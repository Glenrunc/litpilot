#!/usr/bin/env python3
"""Recall benchmark: how many studies included in published Cochrane reviews does the
tool retrieve, from a protocol written from the review title only?

Gold standard: CLEF eHealth 2019 TAR intervention reviews (MIT licence), final
included studies with a PMID (benchmarks/recall/gold.json). Protocols:
benchmarks/recall/protocols.json, written before any search was run.

For each review:
1. search PubMed, Europe PMC and OpenAlex with the protocol (the real web-app wiring);
2. measure recall of the included studies, per source and combined;
3. simulate screening by taking the included studies the search found as seeds for
   citation searching, then measure recall again.

Usage:
  uv run python tools/recall_benchmark.py --count-only     # hit counts only (cheap)
  uv run python tools/recall_benchmark.py [TOPIC ...]      # full run, writes results
API keys are read from .env like the web app (never printed).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from sysrev_search.adapters.http import Throttle
from sysrev_search.adapters.pubmed import PubMedClient
from sysrev_search.domain.api_queries import build_europepmc, build_openalex
from sysrev_search.domain.chasing import new_candidates, seeds_from_records
from sysrev_search.domain.dedup import deduplicate
from sysrev_search.domain.protocol import Protocol
from sysrev_search.domain.query import Database, build_search
from sysrev_search.domain.record import Record
from sysrev_search.domain.sources import SourceError
from sysrev_search.domain.validation import check_known_studies
from sysrev_search.entrypoints.production import production_chaser, production_searchers

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks" / "recall"
SOURCES = ("pubmed", "europepmc", "openalex")


@dataclass
class TopicResult:
    topic: str
    title: str
    included: int
    gold_resolved: int
    hits: dict[str, int | None] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    recall_by_source: dict[str, float | None] = field(default_factory=dict)
    recall_search: float | None = None
    to_screen: int = 0
    recall_with_citations: float | None = None
    citation_new_records: int = 0
    missing_after_all: list[str] = field(default_factory=list)


def _ncbi(client: httpx.Client) -> PubMedClient:
    key = os.environ.get("NCBI_API_KEY") or None
    return PubMedClient(client, Throttle(0.11 if key else 0.34), key)


GOLD_BATCH = 100  # longer [uid] lists exceed the URL length NCBI accepts (HTTP 414)


def fetch_gold(pmids: list[str], client: httpx.Client) -> list[Record]:
    """Bibliographic records of the included studies, from PubMed."""
    ncbi = _ncbi(client)
    records: list[Record] = []
    for first in range(0, len(pmids), GOLD_BATCH):
        batch = pmids[first : first + GOLD_BATCH]
        search = ncbi.esearch(" OR ".join(f"{p}[uid]" for p in batch))
        for start in range(0, search.count, 500):
            records += ncbi.efetch(search, start)
    return [r for r in records if r.pmid in set(pmids)]


def count_hits(protocol: Protocol, client: httpx.Client) -> dict[str, int]:
    """Hit counts per source without downloading records."""
    pubmed = _ncbi(client).esearch(build_search(protocol, Database.PUBMED).query).count
    epmc = client.get(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        params={"query": build_europepmc(protocol).query, "format": "json", "pageSize": "1"},
    ).json()["hitCount"]
    query = build_openalex(protocol)
    params = {"search.title_and_abstract.exact": query.search, "per_page": "1", "select": "id"}
    if query.filter:
        params["filter"] = query.filter
    key = os.environ.get("OPENALEX_API_KEY")
    auth = {"Authorization": f"Bearer {key}"} if key else {}
    openalex = client.get("https://api.openalex.org/works", params=params, headers=auth)
    openalex = openalex.json()["meta"]["count"]
    return {"pubmed": pubmed, "europepmc": int(epmc), "openalex": openalex}


def run_topic(topic: str, gold_entry: dict[str, Any], protocol: Protocol) -> TopicResult:
    with httpx.Client(timeout=60) as client:
        gold = fetch_gold(gold_entry["included_pmids"], client)
    result = TopicResult(topic, gold_entry["title"], len(gold_entry["included_pmids"]), len(gold))
    searchers = production_searchers()
    retrieved: list[Record] = []
    for name in SOURCES:
        try:
            source = searchers[name](protocol)
        except SourceError as exc:
            result.errors[name], result.hits[name] = str(exc), None
            result.recall_by_source[name] = None
            continue
        result.hits[name] = source.total
        result.recall_by_source[name] = check_known_studies(gold, source.records).recall
        retrieved += source.records
    search_check = check_known_studies(gold, retrieved)
    result.recall_search = search_check.recall
    result.to_screen = len(deduplicate(retrieved).records)

    missing = search_check.missing
    if search_check.found:
        try:
            chase = production_chaser()(seeds_from_records(search_check.found))
        except SourceError as exc:
            result.errors["citations"] = str(exc)
        else:
            chased = [*chase.backward, *chase.forward]
            final = check_known_studies(gold, [*retrieved, *chased])
            result.recall_with_citations = final.recall
            result.citation_new_records = len(new_candidates(chase, retrieved).records)
            missing = final.missing
    result.missing_after_all = sorted(r.pmid or r.key for r in missing)
    return result


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.0f}%"


def to_markdown(results: list[TopicResult], date: str) -> str:
    lines = [
        f"# Recall benchmark results ({date})",
        "",
        "| Review | Included | PubMed | Europe PMC | OpenAlex | All sources | To screen | "
        "+ citations | New from citations |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.topic} {r.title} | {r.gold_resolved} | "
            + " | ".join(_pct(r.recall_by_source.get(s)) for s in SOURCES)
            + f" | {_pct(r.recall_search)} | {r.to_screen} | "
            f"{_pct(r.recall_with_citations)} | {r.citation_new_records} |"
        )
    lines += ["", *_summary(results), ""]
    errors = [f"- {r.topic} {name}: {msg}" for r in results for name, msg in r.errors.items()]
    if errors:
        lines += ["## Errors", "", *errors, ""]
    return "\n".join(lines)


def _summary(results: list[TopicResult]) -> list[str]:
    def macro(values: list[float | None]) -> str:
        known = [v for v in values if v is not None]
        return _pct(sum(known) / len(known)) if known else "—"

    def micro(attr: str) -> str:
        found = sum(
            round(getattr(r, attr) * r.gold_resolved)
            for r in results
            if getattr(r, attr) is not None
        )
        total = sum(r.gold_resolved for r in results if getattr(r, attr) is not None)
        return _pct(found / total) if total else "—"

    return [
        "## Summary",
        "",
        f"- Reviews: {len(results)}; included studies with a PubMed record: "
        f"{sum(r.gold_resolved for r in results)}",
        f"- Mean recall per review, search only: {macro([r.recall_search for r in results])}; "
        f"with citation searching: {macro([r.recall_with_citations for r in results])}",
        f"- Recall over all included studies, search only: {micro('recall_search')}; "
        f"with citation searching: {micro('recall_with_citations')}",
    ]


def openalex_budget(client: httpx.Client) -> str:
    """Remaining OpenAlex daily budget for the configured key (free endpoint)."""
    key = os.environ.get("OPENALEX_API_KEY")
    if not key:
        return "no OPENALEX_API_KEY set"
    auth = {"Authorization": f"Bearer {key}"}
    data = client.get("https://api.openalex.org/rate-limit", headers=auth).json()
    data.pop("api_key", None)
    return json.dumps(data, indent=2)


def _load_saved(path: Path) -> dict[str, TopicResult]:
    if not path.exists():
        return {}
    return {item["topic"]: TopicResult(**item) for item in json.loads(path.read_text("utf-8"))}


def _save(path: Path, results: dict[str, TopicResult], date: str) -> None:
    ordered = [results[t] for t in sorted(results)]
    path.write_text(json.dumps([r.__dict__ for r in ordered], indent=2) + "\n", "utf-8")
    path.with_suffix(".md").write_text(to_markdown(ordered, date), "utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Recall benchmark against Cochrane reviews")
    parser.add_argument("topics", nargs="*", help="Topic IDs (default: all)")
    parser.add_argument("--count-only", action="store_true", help="Only report hit counts")
    parser.add_argument("--budget", action="store_true", help="Show remaining OpenAlex budget")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env", override=False)
    gold = json.loads((BENCH / "gold.json").read_text(encoding="utf-8"))
    protocols = json.loads((BENCH / "protocols.json").read_text(encoding="utf-8"))
    topics = args.topics or sorted(gold)

    if args.budget:
        with httpx.Client(timeout=60) as client:
            print(openalex_budget(client))
        return 0

    if args.count_only:
        with httpx.Client(timeout=60) as client:
            for topic in topics:
                counts = count_hits(Protocol.from_dict(protocols[topic]), client)
                print(topic, counts, flush=True)
        return 0

    date = datetime.date.today().isoformat()
    out = BENCH / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{date}.json"
    results = _load_saved(path)  # resume: reviews already measured today are kept
    for topic in topics:
        if topic in results:
            print(topic, "already measured, skipped", flush=True)
            continue
        result = run_topic(topic, gold[topic], Protocol.from_dict(protocols[topic]))
        recalls = _pct(result.recall_search), _pct(result.recall_with_citations)
        print(topic, *recalls, result.errors or "", flush=True)
        results[topic] = result
        _save(path, results, date)
    return 0


if __name__ == "__main__":
    sys.exit(main())
