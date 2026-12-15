#!/usr/bin/env python3
"""Check litpilot's PubMed search strings against PubMed itself.

For each benchmark protocol (benchmarks/recall/protocols.json), build the PubMed string
exactly as the tool does, send it to E-utilities esearch (no record is downloaded) and
record what PubMed says about it: the hit count, errors, and the warnings PubMed gives
for parts it could not use (phrases or MeSH headings not found, ignored terms). PubMed
still answers a query with such a warning, so the hit count alone hides them.

Usage:
  uv run python tools/check_search_strings.py   # writes benchmarks/search_strings/results/
NCBI_API_KEY is read from .env if set (never printed).
"""

from __future__ import annotations

import datetime
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx
from dotenv import load_dotenv

from litpilot.adapters.http import Throttle, get
from litpilot.domain.protocol import Protocol
from litpilot.domain.query import Database, build_search
from litpilot.domain.sources import SourceError

ROOT = Path(__file__).resolve().parent.parent
PROTOCOLS = ROOT / "benchmarks" / "recall" / "protocols.json"
RESULTS = ROOT / "benchmarks" / "search_strings" / "results"
ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"


@dataclass(frozen=True)
class Check:
    topic: str
    query: str
    count: int | None
    problems: tuple[str, ...]  # errors and warnings, as PubMed words them


def problems_of(result: dict[str, object]) -> tuple[str, ...]:
    """PubMed's errors and warnings in an esearch result, one line each."""
    found: list[str] = []
    if "ERROR" in result:
        found.append(f"error: {result['ERROR']}")
    for block in ("errorlist", "warninglist"):
        entries = result.get(block)
        if not isinstance(entries, dict):
            continue
        for kind, values in sorted(cast(dict[str, object], entries).items()):
            if isinstance(values, list) and values:
                listed = cast(list[object], values)
                found.append(f"{block} {kind}: {'; '.join(str(v) for v in listed)}")
    return tuple(found)


def check(topic: str, protocol: Protocol, client: httpx.Client, throttle: Throttle) -> Check:
    query = build_search(protocol, Database.PUBMED).query
    params = {"db": "pubmed", "term": query, "retmode": "json", "retmax": "0"}
    if key := os.environ.get("NCBI_API_KEY"):
        params["api_key"] = key
    response = get(client, ESEARCH, params, throttle, "pubmed")
    result = json.loads(response.text, strict=False)["esearchresult"]
    count = int(result["count"]) if "count" in result else None
    return Check(topic, query, count, problems_of(result))


def to_markdown(checks: list[Check], date: str) -> str:
    lines = [
        f"# PubMed search strings checked against PubMed ({date})",
        "",
        "Each string is built from the benchmark protocol by litpilot and sent to",
        "E-utilities esearch. A problem is an error or warning PubMed returned.",
        "",
        "| Review | Hits | Problems |",
        "|---|---:|---|",
    ]
    for c in checks:
        hits = "—" if c.count is None else str(c.count)
        lines.append(f"| {c.topic} | {hits} | {'<br>'.join(c.problems) or 'none'} |")
    lines += ["", "## Strings sent", ""]
    for c in checks:
        lines += [f"- {c.topic}: `{c.query}`"]
    return "\n".join(lines) + "\n"


def main() -> int:
    load_dotenv(ROOT / ".env", override=False)
    protocols = json.loads(PROTOCOLS.read_text(encoding="utf-8"))
    throttle = Throttle(0.11 if os.environ.get("NCBI_API_KEY") else 0.34)
    checks: list[Check] = []
    with httpx.Client(timeout=60) as client:
        for topic, data in sorted(protocols.items()):
            try:
                checks.append(check(topic, Protocol.from_dict(data), client, throttle))
            except SourceError as exc:
                checks.append(Check(topic, "", None, (f"request failed: {exc}",)))
    date = datetime.date.today().isoformat()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{date}-pubmed.md").write_text(to_markdown(checks, date), encoding="utf-8")
    flagged = [c.topic for c in checks if c.problems]
    print(f"{len(checks)} strings checked, {len(flagged)} with problems: {', '.join(flagged)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
