"""Europe PMC REST search (https://europepmc.org/RestfulWebService), cursor paging.

A query with checks (truncated phrases, searched wider than written) keeps only the
records whose title or abstract has the phrases as written; a note gives both counts.
"""

import re

import httpx

from litpilot.adapters.http import Throttle, get
from litpilot.domain.api_queries import EuropePmcQuery
from litpilot.domain.json_values import at, objects, string, strings
from litpilot.domain.phrases import passes_checks
from litpilot.domain.record import Record, clean, normalise_doi, normalise_pmid, parse_year
from litpilot.domain.sources import SourceResult, TooManyResultsError

URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PAGE_SIZE = 1000
_TAG = re.compile(r"<[^>]+>")


def _strip_tags(text: str | None) -> str | None:
    return clean(_TAG.sub(" ", text)) if text else None


def _record(result: dict[str, object]) -> Record:
    return Record(
        source="europepmc",
        source_id=f"{result['source']}:{result['id']}",
        title=_strip_tags(string(result.get("title"))) or "",
        authors=tuple(
            name
            for a in objects(at(result, "authorList", "author"))
            if (name := clean(string(a.get("fullName"))))
        ),
        year=parse_year(string(result.get("pubYear"))),
        journal=clean(string(at(result, "journalInfo", "journal", "title"))),
        volume=clean(string(at(result, "journalInfo", "volume"))),
        issue=clean(string(at(result, "journalInfo", "issue"))),
        pages=clean(string(result.get("pageInfo"))),
        doi=normalise_doi(string(result.get("doi"))),
        pmid=normalise_pmid(string(result.get("pmid"))),
        abstract=_strip_tags(string(result.get("abstractText"))),
        keywords=tuple(
            k for kw in strings(at(result, "keywordList", "keyword")) if (k := clean(kw))
        ),
    )


def search_europepmc(
    query: EuropePmcQuery,
    client: httpx.Client,
    throttle: Throttle,
    max_records: int = 50_000,
) -> SourceResult:
    params = {
        "query": query.query,
        "format": "json",
        "resultType": "core",
        "pageSize": str(PAGE_SIZE),
        "cursorMark": "*",
    }
    records: list[Record] = []
    total = 0
    while True:
        data = get(client, URL, params, throttle, "europepmc").json()
        if params["cursorMark"] == "*":
            total = int(data["hitCount"])
            if total > max_records:
                raise TooManyResultsError("europepmc", total, max_records)
        results = objects(at(data, "resultList", "result"))
        records += [_record(r) for r in results]
        cursor = string(at(data, "nextCursorMark"))
        if not results or not cursor or cursor == params["cursorMark"]:
            break
        params["cursorMark"] = cursor
    if not query.checks:
        return SourceResult("europepmc", query.query, total, tuple(records), query.notes)
    kept = tuple(r for r in records if passes_checks(r, query.checks))
    note = (
        f"{len(records)} records returned by Europe PMC; {len(kept)} kept after checking "
        "each record's title and abstract for the truncated phrases as written"
    )
    return SourceResult("europepmc", query.query, total, kept, (*query.notes, note))
