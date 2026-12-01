"""Semantic Scholar bulk paper search (https://api.semanticscholar.org/graph/v1), token paging.

Without an API key, requests share a pool with every unauthenticated user and are often
refused (HTTP 429) at busy times; a free key allows 1 request per second. The key goes
in the x-api-key header, never in the URL.
"""

from typing import Any

import httpx

from sysrev_search.adapters.http import Throttle, get
from sysrev_search.domain.api_queries import SemanticScholarQuery
from sysrev_search.domain.record import Record, clean, normalise_doi, normalise_pmid
from sysrev_search.domain.sources import SourceError, SourceResult, TooManyResultsError

URL = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
FIELDS = "title,abstract,authors,year,venue,journal,externalIds"


def _record(paper: dict[str, Any]) -> Record:
    journal = paper.get("journal") or {}
    ids = paper.get("externalIds") or {}
    year = paper.get("year")
    return Record(
        source="semanticscholar",
        source_id=paper["paperId"],
        title=clean(paper.get("title")) or "",
        authors=tuple(name for a in paper.get("authors") or [] if (name := clean(a.get("name")))),
        year=year if isinstance(year, int) else None,
        journal=clean(journal.get("name")) or clean(paper.get("venue")),
        volume=clean(journal.get("volume")),
        pages=clean(journal.get("pages")),
        doi=normalise_doi(ids.get("DOI")),
        pmid=normalise_pmid(ids.get("PubMed")),
        abstract=clean(paper.get("abstract")),
    )


def _page(
    client: httpx.Client, params: dict[str, str], throttle: Throttle, keyed: bool
) -> dict[str, Any]:
    try:
        return get(client, URL, params, throttle, "semanticscholar").json()
    except SourceError as exc:
        if not keyed and "HTTP 429" in str(exc):
            raise SourceError(
                "semanticscholar: too many requests from users without an API key; try "
                "again later or set a free key (SEMANTIC_SCHOLAR_API_KEY)"
            ) from exc
        raise


def search_semantic_scholar(
    query: SemanticScholarQuery,
    client: httpx.Client,
    throttle: Throttle,
    api_key: str | None = None,
    max_records: int = 50_000,
) -> SourceResult:
    if api_key:
        # The client must be dedicated to Semantic Scholar (one is created per search).
        client.headers["x-api-key"] = api_key
    params = {"query": query.query, "fields": FIELDS}
    if query.year:
        params["year"] = query.year
    data = _page(client, params, throttle, bool(api_key))
    total = int(data.get("total") or 0)
    if total > max_records:
        raise TooManyResultsError("semanticscholar", total, max_records)
    papers: list[dict[str, Any]] = list(data.get("data") or [])
    while token := data.get("token"):
        data = _page(client, {**params, "token": token}, throttle, bool(api_key))
        papers += data.get("data") or []
    shown = query.query + (f" | year={query.year}" if query.year else "")
    return SourceResult(
        "semanticscholar", shown, total, tuple(_record(p) for p in papers), query.notes
    )
