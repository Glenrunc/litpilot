"""arXiv search API (https://info.arxiv.org/help/api/), Atom feed, offset paging.

arXiv asks for one request every 3 seconds and serves at most 30,000 results per query
(slices of at most 2,000). Pages are sorted by submission date so that offsets stay
stable while paging. A page that comes back empty before the reported total is reached
is an error, not the end: arXiv occasionally returns empty pages, and stopping there
would silently lose records.
"""

from xml.etree.ElementTree import Element

import httpx
from defusedxml.ElementTree import fromstring

from sysrev_search.adapters.http import Throttle, get
from sysrev_search.domain.api_queries import ArxivQuery
from sysrev_search.domain.record import Record, clean, normalise_doi, parse_year
from sysrev_search.domain.sources import SourceError, SourceResult, TooManyResultsError

URL = "https://export.arxiv.org/api/query"
PAGE_SIZE = 1000
MAX_RESULTS = 30_000
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}


def _text(entry: Element, path: str) -> str | None:
    return clean(entry.findtext(path, namespaces=NS))


def arxiv_id(entry_id: str) -> str:
    """'http://arxiv.org/abs/2307.06464v1' -> '2307.06464' (version dropped)."""
    identifier = entry_id.split("/abs/", 1)[-1]
    base, _, version = identifier.rpartition("v")
    return base if base and version.isdigit() else identifier


def _record(entry: Element) -> Record:
    identifier = arxiv_id(_text(entry, "atom:id") or "")
    doi = _text(entry, "arxiv:doi") or f"10.48550/arXiv.{identifier}"
    return Record(
        source="arxiv",
        source_id=identifier,
        title=_text(entry, "atom:title") or "",
        authors=tuple(
            name
            for author in entry.findall("atom:author", NS)
            if (name := _text(author, "atom:name"))
        ),
        year=parse_year(_text(entry, "atom:published")),
        journal="arXiv",
        doi=normalise_doi(doi),
        abstract=_text(entry, "atom:summary"),
    )


def _feed(client: httpx.Client, params: dict[str, str], throttle: Throttle) -> Element:
    try:
        return fromstring(get(client, URL, params, throttle, "arxiv").content)
    except SourceError as exc:
        if "HTTP 403" in str(exc):
            raise SourceError(
                "arxiv: access refused (HTTP 403); arXiv temporarily blocks addresses that "
                "sent too many requests: search arXiv again later"
            ) from exc
        raise


def _search_part(
    search_query: str, client: httpx.Client, throttle: Throttle, limit: int
) -> tuple[int, list[Record]]:
    records: list[Record] = []
    total = 0
    start = 0
    while True:
        params = {
            "search_query": search_query,
            "start": str(start),
            "max_results": str(PAGE_SIZE),
            "sortBy": "submittedDate",
            "sortOrder": "ascending",
        }
        feed = _feed(client, params, throttle)
        if start == 0:
            total = int(feed.findtext("opensearch:totalResults", "0", NS))
            if total > limit:
                raise TooManyResultsError("arxiv", total, limit)
        entries = feed.findall("atom:entry", NS)
        records += [_record(e) for e in entries]
        start += len(entries)
        if start >= total:
            return total, records
        if not entries:
            raise SourceError(
                f"arxiv: empty page at result {start} of {total}; arXiv sometimes returns "
                "empty pages, search again"
            )


def search_arxiv(
    query: ArxivQuery,
    client: httpx.Client,
    throttle: Throttle,
    max_records: int = MAX_RESULTS,
) -> SourceResult:
    """Search arXiv; a query split into parts (URL length limit) is sent part by part and
    the results merged, each paper once, and the total is then the number of papers."""
    limit = min(max_records, MAX_RESULTS)
    parts = query.parts or (query.search_query,)
    if len(parts) == 1:
        total, records = _search_part(parts[0], client, throttle, limit)
        return SourceResult("arxiv", parts[0], total, tuple(records), query.notes)
    merged: dict[str, Record] = {}
    for part in parts:
        _, records = _search_part(part, client, throttle, limit)
        merged.update((r.source_id, r) for r in records if r.source_id not in merged)
    found = tuple(merged.values())
    return SourceResult("arxiv", "\n".join(parts), len(found), found, query.notes)
