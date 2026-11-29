"""OpenAlex works search (https://help.openalex.org).

A free API key is required to follow the cursor past the first page; without one,
searches with more than one page of results are refused rather than truncated.
"""

from typing import Any

import httpx

from sysrev_search.adapters.http import Throttle, get
from sysrev_search.domain.api_queries import OpenAlexQuery
from sysrev_search.domain.record import Record, join_pages, normalise_doi, normalise_pmid
from sysrev_search.domain.sources import SourceError, SourceResult, TooManyResultsError

URL = "https://api.openalex.org/works"
PER_PAGE = 100
SELECT = (
    "id,doi,display_name,publication_year,authorships,primary_location,biblio,ids,"
    "abstract_inverted_index,keywords"
)


def abstract_from_index(index: dict[str, list[int]] | None) -> str | None:
    """Rebuild the abstract text from OpenAlex's inverted index {word: [positions]}."""
    if not index:
        return None
    positions = {pos: word for word, places in index.items() for pos in places}
    return " ".join(positions[pos] for pos in sorted(positions))


def _record(work: dict[str, Any]) -> Record:
    biblio = work.get("biblio") or {}
    location = work.get("primary_location") or {}
    pmid_url = (work.get("ids") or {}).get("pmid") or ""
    return Record(
        source="openalex",
        source_id=work["id"].rsplit("/", 1)[-1],
        title=work.get("display_name") or "",
        authors=tuple(
            a["author"]["display_name"]
            for a in work.get("authorships") or []
            if (a.get("author") or {}).get("display_name")
        ),
        year=work.get("publication_year"),
        journal=(location.get("source") or {}).get("display_name"),
        volume=biblio.get("volume"),
        issue=biblio.get("issue"),
        pages=join_pages(biblio.get("first_page"), biblio.get("last_page")),
        doi=normalise_doi(work.get("doi")),
        pmid=normalise_pmid(pmid_url.rsplit("/", 1)[-1]),
        abstract=abstract_from_index(work.get("abstract_inverted_index")),
        keywords=tuple(k["display_name"] for k in work.get("keywords") or []),
    )


def search_openalex(
    query: OpenAlexQuery,
    client: httpx.Client,
    throttle: Throttle,
    api_key: str | None = None,
    max_records: int = 50_000,
) -> SourceResult:
    params = {
        "search.title_and_abstract.exact": query.search,
        "per_page": str(PER_PAGE),
        "cursor": "*",
        "select": SELECT,
    }
    if query.filter:
        params["filter"] = query.filter
    described = query.search + (f" | filter={query.filter}" if query.filter else "")
    if api_key:
        params["api_key"] = api_key

    records: list[Record] = []
    total = 0
    while True:
        data = get(client, URL, params, throttle, "openalex").json()
        if params["cursor"] == "*":
            total = data["meta"]["count"]
            if total > max_records:
                raise TooManyResultsError("openalex", total, max_records)
            if total > PER_PAGE and not api_key:
                raise SourceError(
                    f"openalex: {total} results need a free API key to page past the first "
                    f"{PER_PAGE}; set OPENALEX_API_KEY"
                )
        records += [_record(work) for work in data["results"]]
        cursor = data["meta"].get("next_cursor")
        if not cursor or not data["results"]:
            break
        params["cursor"] = cursor
    return SourceResult("openalex", described, total, tuple(records), query.notes)
