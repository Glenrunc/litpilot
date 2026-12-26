"""Semantic Scholar bulk paper search (https://api.semanticscholar.org/graph/v1), token paging,
and the ids and open-access PDF of one paper, to find its full text.

Without an API key, requests share a pool with every unauthenticated user and are often
refused (HTTP 429) at busy times; a free key allows 1 request per second. The key goes
in the x-api-key header, never in the URL.
"""

import re
from dataclasses import dataclass

import httpx

from litpilot.adapters.http import Throttle, get
from litpilot.domain.api_queries import SemanticScholarQuery
from litpilot.domain.json_values import at, integer, objects, string
from litpilot.domain.record import Record, clean, normalise_doi, normalise_pmid
from litpilot.domain.sources import SourceError, SourceResult, TooManyResultsError

URL = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
FIELDS = "title,abstract,authors,year,venue,journal,externalIds"
PAPER_URL = "https://api.semanticscholar.org/graph/v1/paper/{paper_id}"
PAPER_FIELDS = "externalIds,openAccessPdf"
_PAPER_ID = re.compile(r"[0-9a-f]{40}")
_DIGITS = re.compile(r"\d+")


def _record(paper: dict[str, object]) -> Record:
    return Record(
        source="semanticscholar",
        source_id=str(paper["paperId"]),
        title=clean(string(paper.get("title"))) or "",
        authors=tuple(
            name for a in objects(paper.get("authors")) if (name := clean(string(a.get("name"))))
        ),
        year=integer(paper.get("year")),
        journal=clean(string(at(paper, "journal", "name"))) or clean(string(paper.get("venue"))),
        volume=clean(string(at(paper, "journal", "volume"))),
        pages=clean(string(at(paper, "journal", "pages"))),
        doi=normalise_doi(string(at(paper, "externalIds", "DOI"))),
        pmid=normalise_pmid(string(at(paper, "externalIds", "PubMed"))),
        abstract=clean(string(paper.get("abstract"))),
    )


def _page(client: httpx.Client, params: dict[str, str], throttle: Throttle, keyed: bool) -> object:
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
    total = integer(at(data, "total")) or 0
    if total > max_records:
        raise TooManyResultsError("semanticscholar", total, max_records)
    papers = objects(at(data, "data"))
    while token := string(at(data, "token")):
        data = _page(client, {**params, "token": token}, throttle, bool(api_key))
        papers += objects(at(data, "data"))
    shown = query.query + (f" | year={query.year}" if query.year else "")
    return SourceResult(
        "semanticscholar", shown, total, tuple(_record(p) for p in papers), query.notes
    )


@dataclass(frozen=True)
class PaperIds:
    """What Semantic Scholar knows of a paper that can lead to its full text."""

    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None  # "PMC123"
    mag: str | None = None  # a Microsoft Academic Graph id, which OpenAlex resolves
    pdf_url: str | None = None  # Semantic Scholar's open-access PDF link

    def described(self) -> str:
        """The ids found, e.g. "DOI 10.1/a, PMCID PMC1"; "no id" when none."""
        named = [
            ("DOI", self.doi),
            ("PMID", self.pmid),
            ("PMCID", self.pmcid),
            ("MAG id", self.mag),
            ("open-access PDF", self.pdf_url),
        ]
        return ", ".join(f"{name} {value}" for name, value in named if value) or "no id"


def _digits(value: str | None) -> str | None:
    return value if value is not None and _DIGITS.fullmatch(value) else None


def paper_ids(
    paper_id: str, client: httpx.Client, throttle: Throttle, api_key: str | None = None
) -> PaperIds:
    """The external ids and open-access PDF link Semantic Scholar gives for a paper id
    (the 40-character id of a record found through Semantic Scholar)."""
    if not _PAPER_ID.fullmatch(paper_id):
        raise SourceError(f"semanticscholar: {paper_id!r} is not a Semantic Scholar paper id")
    if api_key:  # a header, never the URL; the client is dedicated to Semantic Scholar
        client.headers["x-api-key"] = api_key
    url = PAPER_URL.format(paper_id=paper_id)
    paper = get(client, url, {"fields": PAPER_FIELDS}, throttle, "semanticscholar").json()
    pmc = _digits(string(at(paper, "externalIds", "PubMedCentral")))
    return PaperIds(
        doi=normalise_doi(string(at(paper, "externalIds", "DOI"))),
        pmid=normalise_pmid(string(at(paper, "externalIds", "PubMed"))),
        pmcid=f"PMC{pmc}" if pmc else None,
        mag=_digits(string(at(paper, "externalIds", "MAG"))),
        pdf_url=clean(string(at(paper, "openAccessPdf", "url"))),
    )
