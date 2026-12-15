"""PubMed search through NCBI E-utilities (ESearch + EFetch in MEDLINE format).

ESearch and EFetch can only reach the first 9,999 records of one query, so larger
result sets are split into publication-date ranges, the way NCBI's EDirect does,
and the parts are checked to add up to the total.
"""

import json
from dataclasses import dataclass

import httpx

from litpilot.adapters.http import Throttle, get
from litpilot.domain.importers import parse_nbib
from litpilot.domain.json_values import at, strings
from litpilot.domain.record import Record
from litpilot.domain.sources import SourceError, SourceResult, TooManyResultsError

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
MAX_PER_QUERY = 9_999
BATCH = 500
FIRST_YEAR = 1800
TOOL = "litpilot"


@dataclass(frozen=True)
class _Search:
    count: int
    webenv: str
    query_key: str
    warnings: tuple[str, ...] = ()  # parts of the query PubMed left out


# PubMed answers a query it could only partly read with warnings, not an error: the parts
# it does not recognise are dropped from the search. Each becomes a warning of the search.
_WARNINGS = (
    ("errorlist", "phrasesnotfound", "PubMed found no record with {} and searched without it"),
    ("errorlist", "fieldsnotfound", "PubMed does not know the field {} and searched without it"),
    ("warninglist", "phrasesignored", "PubMed ignored {} (a word it does not search)"),
    (
        "warninglist",
        "quotedphrasesnotfound",
        "PubMed did not recognise {} and searched without it: check the term "
        "(a MeSH heading must be written as in the MeSH Browser)",
    ),
)


def _warnings(result: object) -> tuple[str, ...]:
    return tuple(
        message.format(term)
        for block, kind, message in _WARNINGS
        for term in strings(at(result, block, kind))
    )


class PubMedClient:
    def __init__(
        self,
        client: httpx.Client,
        throttle: Throttle,
        api_key: str | None = None,
        email: str | None = None,
    ) -> None:
        self.client = client
        self.throttle = throttle
        self.identity = {"tool": TOOL}
        if api_key:
            self.identity["api_key"] = api_key
        if email:
            self.identity["email"] = email

    def esearch(self, term: str) -> _Search:
        params = {"db": "pubmed", "term": term, "retmode": "json", "usehistory": "y"}
        params |= {"retmax": "0"} | self.identity
        response = get(self.client, f"{BASE}/esearch.fcgi", params, self.throttle, "pubmed")
        # NCBI error messages can contain raw newlines, which strict JSON rejects.
        result = json.loads(response.text, strict=False)["esearchresult"]
        if "ERROR" in result:
            raise SourceError(f"pubmed: {result['ERROR']}")
        return _Search(
            int(result["count"]), result["webenv"], result["querykey"], _warnings(result)
        )

    def efetch(self, search: _Search, start: int) -> list[Record]:
        params = {
            "db": "pubmed",
            "WebEnv": search.webenv,
            "query_key": search.query_key,
            "retstart": str(start),
            "retmax": str(BATCH),
            "rettype": "medline",
            "retmode": "text",
        } | self.identity
        response = get(self.client, f"{BASE}/efetch.fcgi", params, self.throttle, "pubmed")
        return parse_nbib(response.text, "pubmed")


def _date_ranges(
    client: PubMedClient, term: str, start: int, end: int
) -> list[tuple[int, int, _Search]]:
    """Split [start, end] into year ranges that each match at most MAX_PER_QUERY records."""
    search = client.esearch(f"({term}) AND {start}:{end}[dp]")
    if search.count <= MAX_PER_QUERY:
        return [(start, end, search)] if search.count else []
    if start == end:
        raise SourceError(
            f"pubmed: {search.count} records in {start} alone; narrow the search "
            "(splitting below one year is not supported yet)"
        )
    middle = (start + end) // 2
    return _date_ranges(client, term, start, middle) + _date_ranges(client, term, middle + 1, end)


def _fetch_all(client: PubMedClient, search: _Search) -> list[Record]:
    records: list[Record] = []
    for start in range(0, search.count, BATCH):
        records += client.efetch(search, start)
    return records


def search_pubmed(
    term: str, client: PubMedClient, current_year: int, max_records: int = 50_000
) -> SourceResult:
    whole = client.esearch(term)
    if whole.count > max_records:
        raise TooManyResultsError("pubmed", whole.count, max_records)
    if whole.count <= MAX_PER_QUERY:
        records = tuple(_fetch_all(client, whole))
        return SourceResult("pubmed", term, whole.count, records, (), whole.warnings)

    ranges = _date_ranges(client, term, FIRST_YEAR, current_year + 1)
    records = [r for _, _, search in ranges for r in _fetch_all(client, search)]
    split_total = sum(search.count for _, _, search in ranges)
    notes = [
        "Split by publication date to pass the 9,999-record limit: "
        + ", ".join(f"{a}-{b} ({s.count})" for a, b, s in ranges),
    ]
    if split_total != whole.count:
        notes.append(
            f"Date ranges cover {split_total} of {whole.count} records "
            "(records whose date falls outside every range are missing)"
        )
    return SourceResult("pubmed", term, whole.count, tuple(records), tuple(notes), whole.warnings)
