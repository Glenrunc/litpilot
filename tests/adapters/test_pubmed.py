import json
import re
from pathlib import Path

import httpx
import pytest

from litpilot.adapters.http import Throttle
from litpilot.adapters.pubmed import BATCH, PubMedClient, search_pubmed
from litpilot.domain.sources import SourceError, TooManyResultsError

API = Path(__file__).parent.parent / "fixtures" / "api"
_RANGE = re.compile(r"^\((.*)\) AND (\d+):(\d+)\[dp\]$")


class FakeNcbi:
    """Serves ESearch counts from a per-year table and one MEDLINE record per EFetch."""

    def __init__(
        self,
        per_year: dict[int, int],
        total: int | None = None,
        warnings: dict[str, list[str]] | None = None,
    ) -> None:
        self.per_year = per_year
        self.total = total if total is not None else sum(per_year.values())
        self.warnings = warnings  # warninglist of the whole (undated) query
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        params = request.url.params
        if request.url.path.endswith("esearch.fcgi"):
            match = _RANGE.match(params["term"])
            if match:
                start, end = int(match.group(2)), int(match.group(3))
                count = sum(n for y, n in self.per_year.items() if start <= y <= end)
                env = f"{start}-{end}"
            else:
                count, env = self.total, "whole"
            result: dict[str, object] = {"count": str(count), "webenv": env, "querykey": "1"}
            if env == "whole" and self.warnings is not None:
                result["warninglist"] = self.warnings
            return httpx.Response(200, json={"esearchresult": result})
        pmid = f"{params['WebEnv']}/{params['retstart']}"
        return httpx.Response(200, text=f"PMID- {len(self.requests)}\nTI  - {pmid}\n")

    def client(self, **kwargs: str) -> PubMedClient:
        transport = httpx.MockTransport(self.handler)
        return PubMedClient(
            httpx.Client(transport=transport), Throttle(0, sleep=lambda _: None), **kwargs
        )

    def esearch_terms(self) -> list[str]:
        return [r.url.params["term"] for r in self.requests if r.url.path.endswith("esearch.fcgi")]

    def efetch_starts(self) -> list[str]:
        return [
            f"{r.url.params['WebEnv']}@{r.url.params['retstart']}"
            for r in self.requests
            if r.url.path.endswith("efetch.fcgi")
        ]


def _real_client() -> tuple[PubMedClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        name = (
            "pubmed_esearch.json"
            if request.url.path.endswith("esearch.fcgi")
            else "pubmed_efetch.txt"
        )
        return httpx.Response(200, text=(API / name).read_text(encoding="utf-8"))

    throttle = Throttle(0, sleep=lambda _: None)
    return PubMedClient(httpx.Client(transport=httpx.MockTransport(handler)), throttle), seen


def test_small_search_with_real_responses() -> None:
    client, seen = _real_client()
    result = search_pubmed("TERM", client, current_year=2026)
    assert [r.pmid for r in result.records] == [
        "32057211",
        "32020836",
        "32007143",
        "31995857",
        "31987001",
        "31978945",
    ]
    assert (result.source, result.query, result.total, result.notes) == ("pubmed", "TERM", 6, ())
    assert dict(seen[0].url.params) == {
        "db": "pubmed",
        "term": "TERM",
        "retmode": "json",
        "usehistory": "y",
        "retmax": "0",
        "tool": "litpilot",
    }
    assert dict(seen[1].url.params) == {
        "db": "pubmed",
        "WebEnv": "MCID_6b0c73bf12c67c88e4001d13",
        "query_key": "1",
        "retstart": "0",
        "retmax": str(BATCH),
        "rettype": "medline",
        "retmode": "text",
        "tool": "litpilot",
    }


def test_identity_includes_key_and_email_only_when_given() -> None:
    fake = FakeNcbi({2020: 0})
    search_pubmed("T", fake.client(api_key="K", email="me@example.org"), current_year=2026)
    params = fake.requests[0].url.params
    assert (params["api_key"], params["email"], params["tool"]) == (
        "K",
        "me@example.org",
        "litpilot",
    )


def test_batches_of_500() -> None:
    fake = FakeNcbi({2020: 1001})
    result = search_pubmed("T", fake.client(), current_year=2026)
    assert fake.efetch_starts() == ["whole@0", "whole@500", "whole@1000"]
    assert len(result.records) == 3


def test_exactly_9999_is_not_split() -> None:
    fake = FakeNcbi({2020: 9_999})
    result = search_pubmed("T", fake.client(), current_year=2026)
    assert (fake.esearch_terms(), result.notes) == (["T"], ())


def test_large_search_is_split_by_date_ranges() -> None:
    fake = FakeNcbi({2020: 6_000, 2021: 6_000})
    result = search_pubmed("T", fake.client(), current_year=2026)
    assert fake.esearch_terms() == [
        "T",
        "(T) AND 1800:2027[dp]",
        "(T) AND 1800:1913[dp]",
        "(T) AND 1914:2027[dp]",
        "(T) AND 1914:1970[dp]",
        "(T) AND 1971:2027[dp]",
        "(T) AND 1971:1999[dp]",
        "(T) AND 2000:2027[dp]",
        "(T) AND 2000:2013[dp]",
        "(T) AND 2014:2027[dp]",
        "(T) AND 2014:2020[dp]",
        "(T) AND 2021:2027[dp]",
    ]
    starts = fake.efetch_starts()
    assert starts[:2] == ["2014-2020@0", "2014-2020@500"]
    assert (len(starts), starts[-1]) == (24, "2021-2027@5500")
    assert (result.total, len(result.records)) == (12_000, 24)
    assert result.notes == (
        "Split by publication date to pass the 9,999-record limit: "
        "2014-2020 (6000), 2021-2027 (6000)",
    )


def test_split_that_misses_records_is_reported() -> None:
    fake = FakeNcbi({2020: 6_000, 2021: 6_000}, total=12_010)
    result = search_pubmed("T", fake.client(), current_year=2026)
    assert result.notes[1] == (
        "Date ranges cover 12000 of 12010 records "
        "(records whose date falls outside every range are missing)"
    )


def test_single_year_over_limit_is_refused() -> None:
    fake = FakeNcbi({2020: 10_000})
    with pytest.raises(SourceError) as exc_info:
        search_pubmed("T", fake.client(), current_year=2020)
    assert str(exc_info.value) == (
        "pubmed: 10000 records in 2020 alone; narrow the search "
        "(splitting below one year is not supported yet)"
    )


def test_too_many_results() -> None:
    fake = FakeNcbi({2020: 101})
    with pytest.raises(TooManyResultsError) as exc_info:
        search_pubmed("T", fake.client(), current_year=2026, max_records=100)
    assert (exc_info.value.total, fake.efetch_starts()) == (101, [])


def test_esearch_error_with_raw_newline() -> None:
    body = '{"esearchresult":{"ERROR":"Search Backend failed:\n\'retstart\' too large"}}'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body)

    client = PubMedClient(
        httpx.Client(transport=httpx.MockTransport(handler)), Throttle(0, sleep=lambda _: None)
    )
    with pytest.raises(SourceError) as exc_info:
        search_pubmed("T", client, current_year=2026)
    assert str(exc_info.value) == "pubmed: Search Backend failed:\n'retstart' too large"


def test_empty_result() -> None:
    fake = FakeNcbi({})
    result = search_pubmed("T", fake.client(), current_year=2026)
    assert (result.total, result.records, fake.efetch_starts()) == (0, (), [])


def test_esearch_real_fixture_is_valid_json() -> None:
    data = json.loads((API / "pubmed_esearch.json").read_text(encoding="utf-8"))
    assert data["esearchresult"]["count"] == "6"


# ------------------------------------------------------------- mutation-testing gaps


def test_records_are_tagged_pubmed() -> None:
    client, _ = _real_client()
    keys = [r.key for r in search_pubmed("TERM", client, current_year=2026).records]
    assert keys[:2] == ["pubmed:32057211", "pubmed:32020836"]


def test_split_sub_range_of_exactly_9999_is_not_split_further() -> None:
    fake = FakeNcbi({2020: 9_999, 2021: 1})
    result = search_pubmed("T", fake.client(), current_year=2026)
    assert fake.esearch_terms()[-2:] == ["(T) AND 2014:2020[dp]", "(T) AND 2021:2027[dp]"]
    assert (result.source, result.query) == ("pubmed", "T")


def test_default_limit_is_50000() -> None:
    fake = FakeNcbi({2020: 50_001})
    with pytest.raises(TooManyResultsError) as exc_info:
        search_pubmed("T", fake.client(), current_year=2026)
    assert (exc_info.value.source, exc_info.value.limit) == ("pubmed", 50_000)


def test_limit_boundary_is_inclusive() -> None:
    fake = FakeNcbi({2020: 100})
    assert search_pubmed("T", fake.client(), current_year=2026, max_records=100).total == 100


@pytest.mark.parametrize("failing", ["esearch.fcgi", "efetch.fcgi"])
def test_http_errors_name_pubmed(failing: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(failing):
            return httpx.Response(400, text="bad")
        body = {"esearchresult": {"count": "1", "webenv": "W", "querykey": "1"}}
        return httpx.Response(200, json=body)

    client = PubMedClient(
        httpx.Client(transport=httpx.MockTransport(handler)), Throttle(0, sleep=lambda _: None)
    )
    with pytest.raises(SourceError) as exc_info:
        search_pubmed("T", client, current_year=2026)
    assert str(exc_info.value) == "pubmed: HTTP 400: bad"


def _client_answering(esearch: dict[str, object]) -> PubMedClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json=esearch)
        return httpx.Response(200, text="PMID- 1\nTI  - A record\n")

    transport = httpx.MockTransport(handler)
    return PubMedClient(httpx.Client(transport=transport), Throttle(0, sleep=lambda _: None))


def test_a_term_pubmed_does_not_recognise_is_reported_in_the_notes() -> None:
    # Real reply: PubMed drops an unknown MeSH heading from the search without an error.
    reply = json.loads((API / "pubmed_esearch_warnings.json").read_text(encoding="utf-8"))
    result = search_pubmed("TERM", _client_answering(reply), current_year=2026)
    assert (result.total, result.notes) == (696, ())
    assert result.warnings == (
        'PubMed did not recognise "Protective Gloves"[Mesh] and searched without it: '
        "check the term (a MeSH heading must be written as in the MeSH Browser)",
    )


def test_every_kind_of_pubmed_warning_becomes_a_note() -> None:
    reply: dict[str, object] = {
        "esearchresult": {
            "count": "1",
            "webenv": "W",
            "querykey": "1",
            "errorlist": {"phrasesnotfound": ["zzyzx"], "fieldsnotfound": ["[xyz]"]},
            "warninglist": {
                "phrasesignored": ["and"],
                "quotedphrasesnotfound": ['"a b"', '"c d"'],
                "outputmessages": ["No items found."],
            },
        }
    }
    result = search_pubmed("T", _client_answering(reply), current_year=2026)
    assert result.warnings == (
        "PubMed found no record with zzyzx and searched without it",
        "PubMed does not know the field [xyz] and searched without it",
        "PubMed ignored and (a word it does not search)",
        'PubMed did not recognise "a b" and searched without it: check the term '
        "(a MeSH heading must be written as in the MeSH Browser)",
        'PubMed did not recognise "c d" and searched without it: check the term '
        "(a MeSH heading must be written as in the MeSH Browser)",
    )


def test_a_split_search_keeps_the_warnings_apart_from_its_notes() -> None:
    fake = FakeNcbi({2020: 6000, 2021: 6000}, warnings={"quotedphrasesnotfound": ['"x"[Mesh]']})
    result = search_pubmed("T", fake.client(), current_year=2026)
    assert result.warnings == (
        'PubMed did not recognise "x"[Mesh] and searched without it: check the term '
        "(a MeSH heading must be written as in the MeSH Browser)",
    )
    assert result.notes[0].startswith("Split by publication date")


def test_a_search_without_warnings_has_no_notes() -> None:
    client, _ = _real_client()
    result = search_pubmed("TERM", client, current_year=2026)
    assert (result.notes, result.warnings) == ((), ())
