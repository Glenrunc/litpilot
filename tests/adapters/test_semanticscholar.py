import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from sysrev_search.adapters.http import MAX_RETRIES, Throttle
from sysrev_search.adapters.semanticscholar import FIELDS, search_semantic_scholar
from sysrev_search.domain.api_queries import SemanticScholarQuery
from sysrev_search.domain.record import Record
from sysrev_search.domain.sources import SourceError, TooManyResultsError

FIXTURE = Path(__file__).parent.parent / "fixtures" / "api" / "semanticscholar_page1.json"
QUERY = SemanticScholarQuery('"systematic review" + screening', "2024", ("a note",))


def _page(total: int, ids: list[str], token: str | None = None) -> dict[str, Any]:
    return {"total": total, "token": token, "data": [{"paperId": i, "title": i} for i in ids]}


def _serve(*responses: httpx.Response) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return queue.pop(0)

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def _json(data: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json=data)


def _throttle() -> Throttle:
    return Throttle(0, sleep=lambda _: None)


def test_maps_recorded_page_and_follows_the_token() -> None:
    page1 = json.loads(FIXTURE.read_text(encoding="utf-8"))
    client, seen = _serve(_json(page1), _json(_page(41, ["P3"])))
    result = search_semantic_scholar(QUERY, client, _throttle())
    first, second, third = result.records
    assert first == Record(
        source="semanticscholar",
        source_id="07a64251b90a91a0d20597457108a9aa9c1845e1",
        title="Exploring the Credibility of Large Language Models for Mental Health "
        "Support: Protocol for a Scoping Review",
        authors=("Dipak Gautam", "P. Kellmeyer"),
        year=2024,
        journal="JMIR Research Protocols",
        volume="14",
        doi="10.2196/62865",
        pmid="39879615",
        abstract=first.abstract,
    )
    assert first.abstract is not None
    assert first.abstract.startswith("Background The rapid evolution of large language models")
    assert (second.journal, second.volume, second.pmid, len(second.authors)) == (
        "The British journal of dermatology",
        None,
        "38330217",
        7,
    )
    assert third.source_id == "P3"
    params = [dict(r.url.params) for r in seen]
    base = {"query": '"systematic review" + screening', "fields": FIELDS, "year": "2024"}
    assert params == [base, {**base, "token": "page-2-token"}]
    assert (result.source, result.total, result.notes) == ("semanticscholar", 41, ("a note",))
    assert result.query == '"systematic review" + screening | year=2024'


def test_sparse_paper_maps_missing_fields_to_none() -> None:
    paper = {"paperId": "P1", "year": "2020", "journal": None, "venue": " Some venue "}
    client, _ = _serve(_json({"total": 1, "data": [paper]}))
    [record] = search_semantic_scholar(QUERY, client, _throttle()).records
    assert record == Record("semanticscholar", "P1", "", journal="Some venue")


def test_no_year_param_and_plain_query_without_limits() -> None:
    client, seen = _serve(_json(_page(0, [])))
    result = search_semantic_scholar(SemanticScholarQuery("x", None, ()), client, _throttle())
    assert ("year" in seen[0].url.params, result.query, result.records) == (False, "x", ())


def test_api_key_goes_in_a_header_not_the_url() -> None:
    client, seen = _serve(_json(_page(2, ["P1"], "t2")), _json(_page(2, ["P2"])))
    search_semantic_scholar(QUERY, client, _throttle(), api_key="secret")
    assert [r.headers.get("x-api-key") for r in seen] == ["secret", "secret"]
    assert all("secret" not in str(r.url) for r in seen)


def test_no_key_header_without_key() -> None:
    client, seen = _serve(_json(_page(0, [])))
    search_semantic_scholar(QUERY, client, _throttle())
    assert "x-api-key" not in seen[0].headers


def test_too_many_results_and_inclusive_boundary() -> None:
    client, _ = _serve(_json(_page(501, [])))
    with pytest.raises(TooManyResultsError) as exc_info:
        search_semantic_scholar(QUERY, client, _throttle(), max_records=500)
    assert (exc_info.value.source, exc_info.value.total, exc_info.value.limit) == (
        "semanticscholar",
        501,
        500,
    )
    client, _ = _serve(_json(_page(500, [])))
    assert search_semantic_scholar(QUERY, client, _throttle(), max_records=500).total == 500


def test_default_limit_is_50000() -> None:
    client, _ = _serve(_json(_page(50_001, [])))
    with pytest.raises(TooManyResultsError) as exc_info:
        search_semantic_scholar(QUERY, client, _throttle())
    assert exc_info.value.limit == 50_000


def test_rate_limit_without_key_suggests_a_key() -> None:
    refusals = [httpx.Response(429, text="Too Many Requests")] * (MAX_RETRIES + 1)
    client, _ = _serve(*refusals)
    with pytest.raises(SourceError) as exc_info:
        search_semantic_scholar(QUERY, client, _throttle())
    assert str(exc_info.value) == (
        "semanticscholar: too many requests from users without an API key; try again later "
        "or set a free key (SEMANTIC_SCHOLAR_API_KEY)"
    )


def test_rate_limit_with_key_and_other_errors_are_reported_as_is() -> None:
    refusals = [httpx.Response(429, text="slow down")] * (MAX_RETRIES + 1)
    client, _ = _serve(*refusals)
    with pytest.raises(SourceError) as keyed:
        search_semantic_scholar(QUERY, client, _throttle(), api_key="k")
    client, _ = _serve(httpx.Response(400, text="bad query"))
    with pytest.raises(SourceError) as invalid:
        search_semantic_scholar(QUERY, client, _throttle())
    assert str(keyed.value) == "semanticscholar: HTTP 429: slow down"
    assert str(invalid.value) == "semanticscholar: HTTP 400: bad query"


def test_journal_pages_and_volume_are_kept() -> None:
    paper = {"paperId": "P1", "journal": {"name": "J", "volume": "18", "pages": " 359-371 "}}
    client, _ = _serve(_json({"total": 1, "data": [paper]}))
    [record] = search_semantic_scholar(QUERY, client, _throttle()).records
    assert (record.journal, record.volume, record.pages) == ("J", "18", "359-371")


def test_page_without_total_counts_as_zero() -> None:
    client, _ = _serve(_json({"data": []}))
    assert search_semantic_scholar(QUERY, client, _throttle()).total == 0


def test_rate_limit_on_a_later_page_also_suggests_a_key() -> None:
    refusals = [httpx.Response(429, text="Too Many Requests")] * (MAX_RETRIES + 1)
    client, _ = _serve(_json(_page(2, ["P1"], "t2")), *refusals)
    with pytest.raises(SourceError) as exc_info:
        search_semantic_scholar(QUERY, client, _throttle())
    assert "set a free key (SEMANTIC_SCHOLAR_API_KEY)" in str(exc_info.value)


def test_rate_limit_on_a_later_page_with_key_is_reported_as_is() -> None:
    refusals = [httpx.Response(429, text="slow down")] * (MAX_RETRIES + 1)
    client, _ = _serve(_json(_page(2, ["P1"], "t2")), *refusals)
    with pytest.raises(SourceError) as exc_info:
        search_semantic_scholar(QUERY, client, _throttle(), api_key="k")
    assert str(exc_info.value) == "semanticscholar: HTTP 429: slow down"
