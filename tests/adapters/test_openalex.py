import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from sysrev_search.adapters.http import Throttle
from sysrev_search.adapters.openalex import SELECT, abstract_from_index, search_openalex
from sysrev_search.domain.api_queries import OpenAlexQuery
from sysrev_search.domain.record import Record
from sysrev_search.domain.sources import SourceError, TooManyResultsError

FIXTURE = Path(__file__).parent.parent / "fixtures" / "api" / "openalex_page1.json"
QUERY = OpenAlexQuery(
    search='"novel coronavirus" AND pneumonia AND wuhan',
    filter="publication_year:2020",
    notes=("a note",),
)


def _page1() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _page(count: int, results: list[dict[str, Any]], next_cursor: str | None) -> dict[str, Any]:
    return {"meta": {"count": count, "next_cursor": next_cursor}, "results": results}


def _serve(*pages: dict[str, Any]) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    queue = list(pages)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=queue.pop(0))

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def _throttle() -> Throttle:
    return Throttle(0, sleep=lambda _: None)


def test_abstract_from_inverted_index() -> None:
    assert abstract_from_index({"b": [1], "a": [0, 2]}) == "a b a"


@pytest.mark.parametrize("index", [None, {}])
def test_abstract_from_empty_index(index: dict[str, list[int]] | None) -> None:
    assert abstract_from_index(index) is None


def test_maps_real_work_to_record() -> None:
    page = _page1()
    page["meta"]["count"] = 2
    client, _ = _serve(_page(2, page["results"], None))
    result = search_openalex(QUERY, client, _throttle())
    first = result.records[0]
    assert first.abstract is not None
    assert first.abstract.startswith(
        "BACKGROUND: The initial cases of novel coronavirus (2019-nCoV)-infected pneumonia"
    )
    assert first.abstract.endswith("and Technology of China and others.).")
    assert first.authors[:3] == ("Qun Li", "Xuhua Guan", "Peng Wu")
    assert (len(first.authors), first.authors[-1]) == (45, "Zijian Feng")
    expected = Record(
        source="openalex",
        source_id="W3003668884",
        title="Early Transmission Dynamics in Wuhan, China, of Novel Coronavirus\u2013Infected "
        "Pneumonia",
        authors=first.authors,
        year=2020,
        journal="New England Journal of Medicine",
        volume="382",
        issue="13",
        pages="1199-1207",
        doi="10.1056/nejmoa2001316",
        pmid="31995857",
        abstract=first.abstract,
        keywords=(
            "novel coronavirus",
            "SARS-CoV-2",
            "COVID-19 pandemic",
            "transmission dynamics",
            "Wuhan",
            "incubation period",
            "serial interval",
            "epidemic doubling time",
            "basic reproduction number",
            "human-to-human transmission",
            "epidemic control",
        ),
    )
    assert first == expected
    second = result.records[1]
    assert (second.key, second.pages, second.doi) == (
        "openalex:W3006967091",
        "19",
        "10.1186/s40169-020-00271-z",
    )
    assert (result.source, result.total, result.notes) == ("openalex", 2, ("a note",))
    assert (
        result.query == '"novel coronavirus" AND pneumonia AND wuhan | filter=publication_year:2020'
    )


def test_sparse_work_maps_missing_fields_to_none() -> None:
    work = {"id": "https://openalex.org/W1", "authorships": [{"author": {}}, {}]}
    client, _ = _serve(_page(1, [work], None))
    [record] = search_openalex(QUERY, client, _throttle()).records
    assert record == Record(source="openalex", source_id="W1", title="")


def test_follows_cursor_with_api_key_and_hides_key_from_query() -> None:
    works = _page1()["results"]
    client, seen = _serve(
        _page(150, works[:1], "C2"), _page(150, works[1:], "C3"), _page(150, [], None)
    )
    result = search_openalex(QUERY, client, _throttle(), api_key="secret")
    assert [r.source_id for r in result.records] == ["W3003668884", "W3006967091"]
    assert [dict(r.url.params) for r in seen] == [
        {
            "search.title_and_abstract.exact": '"novel coronavirus" AND pneumonia AND wuhan',
            "per_page": "100",
            "cursor": cursor,
            "select": SELECT,
            "filter": "publication_year:2020",
        }
        for cursor in ("*", "C2", "C3")
    ]
    assert "secret" not in result.query
    assert result.total == 150


def test_no_filter_param_when_query_has_none() -> None:
    client, seen = _serve(_page(0, [], None))
    result = search_openalex(OpenAlexQuery("x", None, ()), client, _throttle())
    assert ("filter" in seen[0].url.params, result.query, result.records) == (False, "x", ())


def test_more_than_one_page_without_key_is_refused() -> None:
    client, _ = _serve(_page(101, [], "C2"))
    with pytest.raises(SourceError) as exc_info:
        search_openalex(QUERY, client, _throttle())
    assert str(exc_info.value) == (
        "openalex: 101 results need a free API key to page past the first 100; set OPENALEX_API_KEY"
    )


def test_exactly_one_page_without_key_is_allowed() -> None:
    client, _ = _serve(_page(100, [], None))
    assert search_openalex(QUERY, client, _throttle()).total == 100


def test_too_many_results() -> None:
    client, _ = _serve(_page(501, [], "C2"))
    with pytest.raises(TooManyResultsError) as exc_info:
        search_openalex(QUERY, client, _throttle(), api_key="k", max_records=500)
    assert (exc_info.value.total, exc_info.value.limit, exc_info.value.source) == (
        501,
        500,
        "openalex",
    )


def test_max_records_boundary_is_inclusive() -> None:
    client, _ = _serve(_page(500, [], None))
    assert search_openalex(QUERY, client, _throttle(), api_key="k", max_records=500).total == 500


def test_default_limit_is_50000() -> None:
    client, _ = _serve(_page(50_001, [], "C2"))
    with pytest.raises(TooManyResultsError) as exc_info:
        search_openalex(QUERY, client, _throttle(), api_key="k")
    assert exc_info.value.limit == 50_000


def test_http_error_names_openalex() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400, text="bad")))
    with pytest.raises(SourceError) as exc_info:
        search_openalex(QUERY, client, _throttle())
    assert str(exc_info.value) == "openalex: HTTP 400: bad"


# ------------------------------------------- security: API key never in a URL or log


def test_api_key_goes_in_authorization_header_not_url() -> None:
    client, seen = _serve(_page(1, _page1()["results"][:1], None))
    search_openalex(QUERY, client, _throttle(), api_key="secret")
    request = seen[0]
    assert "api_key" not in request.url.params
    assert "secret" not in str(request.url)
    assert request.headers["Authorization"] == "Bearer secret"


def test_no_authorization_header_without_key() -> None:
    client, seen = _serve(_page(1, [], None))
    search_openalex(QUERY, client, _throttle())
    assert "Authorization" not in seen[0].headers
