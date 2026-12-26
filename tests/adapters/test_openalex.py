import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from litpilot.adapters.http import Throttle
from litpilot.adapters.openalex import (
    SELECT,
    abstract_from_index,
    search_openalex,
    search_openalex_authors,
)
from litpilot.domain.api_queries import OpenAlexQuery
from litpilot.domain.record import Record
from litpilot.domain.sources import SourceError, TooManyResultsError

FIXTURE = Path(__file__).parent.parent / "fixtures" / "api" / "openalex_page1.json"
FILTER = 'title_abstract_keywords.search.exact:"novel coronavirus",publication_year:2020'
QUERY = OpenAlexQuery(filter=FILTER, notes=("a note",))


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
    assert result.query == f"filter={FILTER}"


def test_sparse_work_maps_missing_fields_to_none() -> None:
    work: dict[str, Any] = {"id": "https://openalex.org/W1", "authorships": [{"author": {}}, {}]}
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
        {"filter": FILTER, "per_page": "100", "cursor": cursor, "select": SELECT}
        for cursor in ("*", "C2", "C3")
    ]
    assert "secret" not in result.query
    assert result.total == 150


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


# ------------------------------------------------------------------ author search

AUTHOR = {
    "id": "https://openalex.org/A5023888391",
    "display_name": "Jane Smallwood",
    "works_count": 312,
}


def _authors_api(works: list[dict[str, Any]]) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path == "/authors/orcid:0000-0002-1825-0097":
            return httpx.Response(200, json=AUTHOR)
        if path == "/authors/A5000000001":
            return httpx.Response(
                200,
                json={
                    "id": "https://openalex.org/A5000000001",
                    "display_name": "Bo Li",
                    "works_count": 7,
                },
            )
        if path.startswith("/authors/"):
            return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(200, json=_page(len(works), works, None))

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_authors_are_resolved_then_their_works_searched() -> None:
    works = _page1()["results"][:2]
    client, seen = _authors_api(works)
    result = search_openalex_authors(
        ["https://orcid.org/0000-0002-1825-0097", "A5000000001"],
        lambda ids: OpenAlexQuery("author.id:" + "|".join(ids), ("a limit note",)),
        client,
        _throttle(),
    )
    assert result.source == "authors"
    assert result.query == "filter=author.id:A5023888391|A5000000001"
    assert result.total == 2
    assert [r.source for r in result.records] == ["authors", "authors"]
    assert result.notes == (
        "0000-0002-1825-0097 = A5023888391 (Jane Smallwood, 312 works)",
        "A5000000001 = A5000000001 (Bo Li, 7 works)",
        "a limit note",
    )
    works_request = seen[-1]
    assert works_request.url.path == "/works"
    assert works_request.url.params["filter"] == "author.id:A5023888391|A5000000001"
    assert works_request.url.params["select"] == SELECT


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ("Jane Smallwood", "'Jane Smallwood' is not an ORCID or an OpenAlex author id (A123...)"),
        ("0000-0000-0000-0000", "openalex: no author with ORCID 0000-0000-0000-0000"),
        ("A9", "openalex: no author A9"),
    ],
)
def test_unknown_or_malformed_authors_stop_the_search(given: str, message: str) -> None:
    client, seen = _authors_api([])
    with pytest.raises(SourceError, match=f"^{re.escape(message)}$"):
        search_openalex_authors([given], lambda _: OpenAlexQuery("x", ()), client, _throttle())
    assert not [r for r in seen if r.url.path == "/works"]


def test_author_lookup_failing_otherwise_is_reported() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(400, text="bad")))
    with pytest.raises(SourceError, match=r"^openalex: HTTP 400: bad$"):
        search_openalex_authors(["A1"], lambda _: OpenAlexQuery("x", ()), client, _throttle())


def test_author_search_sends_the_key_and_pages_past_100_works() -> None:
    seen: list[httpx.Request] = []
    work = _page1()["results"][0]
    pages = [_page(150, [work], "c2"), _page(150, [work], None)]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.startswith("/authors/"):
            return httpx.Response(200, json=AUTHOR)
        return httpx.Response(200, json=pages.pop(0))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = search_openalex_authors(
        ["0000-0002-1825-009x"],
        lambda ids: OpenAlexQuery("author.id:x", ()),
        client,
        _throttle(),
        api_key="secret",
    )
    assert result.total == 150
    assert len(seen) == 3
    assert all(r.headers["Authorization"] == "Bearer secret" for r in seen)
    assert seen[0].url.path == "/authors/orcid:0000-0002-1825-009X"
    assert result.notes[0].startswith("0000-0002-1825-009X = A5023888391")


def test_query_warnings_become_search_warnings() -> None:
    warned = OpenAlexQuery(filter=FILTER, notes=("a note",), warnings=("a warning",))
    client, _ = _serve(_page(0, [], None))
    result = search_openalex(warned, client, _throttle())
    assert (result.notes, result.warnings) == (("a note",), ("a warning",))
