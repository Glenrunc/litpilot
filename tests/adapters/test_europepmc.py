import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from litpilot.adapters.europepmc import PAGE_SIZE, search_europepmc
from litpilot.adapters.http import Throttle
from litpilot.domain.api_queries import EuropePmcQuery
from litpilot.domain.record import Record
from litpilot.domain.sources import SourceError, TooManyResultsError

API = Path(__file__).parent.parent / "fixtures" / "api"
QUERY = EuropePmcQuery(query="TITLE_ABS:(x)", notes=("n",))


def _load(name: str) -> dict[str, Any]:
    return json.loads((API / name).read_text(encoding="utf-8"))


def _serve(*pages: dict[str, Any]) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    queue = list(pages)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=queue.pop(0))

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def _throttle() -> Throttle:
    return Throttle(0, sleep=lambda _: None)


def test_real_pages_are_followed_until_empty_page() -> None:
    page1, page2 = _load("europepmc_page1.json"), _load("europepmc_page2.json")
    last: dict[str, Any] = {"hitCount": 1615, "nextCursorMark": "END", "resultList": {"result": []}}
    client, seen = _serve(page1, page2, last)
    result = search_europepmc(QUERY, client, _throttle())
    assert [r.source_id for r in result.records] == [
        "MED:33088307",
        "MED:33042478",
        "MED:33088432",
        "MED:32111295",
    ]
    assert [r.url.params["cursorMark"] for r in seen] == [
        "*",
        "AoIIP9vjnCg0MjQyODYyMw==",
        "AoIIP9Kc5Sg0MTE0MTg2Nw==",
    ]
    assert dict(seen[0].url.params) == {
        "query": "TITLE_ABS:(x)",
        "format": "json",
        "resultType": "core",
        "pageSize": str(PAGE_SIZE),
        "cursorMark": "*",
    }
    assert (result.source, result.query, result.total, result.notes) == (
        "europepmc",
        "TITLE_ABS:(x)",
        1615,
        ("n",),
    )
    assert result.records[0] == Record(
        source="europepmc",
        source_id="MED:33088307",
        title="Bioinformatics analysis of Wuhan novel coronavirus pathogen: A clue for finding "
        "antiviral drug against Wuhan novel coronavirus.",
        authors=("Mungmunpuntipantip R", "Wiwanitkit V"),
        year=2020,
        journal="Journal of research in medical sciences : the official journal of Isfahan "
        "University of Medical Sciences",
        volume="25",
        pages="70",
        doi="10.4103/jrms.jrms_109_20",
        pmid="33088307",
    )


@pytest.mark.parametrize("next_cursor", [None, "*"])
def test_stops_without_new_cursor(next_cursor: str | None) -> None:
    page: dict[str, Any] = {"hitCount": 1, "resultList": {"result": [{"id": "1", "source": "PPR"}]}}
    if next_cursor is not None:
        page["nextCursorMark"] = next_cursor
    client, seen = _serve(page)
    result = search_europepmc(QUERY, client, _throttle())
    assert ([r.key for r in result.records], len(seen)) == (["europepmc:PPR:1"], 1)


def test_strips_html_and_maps_keywords_and_issue() -> None:
    result_json: dict[str, Any] = {
        "id": "9",
        "source": "MED",
        "title": "A <i>title</i>",
        "abstractText": "<h4>Background</h4>Some <b>bold</b> text.",
        "journalInfo": {"issue": "4", "journal": {}},
        "keywordList": {"keyword": ["k1", " ", "k2"]},
        "authorList": {"author": [{"fullName": "Doe J"}, {"lastName": "NoFullName"}]},
        "pubYear": "2021",
    }
    client, _ = _serve({"hitCount": 1, "resultList": {"result": [result_json]}})
    [record] = search_europepmc(QUERY, client, _throttle()).records
    assert (record.title, record.abstract, record.keywords, record.issue, record.authors) == (
        "A title",
        "Background Some bold text.",
        ("k1", "k2"),
        "4",
        ("Doe J",),
    )


def test_empty_response() -> None:
    client, _ = _serve({"hitCount": 0, "resultList": {"result": []}})
    result = search_europepmc(QUERY, client, _throttle())
    assert (result.total, result.records) == (0, ())


def test_too_many_results() -> None:
    client, _ = _serve({"hitCount": "11", "resultList": {"result": []}})
    with pytest.raises(TooManyResultsError) as exc_info:
        search_europepmc(QUERY, client, _throttle(), max_records=10)
    assert (exc_info.value.total, exc_info.value.source) == (11, "europepmc")


def test_max_records_boundary_is_inclusive() -> None:
    client, _ = _serve({"hitCount": 10, "resultList": {"result": []}})
    assert search_europepmc(QUERY, client, _throttle(), max_records=10).total == 10


def test_default_limit_and_error_fields() -> None:
    client, _ = _serve({"hitCount": 50_001, "resultList": {"result": []}})
    with pytest.raises(TooManyResultsError) as exc_info:
        search_europepmc(QUERY, client, _throttle())
    assert (exc_info.value.limit, str(exc_info.value)) == (
        50_000,
        "europepmc: 50001 results exceed the limit of 50000; narrow the search or raise the limit",
    )


def test_missing_title_becomes_empty_string() -> None:
    client, _ = _serve({"hitCount": 1, "resultList": {"result": [{"id": "1", "source": "MED"}]}})
    assert search_europepmc(QUERY, client, _throttle()).records[0].title == ""


def test_http_error_names_europepmc() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400, text="bad")))
    with pytest.raises(SourceError) as exc_info:
        search_europepmc(QUERY, client, _throttle())
    assert str(exc_info.value) == "europepmc: HTTP 400: bad"


def _result(pmid: str, title: str, abstract: str | None = None) -> dict[str, Any]:
    return {"source": "MED", "id": pmid, "pmid": pmid, "title": title, "abstractText": abstract}


def test_records_without_the_truncated_phrase_as_written_are_left_out_and_counted() -> None:
    page = {
        "hitCount": 3,
        "nextCursorMark": "END",
        "resultList": {
            "result": [
                _result("1", "Spontaneous thoughts and EEG"),
                _result("2", "Theta rhythm", "Spontaneous activity is thought to rise."),
                _result("3", "Off-task <i>thinking</i>", "Spontaneous thought in class."),
            ]
        },
    }
    query = EuropePmcQuery(
        'TITLE_ABS:((spontaneous AND thought*) OR "off-task")',
        ("a note",),
        (("spontaneous thought*", "off-task"),),
    )
    client, _ = _serve(page, {"hitCount": 3, "nextCursorMark": "END", "resultList": {}})
    result = search_europepmc(query, client, _throttle())
    assert [r.source_id for r in result.records] == ["MED:1", "MED:3"]
    assert (result.source, result.query) == ("europepmc", query.query)
    assert result.total == 3  # Europe PMC's own count, before the check
    assert result.notes == (
        "a note",
        "3 records returned by Europe PMC; 2 kept after checking each record's title and "
        "abstract for the truncated phrases as written",
    )


def test_without_checks_every_record_is_kept_and_no_note_is_added() -> None:
    page = {
        "hitCount": 1,
        "nextCursorMark": "END",
        "resultList": {"result": [_result("1", "Anything")]},
    }
    client, _ = _serve(page, {"hitCount": 1, "nextCursorMark": "END", "resultList": {}})
    result = search_europepmc(QUERY, client, _throttle())
    assert ([r.source_id for r in result.records], result.notes) == (["MED:1"], ("n",))
