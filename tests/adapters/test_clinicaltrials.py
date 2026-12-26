import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from litpilot.adapters.clinicaltrials import FIELDS, PAGE_SIZE, search_clinicaltrials
from litpilot.adapters.http import Throttle
from litpilot.domain.api_queries import ClinicalTrialsQuery
from litpilot.domain.record import Record
from litpilot.domain.sources import SourceError, TooManyResultsError

API = Path(__file__).parent.parent / "fixtures" / "api"
QUERY = ClinicalTrialsQuery(
    term="(HIIT)", filter="AREA[StudyFirstPostDate]RANGE[MIN,MAX]", notes=("n",)
)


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


def test_real_pages_are_followed_and_mapped() -> None:
    page2 = _load("clinicaltrials_page2.json")
    last: dict[str, Any] = {"studies": []}
    client, seen = _serve(_load("clinicaltrials_page1.json"), page2, last)
    result = search_clinicaltrials(QUERY, client, _throttle())
    assert [r.source_id for r in result.records] == [
        "NCT05110404",
        "NCT03176888",
        "NCT01732705",
        "NCT01983007",
    ]
    assert dict(seen[0].url.params) == {
        "query.term": "(HIIT)",
        "pageSize": str(PAGE_SIZE),
        "fields": FIELDS,
        "countTotal": "true",
        "filter.advanced": "AREA[StudyFirstPostDate]RANGE[MIN,MAX]",
    }
    assert seen[1].url.params["pageToken"] == "token-page-2"
    assert seen[2].url.params["pageToken"] == "token-page-3"
    assert (result.source, result.total, result.notes) == ("clinicaltrials", 99, ("n",))
    assert result.query == "(HIIT) | filter=AREA[StudyFirstPostDate]RANGE[MIN,MAX]"
    first = result.records[0]
    assert first.abstract is not None
    assert first.abstract.startswith("Recently, HIIT has been recommended by the American diabetes")
    assert first == Record(
        source="clinicaltrials",
        source_id="NCT05110404",
        title="EFFECT OF HIGH VERSUS LOW-VOLUME HIGH INTENSITY INTERVAL TRAINING ON GLYCEMIC "
        "AND LIPIDS CONTROL IN TYPE 2 DIABETES",
        year=2021,
        journal="ClinicalTrials.gov",
        abstract=first.abstract,
        keywords=("Diabetes Mellitus", "DM"),
    )
    assert result.records[1].keywords == (
        "Breast Cancer",
        "Exercise",
        "Aerobic capacity",
        "Rehabilitation",
    )


def test_brief_title_when_no_official_title_and_sparse_study() -> None:
    study = {
        "protocolSection": {"identificationModule": {"nctId": "NCT1", "briefTitle": " Short "}}
    }
    client, _ = _serve({"totalCount": 1, "studies": [study]})
    [record] = search_clinicaltrials(QUERY, client, _throttle()).records
    assert record == Record(
        source="clinicaltrials", source_id="NCT1", title="Short", journal="ClinicalTrials.gov"
    )


def test_study_without_titles_and_duplicate_keywords() -> None:
    study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT2"},
            "conditionsModule": {"conditions": ["Asthma", " "], "keywords": ["Asthma", "Child"]},
        }
    }
    client, _ = _serve({"totalCount": 1, "studies": [study]})
    [record] = search_clinicaltrials(QUERY, client, _throttle()).records
    assert (record.title, record.keywords) == ("", ("Asthma", "Child"))


def test_no_filter_param_when_none() -> None:
    client, seen = _serve({"totalCount": 0, "studies": []})
    result = search_clinicaltrials(ClinicalTrialsQuery("(x)", None, ()), client, _throttle())
    assert ("filter.advanced" in seen[0].url.params, result.query, result.total) == (
        False,
        "(x)",
        0,
    )


def test_empty_term_is_refused_without_a_request() -> None:
    client, seen = _serve()
    with pytest.raises(SourceError) as exc_info:
        search_clinicaltrials(ClinicalTrialsQuery("", None, ()), client, _throttle())
    assert str(exc_info.value) == (
        "clinicaltrials: no searchable term (every concept relies on truncation); "
        "add full word forms or MeSH headings"
    )
    assert seen == []


def test_too_many_results_and_default_limit() -> None:
    client, _ = _serve({"totalCount": 50_001, "studies": []})
    with pytest.raises(TooManyResultsError) as exc_info:
        search_clinicaltrials(QUERY, client, _throttle())
    assert (exc_info.value.source, exc_info.value.total, exc_info.value.limit) == (
        "clinicaltrials",
        50_001,
        50_000,
    )


def test_limit_boundary_is_inclusive() -> None:
    client, _ = _serve({"totalCount": 10, "studies": []})
    assert search_clinicaltrials(QUERY, client, _throttle(), max_records=10).total == 10


def test_http_error_names_the_registry() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400, text="bad")))
    with pytest.raises(SourceError) as exc_info:
        search_clinicaltrials(QUERY, client, _throttle())
    assert str(exc_info.value) == "clinicaltrials: HTTP 400: bad"


def test_study_without_nct_number_fails_the_search_with_a_message() -> None:
    study = {"protocolSection": {"identificationModule": {"briefTitle": "No id"}}}
    client, _ = _serve({"totalCount": 1, "studies": [study]})
    with pytest.raises(SourceError, match=r"^clinicaltrials: a study has no NCT number$"):
        search_clinicaltrials(QUERY, client, _throttle())


def test_values_of_an_unexpected_type_count_as_missing() -> None:
    study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT3", "officialTitle": 7, "briefTitle": "Kept"},
            "conditionsModule": {"conditions": ["Asthma", 3, None], "keywords": "not a list"},
            "statusModule": {"studyFirstPostDateStruct": {"date": 2021}},
        }
    }
    client, _ = _serve({"totalCount": 1, "studies": [study, "not a study"]})
    [record] = search_clinicaltrials(QUERY, client, _throttle()).records
    assert (record.title, record.keywords, record.year) == ("Kept", ("Asthma",), None)


def test_query_warnings_become_search_warnings() -> None:
    warned = ClinicalTrialsQuery(term="(HIIT)", filter=None, notes=("n",), warnings=("w",))
    client, _ = _serve({"totalCount": 0, "studies": []})
    result = search_clinicaltrials(warned, client, _throttle())
    assert (result.notes, result.warnings) == (("n",), ("w",))
