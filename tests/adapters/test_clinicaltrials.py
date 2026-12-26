import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from litpilot.adapters.clinicaltrials import FIELDS, PAGE_SIZE, registry_text, search_clinicaltrials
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


# ------------------------------------------------------------------- registry text

STUDY = "clinicaltrials_study_NCT00886483.json"


def _blocks(text: str) -> dict[str, str]:
    """Each blank-line separated block, by its first line."""
    return {block.split("\n", 1)[0]: block for block in text.split("\n\n")}


def test_registry_text_gives_the_study_s_identity_and_design() -> None:
    text = registry_text(_load(STUDY))
    assert text.startswith(
        "ClinicalTrials.gov registry record NCT00886483 (a trial registration, not an "
        "article)\n"
        "Title: Pilot Feasibility Study of Neurofeedback for Attention Deficit Hyperactivity "
        "Disorder (ADHD)\n"
        "Official title: Pilot Explorations of Neurofeedback Issues in ADHD\n"
        "Conditions: Attention Deficit Hyperactivity Disorder\n"
        "Keywords: Neurofeedback\n\n"
        "Brief summary\nNeurofeedback is increasingly advocated for treatment of ADHD"
    )
    assert _blocks(text)["Design"] == (
        "Design\n"
        "Study type: interventional\n"
        "Phases: na\n"
        "Allocation: randomized\n"
        "Intervention model: parallel\n"
        "Primary purpose: treatment\n"
        "Masking: quadruple (participant, care provider, investigator, outcomes assessor)\n"
        "Enrolment: 39 (actual)\n"
        "Status: completed"
    )


def test_registry_text_gives_arms_eligibility_and_outcomes() -> None:
    text = registry_text(_load(STUDY))
    arms = _blocks(text)["Arms and interventions"]
    assert "\n- Active neurofeedback (active comparator): In the active neurofeedback" in arms
    assert "\n  Interventions: Device: Sham neurofeedback\n" in arms
    assert "\n- Intervention Sham neurofeedback (device): Active neurofeedback vs. sham" in arms
    eligibility = _blocks(text)["Eligibility"]
    assert eligibility.startswith("Eligibility\nSex: all\nAges: 6 Years to 12 Years\n")
    assert "* Age 6-12 inclusive." in text
    assert (
        "- Primary: Necessary Duration of Treatment (The necessary duration of treatments "
    ) in _blocks(text)["Outcomes"]
    assert "[time frame: 2 years]\n" in _blocks(text)["Outcomes"]


def test_registry_text_gives_the_posted_results() -> None:
    blocks = _blocks(registry_text(_load(STUDY)))
    assert "Results posted on the registry" in blocks
    assert blocks["Participant flow"] == (
        "Participant flow\n"
        "- STARTED: Active Neurofeedback 26, Sham Neurofeedback 13\n"
        "- Completed 20 Treatments: Active Neurofeedback 25, Sham Neurofeedback 11\n"
        "- COMPLETED: Active Neurofeedback 24, Sham Neurofeedback 10\n"
        "- NOT COMPLETED: Active Neurofeedback 2, Sham Neurofeedback 3\n"
        "- Withdrawn, Lost to Follow-up: Active Neurofeedback 0, Sham Neurofeedback 1\n"
        "- Withdrawn, Pursue medications: Active Neurofeedback 1, Sham Neurofeedback 2\n"
        "- Withdrawn, Distance to center, poor grades: Active Neurofeedback 1, Sham "
        "Neurofeedback 0"
    )
    baseline = blocks["Baseline characteristics"]
    assert (
        "- Age, Continuous [mean, years]\n  Active Neurofeedback 9.0 (standard deviation "
        "1.5); Sham Neurofeedback 8.7 (standard deviation 2.1); Total 8.9 (standard "
        "deviation 1.8)"
    ) in baseline
    assert "  Female: Active Neurofeedback 4; Sham Neurofeedback 9; Total 13" in baseline
    outcomes = blocks["Outcome results"]
    assert (
        "- primary outcome: Frequency Advisability Outcome (2X vs. 3X/wk) #1 Parent & Child "
        "Satisfaction [mean, units on a scale]\n"
        "  Time frame: 24 treatments ~ 8-12 weeks\n"
        "  Population: Those completing 24 treatments\n"
        "  x2 wk Satisfaction: Active Neurofeedback 5.21 (standard deviation 1.80); Sham "
        "Neurofeedback 5.40 (standard deviation 1.07)\n"
        "  x 3/wk Satisfaction: Active Neurofeedback 5.62 (standard deviation 1.27); Sham "
        "Neurofeedback 5.08 (standard deviation 1.73)"
    ) in outcomes
    assert "  Neurofeedback 26; Sham Neurofeedback 13\n" in outcomes  # no class title


def test_registry_text_says_when_no_results_are_posted() -> None:
    study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT01883765", "briefTitle": "Efficacy"},
            "designModule": {"enrollmentInfo": {"count": 118, "type": "ACTUAL"}},
        }
    }
    assert registry_text(study) == (
        "ClinicalTrials.gov registry record NCT01883765 (a trial registration, not an "
        "article)\nTitle: Efficacy\n\nDesign\nEnrolment: 118 (actual)\n\n"
        "Results: none posted on the registry."
    )


def test_registry_text_gives_limits_and_analyses_of_an_outcome() -> None:
    measure = {
        "type": "SECONDARY",
        "title": "Symptoms",
        "paramType": "MEDIAN",
        "dispersionType": "Inter-Quartile Range",
        "groups": [{"id": "OG000", "title": "NF"}],
        "classes": [
            {
                "categories": [
                    {
                        "title": "Week 8",
                        "measurements": [{"groupId": "OG000", "value": "3", "lowerLimit": "1"}],
                    }
                ]
            }
        ],
        "analyses": [{"statisticalMethod": "ANCOVA", "pValue": "0.04"}, {}, {"pValue": "0.5"}],
    }
    study = {
        "protocolSection": {"identificationModule": {"nctId": "NCT1"}},
        "resultsSection": {"outcomeMeasuresModule": {"outcomeMeasures": [measure]}},
    }
    assert registry_text(study).endswith(
        "Results posted on the registry\n\nOutcome results\n"
        "- secondary outcome: Symptoms [median]\n"
        "  Week 8: NF 3 (inter-quartile range 1 to ?)\n"
        "  Analysis: ANCOVA, p = 0.04\n"
        "  Analysis: method not given, p = 0.5"
    )


def test_registry_text_needs_the_nct_number() -> None:
    with pytest.raises(SourceError, match=r"^clinicaltrials: the study has no NCT number$"):
        registry_text({"protocolSection": {}})


SPARSE = {
    "protocolSection": {
        "identificationModule": {"nctId": "NCT2"},
        "descriptionModule": {"detailedDescription": "Two sites, twelve weeks."},
        "conditionsModule": {"conditions": ["ADHD", "Insomnia"], "keywords": ["EEG", "sleep"]},
        "designModule": {"phases": ["PHASE1", "PHASE2"], "enrollmentInfo": {"type": "ESTIMATED"}},
        "armsInterventionsModule": {
            "armGroups": [
                {"type": "EXPERIMENTAL", "interventionNames": ["Device: A", "Device: B"]}
            ],
            "interventions": [{"type": "DEVICE"}],
        },
        "outcomesModule": {
            "primaryOutcomes": [{"timeFrame": "8 weeks"}],
            "secondaryOutcomes": [{"measure": "Sleep onset"}],
        },
    },
    "resultsSection": {
        "participantFlowModule": {
            "groups": [{"id": "FG000", "title": "NF"}],
            "periods": [
                {
                    "milestones": [{"achievements": [{"groupId": "FG000"}, {"groupId": "FG9"}]}],
                    "dropWithdraws": [
                        {"reasons": [{"groupId": "FG9", "numSubjects": "2"}, {"groupId": "FG000"}]}
                    ],
                }
            ],
        },
        "baselineCharacteristicsModule": {
            "groups": [{"id": "BG000", "title": "NF"}],
            "measures": [
                {
                    "unitOfMeasure": "years",
                    "classes": [
                        {
                            "title": "Age",
                            "categories": [
                                {
                                    "title": "Women",
                                    "measurements": [
                                        {"groupId": "BG000", "value": "30", "spread": "4"},
                                        {"groupId": "BG9"},
                                    ],
                                }
                            ],
                        }
                    ],
                }
            ],
        },
        "outcomeMeasuresModule": {
            "outcomeMeasures": [
                {
                    "type": "PRIMARY",
                    "groups": [{"id": "OG000", "title": "NF"}],
                    "classes": [
                        {
                            "categories": [
                                {
                                    "measurements": [
                                        {"groupId": "OG000", "value": "2", "upperLimit": "5"}
                                    ]
                                }
                            ]
                        }
                    ],
                    "analyses": [{"statisticalMethod": "t-test"}],
                }
            ]
        },
    },
}


def test_registry_text_of_a_sparse_record_names_what_is_missing() -> None:
    assert registry_text(SPARSE) == (
        "ClinicalTrials.gov registry record NCT2 (a trial registration, not an article)\n"
        "Conditions: ADHD; Insomnia\n"
        "Keywords: EEG; sleep\n\n"
        "Detailed description\nTwo sites, twelve weeks.\n\n"
        "Design\nPhases: phase1, phase2\n\n"
        "Arms and interventions\n"
        "- Arm (experimental)\n"
        "  Interventions: Device: A; Device: B\n"
        "- Intervention Intervention (device)\n\n"
        "Outcomes\n"
        "- Primary: [time frame: 8 weeks]\n"
        "- Secondary: Sleep onset\n\n"
        "Results posted on the registry\n\n"
        "Participant flow\n"
        "- Milestone: NF ?, group ?\n"
        "- Withdrawn, reason not given: group 2, NF ?\n\n"
        "Baseline characteristics\n"
        "- Measure [years]\n"
        "  Age / Women: NF 30 (spread 4); group not given\n\n"
        "Outcome results\n"
        "- primary outcome: title not given\n"
        "  NF 2 (? to 5)\n"
        "  Analysis: t-test"
    )
