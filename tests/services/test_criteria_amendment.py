"""Amending a stage's eligibility criteria: versions, re-screening, final verdicts."""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pytest

from litpilot.domain.dedup import MergedRecord
from litpilot.domain.protocol import Concept, Framework, Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceResult
from litpilot.services.review import (
    CriteriaVersion,
    EarlierRun,
    OutsideScreening,
    Review,
    ScreeningDecision,
    ScreeningRun,
    SearchStatus,
    SourceSearch,
)
from litpilot.services.screening import (
    Reviewer,
    ScreeningError,
    Stage,
    amend_criteria,
    amendments,
    exclusion_reasons,
    included,
    pass_decisions,
    pending,
    record_audit,
    record_decisions,
    screening_status,
)
from litpilot.services.screening_pass import PassRunner

PROTOCOL = Protocol(
    title="t",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("hospital*",)),),
)
DAY1 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
DAY2 = datetime(2026, 12, 16, 9, 0, tzinfo=UTC)
IN, OUT = Verdict.INCLUDE, Verdict.EXCLUDE
TA = Stage.TITLE_ABSTRACT
FIRST, SECOND, RESOLVER = Reviewer.FIRST, Reviewer.SECOND, Reviewer.RESOLVER
V1, V2 = "Include hospital data studies.", "Include hospital data studies with patients."


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _review() -> Review:
    records = tuple(
        Record("db", str(n), f"Distinct study number {n} about hospital data", doi=f"10.1/{n}")
        for n in range(1, 7)
    )
    return Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"db": SourceSearch(SearchStatus.DONE, SourceResult("db", "q", 6, records))},
        screening_criteria={"title_abstract": V1},
        criteria_versions={"title_abstract": [CriteriaVersion(1, V1, _sha(V1), DAY1)]},
    )


def _decide(review: Review, reviewer: Reviewer, verdicts: Mapping[str, Verdict]) -> None:
    entries = [
        (k, v, "Fits: yes" if v == IN else "Wrong population: no") for k, v in verdicts.items()
    ]
    record_decisions(review, TA, reviewer, entries, lambda: DAY1)


def _screened_v1() -> Review:
    """db:1-3 included, db:4-5 excluded, db:6 not decided yet, under version 1."""
    review = _review()
    for reviewer in (FIRST, SECOND):
        _decide(review, reviewer, {"db:1": IN, "db:2": IN, "db:3": IN, "db:4": OUT, "db:5": OUT})
    return review


def _keys(records: Sequence[MergedRecord]) -> list[str]:
    return [m.members[0] for m in records]


def test_an_amendment_is_recorded_as_the_next_version_with_the_includes_to_judge_again() -> None:
    review = _screened_v1()
    version = amend_criteria(review, TA, f"  {V2}\n", " Narrower population ", lambda: DAY2)
    assert version == CriteriaVersion(
        2, V2, _sha(V2), DAY2, "Narrower population", ("db:1", "db:2", "db:3")
    )
    assert review.criteria_versions["title_abstract"][-1] == version
    assert review.screening_criteria["title_abstract"] == V2


def test_the_re_screening_judges_the_previous_includes_and_the_undecided_only() -> None:
    review = _screened_v1()
    amend_criteria(review, TA, V2, "Narrower population", lambda: DAY2)
    assert _keys(pending(review, TA, FIRST)) == ["db:1", "db:2", "db:3", "db:6"]
    assert _keys(pending(review, TA, SECOND)) == ["db:1", "db:2", "db:3", "db:6"]
    assert _keys(pending(review, TA, RESOLVER)) == []
    status = screening_status(review, TA)
    # db:4 and db:5 keep their exclusion; the others wait for the version 2 decisions
    assert (status.included, status.excluded, status.undecided) == (0, 2, 4)


def _rescreened() -> Review:
    review = _screened_v1()
    amend_criteria(review, TA, V2, "Narrower population", lambda: DAY2)
    _decide(review, FIRST, {"db:1": IN, "db:2": OUT, "db:3": IN, "db:6": OUT})
    _decide(review, SECOND, {"db:1": IN, "db:2": OUT, "db:3": OUT, "db:6": OUT})
    return review


def test_the_resolver_settles_only_the_disagreements_under_the_new_version() -> None:
    review = _rescreened()
    assert _keys(pending(review, TA, RESOLVER)) == ["db:3"]
    record_decisions(review, TA, RESOLVER, [("db:3", OUT, "Wrong population: x")], lambda: DAY2)
    assert _keys(pending(review, TA, RESOLVER)) == []


def test_after_the_amendment_a_record_is_included_only_if_included_under_it() -> None:
    review = _rescreened()
    record_decisions(review, TA, RESOLVER, [("db:3", OUT, "Wrong population: x")], lambda: DAY2)
    assert _keys(included(review, TA)) == ["db:1"]
    status = screening_status(review, TA)
    assert (status.included, status.excluded, status.undecided) == (1, 5, 0)
    [amendment] = amendments(review, TA)
    assert (amendment.version.number, amendment.rescreen, amendment.excluded) == (2, 3, 2)
    assert amendment.reasons == (("Wrong population", 2),)
    assert amendment.decided == {"first": 3, "second": 3, "resolver": 1}
    assert (amendment.agreement.compared, amendment.agreement.agreed) == (3, 2)


def test_earlier_decisions_are_kept_as_history_and_new_ones_name_their_version() -> None:
    review = _rescreened()
    first = review.screening["title_abstract"]["first"]
    assert first["db:2"] == ScreeningDecision(OUT, "Wrong population: no", DAY1, 2)
    assert first["db:4"].criteria_version == 1  # excluded under version 1: untouched
    assert review.screening_history["title_abstract"]["first"]["db:2"] == [
        ScreeningDecision(IN, "Fits: yes", DAY1, 1)
    ]
    assert "db:6" not in review.screening_history["title_abstract"]["first"]  # first decision


def test_exclusion_reasons_after_an_amendment_count_every_final_exclusion() -> None:
    review = _rescreened()
    record_decisions(review, TA, RESOLVER, [("db:3", OUT, "Wrong design: x")], lambda: DAY2)
    assert exclusion_reasons(review, TA) == [("Wrong population", 4), ("Wrong design", 1)]


def test_an_amendment_is_refused_while_a_pass_of_the_stage_runs() -> None:
    review = _screened_v1()
    review.screening_runs = {"title_abstract": {"second": ScreeningRun("m", "v", "h", DAY1)}}
    with pytest.raises(ScreeningError) as running:
        amend_criteria(review, TA, V2, "Narrower population", lambda: DAY2)
    assert str(running.value) == (
        "The second pass is running at title_abstract: amend the criteria once it has finished"
    )
    assert len(review.criteria_versions["title_abstract"]) == 1


@pytest.mark.parametrize(
    ("criteria", "reason", "message"),
    [
        (V1, "Narrower population", "These are already the criteria in force (version 1)"),
        ("  ", "Narrower population", "Give the amended criteria"),
        (V2, " ", "Give the reason for the amendment"),
    ],
)
def test_an_amendment_needs_new_criteria_and_a_reason(
    criteria: str, reason: str, message: str
) -> None:
    review = _screened_v1()
    with pytest.raises(ScreeningError) as refused:
        amend_criteria(review, TA, criteria, reason, lambda: DAY2)
    assert str(refused.value) == message


def test_criteria_cannot_be_amended_before_any_pass_fixed_them() -> None:
    review = _review()
    review.screening_criteria, review.criteria_versions = {}, {}
    with pytest.raises(ScreeningError) as refused:
        amend_criteria(review, TA, V2, "Narrower population", lambda: DAY2)
    assert str(refused.value) == (
        "No criteria at title_abstract yet: the first screening pass fixes them"
    )


def test_a_second_amendment_judges_again_only_the_includes_of_the_second_version() -> None:
    review = _rescreened()
    record_decisions(review, TA, RESOLVER, [("db:3", OUT, "Wrong population: x")], lambda: DAY2)
    version = amend_criteria(review, TA, "Version three.", "Even narrower", lambda: DAY2)
    assert (version.number, version.rescreen) == (3, ("db:1",))
    assert _keys(pending(review, TA, FIRST)) == ["db:1"]


# ------------------------------------------------------------------ automated passes


@dataclass(frozen=True)
class Answer:
    structured: object
    model: str | None
    api_equivalent_usd: float | None


class ListingJudge:
    """Includes db:1 only; records the record ids of every batch it is shown."""

    def __init__(self) -> None:
        self.shown: list[str] = []

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> Answer:
        ids = schema["properties"]["decisions"]["items"]["properties"]["record_id"]["enum"]
        self.shown += ids
        rows = [
            {
                "record_id": i,
                "decision": "include" if i == "db:1" else "exclude",
                "reason": "Fits: x" if i == "db:1" else "Wrong population: y",
            }
            for i in ids
        ]
        return Answer({"decisions": rows}, "model-x", 0.1)


def _pass(review: Review, reviewer: Reviewer, criteria: str, judge: ListingJudge) -> None:
    runner = PassRunner(judge, lambda: DAY2, lambda _: None, 20)
    runner.begin(review, TA, reviewer, criteria)
    runner.run(review, TA, reviewer)


def test_passes_after_an_amendment_judge_only_the_previous_includes_and_the_undecided() -> None:
    review = _screened_v1()
    review.screening_runs = {
        "title_abstract": {
            "first": ScreeningRun("m", "v", _sha(V1), DAY1, status=SearchStatus.DONE)
        }
    }
    amend_criteria(review, TA, V2, "Narrower population", lambda: DAY2)
    first, second = ListingJudge(), ListingJudge()
    _pass(review, FIRST, V2, first)
    _pass(review, SECOND, V2, second)
    assert first.shown == ["db:1", "db:2", "db:3", "db:6"]
    assert second.shown == ["db:6", "db:3", "db:2", "db:1"]  # the second pass goes backwards
    assert _keys(included(review, TA)) == ["db:1"]
    run = review.screening_runs["title_abstract"]["first"]
    assert (run.criteria_version, run.criteria_sha256, run.decided) == (2, _sha(V2), 4)
    assert review.earlier_runs == [
        EarlierRun(
            "title_abstract",
            "first",
            ScreeningRun("m", "v", _sha(V1), DAY1, status=SearchStatus.DONE),
        )
    ]


def test_a_pass_must_apply_the_criteria_in_force() -> None:
    review = _screened_v1()
    amend_criteria(review, TA, V2, "Narrower population", lambda: DAY2)
    runner = PassRunner(ListingJudge(), lambda: DAY2, lambda _: None, 20)
    with pytest.raises(ScreeningError) as refused:
        runner.begin(review, TA, FIRST, V1)
    assert str(refused.value) == (
        "These criteria differ from those already used at this stage: both passes and the "
        "resolver must apply the same criteria (to change them, amend them with "
        "amend_criteria)"
    )


def test_the_first_pass_fixes_the_criteria_as_version_1() -> None:
    review = _review()
    review.screening_criteria, review.criteria_versions = {}, {}
    _pass(review, FIRST, V1, ListingJudge())
    assert review.criteria_versions["title_abstract"] == [CriteriaVersion(1, V1, _sha(V1), DAY2)]
    assert review.screening_runs["title_abstract"]["first"].criteria_version == 1
    assert review.earlier_runs == []  # nothing replaced


def test_amendments_count_each_version_s_own_exclusions() -> None:
    review = _rescreened()
    record_decisions(review, TA, RESOLVER, [("db:3", OUT, "Wrong population: x")], lambda: DAY2)
    amend_criteria(review, TA, "Version three.", "Even narrower", lambda: DAY2)
    for reviewer in (FIRST, SECOND):
        record_decisions(review, TA, reviewer, [("db:1", OUT, "Wrong design: y")], lambda: DAY2)
    second, third = amendments(review, TA)
    # version 2 excluded db:2 and db:3; db:1, kept by version 2, is version 3's exclusion
    assert (second.version.number, second.excluded, second.reasons) == (
        2,
        2,
        (("Wrong population", 2),),
    )
    assert (third.version.number, third.rescreen, third.excluded, third.reasons) == (
        3,
        1,
        1,
        (("Wrong design", 1),),
    )
    assert third.decided == {"first": 1, "second": 1, "resolver": 0}


def test_an_amendment_is_refused_for_a_stage_screened_in_another_tool() -> None:
    review = _screened_v1()
    review.outside_screening = {"title_abstract": OutsideScreening("Rayyan", "i.ris", (), DAY1)}
    with pytest.raises(ScreeningError) as refused:
        amend_criteria(review, TA, V2, "Narrower population", lambda: DAY2)
    assert str(refused.value) == (
        "title_abstract screening was done outside litpilot (Rayyan): its criteria cannot "
        "be amended here"
    )


def test_a_decision_made_again_under_the_same_version_replaces_it_without_history() -> None:
    review = _screened_v1()
    _decide(review, FIRST, {"db:1": OUT})
    assert review.screening["title_abstract"]["first"]["db:1"].verdict == OUT
    assert review.screening_history == {}


def test_decisions_made_before_any_criteria_apply_version_1() -> None:
    review = _review()
    review.screening_criteria, review.criteria_versions = {}, {}
    _decide(review, FIRST, {"db:1": IN})
    assert review.screening["title_abstract"]["first"]["db:1"].criteria_version == 1


def test_a_pass_resumed_under_the_same_version_is_not_archived() -> None:
    review = _review()
    review.screening_criteria, review.criteria_versions = {}, {}
    _pass(review, FIRST, V1, ListingJudge())
    _pass(review, FIRST, V1, ListingJudge())  # nothing left: the run is simply replaced
    assert review.earlier_runs == []


# ------------------------------------------------- records not fully judged when amended


def _partly_screened_v1() -> Review:
    """Under version 1: db:1 included by both passes, db:2 a disagreement not settled yet,
    db:3 and db:4 decided by the first pass only, db:5 and db:6 not decided at all."""
    review = _review()
    _decide(review, FIRST, {"db:1": IN, "db:2": IN, "db:3": IN, "db:4": OUT})
    _decide(review, SECOND, {"db:1": IN, "db:2": OUT})
    return review


def test_an_amendment_also_judges_again_the_records_only_partly_decided() -> None:
    review = _partly_screened_v1()
    version = amend_criteria(review, TA, V2, "Narrower population", lambda: DAY2)
    assert version.rescreen == ("db:1", "db:2", "db:3", "db:4")
    every = ["db:1", "db:2", "db:3", "db:4", "db:5", "db:6"]
    assert _keys(pending(review, TA, FIRST)) == every
    assert _keys(pending(review, TA, SECOND)) == every
    assert _keys(pending(review, TA, RESOLVER)) == []  # the version 1 disagreement is void


def test_a_record_is_not_included_on_one_pass_of_each_version() -> None:
    review = _partly_screened_v1()
    amend_criteria(review, TA, V2, "Narrower population", lambda: DAY2)
    record_decisions(review, TA, SECOND, [("db:3", IN, "Fits: yes")], lambda: DAY2)
    assert _keys(included(review, TA)) == []
    assert screening_status(review, TA).undecided == 6


def test_a_later_amendment_keeps_the_figures_of_the_earlier_one() -> None:
    review = _rescreened()
    record_decisions(review, TA, RESOLVER, [("db:3", OUT, "Wrong population: x")], lambda: DAY2)
    amend_criteria(review, TA, "Version three.", "Even narrower", lambda: DAY2)
    for reviewer in (FIRST, SECOND):
        record_decisions(review, TA, reviewer, [("db:1", IN, "Fits: yes")], lambda: DAY2)
    second, third = amendments(review, TA)
    assert second.decided == {"first": 3, "second": 3, "resolver": 1}
    assert (second.agreement.compared, second.agreement.agreed) == (3, 2)
    assert third.decided == {"first": 1, "second": 1, "resolver": 0}
    assert (third.agreement.compared, third.agreement.agreed) == (1, 1)


def test_a_current_decision_counts_even_when_another_version_holds_a_stale_one() -> None:
    records = (
        Record("db", "1", "One study about hospital data", doi="10.1/same"),
        Record("db", "2", "One study about hospital data", doi="10.1/same"),
    )
    review = _review()
    review.searches = {"db": SourceSearch(SearchStatus.DONE, SourceResult("db", "q", 2, records))}
    stale, current = review.deduplicate().records[0].members  # one record, two versions
    review.criteria_versions["title_abstract"].append(
        CriteriaVersion(2, V2, _sha(V2), DAY2, "Narrower population", (stale, current))
    )
    review.screening = {
        "title_abstract": {
            "first": {
                stale: ScreeningDecision(IN, "Fits: yes", DAY1, 1),
                current: ScreeningDecision(OUT, "Wrong population: no", DAY2, 2),
            }
        }
    }
    [merged] = review.deduplicate().records
    assert pending(review, TA, FIRST) == []
    assert pass_decisions(review, TA, merged) == {
        "first": ScreeningDecision(OUT, "Wrong population: no", DAY2, 2)
    }


def test_audit_decisions_on_records_judged_again_no_longer_count() -> None:
    review = _screened_v1()
    review.audit = {"title_abstract": [["db:1", "db:4"]]}
    record_audit(
        review,
        TA,
        1,
        [("db:1", IN, "Fits: yes"), ("db:4", OUT, "Wrong population: no")],
        lambda: DAY1,
    )
    assert screening_status(review, TA).audit_rounds[0].agreement.compared == 2
    amend_criteria(review, TA, V2, "Narrower population", lambda: DAY2)
    # db:1 is judged again: the human judged it under version 1, db:4 keeps its verdict
    assert screening_status(review, TA).audit_rounds[0].agreement.compared == 1


def test_an_amendment_not_judged_yet_has_no_decision_under_it() -> None:
    review = _screened_v1()
    amend_criteria(review, TA, V2, "Narrower population", lambda: DAY2)
    [amendment] = amendments(review, TA)
    assert (amendment.rescreen, amendment.excluded) == (3, 0)
    assert amendment.decided == {"first": 0, "second": 0, "resolver": 0}
    assert amendment.agreement.compared == 0
