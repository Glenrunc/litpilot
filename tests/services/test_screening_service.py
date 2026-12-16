import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

import pytest

from litpilot.domain.chasing import ChaseResult, Seeds
from litpilot.domain.dedup import MergedRecord
from litpilot.domain.protocol import Concept, Framework, Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict, audit_sample
from litpilot.domain.screening_prompt import SYSTEM_PROMPT
from litpilot.domain.sources import SourceResult
from litpilot.services.citations import (
    StageCounts,
    chase_seeds,
    citation_rounds,
)
from litpilot.services.review import (
    CitationSearch,
    FullTextInfo,
    Review,
    ScreeningDecision,
    ScreeningRun,
    SearchStatus,
    SourceSearch,
)
from litpilot.services.screening import (
    MergedAway,
    Reviewer,
    ScreeningError,
    Stage,
    Works,
    draw_audit,
    exclusion_reasons,
    final_verdicts_at,
    included,
    merged_away,
    pass_decisions,
    pending,
    record_audit,
    record_decisions,
    screening_status,
    stage_records,
    version_links,
)
from litpilot.services.screening_pass import PassRunner

PROTOCOL = Protocol(
    title="t",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("hospital*",)),),
)
NOON = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
IN, OUT = Verdict.INCLUDE, Verdict.EXCLUDE
TA, FT = Stage.TITLE_ABSTRACT, Stage.FULL_TEXT
FIRST, SECOND, RESOLVER, HUMAN = Reviewer.FIRST, Reviewer.SECOND, Reviewer.RESOLVER, Reviewer.HUMAN


def _record(source: str, n: int) -> Record:
    title = f"Distinct study number {n} about hospital data protection"
    return Record(source, str(n), title, doi=f"10.1/{n}")


def _review(count: int = 6) -> Review:
    result = SourceResult("db", "q", count, tuple(_record("db", n) for n in range(1, count + 1)))
    return Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"db": SourceSearch(SearchStatus.DONE, result, finished_at=NOON)},
    )


def _keys(records: Sequence[MergedRecord]) -> list[str]:
    return [m.members[0] for m in records]


def _decide(
    review: Review, reviewer: Reviewer, verdicts: dict[str, Verdict], stage: Stage = TA
) -> None:
    entries = [(key, verdict, f"reason for {key}") for key, verdict in verdicts.items()]
    record_decisions(review, stage, reviewer, entries, now=lambda: NOON)


# ------------------------------------------------------------- blinded passes


def test_each_pass_gets_its_own_pending_records() -> None:
    review = _review()
    _decide(review, FIRST, {"db:1": IN, "db:2": OUT})
    assert _keys(pending(review, TA, FIRST)) == ["db:3", "db:4", "db:5", "db:6"]
    assert _keys(pending(review, TA, SECOND)) == ["db:1", "db:2", "db:3", "db:4", "db:5", "db:6"]


def test_decisions_are_stored_with_reason_and_date() -> None:
    review = _review()
    _decide(review, FIRST, {"db:1": IN})
    decision = review.screening["title_abstract"]["first"]["db:1"]
    assert (decision.verdict, decision.reason, decision.decided_at) == (IN, "reason for db:1", NOON)


def test_a_later_decision_replaces_the_earlier_one() -> None:
    review = _review()
    _decide(review, FIRST, {"db:1": IN})
    _decide(review, FIRST, {"db:1": OUT})
    assert review.screening["title_abstract"]["first"]["db:1"].verdict == OUT


def test_unknown_record_and_empty_reason_are_refused_without_side_effects() -> None:
    review = _review()
    with pytest.raises(ScreeningError, match=r"^Unknown record 'db:99' for title_abstract$"):
        record_decisions(review, TA, FIRST, [("db:1", IN, "ok"), ("db:99", IN, "ok")], lambda: NOON)
    with pytest.raises(ScreeningError, match=r"^Give a reason for every decision"):
        record_decisions(review, TA, FIRST, [("db:1", IN, "  ")], lambda: NOON)
    assert review.screening == {}


def test_citation_candidates_are_screened_too() -> None:
    review = _review(2)
    forward = (Record("forward", "W9", "A citing study title that is long enough to compare"),)
    result = ChaseResult((), (), (), forward)
    review.chases = [CitationSearch(Seeds(dois=("10.1/1",)), SearchStatus.DONE, result)]
    assert _keys(pending(review, TA, FIRST)) == ["db:1", "db:2", "forward:W9"]


def test_decision_follows_its_record_when_deduplication_regroups_it() -> None:
    review = _review(2)
    _decide(review, FIRST, {"db:2": IN})
    # A new source returns the same study first: the merged record's first key changes.
    other = SourceResult("other", "q", 1, (_record("other", 2),))
    review.searches = {"other": SourceSearch(SearchStatus.DONE, other), **review.searches}
    assert _keys(pending(review, TA, FIRST)) == ["db:1"]


# ------------------------------------------------------------------ resolution


def test_resolver_gets_only_the_disagreements_and_settles_them() -> None:
    review = _review(4)
    _decide(review, FIRST, {"db:1": IN, "db:2": IN, "db:3": OUT, "db:4": OUT})
    _decide(review, SECOND, {"db:1": IN, "db:2": OUT, "db:3": IN, "db:4": OUT})
    assert _keys(pending(review, TA, RESOLVER)) == ["db:2", "db:3"]
    with pytest.raises(ScreeningError, match=r"^'db:1' is neither a disagreement between"):
        _decide(review, RESOLVER, {"db:1": OUT})
    _decide(review, RESOLVER, {"db:2": IN})
    assert _keys(pending(review, TA, RESOLVER)) == ["db:3"]


def test_status_reports_progress_kappa_and_final_counts() -> None:
    review = _review(6)
    _decide(review, FIRST, {"db:1": IN, "db:2": IN, "db:3": OUT, "db:4": OUT, "db:5": IN})
    _decide(review, SECOND, {"db:1": IN, "db:2": OUT, "db:3": OUT, "db:4": OUT})
    _decide(review, RESOLVER, {"db:2": OUT})
    status = screening_status(review, TA)
    assert (status.records, status.decided) == (6, {"first": 5, "second": 4, "resolver": 1})
    assert (status.agreement.compared, status.agreement.agreed) == (4, 3)
    # po = 3/4; first says include 2/4, second 1/4: pe = 0.5*0.25 + 0.5*0.75 = 0.5.
    assert status.agreement.kappa == pytest.approx(0.5)
    assert (status.unresolved, status.included, status.excluded, status.undecided) == (0, 1, 3, 2)
    assert status.human is None


# ------------------------------------------------------------------ full text


def test_full_text_screens_the_records_included_on_title_and_abstract() -> None:
    review = _review(3)
    _decide(review, FIRST, {"db:1": IN, "db:2": IN, "db:3": OUT})
    _decide(review, SECOND, {"db:1": IN, "db:2": OUT, "db:3": OUT})
    assert _keys(pending(review, FT, FIRST)) == ["db:1"]
    _decide(review, RESOLVER, {"db:2": IN})
    assert _keys(pending(review, FT, FIRST)) == ["db:1", "db:2"]
    with pytest.raises(ScreeningError, match=r"^Unknown record 'db:3' for full_text$"):
        _decide(review, FIRST, {"db:3": IN}, stage=FT)
    _decide(review, FIRST, {"db:1": IN, "db:2": OUT}, stage=FT)
    _decide(review, SECOND, {"db:1": IN, "db:2": OUT}, stage=FT)
    assert _keys(included(review, FT)) == ["db:1"]
    assert _keys(included(review, TA)) == ["db:1", "db:2"]


# ----------------------------------------------------------------------- audit


def test_audit_samples_decided_records_and_measures_human_agreement() -> None:
    review = _review(6)
    verdicts = {"db:1": IN, "db:2": IN, "db:3": OUT, "db:4": OUT, "db:5": OUT}
    _decide(review, FIRST, verdicts)
    _decide(review, SECOND, verdicts)
    sample = _keys(draw_audit(review, TA, 3))
    assert review.audit["title_abstract"] == [sample]  # round 1
    assert len(sample) == 3
    assert set(sample) <= set(verdicts)  # db:6 has no final verdict yet
    assert _keys(draw_audit(review, TA, 3, audit_round=1)) == sample  # drawn once, kept
    assert sorted(_keys(pending(review, TA, HUMAN))) == sorted(sample)
    outside = next(k for k in verdicts if k not in sample)
    with pytest.raises(ScreeningError, match=rf"^'{outside}' is not in the audit sample"):
        _decide(review, HUMAN, {outside: IN})
    _decide(review, HUMAN, {key: verdicts[key] for key in sample})
    human = screening_status(review, TA).human
    assert human is not None
    assert (human.compared, human.agreed) == (3, 3)


def test_human_pass_needs_an_audit_sample_and_audit_needs_final_verdicts() -> None:
    review = _review(2)
    with pytest.raises(ScreeningError, match=r"^No audit sample yet"):
        pending(review, TA, HUMAN)
    with pytest.raises(ScreeningError, match=r"^No record has a final verdict yet"):
        draw_audit(review, TA, 10)


def _agreed_on_all(count: int) -> tuple[Review, dict[str, Verdict]]:
    """A review whose two passes agree on every record: db:1-db:3 included, the rest out."""
    review = _review(count)
    verdicts = {f"db:{n}": IN if n <= 3 else OUT for n in range(1, count + 1)}
    _decide(review, FIRST, verdicts)
    _decide(review, SECOND, verdicts)
    return review, verdicts


def _flip(verdict: Verdict) -> Verdict:
    return OUT if verdict == IN else IN


def test_round_1_is_the_sample_drawn_before_rounds_existed() -> None:
    review, verdicts = _agreed_on_all(12)
    first = _keys(draw_audit(review, TA, 4))
    assert first == audit_sample(verdicts, 4, seed="r1:title_abstract")


def test_a_new_audit_round_shares_no_record_with_earlier_rounds() -> None:
    review, verdicts = _agreed_on_all(12)
    first = _keys(draw_audit(review, TA, 4))
    second = _keys(draw_audit(review, TA, 4))
    third = _keys(draw_audit(review, TA, 4))
    assert (len(second), len(third)) == (4, 4)
    assert not set(first) & set(second)
    assert not (set(first) | set(second)) & set(third)
    assert set(first) | set(second) | set(third) == set(verdicts)  # all 12, none twice
    assert review.audit["title_abstract"] == [first, second, third]
    # Round 2 is a reproducible draw among the records of no earlier round.
    rest = [k for k in verdicts if k not in first]
    assert second == audit_sample(rest, 4, seed="r1:title_abstract:round 2")


def test_drawing_a_round_again_gives_the_same_records_and_changes_nothing() -> None:
    review, _ = _agreed_on_all(12)
    first = _keys(draw_audit(review, TA, 4))
    second = _keys(draw_audit(review, TA, 4))
    assert _keys(draw_audit(review, TA, 4, audit_round=2)) == second
    assert _keys(draw_audit(review, TA, 4, audit_round=1)) == first
    assert review.audit["title_abstract"] == [first, second]
    # Another copy of the review draws the same round 2.
    again, _ = _agreed_on_all(12)
    draw_audit(again, TA, 4)
    assert _keys(draw_audit(again, TA, 4, audit_round=2)) == second


def test_round_1_is_unchanged_after_round_2_is_drawn() -> None:
    review, _ = _agreed_on_all(12)
    first = _keys(draw_audit(review, TA, 4))
    draw_audit(review, TA, 4)
    assert review.audit["title_abstract"][0] == first


def test_human_agreement_is_measured_per_round() -> None:
    review, verdicts = _agreed_on_all(12)
    first = _keys(draw_audit(review, TA, 4))
    _decide(review, HUMAN, {k: verdicts[k] for k in first})  # agrees on all 4
    second = _keys(draw_audit(review, TA, 4))
    _decide(review, HUMAN, {k: _flip(verdicts[k]) for k in second[:3]})  # 3 of 4, all wrong
    rounds = screening_status(review, TA).audit_rounds
    assert [r.sample for r in rounds] == [4, 4]
    assert [(r.agreement.compared, r.agreement.agreed) for r in rounds] == [(4, 4), (3, 0)]
    # Listed in screening order, not in the order drawn.
    assert rounds[1].agreement.disagreements == tuple(k for k in verdicts if k in second[:3])
    assert screening_status(review, TA).human == rounds[0].agreement


def test_human_decisions_of_round_2_do_not_change_round_1() -> None:
    review, verdicts = _agreed_on_all(12)
    first = _keys(draw_audit(review, TA, 6))
    _decide(review, HUMAN, {k: verdicts[k] for k in first[:5]})
    _decide(review, HUMAN, {first[5]: _flip(verdicts[first[5]])})
    before = screening_status(review, TA).human
    second = _keys(draw_audit(review, TA, 6))
    _decide(review, HUMAN, {k: _flip(verdicts[k]) for k in second})
    status = screening_status(review, TA)
    assert before is not None
    assert (before.compared, before.agreed) == (6, 5)
    assert status.human == before
    assert status.audit_rounds[0].agreement == before
    assert (status.audit_rounds[1].agreement.compared, status.audit_rounds[1].agreement.agreed) == (
        6,
        0,
    )


def test_no_human_decision_yet_leaves_human_empty_and_rounds_at_zero() -> None:
    review, _ = _agreed_on_all(12)
    draw_audit(review, TA, 4)
    status = screening_status(review, TA)
    assert status.human is None
    assert [(r.sample, r.agreement.compared) for r in status.audit_rounds] == [(4, 0)]
    assert screening_status(_review(2), TA).audit_rounds == ()


def test_the_human_gets_and_decides_the_latest_round_unless_told_another() -> None:
    review, verdicts = _agreed_on_all(12)
    first = _keys(draw_audit(review, TA, 4))
    second = _keys(draw_audit(review, TA, 4))
    assert _keys(pending(review, TA, HUMAN)) == [k for k in verdicts if k in second]
    assert _keys(pending(review, TA, HUMAN, audit_round=1)) == [k for k in verdicts if k in first]
    with pytest.raises(
        ScreeningError, match=rf"^'{first[0]}' is not in the audit sample \(round 2\)$"
    ):
        _decide(review, HUMAN, {first[0]: IN})
    record_audit(review, TA, 1, [(first[0], IN, "  human on round 1  ")], now=lambda: NOON)
    assert review.screening["title_abstract"]["human"][first[0]].reason == "human on round 1"
    assert _keys(pending(review, TA, HUMAN, audit_round=1)) == [
        k for k in verdicts if k in first[1:]
    ]
    assert len(pending(review, TA, HUMAN)) == 4  # round 2 untouched
    with pytest.raises(
        ScreeningError, match=rf"^'{second[0]}' is not in the audit sample \(round 1\)$"
    ):
        record_audit(review, TA, 1, [(second[0], IN, "r")], now=lambda: NOON)


def test_record_audit_refuses_an_unknown_record_and_an_empty_reason() -> None:
    review, _ = _agreed_on_all(12)
    first = _keys(draw_audit(review, TA, 4))
    with pytest.raises(ScreeningError, match=r"^Unknown record 'x:1' for title_abstract$"):
        record_audit(review, TA, 1, [("x:1", IN, "r")], now=lambda: NOON)
    with pytest.raises(ScreeningError, match=r"^Give a reason for every decision$"):
        record_audit(review, TA, 1, [(first[0], IN, " ")], now=lambda: NOON)
    assert "human" not in review.screening["title_abstract"]


@pytest.mark.parametrize("audit_round", [0, 3])
def test_an_audit_round_that_was_not_drawn_is_refused(audit_round: int) -> None:
    review, _ = _agreed_on_all(12)
    draw_audit(review, TA, 4)
    draw_audit(review, TA, 4)
    message = rf"^No audit round {audit_round}: rounds 1 to 2 were drawn$"
    with pytest.raises(ScreeningError, match=message):
        pending(review, TA, HUMAN, audit_round=audit_round)
    with pytest.raises(ScreeningError, match=message):
        record_audit(review, TA, audit_round, [("db:1", IN, "r")], now=lambda: NOON)


@pytest.mark.parametrize("audit_round", [0, 3])
def test_only_the_next_round_can_be_drawn(audit_round: int) -> None:
    review, _ = _agreed_on_all(12)
    draw_audit(review, TA, 4)
    with pytest.raises(
        ScreeningError, match=rf"^Audit round {audit_round} cannot be drawn: the next round is 2$"
    ):
        draw_audit(review, TA, 4, audit_round=audit_round)
    assert len(review.audit["title_abstract"]) == 1


def test_a_new_round_is_refused_when_too_few_unaudited_records_remain() -> None:
    review, _ = _agreed_on_all(6)
    first = _keys(draw_audit(review, TA, 4))
    with pytest.raises(
        ScreeningError,
        match=r"^Audit round 2 needs 3 records, but only 2 with a final verdict are in no "
        r"earlier round$",
    ):
        draw_audit(review, TA, 3)
    assert review.audit["title_abstract"] == [first]
    assert len(draw_audit(review, TA, 2)) == 2  # exactly what remains
    with pytest.raises(ScreeningError, match=r"^Audit round 3 needs 1 records, but only 0 "):
        draw_audit(review, TA, 1)


def test_pass_decisions_on_a_record_for_the_resolver() -> None:
    review = _review(2)
    _decide(review, FIRST, {"db:1": IN})
    _decide(review, SECOND, {"db:1": OUT})
    [merged, other] = review.deduplicate().records
    decisions = pass_decisions(review, TA, merged)
    assert {r: (d.verdict, d.reason) for r, d in decisions.items()} == {
        "first": (IN, "reason for db:1"),
        "second": (OUT, "reason for db:1"),
    }
    assert pass_decisions(review, TA, other) == {}


def test_exclusion_reasons_are_grouped_by_their_category() -> None:
    review = _review(5)
    for reviewer in (FIRST, SECOND):
        _decide(review, reviewer, dict.fromkeys(("db:1", "db:2", "db:3", "db:4", "db:5"), IN))
    first = {"db:1": OUT, "db:2": OUT, "db:3": OUT, "db:4": IN, "db:5": OUT}
    second = {"db:1": OUT, "db:2": OUT, "db:3": IN, "db:4": IN, "db:5": OUT}
    reasons = {
        "db:1": "Wrong population: students, not developers",
        "db:2": "Wrong population: end users",
        "db:3": "No anonymization",
        "db:5": "No anonymization: only access control",
    }
    for reviewer, verdicts in ((FIRST, first), (SECOND, second)):
        record_decisions(
            review,
            FT,
            reviewer,
            [(k, v, reasons.get(k, "fits")) for k, v in verdicts.items()],
            lambda: NOON,
        )
    # db:3 is a disagreement until the resolver excludes it, with its own reason.
    assert exclusion_reasons(review, FT) == [("Wrong population", 2), ("No anonymization", 1)]
    record_decisions(review, FT, RESOLVER, [("db:3", OUT, "Not a coding assistant")], lambda: NOON)
    assert exclusion_reasons(review, FT) == [
        ("Wrong population", 2),
        ("No anonymization", 1),
        ("Not a coding assistant", 1),
    ]


def test_title_abstract_reasons_and_a_reason_with_two_colons() -> None:
    review = _review(3)
    for reviewer in (FIRST, SECOND):
        record_decisions(
            review,
            TA,
            reviewer,
            [
                ("db:1", OUT, "Wrong population: students: master's level"),
                ("db:2", OUT, "Wrong population: end users"),
                ("db:3", IN, "fits"),
            ],
            lambda: NOON,
        )
    assert exclusion_reasons(review, TA) == [("Wrong population", 2)]


# ----------------------------------------------------------------- automated passes


@dataclass(frozen=True)
class JudgeAnswer:
    structured: object
    model: str | None
    api_equivalent_usd: float | None


class FakeJudge:
    """Decides by title: 'study number 1' and '3' are included. Records every prompt."""

    def __init__(self, replies: list[object] | None = None, fail_on: int | None = None) -> None:
        self.prompts: list[str] = []
        self.replies = replies
        self.fail_on = fail_on

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> JudgeAnswer:
        self.prompts.append(prompt)
        if self.fail_on == len(self.prompts):
            raise RuntimeError("claude: no answer within 600 s")
        if self.replies is not None:
            return JudgeAnswer(self.replies.pop(0), "model-x", 0.5)
        ids = schema["properties"]["decisions"]["items"]["properties"]["record_id"]["enum"]
        decisions = [
            {
                "record_id": i,
                "decision": "include" if i in ("db:1", "db:3") else "exclude",
                "reason": "Fits: assistant" if i in ("db:1", "db:3") else "Wrong topic: other",
            }
            for i in ids
        ]
        return JudgeAnswer({"decisions": decisions}, "model-x", 0.5)


CRITERIA_TEXT = "Include studies on hospital data protection."


def _runner(judge: FakeJudge, size: int = 2, saves: list[int] | None = None) -> PassRunner:
    def save(review: Review) -> None:
        if saves is not None:
            saves.append(sum(len(d) for d in review.screening.get("title_abstract", {}).values()))

    return PassRunner(judge, lambda: NOON, save, size)


def _run(review: Review, reviewer: Reviewer, judge: FakeJudge, size: int = 2) -> list[int]:
    saves: list[int] = []
    runner = _runner(judge, size, saves)
    runner.begin(review, TA, reviewer, CRITERIA_TEXT)
    runner.run(review, TA, reviewer)
    return saves


def test_automated_pass_decides_every_record_in_batches_and_saves_after_each() -> None:
    review = _review(5)
    judge = FakeJudge()
    saves = _run(review, FIRST, judge, size=2)
    decisions = review.screening["title_abstract"]["first"]
    assert {k: d.verdict for k, d in decisions.items()} == {
        "db:1": IN,
        "db:2": OUT,
        "db:3": IN,
        "db:4": OUT,
        "db:5": OUT,
    }
    assert decisions["db:2"].reason == "Wrong topic: other"
    assert saves == [0, 2, 4, 5, 5]  # begun, after each of the three batches, finished
    assert len(judge.prompts) == 3
    assert "Include studies on hospital data protection." in judge.prompts[0]


def test_run_provenance_is_recorded() -> None:
    review = _review(3)
    _run(review, FIRST, FakeJudge(), size=2)
    run = review.screening_runs["title_abstract"]["first"]
    assert run == ScreeningRun(
        method="claude -p (isolated print session: no tools, no settings, empty folder)",
        prompt_version="screening-v1",
        criteria_sha256=hashlib.sha256(CRITERIA_TEXT.encode()).hexdigest(),
        started_at=NOON,
        model="model-x",
        finished_at=NOON,
        status=SearchStatus.DONE,
        error=None,
        batches=2,
        decided=3,
        api_equivalent_usd=1.0,
    )
    assert review.screening_criteria == {"title_abstract": CRITERIA_TEXT}


def test_second_pass_sees_no_first_pass_decision_and_runs_in_reverse_order() -> None:
    review = _review(3)
    _run(review, FIRST, FakeJudge())
    judge = FakeJudge()
    _run(review, SECOND, judge, size=10)
    [prompt] = judge.prompts
    assert "Fits: assistant" not in prompt
    assert "first reviewer" not in prompt
    assert prompt.index("record_id: db:3") < prompt.index("record_id: db:1")
    assert "disagreed" not in prompt  # only the resolver is told about disagreements


def test_resolver_pass_gets_both_decisions_on_disagreements_only() -> None:
    review = _review(3)
    _run(review, FIRST, FakeJudge())
    flipped = {
        "decisions": [
            {"record_id": "db:3", "decision": "include", "reason": "Fits: x"},
            {"record_id": "db:2", "decision": "include", "reason": "Fits: y"},
            {"record_id": "db:1", "decision": "include", "reason": "Fits: z"},
        ]
    }
    _run(review, SECOND, FakeJudge(replies=[flipped]), size=10)
    judge = FakeJudge()
    _run(review, RESOLVER, judge, size=10)
    [prompt] = judge.prompts
    assert "record_id: db:2" in prompt
    assert "record_id: db:1" not in prompt
    assert "first reviewer: exclude (Wrong topic: other)" in prompt
    assert "second reviewer: include (Fits: y)" in prompt
    assert review.screening["title_abstract"]["resolver"]["db:2"].verdict == OUT


def test_failed_batch_stops_the_pass_and_a_rerun_resumes_it() -> None:
    review = _review(5)
    _run(review, FIRST, FakeJudge(fail_on=2), size=2)
    run = review.screening_runs["title_abstract"]["first"]
    assert (run.status, run.error, run.decided) == (
        SearchStatus.FAILED,
        "claude: no answer within 600 s",
        2,
    )
    judge = FakeJudge()
    _run(review, FIRST, judge, size=2)
    assert len(review.screening["title_abstract"]["first"]) == 5
    assert "record_id: db:1" not in judge.prompts[0]  # already decided before the failure
    assert review.screening_runs["title_abstract"]["first"].status == SearchStatus.DONE


def test_invalid_reply_fails_the_pass_without_recording_the_batch() -> None:
    review = _review(2)
    invalid = {"decisions": [{"record_id": "db:1", "decision": "maybe", "reason": "x"}]}
    _run(review, FIRST, FakeJudge(replies=[invalid]), size=2)
    run = review.screening_runs["title_abstract"]["first"]
    assert (run.status, run.error) == (SearchStatus.FAILED, "Decision 'maybe' for db:1")
    assert review.screening.get("title_abstract", {}).get("first", {}) == {}


def test_pass_refuses_human_full_text_and_changed_criteria() -> None:
    review = _review(2)
    runner = _runner(FakeJudge())
    with pytest.raises(ScreeningError, match=r"^The human audit cannot be automated$"):
        runner.begin(review, TA, HUMAN, CRITERIA_TEXT)
    with pytest.raises(ScreeningError, match=r"^Automated full-text screening needs"):
        runner.begin(review, FT, FIRST, CRITERIA_TEXT)
    _run(review, FIRST, FakeJudge())
    with pytest.raises(ScreeningError, match=r"^These criteria differ from those already used"):
        runner.begin(review, TA, SECOND, "Other criteria")
    with pytest.raises(ScreeningError, match=r"^Give the eligibility criteria"):
        runner.begin(review, TA, SECOND, "  ")
    runner.begin(review, TA, SECOND, f"  {CRITERIA_TEXT}\n")  # same criteria, spacing aside
    assert "second" in review.screening_runs["title_abstract"]


class RecordingJudge(FakeJudge):
    def __init__(self, cost: float | None = 0.5) -> None:
        super().__init__()
        self.systems: list[str] = []
        self.cost = cost

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> JudgeAnswer:
        self.systems.append(system_prompt)
        answer = super().judge(system_prompt, prompt, schema)
        return JudgeAnswer(answer.structured, None, self.cost)


def test_prompt_carries_the_record_fields_stage_and_system_prompt() -> None:
    record = Record(
        "db",
        "1",
        "Distinct study number 1 about hospital data protection",
        year=2024,
        journal="J Priv",
        abstract="We protect data.",
        doi="10.1/1",
    )
    review = Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"db": SourceSearch(SearchStatus.DONE, SourceResult("db", "q", 1, (record,)))},
    )
    judge = RecordingJudge(cost=None)
    runner = PassRunner(judge, lambda: NOON, lambda _: None, 0)
    runner.begin(review, TA, FIRST, CRITERIA_TEXT)
    runner.run(review, TA, FIRST)
    [prompt] = judge.prompts
    assert prompt.startswith("Stage: title and abstract screening.\n")
    assert "title: Distinct study number 1 about hospital data protection\n" in prompt
    assert "year: 2024\njournal: J Priv\n" in prompt
    assert "abstract: We protect data.\n" in prompt
    assert judge.systems == [SYSTEM_PROMPT]
    run = review.screening_runs["title_abstract"]["first"]
    assert (run.api_equivalent_usd, run.model) == (0.0, None)


def test_batch_size_below_one_means_one_record_per_batch() -> None:
    review = _review(3)
    judge = FakeJudge()
    runner = PassRunner(judge, lambda: NOON, lambda _: None, 0)
    runner.begin(review, TA, FIRST, CRITERIA_TEXT)
    runner.run(review, TA, FIRST)
    assert len(judge.prompts) == 3


def test_refusal_messages_in_full() -> None:
    review = _review(2)
    runner = _runner(FakeJudge())
    with pytest.raises(ScreeningError) as full_text:
        runner.begin(review, FT, FIRST, CRITERIA_TEXT)
    assert str(full_text.value) == (
        "Automated full-text screening needs the full texts: retrieve them first "
        "(retrieve_full_texts)"
    )
    runner.begin(review, TA, FIRST, CRITERIA_TEXT)
    with pytest.raises(ScreeningError) as changed:
        runner.begin(review, TA, SECOND, "Other")
    assert str(changed.value) == (
        "These criteria differ from those already used at this stage: both passes and the "
        "resolver must apply the same criteria (to change them, amend them with "
        "amend_criteria)"
    )


# ----------------------------------------------------------- automated full text


class TextMemory:
    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts

    def save_text(self, review_id: str, key: str, text: str) -> None:
        self.texts[key] = text

    def load_text(self, review_id: str, key: str) -> str | None:
        return self.texts.get(key) if review_id == "r1" else None


class QuotingJudge:
    """Includes with a quote taken from the text it is shown, or a made-up one."""

    def __init__(
        self, invent: bool = False, wrong_first: int = 0, cost: float | None = 0.1
    ) -> None:
        self.prompts: list[str] = []
        self.systems: list[str] = []
        self.invent = invent
        self.wrong_first = wrong_first  # made-up quotes before the right one
        self.cost = cost

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> JudgeAnswer:
        self.prompts.append(prompt)
        self.systems.append(system_prompt)
        [record_id] = schema["properties"]["decisions"]["items"]["properties"]["record_id"]["enum"]
        wrong = self.invent or len(self.prompts) <= self.wrong_first
        quote = "a sentence the article never says" if wrong else "customer data is masked"
        row = {
            "record_id": record_id,
            "decision": "include",
            "reason": "Fits: masking",
            "quote": quote,
        }
        return JudgeAnswer({"decisions": [row]}, "model-x", self.cost)


def _full_text_review() -> tuple[Review, TextMemory]:
    review = _review(3)
    for reviewer in (FIRST, SECOND):
        _decide(review, reviewer, {"db:1": IN, "db:2": IN, "db:3": IN})
    review.full_texts = {
        "db:1": FullTextInfo(True, NOON, "u1", "h1", 3, 40),
        "db:2": FullTextInfo(False, NOON, reason="no open-access PDF found"),
        "db:3": FullTextInfo(True, NOON, "u3", "h3", 3, 40),
    }
    texts = TextMemory(
        {
            "db:1": "In this study customer data is masked.",
            "db:3": "Here customer data is masked too.",
        }
    )
    return review, texts


def test_full_text_pass_reads_each_retrieved_text_one_record_at_a_time() -> None:
    review, texts = _full_text_review()
    judge = QuotingJudge()
    runner = PassRunner(judge, lambda: NOON, lambda _: None, 20, texts)
    runner.begin(review, FT, FIRST, CRITERIA_TEXT)
    runner.run(review, FT, FIRST)
    decisions = review.screening["full_text"]["first"]
    assert sorted(decisions) == ["db:1", "db:3"]  # db:2 has no full text: not screened
    assert decisions["db:1"].reason == 'Fits: masking | quote: "customer data is masked"'
    assert len(judge.prompts) == 2
    assert "In this study customer data is masked." in judge.prompts[0]
    assert judge.systems == [SYSTEM_PROMPT, SYSTEM_PROMPT]
    assert all("disagreed" not in prompt for prompt in judge.prompts)
    assert review.screening_runs["full_text"]["first"].status == SearchStatus.DONE


def test_invented_quote_stops_the_full_text_pass_after_three_attempts() -> None:
    review, texts = _full_text_review()
    judge = QuotingJudge(invent=True)
    runner = PassRunner(judge, lambda: NOON, lambda _: None, 20, texts)
    runner.begin(review, FT, FIRST, CRITERIA_TEXT)
    runner.run(review, FT, FIRST)
    run = review.screening_runs["full_text"]["first"]
    assert (run.status, run.error) == (
        SearchStatus.FAILED,
        'Quote for db:1 not found in its full text: "a sentence the article never says" '
        "(after 3 attempts)",
    )
    assert len(judge.prompts) == 3
    assert (run.requoted, run.decided, run.batches) == (2, 0, 0)
    assert run.model == "model-x"  # the model that answered, even if it never quoted right
    assert run.api_equivalent_usd == pytest.approx(0.3)  # every attempt is counted
    assert review.screening.get("full_text", {}).get("first", {}) == {}


def test_rejected_attempts_without_a_reported_cost_add_nothing() -> None:
    review, texts = _full_text_review()
    runner = PassRunner(
        QuotingJudge(invent=True, cost=None), lambda: NOON, lambda _: None, 20, texts
    )
    runner.begin(review, FT, FIRST, CRITERIA_TEXT)
    runner.run(review, FT, FIRST)
    assert review.screening_runs["full_text"]["first"].api_equivalent_usd == 0.0


def test_a_quote_not_found_is_asked_again_and_the_pass_goes_on() -> None:
    review, texts = _full_text_review()
    judge = QuotingJudge(wrong_first=2)
    runner = PassRunner(judge, lambda: NOON, lambda _: None, 20, texts)
    runner.begin(review, FT, FIRST, CRITERIA_TEXT)
    runner.run(review, FT, FIRST)
    run = review.screening_runs["full_text"]["first"]
    assert (run.status, run.error) == (SearchStatus.DONE, None)
    assert sorted(review.screening["full_text"]["first"]) == ["db:1", "db:3"]
    assert (run.requoted, run.decided, run.batches) == (2, 2, 2)
    assert run.api_equivalent_usd == pytest.approx(0.4)  # 3 calls for db:1, 1 for db:3
    assert len(judge.prompts) == 4
    note = 'Your earlier quote was not found word for word in the full text: "a sentence the'
    assert note not in judge.prompts[0]
    assert judge.prompts[1].count(note) == 1
    assert judge.prompts[2].count(note) == 2  # both earlier quotes are named
    assert note not in judge.prompts[3]  # the next record starts afresh
    assert all(p.startswith("Stage: full text screening.") for p in judge.prompts)


def test_full_text_resolver_sees_both_passes() -> None:
    review, texts = _full_text_review()
    record_decisions(
        review, FT, FIRST, [("db:1", IN, "Fits: a"), ("db:3", IN, "Fits: b")], lambda: NOON
    )
    record_decisions(
        review,
        FT,
        SECOND,
        [("db:1", OUT, "No assistant: x"), ("db:3", IN, "Fits: c")],
        lambda: NOON,
    )
    judge = QuotingJudge()
    runner = PassRunner(judge, lambda: NOON, lambda _: None, 20, texts)
    runner.begin(review, FT, RESOLVER, CRITERIA_TEXT)
    runner.run(review, FT, RESOLVER)
    [prompt] = judge.prompts
    assert "first reviewer: include (Fits: a)\nsecond reviewer: exclude (No assistant: x)" in prompt
    assert sorted(review.screening["full_text"]["resolver"]) == ["db:1"]


def test_missing_stored_text_stops_the_pass_with_its_record() -> None:
    review, texts = _full_text_review()
    del texts.texts["db:1"]
    runner = PassRunner(QuotingJudge(), lambda: NOON, lambda _: None, 20, texts)
    runner.begin(review, FT, FIRST, CRITERIA_TEXT)
    runner.run(review, FT, FIRST)
    run = review.screening_runs["full_text"]["first"]
    assert (run.status, run.error) == (
        SearchStatus.FAILED,
        "The stored full text of db:1 is missing",
    )


def test_duplicate_keys_in_a_batch_stop_the_pass_before_the_model_is_called() -> None:
    twins = (
        Record(
            "arxiv", "SRS00001", "A first study about hospital records protection", doi="10.1/x"
        ),
        Record(
            "arxiv", "SRS00001", "A second study about hospital records protection", doi="10.1/y"
        ),
    )
    review = Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"a": SourceSearch(SearchStatus.DONE, SourceResult("arxiv", "q", 2, twins))},
    )
    judge = FakeJudge()
    runner = PassRunner(judge, lambda: NOON, lambda _: None, 20)
    runner.begin(review, TA, FIRST, CRITERIA_TEXT)
    runner.run(review, TA, FIRST)
    run = review.screening_runs["title_abstract"]["first"]
    assert (run.status, run.error) == (
        SearchStatus.FAILED,
        "Two records share the key arxiv:SRS00001: rebuild the review with unique ids "
        "(re-import the file) before screening",
    )
    assert judge.prompts == []


class ForgetfulJudge(FakeJudge):
    """Leaves db:2 out of its first `forget` answers, like a model skipping a record."""

    def __init__(self, forget: int) -> None:
        super().__init__()
        self.forget = forget

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> JudgeAnswer:
        answer = super().judge(system_prompt, prompt, schema)
        structured = answer.structured
        assert isinstance(structured, dict)
        rows: list[dict[str, Any]] = cast(dict[str, Any], structured)["decisions"]
        if self.forget and any(r["record_id"] == "db:2" for r in rows):
            self.forget -= 1
            rows = [r for r in rows if r["record_id"] != "db:2"]
        return JudgeAnswer({"decisions": rows}, answer.model, answer.api_equivalent_usd)


def test_a_left_out_record_is_asked_again_without_redoing_the_batch() -> None:
    review = _review(3)
    judge = ForgetfulJudge(forget=1)
    runner = PassRunner(judge, lambda: NOON, lambda _: None, 20)
    runner.begin(review, TA, FIRST, CRITERIA_TEXT)
    runner.run(review, TA, FIRST)
    run = review.screening_runs["title_abstract"]["first"]
    assert (run.status, run.decided, run.omitted) == (SearchStatus.DONE, 3, 1)
    assert sorted(review.screening["title_abstract"]["first"]) == ["db:1", "db:2", "db:3"]
    assert len(judge.prompts) == 2
    assert "record_id: db:1" not in judge.prompts[1]  # only db:2 is asked again
    assert "record_id: db:2" in judge.prompts[1]


def test_a_record_left_out_three_times_stops_the_pass() -> None:
    review = _review(3)
    runner = PassRunner(ForgetfulJudge(forget=10), lambda: NOON, lambda _: None, 20)
    runner.begin(review, TA, FIRST, CRITERIA_TEXT)
    runner.run(review, TA, FIRST)
    run = review.screening_runs["title_abstract"]["first"]
    assert (run.status, run.error, run.omitted) == (
        SearchStatus.FAILED,
        "The model left out db:2 three times; run the pass again to retry",
        3,
    )
    assert sorted(review.screening["title_abstract"]["first"]) == ["db:1", "db:3"]


def test_requested_model_is_shown_from_the_start_then_the_reported_one() -> None:
    review = _review(2)
    runner = PassRunner(FakeJudge(), lambda: NOON, lambda _: None, 20, model="opus")
    runner.begin(review, TA, FIRST, CRITERIA_TEXT)
    assert review.screening_runs["title_abstract"]["first"].model == "opus"
    runner.run(review, TA, FIRST)
    assert review.screening_runs["title_abstract"]["first"].model == "model-x"


# ------------------------------------------------------- versions of one work

WORK_TITLE = "RewardDS: privacy-preserving fine-tuning with synthetic data"


def _versions_review() -> Review:
    """db:1 and db:2 are one work (a talk and the paper: two DOIs that never merge, same
    title, author in common); db:3 is another study."""
    records = (
        Record("db", "1", WORK_TITLE, authors=("Ma, Wei",), doi="10.48448/talk"),
        Record("db", "2", WORK_TITLE, authors=("Wei Ma", "Li Chen"), doi="10.18653/paper"),
        _record("db", 3),
    )
    result = SourceResult("db", "q", 3, records)
    return Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"db": SourceSearch(SearchStatus.DONE, result, finished_at=NOON)},
    )


def _both(review: Review, verdicts: dict[str, Verdict], stage: Stage = TA) -> None:
    for reviewer in (FIRST, SECOND):
        _decide(review, reviewer, verdicts, stage)


def test_versions_with_one_verdict_count_as_one_included_study() -> None:
    review = _versions_review()
    _both(review, {"db:1": IN, "db:2": IN, "db:3": IN})
    status = screening_status(review, TA)
    assert (status.records, status.included) == (3, 3)
    assert status.works == Works(
        linked=(("db:1", "db:2"),), count=2, included=2, excluded=0, undecided=0
    )
    assert status.inconsistent_works == ()


def test_versions_with_contradictory_verdicts_have_no_final_verdict() -> None:
    review = _versions_review()
    _both(review, {"db:1": OUT, "db:2": IN, "db:3": IN})
    status = screening_status(review, TA)
    assert (status.included, status.excluded, status.undecided) == (1, 0, 2)
    assert (status.works.included, status.works.undecided) == (1, 1)
    assert status.inconsistent_works == (("db:1", "db:2"),)
    assert _keys(included(review, TA)) == ["db:3"]  # not sent to full text until settled


def test_resolver_settles_an_inconsistent_work_for_all_its_versions() -> None:
    review = _versions_review()
    _both(review, {"db:1": OUT, "db:2": IN, "db:3": IN})
    assert _keys(pending(review, TA, RESOLVER)) == ["db:1", "db:2"]
    with pytest.raises(
        ScreeningError,
        match=r"^'db:3' is neither a disagreement between the passes nor a version of a work "
        r"with contradictory verdicts$",
    ):
        _decide(review, RESOLVER, {"db:3": OUT})
    _decide(review, RESOLVER, {"db:2": IN})
    resolver = review.screening["title_abstract"]["resolver"]
    assert {k: d.verdict for k, d in resolver.items()} == {"db:1": IN, "db:2": IN}
    status = screening_status(review, TA)
    assert (status.included, status.inconsistent_works, status.works.included) == (3, (), 2)
    assert pending(review, TA, RESOLVER) == []


def test_an_earlier_disagreement_settlement_does_not_settle_the_work() -> None:
    review = _versions_review()
    _decide(review, FIRST, {"db:1": IN, "db:2": OUT})
    _decide(review, SECOND, {"db:1": OUT, "db:2": OUT})
    _decide(review, RESOLVER, {"db:1": IN})  # the disagreement, settled on its own
    status = screening_status(review, TA)
    assert status.inconsistent_works == (("db:1", "db:2"),)
    assert _keys(pending(review, TA, RESOLVER)) == ["db:1", "db:2"]  # asked again, for the work
    _decide(review, RESOLVER, {"db:1": OUT})
    assert screening_status(review, TA).works.excluded == 1


def test_work_settled_as_excluded_gives_the_resolver_reason() -> None:
    review = _versions_review()
    _both(review, {"db:1": OUT, "db:2": IN, "db:3": IN})
    record_decisions(review, TA, RESOLVER, [("db:2", OUT, "Wrong topic: talk")], lambda: NOON)
    assert exclusion_reasons(review, TA) == [("Wrong topic", 2)]


def test_resolver_pass_sees_every_version_and_decides_once_for_the_work() -> None:
    review = _versions_review()
    _both(review, {"db:1": OUT, "db:2": IN, "db:3": IN})
    judge = FakeJudge()
    _run(review, RESOLVER, judge, size=10)
    [prompt] = judge.prompts
    assert "record_id: db:1" in prompt
    assert "record_id: db:2" not in prompt
    assert "first reviewer on db:1: exclude (reason for db:1)" in prompt
    assert "second reviewer on db:2: include (reason for db:2)" in prompt
    assert "versions of one work" in prompt
    resolver = review.screening["title_abstract"]["resolver"]
    assert {k: d.verdict for k, d in resolver.items()} == {"db:1": IN, "db:2": IN}


def test_full_text_resolver_settles_a_work_from_the_version_it_has_a_text_for() -> None:
    review = _versions_review()
    _both(review, {"db:1": IN, "db:2": IN, "db:3": IN})
    _both(review, {"db:1": IN, "db:2": OUT, "db:3": IN}, FT)
    review.full_texts = {
        "db:1": FullTextInfo(False, NOON, reason="no open-access PDF found"),
        "db:2": FullTextInfo(True, NOON, "u2", "h2", 3, 40),
        "db:3": FullTextInfo(True, NOON, "u3", "h3", 3, 40),
    }
    judge = QuotingJudge()
    texts = TextMemory({"db:2": "The paper: customer data is masked."})
    runner = PassRunner(judge, lambda: NOON, lambda _: None, 20, texts)
    runner.begin(review, FT, RESOLVER, CRITERIA_TEXT)
    runner.run(review, FT, RESOLVER)
    [prompt] = judge.prompts
    assert "record_id: db:2" in prompt
    assert "first reviewer on db:1: include (reason for db:1)" in prompt
    assert "second reviewer on db:2: exclude (reason for db:2)" in prompt
    assert "disagreed" not in prompt
    assert "settle the work with one decision" in prompt
    resolver = review.screening["full_text"]["resolver"]
    assert {k: d.verdict for k, d in resolver.items()} == {"db:1": IN, "db:2": IN}
    status = screening_status(review, FT)
    assert (status.included, status.works.included, status.inconsistent_works) == (3, 2, ())


def _two_works_review() -> Review:
    """Works A (db:a1, db:a2) and B (db:b1, db:b2, db:b3), each version with its own DOI."""
    title_a = "RewardDS: privacy-preserving fine-tuning with synthetic data"
    title_b = "Masking customer identifiers in hospital source code"
    records = (
        Record("db", "a1", title_a, authors=("Ma, Wei",), doi="10.48448/a1"),
        Record("db", "a2", title_a, authors=("Wei Ma",), doi="10.18653/a2"),
        Record("db", "b1", title_b, authors=("Okafor, Ada",), doi="10.5281/b1"),
        Record("db", "b2", title_b, authors=("Ada Okafor",), doi="10.1109/b2"),
        Record("db", "b3", title_b, authors=("Okafor, A",), doi="10.2139/b3"),
    )
    result = SourceResult("db", "q", 5, records)
    return Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"db": SourceSearch(SearchStatus.DONE, result, finished_at=NOON)},
    )


def test_every_work_is_checked_and_an_undecided_version_does_not_stop_it() -> None:
    review = _two_works_review()
    _both(review, {"db:a1": IN, "db:a2": IN, "db:b1": IN, "db:b2": OUT})  # b3 undecided
    status = screening_status(review, TA)
    assert status.inconsistent_works == (("db:b1", "db:b2", "db:b3"),)
    assert (status.included, status.undecided) == (2, 3)
    _both(review, {"db:a1": IN, "db:a2": OUT})  # now both works contradict themselves
    _decide(review, RESOLVER, {"db:a2": IN})  # A settled by the resolver, B not yet
    status = screening_status(review, TA)
    assert status.inconsistent_works == (("db:b1", "db:b2", "db:b3"),)
    assert status.works.included == 1


def test_one_resolver_call_settles_several_works() -> None:
    review = _two_works_review()
    _both(review, {"db:a1": IN, "db:a2": OUT, "db:b1": IN, "db:b2": OUT, "db:b3": OUT})
    _decide(review, RESOLVER, {"db:a1": OUT, "db:b3": IN})
    resolver = review.screening["title_abstract"]["resolver"]
    assert {k: d.verdict for k, d in resolver.items()} == {
        "db:a1": OUT,
        "db:a2": OUT,
        "db:b1": IN,
        "db:b2": IN,
        "db:b3": IN,
    }


# ------------------------------------------------- data of merged-away records


def _merged_review() -> Review:
    """db:1 and zz:9 are one record (same DOI): its data is read under db:1, its first key."""
    db = SourceResult("db", "q", 2, (_record("db", 1), _record("db", 2)))
    zz = SourceResult("zz", "q", 1, (Record("zz", "9", "Another title", doi="10.1/1"),))
    return Review(
        id="r1",
        protocol=PROTOCOL,
        searches={
            "db": SourceSearch(SearchStatus.DONE, db, finished_at=NOON),
            "zz": SourceSearch(SearchStatus.DONE, zz, finished_at=NOON),
        },
    )


def test_data_left_under_a_merged_away_key_is_listed_not_counted() -> None:
    review = _merged_review()
    later = datetime(2026, 12, 3, 9, 0, tzinfo=UTC)
    stored = review.screening.setdefault("title_abstract", {})
    stored["first"] = {"db:1": ScreeningDecision(IN, "fits", NOON)}
    stored["second"] = {
        "db:1": ScreeningDecision(IN, "fits", NOON),
        "zz:9": ScreeningDecision(OUT, "Wrong topic: x", later),
    }
    review.full_texts = {"zz:9": FullTextInfo(True, later, "u", "4b4917e2f5a6" + "0" * 52, 3, 9)}
    assert merged_away(review) == [
        MergedAway("zz:9", "db:1", "title_abstract second decision: exclude", later, "include"),
        MergedAway("zz:9", "db:1", "full text (retrieved, sha256 4b4917e2f5a6)", later, None),
    ]
    status = screening_status(review, TA)
    assert (status.decided["second"], status.included) == (1, 1)
    assert review.screening["title_abstract"]["second"]["zz:9"].verdict == OUT  # kept


@pytest.mark.parametrize(("own", "used"), [(True, "retrieved"), (False, "not retrieved")])
def test_merged_away_skips_unknown_keys_and_a_records_own_data(own: bool, used: str) -> None:
    review = _merged_review()
    stored = review.screening.setdefault("title_abstract", {})
    stored["second"] = {
        "gone:1": ScreeningDecision(IN, "a record no longer in the review", NOON),
        "db:1": ScreeningDecision(IN, "fits", NOON),
        "zz:9": ScreeningDecision(OUT, "Wrong topic: x", NOON),
    }
    review.full_texts = {
        "gone:1": FullTextInfo(False, NOON, reason="HTTP 502"),
        "db:1": FullTextInfo(own, NOON, sha256="ab" * 32 if own else None),
        "zz:9": FullTextInfo(False, NOON, reason="no open-access PDF found"),
    }
    assert merged_away(review) == [
        MergedAway("zz:9", "db:1", "title_abstract second decision: exclude", NOON, "include"),
        MergedAway("zz:9", "db:1", "full text (not retrieved)", NOON, used),
    ]


# ----------------------------------------------------- iterative citation rounds


_CITED_TITLES = {
    10: "Masking patient identifiers before prompting a code assistant",
    11: "A survey of developers sharing proprietary code with chatbots",
    12: "Local language models for confidential software repositories",
}


def _cited(source: str, n: int) -> Record:
    return Record(source, f"W{n}", _CITED_TITLES[n], doi=f"10.9/{n}")


def _round(seed_dois: tuple[str, ...], *records: Record) -> CitationSearch:
    result = ChaseResult(
        seeds=(),
        unresolved=(),
        backward=tuple(r for r in records if r.source == "backward"),
        forward=tuple(r for r in records if r.source == "forward"),
    )
    return CitationSearch(Seeds(dois=seed_dois), SearchStatus.DONE, result, finished_at=NOON)


def test_a_second_round_leaves_the_first_rounds_ids_decisions_and_counts_alone() -> None:
    review = _review(2)
    w10 = Record("backward", "W10", "A record both rounds find, cited by one", doi="10.9/10")
    review.chases = [_round(("10.1/1",), w10, _cited("forward", 11))]
    _both(review, {"db:1": IN, "db:2": OUT, "backward:W10": IN, "forward:W11": OUT})
    before = screening_status(review, TA)
    again = Record("forward", "W99", "A record both rounds find, cited by one", doi="10.9/10")
    review.chases.append(_round(("10.9/10",), again, _cited("backward", 12)))
    after = screening_status(review, TA)
    assert _keys(pending(review, TA, FIRST)) == ["backward:W12"]  # W99 is W10: not added
    assert (after.records, after.included, after.excluded) == (5, 2, 2)
    assert (before.records, before.included, before.excluded) == (4, 2, 2)
    assert after.decided == {"first": 4, "second": 4, "resolver": 0}


def test_new_only_seeds_skip_studies_seeded_before_by_any_of_their_versions() -> None:
    review = _review(3)
    # db:1 was seeded by DOI; db:2's other version (zz:2, merged by DOI) by its PMID
    zz = SourceResult("zz", "q", 1, (Record("zz", "2", "Other title", doi="10.1/2", pmid="222"),))
    review.searches["zz"] = SourceSearch(SearchStatus.DONE, zz, finished_at=NOON)
    review.chases = [_round(("10.1/1",)), _round(())]
    review.chases[1].seeds = Seeds(pmids=("222",))
    _both(review, {"db:1": IN, "db:2": IN, "db:3": IN})
    chosen = chase_seeds(review, TA, new_only=True)
    assert chosen.seeds == Seeds(dois=("10.1/3",))
    assert chosen.already_chased == ("db:1", "db:2")
    assert chase_seeds(review, TA).seeds == Seeds(dois=("10.1/1", "10.1/2", "10.1/3"))


def test_a_round_without_a_result_chased_nothing() -> None:
    review = _review(1)
    review.chases = [CitationSearch(Seeds(dois=("10.1/1",)), SearchStatus.FAILED, error="x")]
    _both(review, {"db:1": IN})
    assert chase_seeds(review, TA, new_only=True).already_chased == ()


def test_citation_rounds_count_each_rounds_records_at_each_stage() -> None:
    review = _review(1)
    review.chases = [
        _round(("10.1/1",), _cited("backward", 10), _cited("forward", 11)),
        CitationSearch(Seeds(dois=("10.9/x",)), SearchStatus.FAILED, error="boom"),
    ]
    _both(review, {"db:1": IN, "backward:W10": IN, "forward:W11": OUT})
    _both(review, {"backward:W10": OUT}, FT)
    first, failed = citation_rounds(review)
    assert (first.number, first.title_abstract, first.full_text) == (
        1,
        StageCounts(1, 1, 0),
        StageCounts(0, 1, 0),
    )
    assert (failed.number, failed.found, failed.title_abstract) == (2, None, StageCounts(0, 0, 0))


def test_new_only_skips_a_study_whose_other_version_was_seeded() -> None:
    review = _versions_review()  # db:1 and db:2: one work, two DOIs never merged
    review.chases = [_round(("10.48448/talk",))]
    _both(review, {"db:1": IN, "db:2": IN, "db:3": IN})
    chosen = chase_seeds(review, TA, new_only=True)
    assert chosen.already_chased == ("db:1", "db:2")
    assert chosen.seeds == Seeds(dois=("10.1/3",))


def test_new_only_keeps_a_linked_work_none_of_whose_versions_was_seeded() -> None:
    review = _versions_review()
    review.chases = [_round(("10.1/3",))]
    _both(review, {"db:1": IN, "db:2": IN, "db:3": IN})
    chosen = chase_seeds(review, TA, new_only=True)
    assert chosen.already_chased == ("db:3",)
    assert chosen.seeds == Seeds(dois=("10.48448/talk", "10.18653/paper"))


def test_new_only_adds_a_seeded_works_versions_to_the_other_seeded_studies() -> None:
    review = _versions_review()
    review.chases = [_round(("10.48448/talk", "10.1/3"))]
    _both(review, {"db:1": IN, "db:2": IN, "db:3": IN})
    assert chase_seeds(review, TA, new_only=True).already_chased == ("db:1", "db:2", "db:3")


def test_stage_records_and_version_links_cover_excluded_records_too() -> None:
    review = _versions_review()
    _both(review, {"db:1": OUT, "db:2": OUT, "db:3": IN})
    assert _keys(stage_records(review, TA)) == ["db:1", "db:2", "db:3"]
    assert _keys(stage_records(review, FT)) == ["db:3"]
    assert version_links(review, TA) == (("db:1", "db:2"),)
    assert version_links(review, FT) == ()
    assert final_verdicts_at(review, TA) == {"db:1": OUT, "db:2": OUT, "db:3": IN}
