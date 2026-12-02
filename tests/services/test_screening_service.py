from datetime import UTC, datetime

import pytest

from sysrev_search.domain.chasing import ChaseResult, Seeds
from sysrev_search.domain.protocol import Concept, Framework, Protocol
from sysrev_search.domain.record import Record
from sysrev_search.domain.screening import Verdict
from sysrev_search.domain.sources import SourceResult
from sysrev_search.services.review import CitationSearch, Review, SearchStatus, SourceSearch
from sysrev_search.services.screening import (
    Reviewer,
    ScreeningError,
    Stage,
    draw_audit,
    exclusion_reasons,
    included,
    pass_decisions,
    pending,
    record_decisions,
    screening_status,
)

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


def _keys(records: list) -> list[str]:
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
    review.chase = CitationSearch(Seeds(dois=("10.1/1",)), SearchStatus.DONE, result)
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
    with pytest.raises(ScreeningError, match=r"^'db:1' is not a disagreement"):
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
    assert review.audit["title_abstract"] == sample
    assert len(sample) == 3
    assert set(sample) <= set(verdicts)  # db:6 has no final verdict yet
    assert _keys(draw_audit(review, TA, 3)) == sample  # reproducible for one review and stage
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
