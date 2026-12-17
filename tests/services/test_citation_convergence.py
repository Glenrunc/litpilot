"""Convergence of iterative citation searching, and the stopping rule's verdict."""

import re
from collections.abc import Mapping
from datetime import UTC, datetime

import pytest

from litpilot.domain.chasing import ChaseResult, Seeds
from litpilot.domain.protocol import Concept, Framework, Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceResult
from litpilot.services.citations import (
    RoundConvergence,
    StopVerdict,
    convergence,
    stopping_verdict,
)
from litpilot.services.review import (
    CitationSearch,
    FullTextInfo,
    Review,
    SearchStatus,
    SourceSearch,
    StoppingRule,
)
from litpilot.services.screening import Reviewer, Stage, record_decisions

PROTOCOL = Protocol(
    title="t",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("hospital*",)),),
)
NOON = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
IN, OUT = Verdict.INCLUDE, Verdict.EXCLUDE
TA, FT = Stage.TITLE_ABSTRACT, Stage.FULL_TEXT
TITLES = {
    1: "Distinct study number 1 about hospital data protection",
    2: "Distinct study number 2 about hospital data protection",
    3: "Distinct study number 3 about hospital data protection",
    10: "Masking patient identifiers before prompting a code assistant",
    11: "A survey of developers sharing proprietary code with chatbots",
    12: "Local language models for confidential software repositories",
    13: "Secret leakage through autonomous coding agents in practice",
}


def _record(source: str, n: int) -> Record:
    return Record(source, str(n), TITLES[n], doi=f"10.1/{n}")


def _cited(source: str, n: int, doi: str | None = None) -> Record:
    return Record(source, f"W{n}", TITLES[n], doi=doi or f"10.9/{n}")


def _round(*records: Record) -> CitationSearch:
    result = ChaseResult(
        seeds=(),
        unresolved=(),
        backward=tuple(r for r in records if r.source == "backward"),
        forward=tuple(r for r in records if r.source == "forward"),
    )
    return CitationSearch(Seeds(dois=("10.1/1",)), SearchStatus.DONE, result, finished_at=NOON)


def _decide(review: Review, stage: Stage, verdicts: Mapping[str, Verdict]) -> None:
    entries = [
        (k, v, "Fits: yes" if v == IN else "Wrong population: no") for k, v in verdicts.items()
    ]
    for reviewer in (Reviewer.FIRST, Reviewer.SECOND):
        record_decisions(review, stage, reviewer, entries, lambda: NOON)


def _two_rounds() -> Review:
    """Round 1 reaches db:2 again (known, included) and three new works, one of them
    included on full text; round 2 reaches db:1 and round 1's W11 again (known) and one
    new work, W13, included on title and abstract and not yet judged on full text."""
    result = SourceResult("db", "q", 3, tuple(_record("db", n) for n in (1, 2, 3)))
    review = Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"db": SourceSearch(SearchStatus.DONE, result, finished_at=NOON)},
    )
    review.chases = [
        _round(
            Record("backward", "W1", TITLES[2], doi="10.1/2"),
            _cited("backward", 10),
            _cited("forward", 11),
            _cited("forward", 12),
        ),
        _round(
            Record("backward", "W5", TITLES[1], doi="10.1/1"),
            _cited("backward", 11),
            _cited("forward", 13),
        ),
    ]
    _decide(
        review,
        TA,
        {
            "db:1": IN,
            "db:2": IN,
            "db:3": OUT,
            "backward:W10": IN,
            "forward:W11": IN,
            "forward:W12": OUT,
            "forward:W13": IN,
        },
    )
    _decide(review, FT, {"db:1": IN, "db:2": IN, "backward:W10": IN, "forward:W11": OUT})
    return review


def test_each_round_counts_the_studies_it_reached_and_those_already_known() -> None:
    first, second = convergence(_two_rounds())
    assert first == RoundConvergence(
        number=1, reached=4, known=1, included=2, included_known=1, to_judge=0, without_text=0
    )
    assert second == RoundConvergence(
        number=2, reached=3, known=2, included=1, included_known=1, to_judge=1, without_text=0
    )


def test_saturation_is_the_share_of_included_studies_reached_already_known() -> None:
    first, _ = convergence(_two_rounds())
    assert (first.new_included, first.saturation) == (1, 0.5)
    empty = RoundConvergence(1, reached=3, known=0, included=0, included_known=0)
    assert (empty.new_included, empty.saturation) == (0, None)


def test_a_round_is_not_judged_while_some_of_its_records_wait_for_screening() -> None:
    assert stopping_verdict(_two_rounds()) == StopVerdict(
        None, "Round 2 is not fully screened: 1 of its records still to judge"
    )


def _settled(verdict: Verdict) -> Review:
    review = _two_rounds()
    _decide(review, FT, {"forward:W13": verdict})
    return review


def test_without_a_rule_a_round_is_due_while_the_last_one_added_an_included_study() -> None:
    review = _settled(IN)
    assert convergence(review)[1].new_included == 1
    assert stopping_verdict(review) == StopVerdict(
        True, "Round 3 is due: round 2 added 1 new included study"
    )


def test_chasing_converged_when_the_last_round_added_no_included_study() -> None:
    assert stopping_verdict(_settled(OUT)) == StopVerdict(
        False, "Stop: round 2 added no new included study, so citation searching converged"
    )


def test_a_round_adding_fewer_than_the_rule_s_minimum_is_the_last() -> None:
    review = _settled(IN)
    review.stopping_rule = StoppingRule(last_below=5)
    assert stopping_verdict(review) == StopVerdict(
        False, "Stop: round 2 added 1 new included study, fewer than 5, so it was the last round"
    )


def test_the_rule_s_maximum_of_rounds_stops_chasing_without_convergence() -> None:
    review = _settled(IN)
    review.stopping_rule = StoppingRule(max_rounds=2)
    assert stopping_verdict(review) == StopVerdict(
        False,
        "Stop: the maximum of 2 rounds is reached without convergence (round 2 added 1 new "
        "included study)",
    )


def test_a_round_reaching_only_known_studies_converged() -> None:
    review = _settled(IN)
    review.chases.append(_round(_cited("forward", 12, doi="10.9/12x")))  # round 1's W12
    review.stopping_rule = StoppingRule(last_below=1, max_rounds=5)
    assert convergence(review)[2] == RoundConvergence(
        number=3, reached=1, known=1, included=0, included_known=0
    )
    assert stopping_verdict(review) == StopVerdict(
        False, "Stop: round 3 added no new included study, so citation searching converged"
    )


def test_the_verdict_counts_the_new_included_studies_of_the_last_round_only() -> None:
    review = _settled(IN)
    review.chases.append(_round(_cited("backward", 10), Record("forward", "W30", "x" * 40)))
    _decide(review, TA, {"forward:W30": IN})
    _decide(review, FT, {"forward:W30": IN})
    review.stopping_rule = StoppingRule(last_below=2, max_rounds=5)
    assert stopping_verdict(review) == StopVerdict(
        False, "Stop: round 3 added 1 new included study, fewer than 2, so it was the last round"
    )
    review.stopping_rule = StoppingRule(last_below=1, max_rounds=5)
    assert stopping_verdict(review) == StopVerdict(
        True, "Round 4 is due: round 3 added 1 new included study"
    )


def test_records_whose_full_text_could_not_be_found_do_not_hold_the_verdict() -> None:
    review = _two_rounds()
    review.full_texts["forward:W13"] = FullTextInfo(False, NOON, reason="No open-access PDF")
    second = convergence(review)[1]
    assert (second.to_judge, second.without_text, second.new_included) == (0, 1, 0)
    assert stopping_verdict(review) == StopVerdict(
        False, "Stop: round 2 added no new included study, so citation searching converged"
    )


def test_a_last_round_without_a_result_has_no_verdict() -> None:
    review = _settled(IN)
    review.chases.append(CitationSearch(Seeds(dois=("10.9/x",)), SearchStatus.FAILED, error="x"))
    assert [c.number for c in convergence(review)] == [1, 2]
    assert stopping_verdict(review) == StopVerdict(
        None, "Round 3 has no result: run it again, or drop it with drop_last_citation_round"
    )


def test_no_verdict_before_any_round() -> None:
    review = _two_rounds()
    review.chases = []
    assert convergence(review) == []
    assert stopping_verdict(review) == StopVerdict(None, "No citation round yet")


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ({"last_below": 0}, "last_below must be 1 or more"),
        ({"max_rounds": 0}, "max_rounds must be 1 or more"),
    ],
)
def test_a_stopping_rule_needs_positive_numbers(rule: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        StoppingRule(**rule)


def test_one_round_at_most_and_one_new_study_are_valid_rules() -> None:
    assert StoppingRule(last_below=1, max_rounds=1) == StoppingRule(1, 1)


def test_a_failed_round_between_two_others_is_left_out_of_the_convergence() -> None:
    review = _settled(IN)
    review.chases.insert(1, CitationSearch(Seeds(dois=("10.9/x",)), SearchStatus.FAILED))
    assert [(c.number, c.reached) for c in convergence(review)] == [(1, 4), (3, 3)]


def test_the_verdict_counts_several_new_included_studies_in_the_plural() -> None:
    review = _two_rounds()
    review.chases[1] = _round(
        Record("backward", "W5", TITLES[1], doi="10.1/1"),
        _cited("backward", 11),
        _cited("forward", 13),
        Record("forward", "W40", "y" * 40),
    )
    _decide(review, TA, {"forward:W40": IN})
    _decide(review, FT, {"forward:W40": IN, "forward:W13": IN})
    assert stopping_verdict(review) == StopVerdict(
        True, "Round 3 is due: round 2 added 2 new included studies"
    )


def test_no_saturation_while_some_of_a_round_s_records_wait_for_screening() -> None:
    # Unscreened new records cannot count as included yet: the share would read 100%.
    _, second = convergence(_two_rounds())
    assert (second.to_judge, second.included, second.included_known) == (1, 1, 1)
    assert second.saturation is None


def test_a_round_reaching_one_of_its_outside_seeds_counts_it_as_known() -> None:
    review = _settled(IN)
    outside = "An outside study given only by its DOI to chase from"
    result = ChaseResult(
        (Record("seed", "W77", outside, doi="10.7/77"),),
        (),
        (),
        (Record("forward", "W78", outside, doi="10.7/77"),),
    )
    review.chases.append(
        CitationSearch(Seeds(dois=("10.7/77",)), SearchStatus.DONE, result, finished_at=NOON)
    )
    assert convergence(review)[2] == RoundConvergence(
        number=3, reached=1, known=1, included=0, included_known=0
    )
