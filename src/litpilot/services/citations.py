"""Citation searching in rounds: each round's figures and screening, and the seeds of
the next round.

A review keeps every round (Review.chases); a round's new records are those in neither
the searches nor an earlier round. citation_rounds gives, per round, what screening made
of its records; chase_seeds picks the included studies to seed a round with, optionally
only those never used as seeds before (iterative chasing). convergence tells, per round,
how many of the studies it reached were already known, and stopping_verdict applies the
review's stopping rule to the last round.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from litpilot.domain.chasing import ChaseCandidates, Seeds, seeds_from_records
from litpilot.domain.dedup import MergedRecord
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.services.review import CitationSearch, Review, StoppingRule
from litpilot.services.screening import (
    ScreeningError,
    Stage,
    final_verdicts_at,
    included,
    stage_records,
    version_links,
)


def _record_id(merged: MergedRecord) -> str:
    return merged.members[0]


class StageCounts(NamedTuple):
    included: int
    excluded: int
    undecided: int


@dataclass(frozen=True)
class RoundFlow:
    """A citation round (1 first) and its records' screening, for status and PRISMA."""

    number: int
    search: CitationSearch
    found: ChaseCandidates | None  # None while running, or when the round failed
    title_abstract: StageCounts
    full_text: StageCounts  # among the round's records included on title and abstract


def _stage_counts(keys: Sequence[str], final: Mapping[str, Verdict]) -> StageCounts:
    verdicts = [final.get(key) for key in keys]
    return StageCounts(
        verdicts.count(Verdict.INCLUDE), verdicts.count(Verdict.EXCLUDE), verdicts.count(None)
    )


def citation_rounds(review: Review) -> list[RoundFlow]:
    """Every citation round, with how many of its new records each stage included."""
    title_abstract = final_verdicts_at(review, Stage.TITLE_ABSTRACT)
    full_text = final_verdicts_at(review, Stage.FULL_TEXT)
    flows: list[RoundFlow] = []
    for number, (search, found) in enumerate(
        zip(review.chases, review.chase_rounds(), strict=True), start=1
    ):
        keys = [_record_id(m) for m in found.records] if found is not None else []
        passed = [k for k in keys if title_abstract.get(k) == Verdict.INCLUDE]
        flows.append(
            RoundFlow(
                number,
                search,
                found,
                _stage_counts(keys, title_abstract),
                _stage_counts(passed, full_text),
            )
        )
    return flows


@dataclass(frozen=True)
class ChaseSeeds:
    seeds: Seeds
    already_chased: tuple[str, ...]  # record keys left out by new_only


def chase_seeds(
    review: Review, stage: Stage, exclude: Sequence[str] = (), new_only: bool = False
) -> ChaseSeeds:
    """Seeds for citation searching from the records included at a stage, less those
    named in exclude (by any of their source keys). With new_only, a record is left out
    when any of its source records' DOIs or PMIDs was a seed of an earlier round."""
    chosen = included(review, stage)
    known = {k for m in chosen for k in m.members}
    if unknown := [k for k in exclude if k not in known]:
        raise ScreeningError(
            f"Not included at {stage}, so cannot be excluded: {', '.join(unknown)}"
        )
    left_out = set(exclude)
    kept = [m for m in chosen if not left_out & set(m.members)]
    chased = _already_chased(review, kept) if new_only else set[str]()
    seeds = seeds_from_records(m.record for m in kept if _record_id(m) not in chased)
    return ChaseSeeds(seeds, tuple(_record_id(m) for m in kept if _record_id(m) in chased))


def _already_chased(review: Review, records: Sequence[MergedRecord]) -> set[str]:
    """Keys of the records any of whose source records was a seed of an earlier round
    (by DOI or PMID), or that are a version of such a record's work (VERSION_RULE);
    a round without a result chased nothing."""
    by_key = {r.key: r for r in _all_records(review)}
    seeded = [c.seeds for c in review.chases if c.result is not None]
    dois = {d for s in seeded for d in s.dois}
    pmids = {p for s in seeded for p in s.pmids}
    pool = stage_records(review, Stage.TITLE_ABSTRACT)
    chased = {
        _record_id(m)
        for m in pool
        if any(
            (r := by_key.get(k)) is not None and (r.doi in dois or r.pmid in pmids)
            for k in m.members
        )
    }
    for work in version_links(review, Stage.TITLE_ABSTRACT):
        if chased & set(work):
            chased |= set(work)
    return {_record_id(m) for m in records} & chased


def _all_records(review: Review) -> list[Record]:
    """Every source record: searches, imports and every citation round's results."""
    found = [c.result for c in review.chases if c.result is not None]
    chased = [r for f in found for r in (*f.seeds, *f.backward, *f.forward)]
    return [*review.records(), *chased]


def citation_records(review: Review) -> tuple[list[MergedRecord], list[int]]:
    """The new records of every round with a result, in round order, and each one's round."""
    found = [(n, f) for n, f in enumerate(review.chase_rounds(), start=1) if f is not None]
    return [m for _, f in found for m in f.records], [n for n, f in found for _ in f.records]


# ------------------------------------------------------------------ convergence


@dataclass(frozen=True)
class RoundConvergence:
    """What a citation round reached, and how much of it was already known."""

    number: int
    reached: int  # works the round found, cited or citing
    known: int  # of them, already in the review before the round
    included: int  # of them, included on full text under the criteria in force
    included_known: int  # of those, already in the review before the round
    to_judge: int = 0  # new records still to screen (title and abstract, or full text)
    without_text: int = 0  # new records included on title and abstract, full text not found

    @property
    def new_included(self) -> int:
        """Studies the round added to the full-text includes."""
        return self.included - self.included_known

    @property
    def saturation(self) -> float | None:
        """Share of the included studies reached that were already known; it nears 1 as
        citation searching converges. None while some new records wait for screening, or
        when no included study was reached."""
        if self.to_judge or not self.included:
            return None
        return self.included_known / self.included


def convergence(review: Review) -> list[RoundConvergence]:
    """Each citation round with a result, with its convergence figures."""
    pool = stage_records(review, Stage.TITLE_ABSTRACT)
    owner = {member: _record_id(m) for m in pool for member in m.members}
    title_abstract = final_verdicts_at(review, Stage.TITLE_ABSTRACT)
    full_text = final_verdicts_at(review, Stage.FULL_TEXT)
    found: list[RoundConvergence] = []
    for number, works in enumerate(review.chase_reach(), start=1):
        if works is None:
            continue
        # (already known, included on full text) for each work the round reached
        flags = [
            (
                bool(w.known),
                any(
                    full_text.get(owner[k]) == Verdict.INCLUDE
                    for k in w.known or w.found
                    if k in owner
                ),
            )
            for w in works
        ]
        new = [owner[w.found[0]] for w in works if not w.known]
        passed = [k for k in new if title_abstract.get(k) == Verdict.INCLUDE]
        waiting = [k for k in passed if k not in full_text]
        missing = [k for k in waiting if _not_found(review, k)]
        found.append(
            RoundConvergence(
                number=number,
                reached=len(works),
                known=sum(1 for known, _ in flags if known),
                included=sum(1 for _, inc in flags if inc),
                included_known=sum(1 for known, inc in flags if known and inc),
                to_judge=sum(1 for k in new if k not in title_abstract)
                + len(waiting)
                - len(missing),
                without_text=len(missing),
            )
        )
    return found


def _not_found(review: Review, key: str) -> bool:
    info = review.full_texts.get(key)
    return info is not None and not info.retrieved


@dataclass(frozen=True)
class StopVerdict:
    """The stopping rule applied to the last round: due is True when another round is
    due, False when citation searching stops, None when it cannot be told yet."""

    due: bool | None
    text: str


def rule_text(rule: StoppingRule) -> str:
    """The stopping rule in words, as reported."""
    stop = (
        "citation searching stops at the first round that adds no new included study"
        if rule.last_below == 1
        else f"a round that adds fewer than {rule.last_below} new included studies is the last"
    )
    most = (
        "no maximum number of rounds"
        if rule.max_rounds is None
        else f"at most {rule.max_rounds} rounds"
    )
    return f"{stop}; {most}"


def _studies(n: int) -> str:
    return f"{n} new included {'study' if n == 1 else 'studies'}"


def stopping_verdict(review: Review) -> StopVerdict:
    """The review's stopping rule applied to its last citation round."""
    if not review.chases:
        return StopVerdict(None, "No citation round yet")
    number = len(review.chases)
    rounds = {r.number: r for r in convergence(review)}
    last = rounds.get(number)
    if last is None:
        return StopVerdict(
            None,
            f"Round {number} has no result: run it again, or drop it with drop_last_citation_round",
        )
    if last.to_judge:
        return StopVerdict(
            None,
            f"Round {number} is not fully screened: {last.to_judge} of its records still to judge",
        )
    return _apply(review.stopping_rule, number, last.new_included)


def _apply(rule: StoppingRule, number: int, added: int) -> StopVerdict:
    """The rule's verdict once round `number`, fully screened, added `added` studies."""
    if added == 0:
        return StopVerdict(
            False,
            f"Stop: round {number} added no new included study, so citation searching converged",
        )
    if added < rule.last_below:
        return StopVerdict(
            False,
            f"Stop: round {number} added {_studies(added)}, fewer than {rule.last_below}, so "
            "it was the last round",
        )
    if rule.max_rounds is not None and number >= rule.max_rounds:
        return StopVerdict(
            False,
            f"Stop: the maximum of {rule.max_rounds} rounds is reached without convergence "
            f"(round {number} added {_studies(added)})",
        )
    return StopVerdict(True, f"Round {number + 1} is due: round {number} added {_studies(added)}")
