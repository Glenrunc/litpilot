"""Screening a review's records in two independent passes, then a resolver and an audit.

The passes are blinded by construction: `pending` gives a reviewer the records it has not
decided yet and never shows another reviewer's decisions. The resolver only gets the
records the two passes disagree on; the human audit only gets a random sample of records
that have a final verdict. Full-text screening covers the records included on title and
abstract.

A decision is stored under the key of one source record (e.g. "openalex:W123"), and a
merged record carries the decisions of any of its source records, so decisions survive a
new deduplication that regroups records.

A stage's criteria can be amended (amend_criteria): the records it included under the
previous version, and those some reviewer had judged without a final verdict yet, are
judged again under the new one; the excluded records keep their verdict. A decision
counts only if it applied the latest version that put its record in question (the human
audit's included); the decisions it replaces are kept in the review's screening history.
"""

import dataclasses
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol as Port

from litpilot.domain.dedup import MergedRecord, link_versions
from litpilot.domain.screening import (
    Agreement,
    Verdict,
    agreement,
    audit_sample,
    final_verdicts,
)
from litpilot.services.review import (
    Basis,
    Clock,
    CriteriaVersion,
    Review,
    ScreeningDecision,
    SearchStatus,
)


class Stage(StrEnum):
    TITLE_ABSTRACT = "title_abstract"
    FULL_TEXT = "full_text"


class Reviewer(StrEnum):
    FIRST = "first"
    SECOND = "second"
    RESOLVER = "resolver"
    HUMAN = "human"


class ScreeningError(ValueError):
    """Raised for a decision on a record the reviewer may not decide on."""


Entry = tuple[str, Verdict, str]  # record key, verdict, reason


def _key(merged: MergedRecord) -> str:
    return merged.members[0]


def _required(review: Review, stage: Stage) -> dict[str, int]:
    """Source key -> the latest criteria version that put its record in question."""
    versions = review.criteria_versions.get(stage, [])
    return review.memo.get(
        f"required:{stage}",
        tuple(versions),
        lambda: {key: v.number for v in versions for key in v.rescreen},
    )


def _decision(
    review: Review, stage: Stage, reviewer: Reviewer, merged: MergedRecord
) -> ScreeningDecision | None:
    """The reviewer's decision on any of the merged record's source records, if it
    applied the latest criteria version that put the record in question."""
    decisions = review.screening.get(stage, {}).get(reviewer, {})
    required = _required(review, stage)
    version = max(required.get(k, 1) for k in merged.members)  # members never empty
    return next(
        (
            decisions[k]
            for k in merged.members
            if k in decisions and decisions[k].criteria_version >= version
        ),
        None,
    )


def _verdicts(
    review: Review, stage: Stage, reviewer: Reviewer, pool: Sequence[MergedRecord]
) -> dict[str, Verdict]:
    found: dict[str, Verdict] = {}
    for merged in pool:
        if (decision := _decision(review, stage, reviewer, merged)) is not None:
            found[_key(merged)] = decision.verdict
    return found


def _record_final(review: Review, stage: Stage, pool: Sequence[MergedRecord]) -> dict[str, Verdict]:
    """Each record's own final verdict, before versions of one work are compared."""
    outside = review.outside_screening.get(stage)
    if outside is not None:  # screened in another tool: the imported list is included
        chosen = set(outside.included)
        return {_key(m): Verdict.INCLUDE if _key(m) in chosen else Verdict.EXCLUDE for m in pool}
    return final_verdicts(
        _verdicts(review, stage, Reviewer.FIRST, pool),
        _verdicts(review, stage, Reviewer.SECOND, pool),
        _verdicts(review, stage, Reviewer.RESOLVER, pool),
    )


def _linked(
    review: Review, stage: Stage, pool: Sequence[MergedRecord]
) -> tuple[tuple[str, ...], ...]:
    """The versions linked among a stage's records, kept until those records change."""
    return review.memo.get(f"versions:{stage}", tuple(pool), lambda: link_versions(pool))


def version_links(review: Review, stage: Stage) -> tuple[tuple[str, ...], ...]:
    """The versions of one work linked among the records of a stage (VERSION_RULE)."""
    return _linked(review, stage, _pool(review, stage))


def _settled(
    review: Review, stage: Stage, pool: Sequence[MergedRecord]
) -> tuple[dict[str, Verdict], tuple[tuple[str, ...], ...]]:
    """Final verdicts, and the works whose versions still have contradictory verdicts.

    Versions of one work whose own verdicts differ take the resolver's verdict where it
    gave one; while they still differ, none of them has a final verdict.
    """
    final = _record_final(review, stage, pool)
    if stage in review.outside_screening:
        return final, ()
    resolver = _verdicts(review, stage, Reviewer.RESOLVER, pool)
    inconsistent: list[tuple[str, ...]] = []
    for work in _linked(review, stage, pool):
        if len({final[k] for k in work if k in final}) < 2:
            continue
        settled = {k: resolver.get(k, final.get(k)) for k in work}
        if len({v for v in settled.values() if v is not None}) < 2:
            final.update({k: v for k, v in settled.items() if v is not None})
            continue
        inconsistent.append(work)
        for key in work:
            final.pop(key, None)
    return final, tuple(inconsistent)


def _final(review: Review, stage: Stage, pool: Sequence[MergedRecord]) -> dict[str, Verdict]:
    return _settled(review, stage, pool)[0]


def _pool(review: Review, stage: Stage) -> list[MergedRecord]:
    """Records to screen at a stage: all search and citation records on title and
    abstract; those finally included on title and abstract for full text."""
    records = list(review.deduplicate().records)
    candidates = review.chase_candidates()
    if candidates is not None:
        records += candidates.records
    if stage == Stage.TITLE_ABSTRACT:
        return records
    final = _final(review, Stage.TITLE_ABSTRACT, records)
    return [m for m in records if final.get(_key(m)) == Verdict.INCLUDE]


def _disagreements(review: Review, stage: Stage, pool: Sequence[MergedRecord]) -> set[str]:
    first = _verdicts(review, stage, Reviewer.FIRST, pool)
    second = _verdicts(review, stage, Reviewer.SECOND, pool)
    return set(agreement(first, second).disagreements)


def _audit_round(review: Review, stage: Stage, audit_round: int | None) -> list[str]:
    """Keys of an audit round (1 for the first), the latest when audit_round is None."""
    rounds = review.audit.get(stage)
    if not rounds:
        raise ScreeningError("No audit sample yet: draw one first")
    number = len(rounds) if audit_round is None else audit_round
    if not 1 <= number <= len(rounds):
        raise ScreeningError(f"No audit round {number}: rounds 1 to {len(rounds)} were drawn")
    return rounds[number - 1]


def _allowed(
    review: Review,
    stage: Stage,
    reviewer: Reviewer,
    pool: Sequence[MergedRecord],
    audit_round: int | None = None,
) -> tuple[set[str], str | None]:
    """Keys the reviewer may decide on, with the message for any other key. The human
    decides on one audit round: the latest unless audit_round names another."""
    outside = review.outside_screening.get(stage)
    if outside is not None and reviewer != Reviewer.HUMAN:
        raise ScreeningError(
            f"{stage} screening was done outside litpilot ({outside.tool}): its "
            "decisions cannot be added to here"
        )
    if reviewer == Reviewer.RESOLVER:
        _, inconsistent = _settled(review, stage, pool)
        versions = {key for work in inconsistent for key in work}
        return _disagreements(review, stage, pool) | versions, (
            "is neither a disagreement between the passes nor a version of a work with "
            "contradictory verdicts"
        )
    if reviewer == Reviewer.HUMAN:
        keys = _audit_round(review, stage, audit_round)
        number = review.audit[stage].index(keys) + 1
        return set(keys), f"is not in the audit sample (round {number})"
    return {_key(m) for m in pool}, None


def pending(
    review: Review, stage: Stage, reviewer: Reviewer, audit_round: int | None = None
) -> list[MergedRecord]:
    """Records the reviewer still has to decide on, in screening order; for the human,
    those of the latest audit round, or of audit_round. The resolver gets the
    disagreements it has not settled and every version of each work whose versions have
    contradictory verdicts, even those it decided on: one decision settles the work."""
    pool = _pool(review, stage)
    allowed, _ = _allowed(review, stage, reviewer, pool, audit_round)
    done = _verdicts(review, stage, reviewer, pool)
    if reviewer == Reviewer.RESOLVER:
        _, inconsistent = _settled(review, stage, pool)
        done = {k: v for k, v in done.items() if not any(k in work for work in inconsistent)}
    return [m for m in pool if _key(m) in allowed and _key(m) not in done]


def record_decisions(
    review: Review, stage: Stage, reviewer: Reviewer, entries: Sequence[Entry], now: Clock
) -> None:
    """Store the reviewer's decisions; all are checked before any is stored. The human's
    go to the latest audit round (record_audit for an earlier one)."""
    _store(review, stage, reviewer, _prepared(review, stage, reviewer, entries), now)


def record_abstract_decisions(
    review: Review, reviewer: Reviewer, entries: Sequence[Entry], now: Clock
) -> None:
    """Store full-text decisions made on the abstract of records whose full text was not
    obtained, as record_decisions does, marked Basis.ABSTRACT (a resolver's decision on
    every version of the work it settles)."""
    stage = Stage.FULL_TEXT
    prepared = _prepared(review, stage, reviewer, entries)
    _store(review, stage, reviewer, prepared, now)
    decisions = review.screening[stage][reviewer]
    for key, _, _ in prepared:
        decisions[key] = dataclasses.replace(decisions[key], basis=Basis.ABSTRACT)


def _prepared(
    review: Review, stage: Stage, reviewer: Reviewer, entries: Sequence[Entry]
) -> list[Entry]:
    """The entries checked, and a resolver's spread over the versions of a work."""
    pool = _pool(review, stage)
    allowed = _allowed(review, stage, reviewer, pool)
    checked = _checked(stage, pool, entries, allowed)
    if reviewer == Reviewer.RESOLVER:
        checked = _for_every_version(review, stage, pool, checked)
    return checked


def _for_every_version(
    review: Review, stage: Stage, pool: Sequence[MergedRecord], entries: Sequence[Entry]
) -> list[Entry]:
    """The resolver's entries, each one on a version of a work with contradictory
    verdicts given for every version of that work."""
    _, inconsistent = _settled(review, stage, pool)
    by_member = {member: _key(m) for m in pool for member in m.members}
    work_of = {key: work for work in inconsistent for key in work}
    spread: list[Entry] = []
    for key, verdict, reason in entries:
        spread += [(k, verdict, reason) for k in work_of.get(by_member[key], (key,))]
    return spread


def record_audit(
    review: Review, stage: Stage, audit_round: int, entries: Sequence[Entry], now: Clock
) -> None:
    """Store the human's decisions on the records of one audit round."""
    pool = _pool(review, stage)
    allowed = _allowed(review, stage, Reviewer.HUMAN, pool, audit_round)
    _store(review, stage, Reviewer.HUMAN, _checked(stage, pool, entries, allowed), now)


def _checked(
    stage: Stage,
    pool: Sequence[MergedRecord],
    entries: Sequence[Entry],
    allowed: tuple[set[str], str | None],
) -> list[Entry]:
    """The entries with their reasons trimmed, once each is known to be allowed."""
    by_member = {member: _key(m) for m in pool for member in m.members}
    keys, refusal = allowed
    resolved: list[Entry] = []
    for key, verdict, reason in entries:
        if key not in by_member:
            raise ScreeningError(f"Unknown record {key!r} for {stage}")
        if by_member[key] not in keys:
            raise ScreeningError(f"{key!r} {refusal}")
        if not reason.strip():
            raise ScreeningError("Give a reason for every decision")
        resolved.append((key, verdict, reason.strip()))
    return resolved


def _store(
    review: Review, stage: Stage, reviewer: Reviewer, entries: Sequence[Entry], now: Clock
) -> None:
    """Store decisions under the criteria in force; a decision made under an earlier
    version goes to the screening history instead of being overwritten."""
    version = criteria_in_force(review, stage)
    number = version.number if version is not None else 1
    decisions = review.screening.setdefault(stage, {}).setdefault(reviewer, {})
    for key, verdict, reason in entries:
        earlier = decisions.get(key)
        if earlier is not None and earlier.criteria_version < number:
            history = review.screening_history.setdefault(stage, {}).setdefault(reviewer, {})
            history.setdefault(key, []).append(earlier)
        decisions[key] = ScreeningDecision(verdict, reason, now(), number)


# ------------------------------------------------------------------- criteria versions


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _versions(review: Review, stage: Stage) -> list[CriteriaVersion]:
    """The stage's criteria versions, the first first (format 1 files load theirs as
    version 1, see adapters.review_files)."""
    return review.criteria_versions.setdefault(stage, [])


def criteria_in_force(review: Review, stage: Stage) -> CriteriaVersion | None:
    """The latest version of the stage's criteria; None before any pass fixed them."""
    versions = _versions(review, stage)
    return versions[-1] if versions else None


def adopt_criteria(review: Review, stage: Stage, criteria: str, now: Clock) -> CriteriaVersion:
    """The criteria a pass applies: the first pass fixes them (version 1); later passes
    must apply the version in force, or amend it first (amend_criteria)."""
    text = criteria.strip()
    if not text:
        raise ScreeningError("Give the eligibility criteria the pass must apply")
    current = criteria_in_force(review, stage)
    if current is None:
        current = CriteriaVersion(1, text, _sha256(text), now())
        review.criteria_versions[stage] = [current]
        review.screening_criteria[stage] = text
    elif current.text != text:
        raise ScreeningError(
            "These criteria differ from those already used at this stage: both passes "
            "and the resolver must apply the same criteria (to change them, amend them "
            "with amend_criteria)"
        )
    return current


def amend_criteria(
    review: Review, stage: Stage, criteria: str, reason: str, now: Clock
) -> CriteriaVersion:
    """Record new criteria for a stage, as its next version. The records the stage
    includes now, and those judged by some reviewer but without a final verdict yet, are
    judged again under them, so no verdict mixes two versions; the excluded ones keep
    their verdict (stricter criteria cannot bring them back). Refused while a pass of the
    stage runs."""
    text, why = criteria.strip(), reason.strip()
    current = criteria_in_force(review, stage)
    if current is None:
        raise ScreeningError(f"No criteria at {stage} yet: the first screening pass fixes them")
    if not text:
        raise ScreeningError("Give the amended criteria")
    if not why:
        raise ScreeningError("Give the reason for the amendment")
    if text == current.text:
        raise ScreeningError(f"These are already the criteria in force (version {current.number})")
    if (outside := review.outside_screening.get(stage)) is not None:
        raise ScreeningError(
            f"{stage} screening was done outside litpilot ({outside.tool}): its criteria "
            "cannot be amended here"
        )
    for reviewer, run in review.screening_runs.get(stage, {}).items():
        if run.status == SearchStatus.RUNNING:
            raise ScreeningError(
                f"The {reviewer} pass is running at {stage}: amend the criteria once it "
                "has finished"
            )
    rescreen = tuple(member for m in _in_question(review, stage) for member in m.members)
    version = CriteriaVersion(current.number + 1, text, _sha256(text), now(), why, rescreen)
    _versions(review, stage).append(version)
    review.screening_criteria[stage] = text
    return version


def _in_question(review: Review, stage: Stage) -> list[MergedRecord]:
    """The records an amendment judges again: included, or judged by some reviewer
    without a final verdict yet."""
    pool = _pool(review, stage)
    final = _final(review, stage, pool)
    reviewers = (Reviewer.FIRST, Reviewer.SECOND, Reviewer.RESOLVER)
    return [
        m
        for m in pool
        if final.get(_key(m)) == Verdict.INCLUDE
        or (
            _key(m) not in final
            and any(_decision(review, stage, r, m) is not None for r in reviewers)
        )
    ]


def _of_version(
    review: Review, stage: Stage, reviewer: Reviewer, merged: MergedRecord, number: int
) -> ScreeningDecision | None:
    """The reviewer's decision on the record under exactly this criteria version, in
    force or since replaced (screening history). Only called for records an amendment
    put in question, so the stage has decisions."""
    stored = review.screening[stage].get(reviewer, {})
    history = review.screening_history.get(stage, {}).get(reviewer, {})
    for key in merged.members:
        earlier = [stored[key]] if key in stored else []
        for decision in [*earlier, *history.get(key, [])]:
            if decision.criteria_version == number:
                return decision
    return None


@dataclass(frozen=True)
class Amendment:
    """The re-screening under one amended version of a stage's criteria."""

    version: CriteriaVersion
    rescreen: int  # records judged again: included, or not settled, under the version before
    decided: Mapping[str, int]  # of them, decided under this version, per reviewer
    agreement: Agreement  # first versus second pass on them, under this version
    excluded: int  # excluded under this version, though in question before it
    reasons: tuple[tuple[str, int], ...]  # their exclusion reasons by category


def amendments(review: Review, stage: Stage) -> tuple[Amendment, ...]:
    """Each amendment of the stage's criteria (version 2 on), with its re-screening."""
    pool = _pool(review, stage)
    final = _final(review, stage, pool)
    versions = _versions(review, stage)
    found: list[Amendment] = []
    for index, version in enumerate(versions[1:], start=1):
        keys = set(version.rescreen)
        later = {key for v in versions[index + 1 :] for key in v.rescreen}
        records = [m for m in pool if keys & set(m.members)]
        decided: dict[str, dict[str, Verdict]] = {}
        for reviewer in (Reviewer.FIRST, Reviewer.SECOND, Reviewer.RESOLVER):
            decided[reviewer.value] = {
                _key(m): d.verdict
                for m in records
                if (d := _of_version(review, stage, reviewer, m, version.number)) is not None
            }
        out = [
            m
            for m in records
            if final.get(_key(m)) == Verdict.EXCLUDE and not later & set(m.members)
        ]
        found.append(
            Amendment(
                version=version,
                rescreen=len(records),
                decided={name: len(v) for name, v in decided.items()},
                agreement=agreement(decided["first"], decided["second"]),
                excluded=len(out),
                reasons=tuple(_reasons(review, stage, out)),
            )
        )
    return tuple(found)


@dataclass(frozen=True)
class AuditRound:
    sample: int  # records drawn for the round
    agreement: Agreement  # the human's decisions on them versus the final verdicts


@dataclass(frozen=True)
class Works:
    """Studies rather than records: versions of one work (VERSION_RULE) count once."""

    linked: tuple[tuple[str, ...], ...]  # records that are versions of one work
    count: int  # works at this stage
    included: int
    excluded: int
    undecided: int


@dataclass(frozen=True)
class ScreeningStatus:
    records: int  # records to screen at this stage
    decided: Mapping[str, int]  # records decided per reviewer
    agreement: Agreement  # first versus second pass
    unresolved: int  # disagreements without a resolver decision
    included: int
    excluded: int
    undecided: int  # no final verdict yet
    human: Agreement | None  # audit round 1 versus final verdicts, once begun
    works: Works  # the counts by work
    inconsistent_works: tuple[tuple[str, ...], ...]  # versions with contradictory verdicts
    audit_rounds: tuple[AuditRound, ...] = ()  # every audit round drawn, in order


def screening_status(review: Review, stage: Stage) -> ScreeningStatus:
    pool = _pool(review, stage)
    passes = {r: _verdicts(review, stage, r, pool) for r in Reviewer}
    final, inconsistent = _settled(review, stage, pool)
    pair = agreement(passes[Reviewer.FIRST], passes[Reviewer.SECOND])
    human = passes[Reviewer.HUMAN]
    rounds = tuple(
        AuditRound(len(keys), agreement(final, {k: v for k, v in human.items() if k in keys}))
        for keys in review.audit.get(stage, [])
    )
    included_count = sum(1 for v in final.values() if v == Verdict.INCLUDE)
    return ScreeningStatus(
        records=len(pool),
        decided={r.value: len(v) for r, v in passes.items() if r != Reviewer.HUMAN},
        agreement=pair,
        unresolved=len(set(pair.disagreements) - set(passes[Reviewer.RESOLVER])),
        included=included_count,
        excluded=len(final) - included_count,
        undecided=len(pool) - len(final),
        human=rounds[0].agreement if rounds and rounds[0].agreement.compared else None,
        audit_rounds=rounds,
        works=_works(pool, final, _linked(review, stage, pool)),
        inconsistent_works=inconsistent,
    )


def _works(
    pool: Sequence[MergedRecord],
    final: Mapping[str, Verdict],
    linked: tuple[tuple[str, ...], ...],
) -> Works:
    """Counts by work. The versions of a work share one final verdict, or none."""
    later = {key for work in linked for key in work[1:]}
    firsts = [_key(m) for m in pool if _key(m) not in later]
    verdicts = [final.get(key) for key in firsts]
    return Works(
        linked=linked,
        count=len(firsts),
        included=verdicts.count(Verdict.INCLUDE),
        excluded=verdicts.count(Verdict.EXCLUDE),
        undecided=verdicts.count(None),
    )


def draw_audit(
    review: Review, stage: Stage, size: int, audit_round: int | None = None
) -> list[MergedRecord]:
    """The records of an audit round, drawn at random among those with a final verdict
    and in no earlier round; audit_round None draws the next round. Each round is
    reproducible and kept: drawing a round again returns the same records."""
    pool = _pool(review, stage)
    by_member = {member: m for m in pool for member in m.members}
    rounds = review.audit.get(stage, [])
    number = len(rounds) + 1 if audit_round is None else audit_round
    if 1 <= number <= len(rounds):
        return [by_member[key] for key in rounds[number - 1]]
    if number != len(rounds) + 1:
        raise ScreeningError(
            f"Audit round {number} cannot be drawn: the next round is {len(rounds) + 1}"
        )
    final = _final(review, stage, pool)
    if not final:
        raise ScreeningError("No record has a final verdict yet: finish both passes first")
    if number == 1:  # the seed audits had before rounds existed, so round 1 stays the same
        sample = audit_sample(final, size, seed=f"{review.id}:{stage}")
    else:
        audited = {key for keys in rounds for key in keys}
        rest = [key for key in final if key not in audited]
        if len(rest) < size:
            raise ScreeningError(
                f"Audit round {number} needs {size} records, but only {len(rest)} with a "
                "final verdict are in no earlier round"
            )
        sample = audit_sample(rest, size, seed=f"{review.id}:{stage}:round {number}")
    review.audit[stage] = [*rounds, sample]
    return [by_member[key] for key in sample]


def stage_records(review: Review, stage: Stage) -> list[MergedRecord]:
    """The records to screen at a stage, in screening order (see _pool)."""
    return _pool(review, stage)


def final_verdicts_at(review: Review, stage: Stage) -> dict[str, Verdict]:
    """Each record's final verdict at a stage, by record id; undecided ones are absent."""
    return _final(review, stage, _pool(review, stage))


def included(review: Review, stage: Stage) -> list[MergedRecord]:
    """Records whose final verdict at this stage is include, in screening order."""
    pool = _pool(review, stage)
    final = _final(review, stage, pool)
    return [m for m in pool if final.get(_key(m)) == Verdict.INCLUDE]


def pass_decisions(
    review: Review, stage: Stage, merged: MergedRecord
) -> dict[str, ScreeningDecision]:
    """The first and second passes' decisions on a record, for the resolver."""
    found: dict[str, ScreeningDecision] = {}
    for reviewer in (Reviewer.FIRST, Reviewer.SECOND):
        if (decision := _decision(review, stage, reviewer, merged)) is not None:
            found[reviewer.value] = decision
    return found


def _category(reason: str) -> str:
    """'Wrong population: students' -> 'Wrong population'; a reason without ':' is kept."""
    return reason.split(":", 1)[0].strip()


def exclusion_reasons(
    review: Review, stage: Stage, leave_out: frozenset[str] = frozenset()
) -> list[tuple[str, int]]:
    """Reasons of the final exclusions, grouped by category (the text before ':'), most
    frequent first. The reason is the first pass's when both passes agree, the
    resolver's when it settled a disagreement. Records whose key is in leave_out are not
    counted (e.g. those judged on the abstract only)."""
    pool = _pool(review, stage)
    final = _final(review, stage, pool)
    outside = review.outside_screening.get(stage)
    if outside is not None:
        excluded = sum(1 for v in final.values() if v == Verdict.EXCLUDE)
        return [(f"Reason not recorded (screened in {outside.tool})", excluded)] if excluded else []
    excluded = [
        m for m in pool if final.get(_key(m)) == Verdict.EXCLUDE and _key(m) not in leave_out
    ]
    return _reasons(review, stage, excluded)


def _reasons(
    review: Review, stage: Stage, excluded: Sequence[MergedRecord]
) -> list[tuple[str, int]]:
    """Exclusion reasons by category, most frequent first."""
    counts: dict[str, int] = {}
    for merged in excluded:
        first = _decision(review, stage, Reviewer.FIRST, merged)
        resolver = _decision(review, stage, Reviewer.RESOLVER, merged)
        # The resolver decided on this record only to settle a disagreement, or a work
        # whose versions got contradictory verdicts: its decision is then the final one.
        # Otherwise both passes agreed, and the first pass gives the reason.
        decisive = [d for d in (resolver, first) if d is not None]
        reason = decisive[0].reason
        category = _category(reason)
        counts[category] = counts.get(category, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


# ------------------------------------------------- data of merged-away records


@dataclass(frozen=True)
class MergedAway:
    """Data stored under a source key that deduplication merged into another record:
    kept in the review but not counted, since a record's data is read under its first
    key (decisions: the first key that has one)."""

    key: str  # the merged-away source key holding the data
    record_id: str  # the record it now belongs to
    data: str  # what is stored, e.g. "full_text first decision: include"
    dated: datetime  # when it was stored
    used: str | None  # the record's own data of the same kind, if any (a verdict, ...)


def merged_away(review: Review) -> list[MergedAway]:
    """Decisions and full texts that no count uses because their key was merged into
    another record, in the order they are stored; full texts last."""
    owner = {key: m for m in _pool(review, Stage.TITLE_ABSTRACT) for key in m.members}
    found: list[MergedAway] = []
    for stage, by_reviewer in review.screening.items():
        for reviewer, decisions in by_reviewer.items():
            for key, decision in decisions.items():
                merged = owner.get(key)
                if merged is None:
                    continue
                used = next(k for k in merged.members if k in decisions)
                if used == key:
                    continue
                found.append(
                    MergedAway(
                        key,
                        _key(merged),
                        f"{stage} {reviewer} decision: {decision.verdict}",
                        decision.decided_at,
                        decisions[used].verdict.value,
                    )
                )
    for key, info in review.full_texts.items():
        merged = owner.get(key)
        if merged is None or key == _key(merged):
            continue
        own = review.full_texts.get(_key(merged))
        state = (
            f"retrieved, sha256 {(info.sha256 or '')[:12]}" if info.retrieved else "not retrieved"
        )
        found.append(
            MergedAway(
                key,
                _key(merged),
                f"full text ({state})",
                info.retrieved_at,
                None if own is None else ("retrieved" if own.retrieved else "not retrieved"),
            )
        )
    return found


# ------------------------------------------------------- decisions on the abstract


def _deciding(review: Review, merged: MergedRecord) -> list[ScreeningDecision]:
    """The full-text decisions a record's verdict rests on: the resolver's when it
    decided (it settles the record, or every version of its work), else both passes'."""
    stage = Stage.FULL_TEXT
    resolver = _decision(review, stage, Reviewer.RESOLVER, merged)
    if resolver is not None:
        return [resolver]
    passes = (_decision(review, stage, r, merged) for r in (Reviewer.FIRST, Reviewer.SECOND))
    return [d for d in passes if d is not None]


def on_abstract(review: Review) -> frozenset[str]:
    """Keys of the full-text records whose verdict rests on a decision made on the
    abstract only: their full text was not obtained, so it is not a full-text verdict."""
    return frozenset(
        _key(m)
        for m in _pool(review, Stage.FULL_TEXT)
        if any(d.basis == Basis.ABSTRACT for d in _deciding(review, m))
    )


def full_text_decided(review: Review, members: Sequence[str]) -> bool:
    """Whether a pass or the resolver decided on these source keys from a full text (the
    human audit only checks a verdict: it does not make one)."""
    return any(
        decisions[key].basis == Basis.FULL_TEXT
        for reviewer, decisions in review.screening.get(Stage.FULL_TEXT, {}).items()
        if reviewer != Reviewer.HUMAN
        for key in members
        if key in decisions
    )


def replace_abstract_decisions(review: Review, members: Sequence[str]) -> None:
    """Move the full-text decisions made on the abstract of these source keys to the
    screening history, now that their full text is there: the record is judged again on
    it. A human audit decision on such a key checked a verdict made on the abstract: it
    goes to the history too."""
    by_reviewer = review.screening.get(Stage.FULL_TEXT, {})
    moved = {
        key
        for reviewer, decisions in by_reviewer.items()
        if reviewer != Reviewer.HUMAN
        for key in members
        if key in decisions and decisions[key].basis == Basis.ABSTRACT
    }
    for reviewer, decisions in by_reviewer.items():
        for key in sorted(moved):
            decision = decisions.get(key)
            if decision is None or (
                reviewer != Reviewer.HUMAN and decision.basis != Basis.ABSTRACT
            ):
                continue
            history = review.screening_history.setdefault(Stage.FULL_TEXT, {})
            history.setdefault(reviewer, {}).setdefault(key, []).append(decision)
            del decisions[key]


def inconsistent_works(review: Review, stage: Stage) -> tuple[tuple[str, ...], ...]:
    """The works of a stage whose versions still have contradictory verdicts."""
    return _settled(review, stage, _pool(review, stage))[1]


class TextStore(Port):
    """Where extracted full texts are kept, apart from the review (port)."""

    def save_text(self, review_id: str, key: str, text: str) -> None: ...
    def load_text(self, review_id: str, key: str) -> str | None: ...
