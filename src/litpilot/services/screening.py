"""Screening a review's records in two independent passes, then a resolver and an audit.

The passes are blinded by construction: `pending` gives a reviewer the records it has not
decided yet and never shows another reviewer's decisions. The resolver only gets the
records the two passes disagree on; the human audit only gets a random sample of records
that have a final verdict. Full-text screening covers the records included on title and
abstract.

A decision is stored under the key of one source record (e.g. "openalex:W123"), and a
merged record carries the decisions of any of its source records, so decisions survive a
new deduplication that regroups records.
"""

import dataclasses
import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import NamedTuple
from typing import Protocol as Port

from litpilot.domain.chasing import ChaseCandidates, Seeds, seeds_from_records
from litpilot.domain.dedup import MergedRecord, deduplicate, link_versions
from litpilot.domain.record import Record
from litpilot.domain.screening import (
    Agreement,
    Verdict,
    agreement,
    audit_sample,
    final_verdicts,
)
from litpilot.domain.screening_prompt import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    PriorDecision,
    QuoteNotFoundError,
    RecordText,
    build_full_text_prompt,
    build_prompt,
    full_text_schema,
    parse_full_text_reply,
    parse_partial_reply,
    reply_schema,
)
from litpilot.services.review import (
    CitationSearch,
    Clock,
    Judge,
    JudgeAnswer,
    OutsideScreening,
    Review,
    ScreeningDecision,
    ScreeningRun,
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


def _decision(
    review: Review, stage: Stage, reviewer: Reviewer, merged: MergedRecord
) -> ScreeningDecision | None:
    """The reviewer's decision on any of the merged record's source records."""
    decisions = review.screening.get(stage, {}).get(reviewer, {})
    return next((decisions[k] for k in merged.members if k in decisions), None)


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
    for work in link_versions(pool):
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
    pool = _pool(review, stage)
    allowed = _allowed(review, stage, reviewer, pool)
    checked = _checked(stage, pool, entries, allowed)
    if reviewer == Reviewer.RESOLVER:
        checked = _for_every_version(review, stage, pool, checked)
    _store(review, stage, reviewer, checked, now)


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
    decisions = review.screening.setdefault(stage, {}).setdefault(reviewer, {})
    for key, verdict, reason in entries:
        decisions[key] = ScreeningDecision(verdict, reason, now())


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
        works=_works(pool, final),
        inconsistent_works=inconsistent,
    )


def _works(pool: Sequence[MergedRecord], final: Mapping[str, Verdict]) -> Works:
    """Counts by work. The versions of a work share one final verdict, or none."""
    linked = link_versions(pool)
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


def included(review: Review, stage: Stage) -> list[MergedRecord]:
    """Records whose final verdict at this stage is include, in screening order."""
    pool = _pool(review, stage)
    final = _final(review, stage, pool)
    return [m for m in pool if final.get(_key(m)) == Verdict.INCLUDE]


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
    title_abstract = _final(review, Stage.TITLE_ABSTRACT, _pool(review, Stage.TITLE_ABSTRACT))
    full_text = _final(review, Stage.FULL_TEXT, _pool(review, Stage.FULL_TEXT))
    flows: list[RoundFlow] = []
    for number, (search, found) in enumerate(
        zip(review.chases, review.chase_rounds(), strict=True), start=1
    ):
        keys = [_key(m) for m in found.records] if found is not None else []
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
    chased = _already_chased(review, kept) if new_only else set()
    seeds = seeds_from_records(m.record for m in kept if _key(m) not in chased)
    return ChaseSeeds(seeds, tuple(_key(m) for m in kept if _key(m) in chased))


def _already_chased(review: Review, records: Sequence[MergedRecord]) -> set[str]:
    """Keys of the records any of whose source records was a seed of an earlier round
    (by DOI or PMID), or that are a version of such a record's work (VERSION_RULE);
    a round without a result chased nothing."""
    by_key = {r.key: r for r in _all_records(review)}
    seeded = [c.seeds for c in review.chases if c.result is not None]
    dois = {d for s in seeded for d in s.dois}
    pmids = {p for s in seeded for p in s.pmids}
    pool = _pool(review, Stage.TITLE_ABSTRACT)
    chased = {
        _key(m)
        for m in pool
        if any(
            (r := by_key.get(k)) is not None and (r.doi in dois or r.pmid in pmids)
            for k in m.members
        )
    }
    for work in link_versions(pool):
        if chased & set(work):
            chased |= set(work)
    return {_key(m) for m in records} & chased


def _all_records(review: Review) -> list[Record]:
    """Every source record: searches, imports and every citation round's results."""
    found = [c.result for c in review.chases if c.result is not None]
    chased = [r for f in found for r in (*f.seeds, *f.backward, *f.forward)]
    return [*review.records(), *chased]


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


def exclusion_reasons(review: Review, stage: Stage) -> list[tuple[str, int]]:
    """Reasons of the final exclusions, grouped by category (the text before ':'), most
    frequent first. The reason is the first pass's when both passes agree, the
    resolver's when it settled a disagreement."""
    pool = _pool(review, stage)
    final = _final(review, stage, pool)
    outside = review.outside_screening.get(stage)
    if outside is not None:
        excluded = sum(1 for v in final.values() if v == Verdict.EXCLUDE)
        return [(f"Reason not recorded (screened in {outside.tool})", excluded)] if excluded else []
    counts: dict[str, int] = {}
    for merged in pool:
        if final.get(_key(merged)) != Verdict.EXCLUDE:
            continue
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


# ------------------------------------------------------- screening done elsewhere

MAX_NAMED = 5  # unknown records named in a refused import


def _matches(found: Sequence[Record], pool: Sequence[MergedRecord]) -> list[set[str]]:
    """For each record of the file, the keys of the review records it is (empty: none):
    its own key when the file is one of our exports, else the deduplication rules."""
    by_member = {member: _key(m) for m in pool for member in m.members}
    tagged_pool = [
        dataclasses.replace(m.record, source="pool", source_id=str(i)) for i, m in enumerate(pool)
    ]
    tagged = [dataclasses.replace(r, source="file", source_id=str(i)) for i, r in enumerate(found)]
    groups = deduplicate([*tagged_pool, *tagged]).records
    matches: list[set[str]] = []
    for i, record in enumerate(found):
        if record.source_id in by_member:
            matches.append({by_member[record.source_id]})
            continue
        group = next(g.members for g in groups if f"file:{i}" in g.members)
        matches.append({_key(pool[int(k.split(":")[1])]) for k in group if k.startswith("pool:")})
    return matches


@dataclass(frozen=True)
class IncludedFile:
    """Another tool's export of the records it included at a stage."""

    tool: str  # e.g. "Rayyan"
    filename: str
    records: Sequence[Record]


def import_included(
    review: Review, stage: Stage, file: IncludedFile, now: Clock
) -> OutsideScreening:
    """Take a stage's screening from another tool: the records of the file (its export
    of the included records) are included, every other record of the stage excluded. A
    new import replaces the stage's earlier one."""
    found = file.records
    if not found:
        raise ScreeningError("The file holds no record")
    if any(review.screening.get(stage, {}).get(r) for r in (Reviewer.FIRST, Reviewer.SECOND)):
        raise ScreeningError(
            f"{stage} already has screening decisions made here: an imported list cannot be "
            "mixed with them"
        )
    pool = _pool(review, stage)
    matches = _matches(found, pool)
    unknown = [r.title for r, keys in zip(found, matches, strict=True) if not keys]
    if unknown:
        named = ", ".join(repr(t) for t in unknown[:MAX_NAMED])
        more = ", ..." if len(unknown) > MAX_NAMED else ""
        raise ScreeningError(
            f"{len(unknown)} records of the file are not in the review: {named}{more}. "
            "Import them with import_export and deduplicate first, or remove them from the file"
        )
    chosen = set().union(*matches)
    keys = tuple(_key(m) for m in pool if _key(m) in chosen)
    outside = OutsideScreening(file.tool, file.filename, keys, now())
    review.outside_screening[stage] = outside
    return outside


# ----------------------------------------------------------------- automated passes

MAX_LEFT_OUT = 3  # a record left out of this many replies stops the pass
MAX_QUOTE_TRIES = 3  # a full-text quote not found this many times stops the pass
METHOD = "claude -p (isolated print session: no tools, no settings, empty folder)"
# Default models (Claude Code aliases): both passes, which judge every record, use the
# cheaper sonnet; the resolver, which only settles disagreements, uses opus.
DEFAULT_MODELS = {Reviewer.FIRST: "sonnet", Reviewer.SECOND: "sonnet", Reviewer.RESOLVER: "opus"}
_STAGE_LABEL = {Stage.TITLE_ABSTRACT: "title and abstract", Stage.FULL_TEXT: "full text"}


def _record_text(merged: MergedRecord) -> RecordText:
    r = merged.record
    return RecordText(_key(merged), r.title, r.abstract, r.year, r.journal, r.keywords)


class TextStore(Port):
    """Where extracted full texts are kept, apart from the review (port)."""

    def save_text(self, review_id: str, key: str, text: str) -> None: ...
    def load_text(self, review_id: str, key: str) -> str | None: ...


@dataclass(frozen=True)
class PassRunner:
    """Runs a reviewer's pass batch by batch with a judge, saving after every batch.

    On full text, it judges one record at a time from its stored text, and only the
    records whose full text was retrieved; each decision must quote the text.
    """

    judge: Judge
    now: Clock
    save: Callable[[Review], None]
    batch_size: int = 20
    texts: TextStore | None = None  # needed for full-text passes
    model: str | None = None  # as requested; replaced by the model the replies report

    def begin(self, review: Review, stage: Stage, reviewer: Reviewer, criteria: str) -> None:
        """Check the pass may run, fix the stage's criteria and record a running run."""
        if reviewer == Reviewer.HUMAN:
            raise ScreeningError("The human audit cannot be automated")
        if stage == Stage.FULL_TEXT and self.texts is None:
            raise ScreeningError(
                "Automated full-text screening needs the full texts: retrieve them first "
                "(retrieve_full_texts)"
            )
        text = criteria.strip()
        if not text:
            raise ScreeningError("Give the eligibility criteria the pass must apply")
        if review.screening_criteria.get(stage, text) != text:
            raise ScreeningError(
                "These criteria differ from those already used at this stage: both passes "
                "and the resolver must apply the same criteria"
            )
        review.screening_criteria[stage] = text
        review.screening_runs.setdefault(stage, {})[reviewer] = ScreeningRun(
            method=METHOD,
            prompt_version=PROMPT_VERSION,
            criteria_sha256=hashlib.sha256(text.encode()).hexdigest(),
            started_at=self.now(),
            model=self.model,
        )
        self.save(review)

    def _todo(self, review: Review, stage: Stage, reviewer: Reviewer) -> list[MergedRecord]:
        todo = pending(review, stage, reviewer)
        if stage == Stage.FULL_TEXT:  # records without a retrieved full text are not judged
            retrieved = {k for k, info in review.full_texts.items() if info.retrieved}
            todo = [m for m in todo if _key(m) in retrieved]
        if reviewer == Reviewer.RESOLVER:  # one record per work: its decision covers all
            _, inconsistent = _settled(review, stage, _pool(review, stage))
            work_of = {key: work for work in inconsistent for key in work}
            seen: set[tuple[str, ...]] = set()
            kept: list[MergedRecord] = []
            for merged in todo:
                work = work_of.get(_key(merged))
                if work is None or work not in seen:
                    kept.append(merged)
                if work is not None:
                    seen.add(work)
            todo = kept
        if reviewer == Reviewer.SECOND:  # the other order from the first pass
            todo.reverse()
        return todo

    def _priors(
        self, review: Review, stage: Stage, reviewer: Reviewer, merged: MergedRecord
    ) -> list[PriorDecision]:
        if reviewer != Reviewer.RESOLVER:
            return []
        pool = _pool(review, stage)
        _, inconsistent = _settled(review, stage, pool)
        work = next((w for w in inconsistent if _key(merged) in w), None)
        if work is None:
            return [
                PriorDecision(name, d.verdict, d.reason)
                for name, d in pass_decisions(review, stage, merged).items()
            ]
        return [
            PriorDecision(name, d.verdict, d.reason, _key(version))
            for version in pool
            if _key(version) in work
            for name, d in pass_decisions(review, stage, version).items()
        ]

    def _judge_batch(
        self, review: Review, stage: Stage, reviewer: Reviewer, batch: list[MergedRecord]
    ) -> tuple[list[tuple[str, Verdict, str]], list[str], JudgeAnswer]:
        criteria = review.screening_criteria[stage]
        if stage == Stage.FULL_TEXT:
            [merged] = batch
            return self._judge_full_text(review, reviewer, merged)
        records = [_record_text(m) for m in batch]
        ids = [r.record_id for r in records]
        if duplicate := next((i for i in ids if ids.count(i) > 1), None):
            raise ScreeningError(
                f"Two records share the key {duplicate}: rebuild the review with unique ids "
                "(re-import the file) before screening"
            )
        priors_by_key = {_key(m): self._priors(review, stage, reviewer, m) for m in batch}
        prompt = build_prompt(
            _STAGE_LABEL[stage],
            criteria,
            records,
            priors_by_key if reviewer == Reviewer.RESOLVER else None,
        )
        answer = self.judge.judge(SYSTEM_PROMPT, prompt, reply_schema(ids))
        entries, missing = parse_partial_reply(answer.structured, ids)
        return entries, missing, answer

    def _judge_full_text(
        self, review: Review, reviewer: Reviewer, merged: MergedRecord
    ) -> tuple[list[tuple[str, Verdict, str]], list[str], JudgeAnswer]:
        """One record judged from its full text. A quote not found in the text is asked
        for again, naming it, in a new isolated call; the rejected calls are counted on
        the run, and MAX_QUOTE_TRIES rejected quotes stop the pass."""
        stage, key = Stage.FULL_TEXT, _key(merged)
        text = self.texts.load_text(review.id, key) if self.texts else None
        if text is None:
            raise ScreeningError(f"The stored full text of {key} is missing")
        run = review.screening_runs[stage][reviewer]
        priors = self._priors(review, stage, reviewer, merged)
        rejected: list[str] = []
        while True:
            prompt = build_full_text_prompt(
                review.screening_criteria[stage], _record_text(merged), text, priors, rejected
            )
            answer = self.judge.judge(SYSTEM_PROMPT, prompt, full_text_schema(key))
            try:
                entries, missing = parse_full_text_reply(answer.structured, key, text)
            except QuoteNotFoundError as exc:
                run.model = answer.model or run.model
                run.api_equivalent_usd += answer.api_equivalent_usd or 0.0
                rejected.append(exc.quote)
                if len(rejected) == MAX_QUOTE_TRIES:
                    raise ScreeningError(f"{exc} (after {MAX_QUOTE_TRIES} attempts)") from exc
                run.requoted += 1
                continue
            return entries, missing, answer

    def run(self, review: Review, stage: Stage, reviewer: Reviewer) -> None:
        """Judge the pending records until none is left or a batch fails; a failure is
        recorded on the run, and running the pass again resumes it."""
        run = review.screening_runs[stage][reviewer]
        size = 1 if stage == Stage.FULL_TEXT else max(1, self.batch_size)
        left_out: dict[str, int] = {}  # times the model left each record out
        try:
            while todo := self._todo(review, stage, reviewer):
                entries, missing, answer = self._judge_batch(review, stage, reviewer, todo[:size])
                record_decisions(review, stage, reviewer, entries, self.now)
                run.omitted += len(missing)
                for key in missing:  # still pending: asked again in the next batch
                    left_out[key] = left_out.get(key, 0) + 1
                    if left_out[key] == MAX_LEFT_OUT:
                        raise ScreeningError(
                            f"The model left out {key} three times; run the pass again to retry"
                        )
                run.model = answer.model or run.model
                run.api_equivalent_usd += answer.api_equivalent_usd or 0.0
                run.batches += 1
                run.decided += len(entries)
                self.save(review)
        except Exception as exc:  # a failed batch must not leave the run "running"
            run.status, run.error = SearchStatus.FAILED, str(exc)
        else:
            run.status, run.error = SearchStatus.DONE, None
        run.finished_at = self.now()
        self.save(review)
