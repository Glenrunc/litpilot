"""Citation searching ("snowballing") from the studies included after screening.

Backward: the works the included studies cite. Forward: the works that cite them.
Only records not already in the review (database results, imports, the seeds
themselves) are new candidates for screening, reported separately as PRISMA's
"identification of studies via other methods: citation searching".
"""

import dataclasses
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from litpilot.domain.dedup import MergedRecord, deduplicate
from litpilot.domain.record import Record, normalise_doi, normalise_pmid

BACKWARD = "backward"
FORWARD = "forward"
SEED = "seed"
CHASE_SOURCES = frozenset({BACKWARD, FORWARD})
_PMID_PREFIX = re.compile(r"^pmid:?", re.IGNORECASE)


@dataclass(frozen=True)
class Seeds:
    """Identifiers of the included studies to chase from."""

    dois: tuple[str, ...] = ()
    pmids: tuple[str, ...] = ()
    unrecognised: tuple[str, ...] = ()

    def __add__(self, other: "Seeds") -> "Seeds":
        return Seeds(
            dois=_unique((*self.dois, *other.dois)),
            pmids=_unique((*self.pmids, *other.pmids)),
            unrecognised=_unique((*self.unrecognised, *other.unrecognised)),
        )

    @property
    def count(self) -> int:
        return len(self.dois) + len(self.pmids)


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def parse_seeds(text: str) -> Seeds:
    """DOIs (bare or as URLs) and PMIDs, separated by whitespace; anything else is reported."""
    dois: list[str] = []
    pmids: list[str] = []
    unrecognised: list[str] = []
    for raw in text.split():
        token = raw.rstrip(",;")
        if (doi := normalise_doi(token)) is not None:
            dois.append(doi)
        elif (pmid := normalise_pmid(_PMID_PREFIX.sub("", token))) is not None:
            pmids.append(pmid)
        elif token:
            unrecognised.append(token)
    return Seeds(_unique(dois), _unique(pmids), _unique(unrecognised))


def seeds_from_records(records: Iterable[Record]) -> Seeds:
    """Seeds from an export of the included studies: DOI first, else PMID, else title."""
    dois: list[str] = []
    pmids: list[str] = []
    unrecognised: list[str] = []
    for record in records:
        if record.doi:
            dois.append(record.doi)
        elif record.pmid:
            pmids.append(record.pmid)
        else:
            unrecognised.append(record.title or record.key)
    return Seeds(_unique(dois), _unique(pmids), _unique(unrecognised))


@dataclass(frozen=True)
class ChaseResult:
    seeds: tuple[Record, ...]  # source SEED: the included studies found in OpenAlex
    unresolved: tuple[str, ...]  # identifiers not found, or not searchable
    backward: tuple[Record, ...]  # source BACKWARD
    forward: tuple[Record, ...]  # source FORWARD
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChaseCandidates:
    identified: Mapping[str, int]  # records per direction, before deduplication
    records: tuple[MergedRecord, ...]  # new records to screen

    @property
    def removed(self) -> int:
        """Duplicates between directions plus records already in the review."""
        return sum(self.identified.values()) - len(self.records)


def new_candidates(chase: ChaseResult, existing: Iterable[Record]) -> ChaseCandidates:
    """Records found by citation searching that are not already in the review."""
    merged = deduplicate([*existing, *chase.seeds, *chase.backward, *chase.forward])
    fresh = tuple(m for m in merged.records if set(m.sources) <= CHASE_SOURCES)
    identified = {BACKWARD: len(chase.backward), FORWARD: len(chase.forward)}
    return ChaseCandidates(identified=identified, records=fresh)


EARLIER = "earlier"  # source given to earlier rounds' records when a later round is compared


def round_candidates(
    results: Sequence[ChaseResult | None], existing: Iterable[Record]
) -> list[ChaseCandidates | None]:
    """The new records of each citation-searching round (None for a round without a
    result), against the review's records and every earlier round's records.

    Round 1 is compared with the review's records alone, so its records keep the ids
    they always had. A later round's records that are an earlier round's works (same
    OpenAlex id, or duplicates by the usual rules) are not new; identified still counts
    every record the round found, per direction, as PRISMA does.
    """
    base = list(existing)
    earlier: list[Record] = []
    rounds: list[ChaseCandidates | None] = []
    for result in results:
        if result is None:
            rounds.append(None)
            continue
        found = [*result.seeds, *result.backward, *result.forward]
        known = {r.source_id for r in earlier}
        fresh = dataclasses.replace(
            result,
            backward=tuple(r for r in result.backward if r.source_id not in known),
            forward=tuple(r for r in result.forward if r.source_id not in known),
        )
        tagged = [dataclasses.replace(r, source=EARLIER) for r in earlier]
        candidates = new_candidates(fresh, [*base, *tagged])
        identified = {BACKWARD: len(result.backward), FORWARD: len(result.forward)}
        rounds.append(ChaseCandidates(identified=identified, records=candidates.records))
        earlier += found
    return rounds


@dataclass(frozen=True)
class ReachedWork:
    """A work one citation round found, and the records it matches that were already
    in the review or found by an earlier round (none: the work is new)."""

    found: tuple[str, ...]  # the round's own records of the work (keys)
    known: tuple[str, ...]  # earlier records of the same work (keys), in input order


def round_reach(
    results: Sequence[ChaseResult | None], existing: Iterable[Record]
) -> list[tuple[ReachedWork, ...] | None]:
    """Every work each round found (cited or citing, duplicates between directions
    merged), in the order found, with the records already in the review it matches (an
    earlier round's record stands for the review's record it matched, if any). As in
    round_candidates, a record whose OpenAlex id an earlier round found is that work
    again, and the round's other records are deduplicated against the review's records,
    the earlier rounds' and the round's own seeds: so a work is new (it matches no
    earlier record) exactly when it is one of the round's candidates. A round without a
    result reached nothing (None)."""
    base = list(existing)
    earlier: list[Record] = []
    resolved: dict[str, tuple[str, ...]] = {}  # earlier record key -> the keys it stands for
    reached: list[tuple[ReachedWork, ...] | None] = []
    for result in results:
        if result is None:
            reached.append(None)
            continue
        reached.append(_reach(result, base, earlier, resolved))
        earlier += [*result.seeds, *result.backward, *result.forward]
    return reached


def _reach(
    result: ChaseResult,
    base: Sequence[Record],
    earlier: Sequence[Record],
    resolved: dict[str, tuple[str, ...]],
) -> tuple[ReachedWork, ...]:
    """One round's works (see round_reach); records what its records stand for."""
    found = [*result.backward, *result.forward]
    order = {r.key: i for i, r in enumerate(found)}
    by_id: dict[str, list[str]] = {}
    for record in earlier:
        by_id.setdefault(record.source_id, []).append(record.key)
    works: list[ReachedWork] = []
    again: dict[str, list[str]] = {}  # an earlier round's OpenAlex id -> this round's keys
    for record in found:
        if record.source_id in by_id:
            again.setdefault(record.source_id, []).append(record.key)
    for source_id, keys in again.items():
        known = _unique(k for e in by_id[source_id] for k in resolved[e])
        works.append(ReachedWork(tuple(keys), known))
        resolved.update(dict.fromkeys(keys, known))
    seeds = {r.key for r in result.seeds}
    fresh = [r for r in found if r.source_id not in by_id]
    tagged = [dataclasses.replace(r, source=EARLIER) for r in earlier]
    for merged in deduplicate([*base, *tagged, *result.seeds, *fresh]).records:
        own = tuple(k for k in merged.members if k in order)
        others = [k for k in merged.members if k not in order and k not in seeds]
        known = _unique(k for o in others for k in _stands_for(o, by_id, resolved))
        known = known or tuple(k for k in merged.members if k in seeds)
        if own:
            works.append(ReachedWork(own, known))
        for key in merged.members:
            if key in order or key in seeds:
                resolved[key] = known or own
    return tuple(sorted(works, key=lambda w: min(order[k] for k in w.found)))


def _stands_for(
    key: str, by_id: Mapping[str, list[str]], resolved: Mapping[str, tuple[str, ...]]
) -> tuple[str, ...]:
    """The review's records a merged member stands for: itself for a record of the
    review, and for an earlier round's record (tagged EARLIER) what it stood for."""
    source, _, source_id = key.partition(":")
    if source != EARLIER:
        return (key,)
    return _unique(k for e in by_id[source_id] for k in resolved[e])
