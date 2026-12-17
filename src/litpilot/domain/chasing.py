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
    merged), in the order found, with the earlier records it matches: by the usual
    deduplication rules, or by OpenAlex id for an earlier round's records, as in
    round_candidates. A round without a result reached nothing (None)."""
    base = list(existing)
    earlier: list[Record] = []
    reached: list[tuple[ReachedWork, ...] | None] = []
    for result in results:
        if result is None:
            reached.append(None)
            continue
        found = [*result.backward, *result.forward]
        by_id: dict[str, list[str]] = {}
        for record in earlier:
            by_id.setdefault(record.source_id, []).append(record.key)
        tagged = [dataclasses.replace(r, source=EARLIER) for r in earlier]
        order = {r.key: i for i, r in enumerate(found)}
        works: list[tuple[int, ReachedWork]] = []
        for merged in deduplicate([*base, *tagged, *found]).records:
            own = tuple(k for k in merged.members if k in order)
            if not own:
                continue
            prefix = f"{EARLIER}:"
            known = [k for k in merged.members if k not in order and not k.startswith(prefix)]
            for key in merged.members:
                if key.startswith(prefix) or key in own:
                    known += by_id.get(key.split(":", 1)[1], [])
            works.append(
                (min(order[k] for k in own), ReachedWork(own, tuple(dict.fromkeys(known))))
            )
        reached.append(tuple(work for _, work in sorted(works, key=lambda w: w[0])))
        earlier += [*result.seeds, *found]
    return reached
