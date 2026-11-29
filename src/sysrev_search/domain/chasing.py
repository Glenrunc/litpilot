"""Citation searching ("snowballing") from the studies included after screening.

Backward: the works the included studies cite. Forward: the works that cite them.
Only records not already in the review (database results, imports, the seeds
themselves) are new candidates for screening, reported separately as PRISMA's
"identification of studies via other methods: citation searching".
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from sysrev_search.domain.dedup import MergedRecord, deduplicate
from sysrev_search.domain.record import Record, normalise_doi, normalise_pmid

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
