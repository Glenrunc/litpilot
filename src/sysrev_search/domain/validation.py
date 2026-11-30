"""Check a search against studies known to be relevant (a validation set).

Testing that a strategy retrieves known relevant studies is recommended practice for
systematic review searches. A known study counts as retrieved when deduplication puts
it in the same group as at least one retrieved record (same DOI, same PMID, or
near-identical title with matching details), so the check uses exactly the matching
rules the review itself relies on.
"""

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

from sysrev_search.domain.dedup import deduplicate
from sysrev_search.domain.record import Record

KNOWN = "known"


@dataclass(frozen=True)
class KnownStudiesCheck:
    found: tuple[Record, ...]
    missing: tuple[Record, ...]

    @property
    def recall(self) -> float | None:
        """Share of known studies retrieved, or None when there is no known study."""
        total = len(self.found) + len(self.missing)
        return len(self.found) / total if total else None


def check_known_studies(known: Sequence[Record], retrieved: Sequence[Record]) -> KnownStudiesCheck:
    """Split the known studies into those the retrieved records contain and the rest."""
    tagged = [
        dataclasses.replace(record, source=KNOWN, source_id=str(i))
        for i, record in enumerate(known)
    ]
    merged = deduplicate([*retrieved, *tagged])
    found_keys = {
        key
        for group in merged.records
        if any(not key.startswith(f"{KNOWN}:") for key in group.members)
        for key in group.members
        if key.startswith(f"{KNOWN}:")
    }
    found = tuple(k for t, k in zip(tagged, known, strict=True) if t.key in found_keys)
    missing = tuple(k for t, k in zip(tagged, known, strict=True) if t.key not in found_keys)
    return KnownStudiesCheck(found=found, missing=missing)
