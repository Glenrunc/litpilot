"""A screening stage done in another tool (Rayyan, Covidence, Zotero...), imported."""

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

from litpilot.domain.dedup import MergedRecord, deduplicate
from litpilot.domain.record import Record
from litpilot.services.review import Clock, OutsideScreening, Review
from litpilot.services.screening import Reviewer, ScreeningError, Stage, stage_records


def _key(merged: MergedRecord) -> str:
    return merged.members[0]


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
    pool = stage_records(review, stage)
    matches = _matches(found, pool)
    unknown = [r.title for r, keys in zip(found, matches, strict=True) if not keys]
    if unknown:
        named = ", ".join(repr(t) for t in unknown[:MAX_NAMED])
        more = ", ..." if len(unknown) > MAX_NAMED else ""
        raise ScreeningError(
            f"{len(unknown)} records of the file are not in the review: {named}{more}. "
            "Import them with import_export and deduplicate first, or remove them from the file"
        )
    chosen = set[str]().union(*matches)
    keys = tuple(_key(m) for m in pool if _key(m) in chosen)
    outside = OutsideScreening(file.tool, file.filename, keys, now())
    review.outside_screening[stage] = outside
    return outside
