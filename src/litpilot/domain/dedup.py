"""Remove duplicate records across database exports, keeping an auditable merge log.

Records are grouped in three passes: same DOI, same PMID, then near-identical title.
The rules are deliberately conservative, because merging two different studies loses
one of them from the review, while a missed duplicate is still caught at screening:

- two records with different DOIs (or different PMIDs) are never merged, except a
  preprint or repository deposit (arXiv 10.48550/arxiv.*, Zenodo 10.5281/zenodo.*) with
  its published version; the merged record keeps the published version, and volume and
  pages are not compared for a preprint. Two different preprint DOIs never merge: a
  Zenodo deposit is not the publication of an arXiv preprint;
- titles must be at least 30 characters once normalised and score >= 95/100;
- years may differ by at most one (online-first versus print, or a preprint published
  the next year; one published later stays a duplicate to remove at screening);
- volume and start page must agree when both records have them;
- first-author surnames must be similar, or one a part of a compound other
  ("Gnecchi", "Gutiérrez-Gnecchi"), when both records have authors;
- an erratum, correction, retraction, comment or reply is never merged with an
  ordinary article;
- these checks hold between every pair of records in the merged group, so a record
  with missing fields cannot bridge two incompatible ones.
"""

import dataclasses
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from rapidfuzz import fuzz, process

from litpilot.domain.record import Record, first_author_surnames, first_page, fold

TITLE_THRESHOLD = 95
SURNAME_THRESHOLD = 80
MIN_TITLE_LENGTH = 30
_NOTICE_WORDS = frozenset(
    {"erratum", "correction", "corrigendum", "retraction", "retracted", "comment", "reply"}
)
_FILLABLE = (
    *("authors", "year", "journal", "volume", "issue", "pages", "doi", "pmid"),
    *("abstract", "keywords"),
)
PREPRINT_DOI_PREFIXES = ("10.48550/arxiv.", "10.5281/zenodo.")


def is_preprint(record: Record) -> bool:
    return record.doi is not None and record.doi.startswith(PREPRINT_DOI_PREFIXES)


def _conflict(a: set[str], b: set[str]) -> bool:
    """Different DOIs conflict, except a preprint DOI against a publisher's DOI: two
    preprints, or two published versions, still never merge."""
    for preprint in (True, False):
        ids_a = {d for d in a if d.startswith(PREPRINT_DOI_PREFIXES) == preprint}
        ids_b = {d for d in b if d.startswith(PREPRINT_DOI_PREFIXES) == preprint}
        if ids_a and ids_b and ids_a != ids_b:
            return True
    return False


@dataclass(frozen=True)
class MergedRecord:
    """A unique record, built from one or more source records."""

    record: Record
    members: tuple[str, ...]  # keys of the source records, in input order
    reasons: tuple[str, ...]  # why they were merged: "doi", "pmid", "title"

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(key.split(":", 1)[0] for key in self.members))


@dataclass(frozen=True)
class DedupResult:
    records: tuple[MergedRecord, ...]
    identified: Mapping[str, int]  # records per source before deduplication

    @property
    def duplicates_removed(self) -> int:
        return sum(self.identified.values()) - len(self.records)

    @property
    def merges(self) -> tuple[MergedRecord, ...]:
        return tuple(m for m in self.records if len(m.members) > 1)


class _Groups:
    """Union-find that refuses to join groups holding different DOIs or PMIDs, or (for
    title matches) groups containing any incompatible pair of records."""

    def __init__(self, records: list[Record]) -> None:
        self._records = records
        self._parent = list(range(len(records)))
        self._members = [[i] for i in range(len(records))]
        self._dois: list[set[str]] = [{r.doi} if r.doi else set() for r in records]
        self._pmids: list[set[str]] = [{r.pmid} if r.pmid else set() for r in records]
        self.reasons: list[set[str]] = [set() for _ in records]

    def find(self, i: int) -> int:
        while self._parent[i] != i:
            self._parent[i] = self._parent[self._parent[i]]
            i = self._parent[i]
        return i

    def _all_compatible(self, ra: int, rb: int) -> bool:
        return all(
            _compatible(self._records[x], self._records[y])
            for x in self._members[ra]
            for y in self._members[rb]
        )

    def union(self, a: int, b: int, reason: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if _conflict(self._dois[ra], self._dois[rb]):
            return
        if self._pmids[ra] and self._pmids[rb] and self._pmids[ra] != self._pmids[rb]:
            return
        if reason == "title" and not self._all_compatible(ra, rb):
            return
        low, high = min(ra, rb), max(ra, rb)
        self._parent[high] = low
        self._members[low] += self._members[high]
        self._dois[low] |= self._dois[high]
        self._pmids[low] |= self._pmids[high]
        self.reasons[low] |= self.reasons[high] | {reason}


def _union_by_identifier(groups: _Groups, records: list[Record], field: str) -> None:
    first_seen: dict[str, int] = {}
    for i, record in enumerate(records):
        value = getattr(record, field)
        if value is None:
            continue
        if value in first_seen:
            groups.union(first_seen[value], i, field)
        else:
            first_seen[value] = i


def _is_notice(folded_title: str) -> bool:
    return folded_title.split(" ", 1)[0] in _NOTICE_WORDS


def _compatible(a: Record, b: Record) -> bool:
    if _is_notice(fold(a.title)) != _is_notice(fold(b.title)):
        return False
    if is_preprint(a) != is_preprint(b):  # a preprint has no volume or pages to compare
        return _same_first_author(a, b)
    if a.volume and b.volume and fold(a.volume) != fold(b.volume):
        return False
    page_a, page_b = first_page(a.pages), first_page(b.pages)
    if page_a and page_b and page_a != page_b:
        return False
    return _same_first_author(a, b)


def _same_first_author(a: Record, b: Record) -> bool:
    names_a, names_b = first_author_surnames(a.authors), first_author_surnames(b.authors)
    if not (names_a and names_b):
        return True
    return any(_similar_surnames(x, y) for x in names_a for y in names_b)


def _similar_surnames(a: str, b: str) -> bool:
    words_a, words_b = set(a.split()), set(b.split())
    # A compound surname written in full or in part: "Gnecchi", "Gutiérrez-Gnecchi"
    part = words_a <= words_b or words_b <= words_a
    return part or fuzz.ratio(a, b) >= SURNAME_THRESHOLD


def _title_pairs(records: list[Record]) -> Iterator[tuple[int, int]]:
    """Index pairs whose titles are near-identical and whose years differ by <= 1."""
    folded = {i: fold(r.title) for i, r in enumerate(records)}
    eligible = [i for i, title in folded.items() if len(title) >= MIN_TITLE_LENGTH]
    by_year: dict[int | None, list[int]] = defaultdict(list)
    for i in eligible:
        by_year[records[i].year].append(i)
    for year, rows in by_year.items():
        columns = eligible if year is None else rows + by_year.get(year + 1, [])
        choices = [folded[j] for j in columns]
        for i in rows:
            matches = process.extract(
                folded[i], choices, scorer=fuzz.ratio, score_cutoff=TITLE_THRESHOLD, limit=None
            )
            for _, _, position in matches:
                if columns[position] != i:
                    yield i, columns[position]


def _completeness(record: Record) -> int:
    return sum(1 for name in _FILLABLE if getattr(record, name))


def _merge(members: list[Record]) -> Record:
    # A published version before a preprint, then the most complete; ties: input order.
    primary = max(members, key=lambda r: (not is_preprint(r), _completeness(r)))
    filled = {
        name: next((v for m in members if (v := getattr(m, name))), getattr(primary, name))
        for name in _FILLABLE
        if not getattr(primary, name)
    }
    if not primary.title:
        filled["title"] = next((m.title for m in members if m.title), "")
    return dataclasses.replace(primary, **filled)


def deduplicate(records: list[Record]) -> DedupResult:
    """Group duplicates and merge each group into one record, filling missing fields."""
    groups = _Groups(records)
    _union_by_identifier(groups, records, "doi")
    _union_by_identifier(groups, records, "pmid")
    for a, b in _title_pairs(records):
        groups.union(a, b, "title")

    members_by_root: dict[int, list[int]] = defaultdict(list)
    for i in range(len(records)):
        members_by_root[groups.find(i)].append(i)

    identified: dict[str, int] = defaultdict(int)
    for record in records:
        identified[record.source] += 1

    merged = tuple(
        MergedRecord(
            record=_merge([records[i] for i in indices]),
            members=tuple(records[i].key for i in indices),
            reasons=tuple(sorted(groups.reasons[root])),
        )
        for root, indices in sorted(members_by_root.items())
    )
    return DedupResult(records=merged, identified=dict(identified))


# ---------------------------------------------------------------- versions of one work

VERSION_RULE = (
    "records left apart by deduplication (different DOIs) are versions of one work when "
    f"their titles are identical once normalised (at least {MIN_TITLE_LENGTH} characters) "
    "and they have an author name in common"
)


def _name_words(record: Record) -> set[str]:
    """Words of the authors' names, of two letters or more, so 'Ma, Wei' and 'Wei Ma'
    give the same words whatever the order."""
    return {w for author in record.authors for w in fold(author).split() if len(w) > 1}


def link_versions(records: Sequence[MergedRecord]) -> tuple[tuple[str, ...], ...]:
    """Groups of records that are versions of one work (VERSION_RULE), each as the keys
    of their first source records in input order; records alone are left out. Linking
    is transitive: a record sharing an author with each of two others joins all three."""
    by_title: dict[str, list[int]] = defaultdict(list)
    for i, merged in enumerate(records):
        title = fold(merged.record.title)
        if len(title) >= MIN_TITLE_LENGTH:
            by_title[title].append(i)
    root = list(range(len(records)))

    def find(i: int) -> int:
        while root[i] != i:
            i = root[i]
        return i

    for rows in by_title.values():
        for x, a in enumerate(rows):
            for b in rows[x + 1 :]:
                if _name_words(records[a].record) & _name_words(records[b].record):
                    root[max(find(a), find(b))] = min(find(a), find(b))
    groups: dict[int, list[str]] = defaultdict(list)
    for i, merged in enumerate(records):
        groups[find(i)].append(merged.members[0])
    return tuple(tuple(keys) for keys in groups.values() if len(keys) > 1)
