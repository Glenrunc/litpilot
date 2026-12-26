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
- an erratum, correction, retraction, expression of concern, comment or reply is never
  merged with an ordinary article;
- these checks hold between every pair of records in the merged group, so a record
  with missing fields cannot bridge two incompatible ones.

attach_notices then attaches a correction notice (erratum, correction, retraction,
expression of concern) or a data or code deposit to the article it belongs to
(NOTICE_RULE): it leaves the records to screen and is counted with that work, not as a new
study. deduplicate alone keeps every record in a group, for callers that match records.
"""

import dataclasses
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from rapidfuzz import fuzz, process

from litpilot.domain.record import (
    Record,
    first_author_surnames,
    first_page,
    fold,
    normalise_doi,
)

TITLE_THRESHOLD = 95
SURNAME_THRESHOLD = 80
MIN_TITLE_LENGTH = 30
# Folded title prefixes of notices about another publication, longest first so that the
# whole prefix is removed to read the title the notice cites. Comments and replies are
# publications of their own: never merged with the article, never attached to it.
_CORRECTION_PREFIXES = (
    *("editorial expression of concern", "expression of concern", "notice of retraction"),
    *("publisher correction", "authors correction", "author correction"),
    *("retraction notice", "retraction note", "retraction", "retracted article", "retracted"),
    *("erratum", "corrigendum", "correction"),
)
_OTHER_NOTICE_PREFIXES = ("comment", "reply")
# A deposit title such as "Data from: <article title>" names the article it belongs to.
# Ordinary articles can start with "Data for", so a prefix only counts on a record whose
# DOI is a data repository's: Zenodo, figshare, Dryad, OSF, Harvard Dataverse.
_DEPOSIT_PREFIXES = (
    *("analysis code for", "code and data for", "data and code for", "replication data for"),
    *("supplementary material for", "supplementary data for", "dataset for", "data from"),
    *("data for", "code for"),
)
DEPOSIT_DOI_PREFIXES = (
    *("10.5281/zenodo.", "10.6084/", "10.5061/dryad.", "10.17605/", "10.7910/dvn/"),
)
# After a correction prefix, a notice's title goes on with a separator ("Erratum: ...",
# "Correction - ...", "Erratum."), "to", "for" or "in" ("Correction to ..."), "of:" or
# nothing: "Correction of hallux valgus ..." is a study, not a notice.
_NOTICE_FORM = re.compile(r"(?:\s*[:.\-\u2013\u2014]|\s+(?:(?:to|for|in)\b|of\s*:)|\s*$)", re.I)
_CITED_DOI = re.compile(r"10\.\d{4,9}/[^\s\"<>]+")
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
    # Correction notices and deposits attached to this work (NOTICE_RULE), each as the
    # keys of its source records
    notices: tuple[tuple[str, ...], ...] = ()

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(key.split(":", 1)[0] for key in self.members))


@dataclass(frozen=True)
class DedupResult:
    records: tuple[MergedRecord, ...]
    identified: Mapping[str, int]  # records per source before deduplication

    @property
    def notices_linked(self) -> int:
        """Correction notices and deposits attached to their work (NOTICE_RULE)."""
        return sum(len(m.notices) for m in self.records)

    @property
    def duplicates_removed(self) -> int:
        return sum(self.identified.values()) - len(self.records) - self.notices_linked

    @property
    def merges(self) -> tuple[MergedRecord, ...]:
        return tuple(m for m in self.records if len(m.members) > 1 or m.notices)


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


def _after_prefix(folded_title: str, prefixes: Sequence[str]) -> str | None:
    """The rest of the title after the first prefix it starts with (whole words), or
    None when it starts with none."""
    for prefix in prefixes:
        if folded_title == prefix or folded_title.startswith(prefix + " "):
            return folded_title[len(prefix) + 1 :]
    return None


def _correction_cites(title: str) -> str | None:
    """The folded rest of a correction notice's title after its prefix, or None when the
    title is not a correction notice (_NOTICE_FORM)."""
    folded = fold(title)
    rest = _after_prefix(folded, _CORRECTION_PREFIXES)
    if rest is None:
        return None
    words = folded.split()[: len(folded.split()) - len(rest.split())]
    prefix = re.match(r"\W*" + r"\W+".join(words), title, re.I)
    return rest if prefix and _NOTICE_FORM.match(title, prefix.end()) else None


def _is_notice(title: str) -> bool:
    return (
        _correction_cites(title) is not None
        or _after_prefix(fold(title), _OTHER_NOTICE_PREFIXES) is not None
    )


def _compatible(a: Record, b: Record) -> bool:
    if _is_notice(a.title) != _is_notice(b.title):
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


NOTICE_RULE = (
    "a correction notice (erratum, correction, retraction, expression of concern), or a "
    "data or code deposit on a repository DOI, is attached to the one article that shares "
    "an author name with it and whose DOI its abstract cites, or else whose normalised "
    f"title it cites after its prefix (at least {MIN_TITLE_LENGTH} characters)"
)


def _cited_title(record: Record) -> str | None:
    """The folded title a notice or deposit cites, or None if the record is neither."""
    cited = _correction_cites(record.title)
    if cited is None and record.doi and record.doi.startswith(DEPOSIT_DOI_PREFIXES):
        cited = _after_prefix(fold(record.title), _DEPOSIT_PREFIXES)
    if cited is None:
        return None
    first, _, rest = cited.partition(" ")
    return rest if first in {"to", "for", "in", "of"} else cited  # "Correction to: <title>"


def _cited_dois(record: Record) -> set[str]:
    found = {normalise_doi(d.rstrip(").,;]")) for d in _CITED_DOI.findall(record.abstract or "")}
    return {d for d in found if d is not None}


def attach_notices(result: DedupResult) -> DedupResult:
    """The records to screen: each correction notice or deposit attached to the work it
    cites (NOTICE_RULE) instead of standing as a record; the others unchanged."""
    return dataclasses.replace(result, records=_attach_notices(result.records))


def _attach_notices(merged: tuple[MergedRecord, ...]) -> tuple[MergedRecord, ...]:
    """Attach each notice or deposit to the work it cites (NOTICE_RULE); the others stay."""
    cited = {i: _cited_title(m.record) for i, m in enumerate(merged)}
    articles = [i for i, title in cited.items() if title is None]
    by_doi = {doi: i for i in articles if (doi := merged[i].record.doi)}
    by_title: dict[str, list[int]] = defaultdict(list)
    for i in articles:
        by_title[fold(merged[i].record.title)].append(i)
    attached: dict[int, list[tuple[str, ...]]] = defaultdict(list)
    gone: set[int] = set()
    for i, title in cited.items():
        if title is None:
            continue
        notice = merged[i].record
        matches = {by_doi[d] for d in _cited_dois(notice) if d in by_doi}
        if not matches and len(title) >= MIN_TITLE_LENGTH:
            matches = set(by_title.get(title, []))
        matches = {j for j in matches if _share_author(notice, merged[j])}
        if len(matches) == 1:
            target = matches.pop()
            attached[target].append(merged[i].members)
            gone.add(i)
    return tuple(
        dataclasses.replace(m, notices=tuple(attached.get(i, ())))
        for i, m in enumerate(merged)
        if i not in gone
    )


def _share_author(notice: Record, article: MergedRecord) -> bool:
    """An author name in common, or a side without authors to compare."""
    words_a, words_b = _name_words(notice), _name_words(article.record)
    return not (words_a and words_b) or bool(words_a & words_b)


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
