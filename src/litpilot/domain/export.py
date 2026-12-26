"""Export deduplicated records for screening tools (Rayyan, Covidence, Zotero, EndNote).

Each record gets a stable screening ID (SRS00001, ...) in input order; the CSV also gives
its litpilot record id (record_id, as in screening and full texts), and both formats keep
the keys of every source record it was merged from, so screening decisions can be traced
back to the PRISMA counts. The PMID goes in a note rather than AN, because importers
(ours included) read AN as the record's own accession number.
"""

import csv
import io
from collections.abc import Sequence
from dataclasses import dataclass

from litpilot.domain.dedup import MergedRecord

CSV_COLUMNS = (
    "id",
    "record_id",  # the id litpilot uses in screening and full texts: the first source key
    "title",
    "authors",
    "year",
    "journal",
    "volume",
    "issue",
    "pages",
    "doi",
    "pmid",
    "abstract",
    "keywords",
    "sources",
    "source_records",
)


def screening_id(position: int) -> str:
    return f"SRS{position:05d}"


def _one_line(value: str) -> str:
    return " ".join(value.split())


def _split_pages(pages: str | None) -> tuple[str | None, str | None]:
    if pages is None:
        return None, None
    start, _, end = pages.partition("-")
    return start.strip() or None, end.strip() or None


def _ris_entry(merged: MergedRecord, position: int) -> list[str]:
    r = merged.record
    start, end = _split_pages(r.pages)
    fields: list[tuple[str, str | None]] = [
        ("TY", "JOUR"),
        ("ID", screening_id(position)),
        ("TI", r.title or None),
        *[("AU", author) for author in r.authors],
        ("PY", str(r.year) if r.year is not None else None),
        ("T2", r.journal),
        ("VL", r.volume),
        ("IS", r.issue),
        ("SP", start),
        ("EP", end),
        ("DO", r.doi),
        ("AB", r.abstract),
        *[("KW", keyword) for keyword in r.keywords],
        ("DB", "; ".join(merged.sources)),
        ("N1", f"PMID: {r.pmid}" if r.pmid else None),
        ("N1", "Source records: " + "; ".join(merged.members)),
    ]
    lines = [f"{tag}  - {_one_line(value)}" for tag, value in fields if value]
    return [*lines, "ER  - ", ""]


def to_ris(records: Sequence[MergedRecord]) -> str:
    lines = [line for i, m in enumerate(records, 1) for line in _ris_entry(m, i)]
    return "\n".join(lines)


def to_csv(
    records: Sequence[MergedRecord],
    rounds: Sequence[int] | None = None,
    bases: Sequence[str] | None = None,
) -> str:
    """One row per record; csv writes None as an empty cell. rounds, one per record,
    adds a last column: the citation-searching round that found it; bases, one per
    record, a last column "basis": what its full-text verdict rests on."""
    if rounds is not None and len(rounds) != len(records):
        raise ValueError("Give one round per record")
    if bases is not None and len(bases) != len(records):
        raise ValueError("Give one basis per record")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        (
            *CSV_COLUMNS,
            *(["round"] if rounds is not None else []),
            *(["basis"] if bases is not None else []),
        )
    )
    for i, merged in enumerate(records, 1):
        r = merged.record
        writer.writerow(
            [
                screening_id(i),
                merged.members[0],
                r.title,
                "; ".join(r.authors),
                r.year,
                r.journal,
                r.volume,
                r.issue,
                r.pages,
                r.doi,
                r.pmid,
                r.abstract,
                "; ".join(r.keywords),
                "; ".join(merged.sources),
                "; ".join(merged.members),
                *([rounds[i - 1]] if rounds is not None else []),
                *([bases[i - 1]] if bases is not None else []),
            ]
        )
    return buffer.getvalue()


DOI_RESOLVER = "https://doi.org/"


@dataclass(frozen=True)
class MissingText:
    """A record included on title and abstract whose full text was not retrieved."""

    record_id: str
    title: str
    first_author: str | None
    year: int | None
    journal: str | None
    doi: str | None
    pmid: str | None
    reason: str  # why it was not retrieved
    has_abstract: bool
    abstract_verdict: str | None = None  # its verdict when judged on the abstract only

    @property
    def doi_url(self) -> str | None:
        return DOI_RESOLVER + self.doi if self.doi else None


MISSING_COLUMNS = (
    "record_id",
    "title",
    "first_author",
    "year",
    "journal",
    "doi",
    "doi_url",
    "pmid",
    "reason",
    "has_abstract",
    "abstract_verdict",
)


def missing_csv(missing: Sequence[MissingText]) -> str:
    """The full texts to obtain, one row per record; has_abstract is yes or no."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(MISSING_COLUMNS)
    for m in missing:
        writer.writerow(
            [
                m.record_id,
                m.title,
                m.first_author,
                m.year,
                m.journal,
                m.doi,
                m.doi_url,
                m.pmid,
                _one_line(m.reason),
                "yes" if m.has_abstract else "no",
                m.abstract_verdict,
            ]
        )
    return buffer.getvalue()
