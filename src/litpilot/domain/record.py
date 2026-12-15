"""Bibliographic record: the common shape every import format is converted to."""

import re
import unicodedata
from dataclasses import dataclass

_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_YEAR = re.compile(r"\b(1[5-9]\d\d|2\d\d\d)\b")
_NON_ALNUM = re.compile(r"[^0-9a-z]+")


@dataclass(frozen=True)
class Record:
    """One record as exported by one database.

    `source` is the database it came from ("pubmed", "scopus", ...) and `source_id` its
    accession number there (PMID, EID, WoS UT, ...) or "#<position>" when the export
    has none, so every record keeps a stable, reportable key.
    """

    source: str
    source_id: str
    title: str
    authors: tuple[str, ...] = ()
    year: int | None = None
    journal: str | None = None
    volume: str | None = None
    issue: str | None = None
    pages: str | None = None
    doi: str | None = None
    pmid: str | None = None
    abstract: str | None = None
    keywords: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.source}:{self.source_id}"


def clean(value: str | None) -> str | None:
    """Collapse whitespace; return None for missing or blank values."""
    if value is None:
        return None
    collapsed = " ".join(value.split())
    return collapsed or None


def normalise_doi(value: str | None) -> str | None:
    """Lower-case DOI without resolver prefix, or None if it is not a DOI. A DOI has no
    whitespace, so only the first word is kept: some sources repeat the DOI."""
    text = clean(value)
    if text is None:
        return None
    words = _DOI_PREFIX.sub("", text).split()
    if not words:  # a resolver prefix alone, e.g. "https://doi.org/"
        return None
    doi = words[0].rstrip(".").lower()
    return doi if doi.startswith("10.") and "/" in doi else None


def normalise_pmid(value: str | None) -> str | None:
    text = clean(value)
    return text if text is not None and text.isdigit() else None


def parse_year(value: str | None) -> int | None:
    """First plausible year (1500-2999) in a date string such as '2020 Feb 20'."""
    text = clean(value)
    if text is None:
        return None
    match = _YEAR.search(text)
    return int(match.group(1)) if match else None


def join_pages(start: str | None, end: str | None) -> str | None:
    start, end = clean(start), clean(end)
    if start and end and "-" not in start and start != end:
        return f"{start}-{end}"
    return start or end


def fold(text: str) -> str:
    """Lower-case ASCII form with punctuation removed, for comparing text across sources."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(_NON_ALNUM.sub(" ", ascii_text.lower()).split())


def first_author_surname(authors: tuple[str, ...]) -> str | None:
    """Folded surname of the first author ('Zhu, Na' and 'Zhu N' both give 'zhu')."""
    if not authors:
        return None
    first = authors[0]
    surname = first.split(",")[0] if "," in first else first.split()[0]
    folded = fold(surname)
    return folded or None


def first_page(pages: str | None) -> str | None:
    """Start page without letters or leading zeros ('e0123-e0130' gives '123')."""
    if pages is None:
        return None
    digits = re.match(r"\D*(\d+)", pages)
    if digits is None:
        return None
    return digits.group(1).lstrip("0") or "0"


_UNSAFE_IN_FILE_NAME = re.compile(r"[^A-Za-z0-9_.-]")


def text_file_name(key: str) -> str:
    """The file name of a record's full text: its key with every character other than
    letters, digits, '_', '.' and '-' replaced by '_', plus ".txt"."""
    return f"{_UNSAFE_IN_FILE_NAME.sub('_', key)}.txt"
