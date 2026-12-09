"""Parse database export files (already decoded to text) into Records.

Supported: RIS (Embase, Scopus, Crossref, most tools), BibTeX (ACM Digital Library,
dblp, Google Scholar, reference managers), PubMed MEDLINE (.nbib/.txt), Web of Science
tab-delimited, Scopus CSV. Parsing is pure: reading and decoding files is the caller's
job.
"""

import csv
import functools
import io
import re
from collections.abc import Callable

from bibtexparser.entrypoint import parse_string as parse_bibtex_string
from bibtexparser.middlewares import (
    MergeNameParts,
    NormalizeFieldKeys,
    SeparateCoAuthors,
    SplitNameParts,
)
from bibtexparser.model import Entry
from pylatexenc.latex2text import LatexNodes2Text

from litpilot.domain.export import CSV_COLUMNS
from litpilot.domain.record import (
    Record,
    clean,
    join_pages,
    normalise_doi,
    normalise_pmid,
    parse_year,
)


class ImportFormatError(ValueError):
    """Raised when an export cannot be recognised or parsed."""


_Fields = dict[str, list[str]]


def _first(fields: _Fields, *tags: str) -> str | None:
    for tag in tags:
        for value in fields.get(tag, []):
            if (cleaned := clean(value)) is not None:
                return cleaned
    return None


def _all(fields: _Fields, tag: str) -> tuple[str, ...]:
    return tuple(c for v in fields.get(tag, []) if (c := clean(v)) is not None)


def _split(value: str | None, sep: str = ";") -> tuple[str, ...]:
    if value is None:
        return ()
    return tuple(c for part in value.split(sep) if (c := clean(part)) is not None)


def _strip_bom(text: str) -> str:
    return text.removeprefix("﻿")


# -------------------------------------------------------------------------------- RIS

_RIS_LINE = re.compile(r"^([A-Z][A-Z0-9])  -(?: (.*))?$")


_SOURCE_RECORDS = "Source records:"


def _exported_id(fields: _Fields, source: str) -> str | None:
    """The real id of a record exported by litpilot, whose RIS ID is only its number
    in the file ("SRS00001"): a note lists its source keys ("arxiv:2203.15851; ...")."""
    note = next((n for n in _all(fields, "N1") if n.startswith(_SOURCE_RECORDS)), None)
    if note is None:
        return None
    return _member_id(_split(note.removeprefix(_SOURCE_RECORDS)), source)


def _member_id(keys: tuple[str, ...], source: str) -> str:
    """The source record of a litpilot export to key it by: the one from the same
    database if any, else the whole first key."""
    same = next((k for k in keys if k.startswith(f"{source}:")), None)
    return same.removeprefix(f"{source}:") if same else keys[0]


def _ris_record(fields: _Fields, source: str, position: int) -> Record:
    doi = normalise_doi(_first(fields, "DO"))
    if doi is None:
        doi = next((d for url in _all(fields, "UR") if (d := normalise_doi(url)) is not None), None)
    return Record(
        source=source,
        source_id=_exported_id(fields, source) or _first(fields, "AN", "ID") or f"#{position}",
        title=_first(fields, "TI", "T1") or "",
        authors=_all(fields, "AU") or _all(fields, "A1"),
        year=parse_year(_first(fields, "PY", "Y1", "DA")),
        journal=_first(fields, "T2", "JF", "JO", "JA"),
        volume=_first(fields, "VL"),
        issue=_first(fields, "IS"),
        pages=join_pages(_first(fields, "SP"), _first(fields, "EP")),
        doi=doi,
        abstract=_first(fields, "AB", "N2"),
        keywords=_all(fields, "KW"),
    )


def parse_ris(text: str, source: str) -> list[Record]:
    records: list[Record] = []
    fields: _Fields | None = None
    last_tag: str | None = None
    for raw in _strip_bom(text).splitlines():
        line = raw.rstrip()
        match = _RIS_LINE.match(line)
        if match is None:
            if line and fields is not None and last_tag is not None:
                fields[last_tag][-1] += " " + line.strip()
            continue
        tag, value = match.group(1), match.group(2) or ""
        if tag == "TY":
            fields, last_tag = {}, None
        elif fields is None:
            continue
        elif tag == "ER":
            records.append(_ris_record(fields, source, len(records) + 1))
            fields, last_tag = None, None
        else:
            fields.setdefault(tag, []).append(value)
            last_tag = tag
    if fields:
        records.append(_ris_record(fields, source, len(records) + 1))
    return records


# ----------------------------------------------------------------------- PubMed MEDLINE

_NBIB_LINE = re.compile(r"^([A-Z0-9]{2,4}) *- (.*)$")


def _nbib_doi(fields: _Fields) -> str | None:
    for value in fields.get("LID", []) + fields.get("AID", []):
        if value.rstrip().endswith("[doi]"):
            return normalise_doi(value.rstrip().removesuffix("[doi]"))
    return None


def _nbib_record(fields: _Fields, source: str, position: int) -> Record:
    pmid = normalise_pmid(_first(fields, "PMID"))
    return Record(
        source=source,
        source_id=pmid or f"#{position}",
        title=_first(fields, "TI") or "",
        authors=_all(fields, "FAU") or _all(fields, "AU"),
        year=parse_year(_first(fields, "DP")),
        journal=_first(fields, "JT", "TA"),
        volume=_first(fields, "VI"),
        issue=_first(fields, "IP"),
        pages=_first(fields, "PG"),
        doi=_nbib_doi(fields),
        pmid=pmid,
        abstract=_first(fields, "AB"),
        keywords=_all(fields, "OT"),
    )


def parse_nbib(text: str, source: str = "pubmed") -> list[Record]:
    records: list[Record] = []
    fields: _Fields = {}
    last_tag: str | None = None
    for raw in _strip_bom(text).splitlines():
        if raw.startswith("      ") and last_tag is not None:
            fields[last_tag][-1] += " " + raw.strip()
            continue
        match = _NBIB_LINE.match(raw.rstrip())
        if match is None:
            continue
        tag, value = match.groups()
        if tag == "PMID" and fields:
            records.append(_nbib_record(fields, source, len(records) + 1))
            fields = {}
        fields.setdefault(tag, []).append(value)
        last_tag = tag
    if fields:
        records.append(_nbib_record(fields, source, len(records) + 1))
    return records


# ------------------------------------------------------------- Web of Science tab-delimited


def parse_wos(text: str, source: str = "wos") -> list[Record]:
    reader = csv.reader(io.StringIO(_strip_bom(text)), delimiter="\t", quoting=csv.QUOTE_NONE)
    header = [h.strip() for h in next(reader, [])]
    if "TI" not in header:
        raise ImportFormatError("Web of Science export has no TI (title) column")
    records: list[Record] = []
    for row in reader:
        if not any(cell.strip() for cell in row):
            continue
        fields = {tag: [value] for tag, value in zip(header, row, strict=False)}
        records.append(
            Record(
                source=source,
                source_id=_first(fields, "UT") or f"#{len(records) + 1}",
                title=_first(fields, "TI") or "",
                authors=_split(_first(fields, "AF")) or _split(_first(fields, "AU")),
                year=parse_year(_first(fields, "PY")),
                journal=_first(fields, "SO"),
                volume=_first(fields, "VL"),
                issue=_first(fields, "IS"),
                pages=join_pages(_first(fields, "BP"), _first(fields, "EP"))
                or _first(fields, "AR"),
                doi=normalise_doi(_first(fields, "DI")),
                pmid=normalise_pmid(_first(fields, "PM")),
                abstract=_first(fields, "AB"),
                keywords=_split(_first(fields, "DE")),
            )
        )
    return records


# ---------------------------------------------------------------------------- Scopus CSV

_SCOPUS_PLACEHOLDERS = {"[No abstract available]", "[No author name available]"}


def _scopus_value(row: dict[str, str], column: str) -> str | None:
    value = clean(row.get(column))
    return None if value in _SCOPUS_PLACEHOLDERS else value


def parse_scopus_csv(text: str, source: str = "scopus") -> list[Record]:
    reader = csv.DictReader(io.StringIO(_strip_bom(text)))
    if reader.fieldnames is None or "Title" not in reader.fieldnames:
        raise ImportFormatError("Scopus CSV export has no 'Title' column")
    records: list[Record] = []
    for row in reader:
        value = functools.partial(_scopus_value, row)
        records.append(
            Record(
                source=source,
                source_id=value("EID") or f"#{len(records) + 1}",
                title=value("Title") or "",
                authors=_split(value("Authors")),
                year=parse_year(value("Year")),
                journal=value("Source title"),
                volume=value("Volume"),
                issue=value("Issue"),
                pages=join_pages(value("Page start"), value("Page end")) or value("Art. No."),
                doi=normalise_doi(value("DOI")),
                pmid=normalise_pmid(value("PubMed ID")),
                abstract=value("Abstract"),
                keywords=_split(value("Author Keywords")),
            )
        )
    return records


# ---------------------------------------------------------------- litpilot's own CSV


def parse_litpilot_csv(text: str, source: str) -> list[Record]:
    """A CSV written by export_records, keyed by its source records like our RIS."""
    records: list[Record] = []
    for row in csv.DictReader(io.StringIO(_strip_bom(text))):
        value = functools.partial(_scopus_value, row)
        members = _split(row["source_records"])
        records.append(
            Record(
                source=source,
                source_id=_member_id(members, source) if members else f"#{len(records) + 1}",
                title=value("title") or "",
                authors=_split(value("authors")),
                year=parse_year(value("year")),
                journal=value("journal"),
                volume=value("volume"),
                issue=value("issue"),
                pages=value("pages"),
                doi=normalise_doi(value("doi")),
                pmid=normalise_pmid(value("pmid")),
                abstract=value("abstract"),
                keywords=_split(value("keywords")),
            )
        )
    return records


# ----------------------------------------------------------------------------- dispatch

_LATEX = LatexNodes2Text()
_DASHES = str.maketrans({"\u2013": "-", "\u2014": "-"})


def _bib_text(entry: Entry, key: str) -> str | None:
    """Field value with LaTeX markup ({\\'e}, {LLM}, \\&) turned into plain text."""
    field = entry.fields_dict.get(key)
    return clean(_LATEX.latex_to_text(str(field.value))) if field is not None else None


def _bib_authors(entry: Entry) -> tuple[str, ...]:
    """'Last, First' names, as in the other formats; braces keep corporate names whole."""
    field = entry.fields_dict.get("author")
    if field is None:
        return ()
    return tuple(name for a in field.value if (name := clean(_LATEX.latex_to_text(a))))


def _bib_doi(entry: Entry) -> str | None:
    doi = normalise_doi(_bib_text(entry, "doi"))
    if doi is None and (url := entry.fields_dict.get("url")) is not None:
        doi = normalise_doi(str(url.value))  # dblp gives the DOI only as a doi.org url
    return doi


def _bib_record(entry: Entry, source: str) -> Record:
    pages = _bib_text(entry, "pages")
    return Record(
        source=source,
        source_id=entry.key,
        title=_bib_text(entry, "title") or "",
        authors=_bib_authors(entry),
        year=parse_year(_bib_text(entry, "year")),
        journal=_bib_text(entry, "journal") or _bib_text(entry, "booktitle"),
        volume=_bib_text(entry, "volume"),
        issue=_bib_text(entry, "number"),
        pages=pages.translate(_DASHES) if pages else None,
        doi=_bib_doi(entry),
        pmid=normalise_pmid(_bib_text(entry, "pmid")),
        abstract=_bib_text(entry, "abstract"),
        keywords=_split((_bib_text(entry, "keywords") or "").replace(";", ",") or None, ","),
    )


def parse_bibtex(text: str, source: str) -> list[Record]:
    """Parse BibTeX; any entry that cannot be read stops the import, so no record is lost
    without the user knowing."""
    library = parse_bibtex_string(
        _strip_bom(text),
        append_middleware=[
            NormalizeFieldKeys(),
            SeparateCoAuthors(),
            SplitNameParts(),
            MergeNameParts(style="last"),
        ],
    )
    if library.failed_blocks:
        line = (library.failed_blocks[0].start_line or 0) + 1  # bibtexparser counts from 0
        raise ImportFormatError(
            f"BibTeX entry starting on line {line} could not be read; fix or remove it "
            "and import the file again (no record was imported)"
        )
    return [_bib_record(entry, source) for entry in library.entries]


_PARSERS: dict[str, Callable[[str, str], list[Record]]] = {
    "ris": parse_ris,
    "bibtex": parse_bibtex,
    "nbib": parse_nbib,
    "wos": parse_wos,
    "scopus_csv": parse_scopus_csv,
    "litpilot_csv": parse_litpilot_csv,
}


def detect_format(text: str) -> str:
    """Return 'ris', 'bibtex', 'nbib', 'wos', 'scopus_csv' or 'litpilot_csv' (written by
    export_records) from the start of the export."""
    first_line = next((line for line in _strip_bom(text).splitlines() if line.strip()), "")
    if _RIS_LINE.match(first_line.rstrip()):
        return "ris"
    if first_line.startswith("PMID-"):
        return "nbib"
    if {"PT", "TI"} <= {cell.strip() for cell in first_line.split("\t")}:
        return "wos"
    columns = {cell.strip() for cell in next(csv.reader([first_line]), [])}
    if {"Title", "EID"} <= columns:
        return "scopus_csv"
    if set(CSV_COLUMNS) - {"record_id"} <= columns:  # exports made before record_id too
        return "litpilot_csv"
    lines = (line.strip() for line in _strip_bom(text).splitlines())
    if next((line for line in lines if line and not line.startswith("%")), "").startswith("@"):
        return "bibtex"
    raise ImportFormatError(
        "Unrecognised export format: expected RIS, BibTeX, PubMed MEDLINE, "
        "Web of Science tab-delimited, Scopus CSV or a litpilot CSV export"
    )


def parse_export(text: str, source: str) -> list[Record]:
    """Detect the export format and parse it; `source` names the database it came from."""
    return _PARSERS[detect_format(text)](text, source)
