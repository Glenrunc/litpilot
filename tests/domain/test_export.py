import csv
import io

import pytest

from litpilot.domain.dedup import MergedRecord, deduplicate
from litpilot.domain.export import (
    CSV_COLUMNS,
    MissingText,
    missing_csv,
    screening_id,
    to_csv,
    to_ris,
)
from litpilot.domain.importers import parse_ris
from litpilot.domain.record import Record

FULL = MergedRecord(
    record=Record(
        source="scopus",
        source_id="2-s2.0-1",
        title="A  title\nwith a line break",
        authors=("Zhu, Na", "Zhang, D"),
        year=2020,
        journal="New England Journal of Medicine",
        volume="382",
        issue="8",
        pages="727-733",
        doi="10.1056/nejmoa2001017",
        pmid="31978945",
        abstract="Abstract text.",
        keywords=("COVID-19", "SARS-CoV-2"),
    ),
    members=("pubmed:31978945", "scopus:2-s2.0-1"),
    reasons=("doi",),
)
BARE = MergedRecord(
    record=Record(source="wos", source_id="#1", title="Bare"), members=("wos:#1",), reasons=()
)


def test_screening_id() -> None:
    assert (screening_id(1), screening_id(12345)) == ("SRS00001", "SRS12345")


def test_ris_full_and_bare_records() -> None:
    assert to_ris([FULL, BARE]) == "\n".join(
        [
            "TY  - JOUR",
            "ID  - SRS00001",
            "TI  - A title with a line break",
            "AU  - Zhu, Na",
            "AU  - Zhang, D",
            "PY  - 2020",
            "T2  - New England Journal of Medicine",
            "VL  - 382",
            "IS  - 8",
            "SP  - 727",
            "EP  - 733",
            "DO  - 10.1056/nejmoa2001017",
            "AB  - Abstract text.",
            "KW  - COVID-19",
            "KW  - SARS-CoV-2",
            "DB  - pubmed; scopus",
            "N1  - PMID: 31978945",
            "N1  - Source records: pubmed:31978945; scopus:2-s2.0-1",
            "ER  - ",
            "",
            "TY  - JOUR",
            "ID  - SRS00002",
            "TI  - Bare",
            "DB  - wos",
            "N1  - Source records: wos:#1",
            "ER  - ",
            "",
        ]
    )


def test_ris_single_page_and_open_range() -> None:
    single = MergedRecord(Record("s", "1", "T", pages="e0123"), ("s:1",), ())
    open_end = MergedRecord(Record("s", "2", "T", pages="12-"), ("s:2",), ())
    lines = to_ris([single, open_end]).splitlines()
    assert [line for line in lines if line.startswith(("SP", "EP"))] == [
        "SP  - e0123",
        "SP  - 12",
    ]


def test_ris_round_trips_through_our_own_importer() -> None:
    [record] = parse_ris(to_ris([FULL]), "export")
    assert (
        record.source_id,
        record.title,
        record.authors,
        record.year,
        record.journal,
        record.pages,
        record.doi,
        record.keywords,
    ) == (
        "pubmed:31978945",  # the real key from the note, not the file's SRS number
        "A title with a line break",
        ("Zhu, Na", "Zhang, D"),
        2020,
        "New England Journal of Medicine",
        "727-733",
        "10.1056/nejmoa2001017",
        ("COVID-19", "SARS-CoV-2"),
    )


def test_ris_of_nothing_is_empty() -> None:
    assert to_ris([]) == ""


def test_csv_rows() -> None:
    rows = list(csv.reader(io.StringIO(to_csv([FULL, BARE]))))
    assert rows[0] == [
        "id",
        "record_id",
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
    ]
    assert rows == [
        list(CSV_COLUMNS),
        [
            "SRS00001",
            "pubmed:31978945",  # the id screening and full texts use: the first source key
            "A  title\nwith a line break",
            "Zhu, Na; Zhang, D",
            "2020",
            "New England Journal of Medicine",
            "382",
            "8",
            "727-733",
            "10.1056/nejmoa2001017",
            "31978945",
            "Abstract text.",
            "COVID-19; SARS-CoV-2",
            "pubmed; scopus",
            "pubmed:31978945; scopus:2-s2.0-1",
        ],
        ["SRS00002", "wos:#1", "Bare", "", "", "", "", "", "", "", "", "", "", "wos", "wos:#1"],
    ]


def test_csv_of_nothing_has_header_only() -> None:
    assert to_csv([]) == ",".join(CSV_COLUMNS) + "\n"


def test_export_after_dedup_keeps_order() -> None:
    title = "Supervised exercise training in adults with type 2 diabetes"
    other = "Another long enough title here"
    records = [Record("a", "1", title), Record("b", "2", other), Record("c", "3", title)]
    result = deduplicate(records)
    ids = [line for line in to_ris(result.records).splitlines() if line.startswith("N1")]
    assert ids == ["N1  - Source records: a:1; c:3", "N1  - Source records: b:2"]


def test_csv_with_rounds_ends_with_a_round_column() -> None:
    rows = list(csv.reader(io.StringIO(to_csv([FULL, BARE], rounds=[1, 2]))))
    assert rows[0][-1] == "round"
    assert [row[-1] for row in rows[1:]] == ["1", "2"]
    assert len(rows[0]) == len(CSV_COLUMNS) + 1


def test_csv_rounds_must_match_the_records() -> None:
    with pytest.raises(ValueError, match=r"^Give one round per record$"):
        to_csv([FULL, BARE], rounds=[1])


def test_bases_add_a_last_basis_column() -> None:
    rows = list(csv.reader(io.StringIO(to_csv([FULL, BARE], bases=["full_text", "abstract"]))))
    assert rows[0] == [*CSV_COLUMNS, "basis"]
    assert [row[-1] for row in rows[1:]] == ["full_text", "abstract"]
    both = list(csv.reader(io.StringIO(to_csv([BARE], rounds=[2], bases=["abstract"]))))
    assert both[0][-2:] == ["round", "basis"]
    assert both[1][-2:] == ["2", "abstract"]


def test_bases_must_match_the_records() -> None:
    with pytest.raises(ValueError, match=r"^Give one basis per record$"):
        to_csv([FULL, BARE], bases=["full_text"])


def test_missing_full_texts_csv_lists_what_is_needed_to_request_each_text() -> None:
    missing = [
        MissingText(
            record_id="pubmed:31978945",
            title="A randomized trial, with a comma",
            first_author="Zhu, Na",
            year=2020,
            journal="Lancet Psychiatry",
            doi="10.1016/s2215-0366(17)30291-2",
            pmid="31978945",
            reason="no open-access PDF found;\n Europe PMC: not in Europe PMC",
            has_abstract=True,
            abstract_verdict="include",
        ),
        MissingText(
            record_id="semanticscholar:abc",
            title="No identifiers",
            first_author=None,
            year=None,
            journal=None,
            doi=None,
            pmid=None,
            reason="no DOI or OpenAlex id: cannot look for a full text",
            has_abstract=False,
            abstract_verdict=None,
        ),
    ]
    assert missing_csv(missing) == (
        "record_id,title,first_author,year,journal,doi,doi_url,pmid,reason,has_abstract,"
        "abstract_verdict\n"
        'pubmed:31978945,"A randomized trial, with a comma","Zhu, Na",2020,Lancet Psychiatry,'
        "10.1016/s2215-0366(17)30291-2,https://doi.org/10.1016/s2215-0366(17)30291-2,31978945,"
        "no open-access PDF found; Europe PMC: not in Europe PMC,yes,include\n"
        "semanticscholar:abc,No identifiers,,,,,,,"
        "no DOI or OpenAlex id: cannot look for a full text,no,\n"
    )


def test_missing_full_texts_csv_without_records_has_its_header_only() -> None:
    assert missing_csv([]) == (
        "record_id,title,first_author,year,journal,doi,doi_url,pmid,reason,has_abstract,"
        "abstract_verdict\n"
    )
