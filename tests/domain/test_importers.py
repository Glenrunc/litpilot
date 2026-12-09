from pathlib import Path

import pytest

from litpilot.domain.importers import (
    ImportFormatError,
    detect_format,
    parse_bibtex,
    parse_export,
    parse_nbib,
    parse_ris,
    parse_scopus_csv,
    parse_wos,
)
from litpilot.domain.record import Record

FIXTURES = Path(__file__).parent.parent / "fixtures"


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


ZHU_AUTHORS_FULL = (
    "Zhu, Na",
    "Zhang, Dingyu",
    "Wang, Wenling",
    "Li, Xingwang",
    "Yang, Bo",
    "Song, Jingdong",
    "Zhao, Xiang",
    "Huang, Baoying",
    "Shi, Weifeng",
    "Lu, Roujian",
    "Niu, Peihua",
    "Zhan, Faxian",
    "Ma, Xuejun",
    "Wang, Dayan",
    "Xu, Wenbo",
    "Wu, Guizhen",
)

# ---------------------------------------------------------------- real-data fixtures


def test_pubmed_real_export() -> None:
    records = parse_nbib(_fixture("pubmed_2records.nbib"))
    first, second = records
    assert [r.key for r in records] == ["pubmed:31978945", "pubmed:32109013"]
    assert first.title == "A Novel Coronavirus from Patients with Pneumonia in China, 2019."
    assert first.authors[:16] == ZHU_AUTHORS_FULL
    assert first.authors[-2:] == ("Gao, George F", "Tan, Wenjie")
    assert len(first.authors) == 18
    assert (first.year, first.journal, first.volume, first.issue, first.pages) == (
        2020,
        "The New England journal of medicine",
        "382",
        "8",
        "727-733",
    )
    assert (first.doi, first.pmid) == ("10.1056/nejmoa2001017", "31978945")
    assert first.abstract is not None
    assert first.abstract.startswith(
        "In December 2019, a cluster of patients with pneumonia of unknown cause was linked "
        "to a seafood wholesale market in Wuhan, China."
    )
    assert (second.issue, second.pages, second.doi) == ("18", "1708-1720", "10.1056/nejmoa2002032")
    assert second.authors[0] == "Guan, Wei-Jie"


def test_crossref_real_ris() -> None:
    [record] = parse_ris(_fixture("crossref_1record.ris"), "crossref")
    assert record == Record(
        source="crossref",
        source_id="#1",
        title="A Novel Coronavirus from Patients with Pneumonia in China, 2019",
        authors=(*ZHU_AUTHORS_FULL, "Gao, George F.", "Tan, Wenjie"),
        year=2020,
        journal="New England Journal of Medicine",
        volume="382",
        issue="8",
        pages="727-733",
        doi="10.1056/nejmoa2001017",
    )


# ----------------------------------------------------------- hand-written fixtures


def test_embase_ris_uses_secondary_tags() -> None:
    first, second = parse_ris(_fixture("embase_2records.ris"), "embase")
    assert first == Record(
        source="embase",
        source_id="2004270166",
        title="A novel coronavirus from patients with pneumonia in China, 2019",
        authors=("Zhu N.", "Zhang D.", "Wang W."),
        year=2020,
        journal="New England Journal of Medicine",
        volume="382",
        issue="8",
        pages="727-733",
        doi="10.1056/nejmoa2001017",
        abstract="In December 2019, a cluster of patients with pneumonia of unknown cause was "
        "linked to a seafood wholesale market in Wuhan, China.",
        keywords=("betacoronavirus", "pneumonia"),
    )
    assert (second.key, second.authors, second.doi, second.issue) == (
        "embase:2005123456",
        ("Müller K.",),
        None,
        None,
    )


def test_scopus_csv() -> None:
    first, second, third = parse_scopus_csv(_fixture("scopus_3records.csv"))
    assert first == Record(
        source="scopus",
        source_id="2-s2.0-85079000001",
        title="A Novel Coronavirus from Patients with Pneumonia in China, 2019",
        authors=("Zhu N.", "Zhang D.", "Wang W."),
        year=2020,
        journal="New England Journal of Medicine",
        volume="382",
        issue="8",
        pages="727-733",
        doi="10.1056/nejmoa2001017",
        pmid="31978945",
        abstract="In December 2019, a cluster of patients with pneumonia of unknown cause was "
        "linked to a seafood wholesale market in Wuhan, China.",
        keywords=("COVID-19", "SARS-CoV-2"),
    )
    assert (second.abstract, second.doi, second.pmid, second.keywords) == (None, None, None, ())
    assert third.title == (
        'High-intensity interval training and glycaemic control: the "HIIT-D" cohort'
    )
    assert (third.authors, third.pages) == ((), "e0265432")


def test_wos_tab_delimited() -> None:
    first, second = parse_wos(_fixture("wos_2records.txt"))
    assert first == Record(
        source="wos",
        source_id="WOS:000500000000001",
        title="A Novel Coronavirus from Patients with Pneumonia in China, 2019",
        authors=("Zhu, Na", "Zhang, Dingyu"),
        year=2020,
        journal="NEW ENGLAND JOURNAL OF MEDICINE",
        volume="382",
        issue="8",
        pages="727-733",
        doi="10.1056/nejmoa2001017",
        pmid="31978945",
        abstract="In December 2019, a cluster of patients with pneumonia of unknown cause.",
        keywords=("COVID-19", "SARS-CoV-2"),
    )
    assert (second.pages, second.doi, second.pmid, second.keywords) == ("e0265432", None, None, ())


# ------------------------------------------------------------------- RIS edge cases


def test_ris_handles_bom_crlf_preamble_and_missing_final_er() -> None:
    text = (
        "﻿Exported by tool\r\n"
        "AU  - Stray, Outside\r\n"
        "TY  - JOUR\r\nTI  - First\r\nAN  - A1\r\nER  -\r\n"
        "TY  - JOUR\r\nTI  - Second\r\n"
    )
    records = parse_ris(text, "x")
    assert [(r.key, r.title, r.authors) for r in records] == [
        ("x:A1", "First", ()),
        ("x:#2", "Second", ()),
    ]


def test_ris_appends_continuation_lines() -> None:
    text = "TY  - JOUR\nTI  - A long\n   wrapped title\nAB  - One\ntwo\nER  - \n"
    [record] = parse_ris(text, "x")
    assert (record.title, record.abstract) == ("A long wrapped title", "One two")


def test_ris_ignores_untagged_lines_before_any_field() -> None:
    [record] = parse_ris("TY  - JOUR\nstray text\nTI  - T\nER  - \n", "x")
    assert record.title == "T"


def test_ris_falls_back_to_doi_in_url_and_id_tag() -> None:
    text = (
        "TY  - JOUR\nID  - 77\nUR  - https://example.org/paper\n"
        "UR  - https://doi.org/10.1/ABC\nER  - \n"
    )
    [record] = parse_ris(text, "x")
    assert (record.key, record.doi, record.title) == ("x:77", "10.1/abc", "")


def test_ris_without_records_gives_empty_list() -> None:
    assert parse_ris("", "x") == []


def test_ris_uses_y1_when_py_missing_and_da_last() -> None:
    first, second = parse_ris(
        "TY  - JOUR\nY1  - 2001///\nDA  - 1999\nER  - \nTY  - JOUR\nDA  - 1998/01/01\nER  - \n",
        "x",
    )
    assert (first.year, second.year) == (2001, 1998)


# ------------------------------------------------------------------ nbib edge cases


def test_nbib_falls_back_to_au_and_aid_doi() -> None:
    text = (
        "PMID- 1\nTI  - T\nAU  - Smith J\nAU  - Doe A\n"
        "LID - S0140 [pii]\nAID - S0140 [pii]\nAID - 10.1/X [doi]\nTA  - Lancet\n"
    )
    [record] = parse_nbib(text)
    assert (record.authors, record.doi, record.journal) == (
        ("Smith J", "Doe A"),
        "10.1/x",
        "Lancet",
    )


def test_nbib_without_doi_or_pmid() -> None:
    [record] = parse_nbib("TI  - Only a title\nOT  - kw1\nOT  - kw2\n", source="medline")
    assert (record.key, record.doi, record.pmid, record.keywords) == (
        "medline:#1",
        None,
        None,
        ("kw1", "kw2"),
    )


def test_nbib_without_records_gives_empty_list() -> None:
    assert parse_nbib("\n\n") == []


def test_nbib_ignores_continuation_before_any_tag() -> None:
    [record] = parse_nbib("      orphan continuation\nPMID- 5\nTI  - T\n")
    assert (record.key, record.title) == ("pubmed:5", "T")


# ------------------------------------------------------------------- WoS edge cases


def test_wos_skips_blank_rows_and_falls_back() -> None:
    text = "PT\tAU\tAF\tTI\tBP\tEP\tUT\nJ\tDoe, A\t\tTitle one\t5\t9\t\n\t\t\t\t\t\t\n"
    [record] = parse_wos(text)
    assert (record.key, record.authors, record.pages) == ("wos:#1", ("Doe, A",), "5-9")


def test_wos_without_title_column_is_rejected() -> None:
    with pytest.raises(ImportFormatError) as exc_info:
        parse_wos("PT\tAU\nJ\tDoe\n")
    assert str(exc_info.value) == "Web of Science export has no TI (title) column"


def test_wos_empty_text_is_rejected() -> None:
    with pytest.raises(ImportFormatError, match="no TI"):
        parse_wos("")


# ---------------------------------------------------------------- Scopus edge cases


def test_scopus_missing_columns_and_eid() -> None:
    [record] = parse_scopus_csv("Title,Year\nA title,2019\n")
    assert record == Record(source="scopus", source_id="#1", title="A title", year=2019)


@pytest.mark.parametrize("text", ["", "Authors,Year\nX,2019\n"])
def test_scopus_without_title_column_is_rejected(text: str) -> None:
    with pytest.raises(ImportFormatError) as exc_info:
        parse_scopus_csv(text)
    assert str(exc_info.value) == "Scopus CSV export has no 'Title' column"


# ------------------------------------------------------------------- format detection


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("pubmed_2records.nbib", "nbib"),
        ("crossref_1record.ris", "ris"),
        ("embase_2records.ris", "ris"),
        ("scopus_3records.csv", "scopus_csv"),
        ("wos_2records.txt", "wos"),
        ("crossref_acm_1record.bib", "bibtex"),
        ("datacite_arxiv_1record.bib", "bibtex"),
        ("acm_dblp_3records.bib", "bibtex"),
    ],
)
def test_detect_format_on_fixtures(name: str, expected: str) -> None:
    assert detect_format(_fixture(name)) == expected


def test_detect_format_skips_bom_and_blank_lines() -> None:
    assert detect_format("﻿\n\n  \nTY  - JOUR\n") == "ris"


@pytest.mark.parametrize(
    "text", ["", "hello world", "Title,Year\nx,1\n", "PT\tAU\n", "PT TI\n", "  TY  - JOUR\n"]
)
def test_detect_format_rejects_unknown(text: str) -> None:
    with pytest.raises(ImportFormatError) as exc_info:
        detect_format(text)
    assert str(exc_info.value) == (
        "Unrecognised export format: expected RIS, BibTeX, PubMed MEDLINE, "
        "Web of Science tab-delimited, Scopus CSV or a litpilot CSV export"
    )


def test_parse_export_dispatches_with_source() -> None:
    records = parse_export(_fixture("wos_2records.txt"), "wos-core")
    assert [r.key for r in records] == [
        "wos-core:WOS:000500000000001",
        "wos-core:WOS:000500000000002",
    ]


# ------------------------------------------------------------- mutation-testing gaps


def test_ris_py_takes_priority_over_y1() -> None:
    [record] = parse_ris("TY  - JOUR\nY1  - 1999\nPY  - 2001\nER  - \n", "x")
    assert record.year == 2001


@pytest.mark.parametrize(("tag", "journal"), [("JO", "J Abbrev"), ("JA", "J. Abbr.")])
def test_ris_journal_fallbacks(tag: str, journal: str) -> None:
    [record] = parse_ris(f"TY  - JOUR\n{tag}  - {journal}\nER  - \n", "x")
    assert record.journal == journal


def test_ris_jo_before_ja() -> None:
    [record] = parse_ris("TY  - JOUR\nJA  - Second\nJO  - First\nER  - \n", "x")
    assert record.journal == "First"


def test_ris_indented_tag_is_a_continuation() -> None:
    [record] = parse_ris("TY  - JOUR\nTI  - Title\n  AU  - Not an author\nER  - \n", "x")
    assert (record.title, record.authors) == ("Title AU - Not an author", ())


def test_ris_empty_field_without_space_is_ignored() -> None:
    [record] = parse_ris("TY  - JOUR\nTI  - T\nKW  -\nER  - \n", "x")
    assert record.keywords == ()


def test_nbib_doi_from_lid_only() -> None:
    [record] = parse_nbib("PMID- 1\nLID - 10.1/LID [doi]\n")
    assert record.doi == "10.1/lid"


def test_nbib_indented_tag_is_ignored() -> None:
    [record] = parse_nbib("PMID- 1\n  TI  - Indented\n")
    assert record.title == ""


def test_nbib_position_counts_records_without_pmid() -> None:
    records = parse_nbib("TI  - A\nPMID- 5\nTI  - B\n")
    assert [(r.key, r.title) for r in records] == [("pubmed:#1", "A"), ("pubmed:5", "B")]


def test_missing_titles_become_empty_strings() -> None:
    assert parse_wos("PT\tTI\tUT\nJ\t\tWOS:1\n")[0].title == ""
    assert parse_scopus_csv("Title,EID\n,2-s2.0-1\n")[0].title == ""


def test_wos_keeps_quotes_literally() -> None:
    [record] = parse_wos('PT\tTI\nJ\t"HIIT-D" cohort: a "pilot" study\n')
    assert record.title == '"HIIT-D" cohort: a "pilot" study'


def test_wos_blank_row_in_the_middle_is_skipped() -> None:
    records = parse_wos("PT\tTI\nJ\tFirst\n\t\nJ\tSecond\n")
    assert [r.title for r in records] == ["First", "Second"]


def test_wos_rows_shorter_than_header() -> None:
    [record] = parse_wos("PT\tTI\tSO\tPY\nJ\tShort row\n")
    assert (record.title, record.journal, record.year) == ("Short row", None, None)


@pytest.mark.parametrize(("text", "expected"), [("PT\tTI\n", "wos"), ("Title,EID\n", "scopus_csv")])
def test_detect_format_minimal_headers(text: str, expected: str) -> None:
    assert detect_format(text) == expected


# ------------------------------------------------------------------------ BibTeX


def test_bibtex_real_crossref_record_of_an_acm_paper() -> None:
    [record] = parse_bibtex(_fixture("crossref_acm_1record.bib"), "acm")
    assert record == Record(
        source="acm",
        source_id="Bender_2021",
        title="On the Dangers of Stochastic Parrots: Can Language Models Be Too Big? 🦜",
        authors=(
            "Bender, Emily M.",
            "Gebru, Timnit",
            "McMillan-Major, Angelina",
            "Shmitchell, Shmargaret",
        ),
        year=2021,
        journal="Proceedings of the 2021 ACM Conference on Fairness, Accountability, and "
        "Transparency",
        pages="610-623",
        doi="10.1145/3442188.3445922",
    )


def test_bibtex_real_datacite_record_of_an_arxiv_preprint() -> None:
    [record] = parse_bibtex(_fixture("datacite_arxiv_1record.bib"), "arxiv-export")
    assert record.source_id == "https://doi.org/10.48550/arxiv.2307.06464"
    assert record.title == (
        "Assessing the Ability of ChatGPT to Screen Articles for Systematic Reviews"
    )
    assert record.authors == ("Syriani, Eugene", "David, Istvan", "Kumar, Gauransh")
    assert (record.year, record.journal, record.doi) == (
        2023,
        None,
        "10.48550/arxiv.2307.06464",
    )
    assert record.keywords[:2] == (
        "Software Engineering (cs.SE)",
        "Computation and Language (cs.CL)",
    )


def test_bibtex_acm_and_dblp_styles_decode_latex_and_names() -> None:
    acm, dblp, minimal = parse_bibtex(_fixture("acm_dblp_3records.bib"), "acm")
    assert acm == Record(
        source="acm",
        source_id="10.1145/0000001.0000002",
        title="Redacting Personal Data from Prompts to LLM Coding Assistants",
        authors=("Müller, Anna", "van der Berg, Pieter", "World Health Organization"),
        year=2024,
        journal="Proceedings of the 33rd ACM SIGSOFT International Symposium on Software "
        "Testing and Analysis",
        pages="1203-1214",
        doi="10.1145/0000001.0000002",
        abstract="Developers paste client data into prompts. We evaluate redaction & "
        "pseudonymisation on 50% of a corpus.",
        keywords=("privacy", "large language models", "data anonymisation"),
    )
    assert dblp == Record(
        source="acm",
        source_id="DBLP:journals/corr/abs-2401-00001",
        title="Pseudonymisation Pipelines for LLM Agents",
        authors=("García, José", "Wei, Li"),
        year=2024,
        journal="CoRR",
        volume="abs/2401.00001",
        doi="10.48550/arxiv.2401.00001",  # no doi field: taken from the doi.org url
    )
    assert minimal == Record(
        source="acm",
        source_id="minimal",
        title="A record with nothing else",
        issue="7",
        pmid="12345678",
    )


def test_bibtex_url_that_is_not_a_doi_is_ignored() -> None:
    text = "@misc{k, title={T}, url={https://example.org/~paper}}"
    [record] = parse_bibtex(text, "x")
    assert (record.doi, record.title) == (None, "T")


def test_bibtex_entry_that_cannot_be_read_stops_the_import() -> None:
    text = "@article{ok, title={Fine}}\n\n@article{broken, title = {never closed\n"
    with pytest.raises(ImportFormatError) as exc_info:
        parse_bibtex(text, "x")
    assert str(exc_info.value) == (
        "BibTeX entry starting on line 3 could not be read; fix or remove it and import "
        "the file again (no record was imported)"
    )


def test_bibtex_without_entries_gives_empty_list() -> None:
    assert parse_bibtex("% only a comment\n@comment{nothing}\n", "x") == []


def test_detect_format_finds_bibtex_after_comment_lines() -> None:
    assert detect_format("\n% Encoding: UTF-8\n\n@article{k, title={T}}\n") == "bibtex"


def test_parse_export_dispatches_bibtex_with_source() -> None:
    records = parse_export(_fixture("acm_dblp_3records.bib"), "dblp")
    assert [r.key for r in records] == [
        "dblp:10.1145/0000001.0000002",
        "dblp:DBLP:journals/corr/abs-2401-00001",
        "dblp:minimal",
    ]


def test_bibtex_entry_without_title_gets_an_empty_title() -> None:
    [record] = parse_bibtex("@misc{k, year={2020}}", "x")
    assert (record.title, record.year) == ("", 2020)


def test_bibtex_unreadable_first_entry_is_reported_on_line_1() -> None:
    with pytest.raises(ImportFormatError, match="starting on line 1 could not"):
        parse_bibtex("@article{broken, title = {never closed\n", "x")


# ------------------------------------------------------- re-importing our own exports


def _our_export(*records: tuple[str, str, str]) -> str:
    """RIS as export_records writes it: ID numbered per file, real keys in a note."""
    return "".join(
        f"TY  - JOUR\nID  - {sid}\nTI  - {title}\nN1  - Source records: {members}\nER  - \n\n"
        for sid, title, members in records
    )


def test_our_exports_keep_the_real_source_id() -> None:
    text = _our_export(
        ("SRS00001", "A first title long enough", "arxiv:2203.15851; openalex:W1"),
        ("SRS00002", "A second title long enough", "openalex:W2; arxiv:2401.00001"),
        ("SRS00003", "A third title long enough", "openalex:W3"),
    )
    records = parse_ris(text, "arxiv")
    assert [r.key for r in records] == [
        "arxiv:2203.15851",
        "arxiv:2401.00001",  # the member from the same database wins
        "arxiv:openalex:W3",  # none from it: the whole first key, still unique
    ]


def test_ris_without_source_note_keeps_its_own_id() -> None:
    assert parse_ris("TY  - JOUR\nID  - ABC1\nTI  - T\nN1  - just a note\nER  - \n", "x")[
        0
    ].key == ("x:ABC1")


OUR_CSV = (
    "id,title,authors,year,journal,volume,issue,pages,doi,pmid,abstract,keywords,sources,"
    "source_records\n"
    'SRS00001,A first title long enough,"Ng, A; Li, B",2024,J Priv,3,2,10-19,10.1/a,123,'
    "We redact.,privacy; LLM,openalex; arxiv,openalex:W1; arxiv:2401.00001\n"
    "SRS00002,A second title long enough,,,,,,,,,,,openalex,openalex:W2\n"
)


def test_our_csv_export_is_recognised_and_read_back() -> None:
    assert detect_format(OUR_CSV) == "litpilot_csv"
    assert parse_export(OUR_CSV, "included") == [
        Record(
            source="included",
            source_id="openalex:W1",
            title="A first title long enough",
            authors=("Ng, A", "Li, B"),
            year=2024,
            journal="J Priv",
            volume="3",
            issue="2",
            pages="10-19",
            doi="10.1/a",
            pmid="123",
            abstract="We redact.",
            keywords=("privacy", "LLM"),
        ),
        Record(source="included", source_id="openalex:W2", title="A second title long enough"),
    ]


def test_our_csv_export_keeps_the_member_from_the_same_database() -> None:
    [first, _] = parse_export(OUR_CSV, "arxiv")
    assert first.key == "arxiv:2401.00001"


def test_csv_with_only_some_of_our_columns_is_not_ours() -> None:
    with pytest.raises(ImportFormatError, match="Unrecognised export format"):
        detect_format("id,title,doi\nSRS00001,T,10.1/a\n")


def test_our_csv_export_with_a_record_id_column_is_read_too() -> None:
    lines = OUR_CSV.splitlines()
    with_ids = [lines[0].replace("id,title", "id,record_id,title", 1)]
    with_ids += [line.replace(",", ",x:1,", 1) for line in lines[1:]]
    records = parse_export("\n".join(with_ids) + "\n", "included")
    assert [r.key for r in records] == ["included:openalex:W1", "included:openalex:W2"]
    assert records[0].title == "A first title long enough"


def test_our_csv_row_without_source_records_or_title_is_numbered() -> None:
    header = OUR_CSV.splitlines()[0]
    text = f"{header}\nSRS00001,T,,,,,,,,,,,,\nSRS00002,,,,,,,,,,,,,\n"
    records = parse_export(text, "x")
    assert [(r.key, r.title) for r in records] == [("x:#1", "T"), ("x:#2", "")]
