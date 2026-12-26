import dataclasses
from pathlib import Path
from typing import Any

import pytest

from litpilot.domain.dedup import (
    DedupResult,
    MergedRecord,
    attach_notices,
    deduplicate,
    link_versions,
)
from litpilot.domain.importers import parse_export
from litpilot.domain.record import Record

FIXTURES = Path(__file__).parent.parent / "fixtures"
TITLE = "Supervised exercise training in adults with type 2 diabetes"  # 59 characters


def _rec(source_id: str, title: str = TITLE, source: str = "db", **fields: object) -> Record:
    return dataclasses.replace(Record(source=source, source_id=source_id, title=title), **fields)


def _groups(records: list[Record]) -> list[tuple[str, ...]]:
    return [m.members for m in deduplicate(records).records]


def _attached(records: list[Record]) -> DedupResult:
    return attach_notices(deduplicate(records))


def _attached_groups(records: list[Record]) -> list[tuple[str, ...]]:
    return [m.members for m in _attached(records).records]


# ------------------------------------------------------------------ all fixtures


def test_fixtures_end_to_end() -> None:
    sources = [
        ("pubmed_2records.nbib", "pubmed"),
        ("crossref_1record.ris", "crossref"),
        ("embase_2records.ris", "embase"),
        ("scopus_3records.csv", "scopus"),
        ("wos_2records.txt", "wos"),
    ]
    records = [
        r
        for name, source in sources
        for r in parse_export((FIXTURES / name).read_text(encoding="utf-8"), source)
    ]
    result = deduplicate(records)
    assert [(m.members, m.reasons) for m in result.records] == [
        (
            (
                "pubmed:31978945",
                "crossref:#1",
                "embase:2004270166",
                "scopus:2-s2.0-85079000001",
                "wos:WOS:000500000000001",
            ),
            ("doi",),
        ),
        (("pubmed:32109013",), ()),
        (("embase:2005123456", "scopus:2-s2.0-85100000002"), ("title",)),
        (("scopus:2-s2.0-85120000003", "wos:WOS:000500000000002"), ("title",)),
    ]
    assert result.identified == {"pubmed": 2, "crossref": 1, "embase": 2, "scopus": 3, "wos": 2}
    assert result.duplicates_removed == 6
    assert len(result.merges) == 3
    hiit = result.records[3].record
    assert (hiit.key, hiit.authors, hiit.doi) == (
        "scopus:2-s2.0-85120000003",
        ("Smith, Jane",),
        "10.1371/journal.pone.0265432",
    )


def test_empty_input() -> None:
    result = deduplicate([])
    assert (result.records, result.identified, result.duplicates_removed) == ((), {}, 0)


# ------------------------------------------------------------------- identifiers


def test_same_doi_merges_even_with_different_titles() -> None:
    records = [_rec("1", doi="10.1/a"), _rec("2", title="Something else", doi="10.1/a")]
    assert _groups(records) == [("db:1", "db:2")]


def test_same_pmid_merges() -> None:
    result = deduplicate([_rec("1", title="x", pmid="9"), _rec("2", title="y", pmid="9")])
    assert [(m.members, m.reasons) for m in result.records] == [(("db:1", "db:2"), ("pmid",))]


def test_different_dois_are_never_merged() -> None:
    records = [_rec("1", doi="10.1/a"), _rec("2", doi="10.1/b")]
    assert _groups(records) == [("db:1",), ("db:2",)]


def test_different_pmids_are_never_merged() -> None:
    records = [_rec("1", pmid="1"), _rec("2", pmid="2")]
    assert _groups(records) == [("db:1",), ("db:2",)]


def test_conflict_is_checked_on_whole_groups() -> None:
    # B matches both by title, but A and C have different DOIs: B joins A only.
    records = [_rec("A", doi="10.1/a"), _rec("B"), _rec("C", doi="10.1/c")]
    assert _groups(records) == [("db:A", "db:B"), ("db:C",)]


def test_same_doi_but_different_pmids_is_refused() -> None:
    records = [
        _rec("1", title="x", doi="10.1/a", pmid="1"),
        _rec("2", title="y", doi="10.1/a", pmid="2"),
    ]
    assert _groups(records) == [("db:1",), ("db:2",)]


def test_reasons_accumulate_across_passes() -> None:
    records = [
        _rec("1", doi="10.1/a"),
        _rec("2", doi="10.1/a"),
        _rec("3", pmid="7"),
        _rec("4", title="z", pmid="7"),
    ]
    result = deduplicate(records)
    assert [(m.members, m.reasons) for m in result.records] == [
        (("db:1", "db:2", "db:3", "db:4"), ("doi", "pmid", "title"))
    ]


# ------------------------------------------------------------------- title rules


def test_title_match_ignores_case_and_punctuation() -> None:
    records = [_rec("1", title=TITLE + "."), _rec("2", title=TITLE.upper().replace(" ", "-"))]
    assert _groups(records) == [("db:1", "db:2")]


def test_title_with_one_word_changed_is_not_merged() -> None:
    records = [_rec("1"), _rec("2", title=TITLE.replace("adults", "children"))]
    assert _groups(records) == [("db:1",), ("db:2",)]


def test_title_with_one_typo_is_merged() -> None:
    records = [_rec("1"), _rec("2", title=TITLE.replace("training", "trainng"))]
    assert _groups(records) == [("db:1", "db:2")]


@pytest.mark.parametrize(
    ("title", "merged"),
    [("a" * 30, True), ("a" * 29, False), ("Editorial", False)],
)
def test_short_titles_are_not_fuzzy_merged(title: str, merged: bool) -> None:
    groups = _groups([_rec("1", title=title), _rec("2", title=title)])
    assert (len(groups) == 1) is merged


@pytest.mark.parametrize(
    ("year_a", "year_b", "merged"),
    [
        (2020, 2020, True),
        (2020, 2021, True),
        (2021, 2020, True),
        (2020, 2022, False),
        (None, 2020, True),
        (2020, None, True),
        (None, None, True),
    ],
)
def test_year_tolerance(year_a: int | None, year_b: int | None, merged: bool) -> None:
    groups = _groups([_rec("1", year=year_a), _rec("2", year=year_b)])
    assert (len(groups) == 1) is merged


@pytest.mark.parametrize(
    ("fields_a", "fields_b", "merged"),
    [
        ({"volume": "64"}, {"volume": "64"}, True),
        ({"volume": "64"}, {"volume": "65"}, False),
        ({"volume": "64"}, {}, True),
        ({"pages": "1001-1010"}, {"pages": "1001"}, True),
        ({"pages": "1001-1010"}, {"pages": "1002-1010"}, False),
        ({"pages": "e0012"}, {"pages": "12"}, True),
        ({"authors": ("Smith, J",)}, {"authors": ("Smith J.",)}, True),
        ({"authors": ("Müller K.",)}, {"authors": ("Mueller K.",)}, True),
        ({"authors": ("Smith, J",)}, {"authors": ("Jones, J",)}, False),
        ({"authors": ("Smith, J",)}, {}, True),
    ],
)
def test_title_match_guards(
    fields_a: dict[str, object], fields_b: dict[str, object], merged: bool
) -> None:
    groups = _groups(
        [dataclasses.replace(_rec("1"), **fields_a), dataclasses.replace(_rec("2"), **fields_b)]
    )
    assert (len(groups) == 1) is merged


@pytest.mark.parametrize(
    ("prefix", "attached"),
    [
        *[(p, True) for p in ("Erratum", "Correction", "Corrigendum", "Retraction")],
        *[(p, True) for p in ("Retracted", "Author Correction", "Expression of concern")],
        ("Comment", False),
        ("Reply", False),
    ],
)
def test_notice_is_not_merged_with_article(prefix: str, attached: bool) -> None:
    # Never merged into the article; a correction notice is attached to it (NOTICE_RULE),
    # a comment or reply stays a record of its own.
    result = _attached([_rec("1"), _rec("2", title=f"{prefix}: {TITLE}")])
    left = [(m.members, m.notices) for m in result.records]
    if attached:
        assert left == [(("db:1",), (("db:2",),))]
    else:
        assert left == [(("db:1",), ()), (("db:2",), ())]


def test_two_notices_with_same_title_are_merged() -> None:
    notice = f"Erratum: {TITLE}"
    assert _groups([_rec("1", title=notice), _rec("2", title=notice)]) == [("db:1", "db:2")]


# ---------------------------------------------------------------------- merging


def test_merge_keeps_most_complete_record_and_fills_gaps() -> None:
    sparse = _rec("1", source="a", year=2020, abstract="Abstract text")
    rich = _rec("2", source="b", authors=("Doe, J",), doi="10.1/x", volume="64", pages="1-9")
    [merged] = deduplicate([sparse, rich]).records
    assert merged.record == Record(
        source="b",
        source_id="2",
        title=TITLE,
        authors=("Doe, J",),
        year=2020,
        volume="64",
        pages="1-9",
        doi="10.1/x",
        abstract="Abstract text",
    )
    assert merged.sources == ("a", "b")


def test_merge_tie_keeps_first_record_and_first_filler() -> None:
    records = [
        _rec("1", source="a", journal="J One"),
        _rec("2", source="b", issue="3"),
        _rec("3", source="c", issue="4", keywords=("k",)),
    ]
    [merged] = deduplicate(records).records
    assert (merged.record.key, merged.record.journal, merged.record.issue) == ("c:3", "J One", "4")
    first_tie = deduplicate([_rec("1", source="a", issue="1"), _rec("2", source="b", issue="2")])
    assert first_tie.records[0].record.key == "a:1"


def test_merge_fills_empty_title() -> None:
    records = [
        _rec("1", title="", doi="10.1/a", authors=("Doe, J",), year=2020, volume="1"),
        _rec("2", doi="10.1/a"),
    ]
    [merged] = deduplicate(records).records
    assert (merged.record.key, merged.record.title) == ("db:1", TITLE)


def test_sources_are_unique_and_ordered() -> None:
    records = [_rec("1", source="b"), _rec("2", source="a"), _rec("3", source="b")]
    [merged] = deduplicate(records).records
    assert merged.sources == ("b", "a")


def test_records_keep_first_appearance_order() -> None:
    records = [
        _rec("1", title="Unique title number one for ordering"),
        _rec("2"),
        _rec("3", title="Unique title number two for ordering"),
        _rec("4"),
    ]
    assert _groups(records) == [("db:1",), ("db:2", "db:4"), ("db:3",)]


# ------------------------------------------------------- group-wide checks (mutation gaps)


def test_record_with_missing_pages_cannot_bridge_two_articles() -> None:
    records = [_rec("A", pages="10-20"), _rec("B"), _rec("C", pages="30-40")]
    assert _groups(records) == [("db:A", "db:B"), ("db:C",)]


def test_record_with_missing_pmid_cannot_bridge_two_pmids() -> None:
    records = [_rec("A", pmid="1"), _rec("B"), _rec("C", pmid="2")]
    assert _groups(records) == [("db:A", "db:B"), ("db:C",)]


def test_surname_threshold_boundary_is_inclusive() -> None:
    # fuzz.ratio("li", "liu") is exactly 80.
    records = [_rec("1", authors=("Li, X",)), _rec("2", authors=("Liu, X",))]
    assert _groups(records) == [("db:1", "db:2")]


def test_word_order_matters_for_titles() -> None:
    shuffled = "type 2 diabetes adults with supervised exercise training in"
    assert _groups([_rec("1"), _rec("2", title=shuffled)]) == [("db:1",), ("db:2",)]


def test_match_is_found_beyond_the_five_best_scores() -> None:
    # Five copies by another author outrank B for A (and A for B); A and B must still merge.
    copies = [_rec(f"C{i}", authors=("Jones, P",)) for i in range(5)]
    a = _rec("A", authors=("Smith, J",))
    b = _rec("B", title=TITLE.replace("training", "trainng"), authors=("Smith, J",))
    assert _groups([*copies, a, b]) == [tuple(f"db:C{i}" for i in range(5)), ("db:A", "db:B")]


def test_merge_of_untitled_records_keeps_empty_title() -> None:
    records = [_rec("1", title="", doi="10.1/a"), _rec("2", title="", doi="10.1/a")]
    [merged] = deduplicate(records).records
    assert merged.record.title == ""


# ------------------------------------------------- arXiv preprints and published versions

PREPRINT: dict[str, Any] = {
    "doi": "10.48550/arxiv.2307.06464",
    "journal": "arXiv",
    "year": 2023,
    "authors": ("Syriani, Eugene",),
    "abstract": "Preprint abstract.",
    "keywords": ("cs.SE",),
}
PUBLISHED: dict[str, Any] = {
    "doi": "10.1016/j.example.2024.101",
    "journal": "Journal of Systems and Software",
    "year": 2024,
    "volume": "210",
    "pages": "101-115",
    "authors": ("Syriani, E",),
}


def test_arxiv_preprint_merges_with_its_published_version() -> None:
    result = deduplicate([_rec("a1", source="arxiv", **PREPRINT), _rec("p1", **PUBLISHED)])
    [merged] = result.records
    assert (merged.members, merged.reasons) == (("arxiv:a1", "db:p1"), ("title",))
    # The published version wins even though the preprint record is more complete.
    assert (merged.record.doi, merged.record.journal, merged.record.volume) == (
        "10.1016/j.example.2024.101",
        "Journal of Systems and Software",
        "210",
    )
    assert merged.record.abstract == "Preprint abstract."  # still filled from the preprint


def test_dblp_corr_volume_does_not_block_the_merge() -> None:
    corr = {**PREPRINT, "journal": "CoRR", "volume": "abs/2307.06464", "pages": "1-20"}
    assert _groups([_rec("c1", **corr), _rec("p1", **PUBLISHED)]) == [("db:c1", "db:p1")]


def test_two_different_arxiv_preprints_are_never_merged() -> None:
    other = {**PREPRINT, "doi": "10.48550/arxiv.2401.00001"}
    assert _groups([_rec("a1", **PREPRINT), _rec("a2", **other)]) == [("db:a1",), ("db:a2",)]


def test_preprint_cannot_bridge_two_different_published_dois() -> None:
    journal = {**PUBLISHED, "doi": "10.1145/0000001.0000002"}
    records = [_rec("p1", **PUBLISHED), _rec("a1", **PREPRINT), _rec("p2", **journal)]
    assert _groups(records) == [("db:p1", "db:a1"), ("db:p2",)]


def test_preprint_published_two_years_later_is_left_for_screening() -> None:
    later: dict[str, Any] = {**PUBLISHED, "year": 2025}
    assert _groups([_rec("a1", **PREPRINT), _rec("p1", **later)]) == [("db:a1",), ("db:p1",)]


def test_preprint_still_needs_a_matching_first_author() -> None:
    other_author: dict[str, Any] = {**PUBLISHED, "authors": ("Kowalczyk, Zofia",)}
    assert _groups([_rec("a1", **PREPRINT), _rec("p1", **other_author)]) == [
        ("db:a1",),
        ("db:p1",),
    ]


def test_zenodo_deposit_is_not_a_published_version_of_an_arxiv_preprint() -> None:
    # Real case (December 2026): Semantic Scholar returned the AIRA preprint's title with
    # a Zenodo DOI and the abstract of another work. Merged as "published version", that
    # record overwrote the correct arXiv DOI and abstract.
    zenodo: dict[str, Any] = {
        **PREPRINT,
        "doi": "10.5281/zenodo.20249103",
        "journal": None,
        "abstract": "Public-sector modernization initiatives frequently fail.",
    }
    groups = _groups([_rec("oa", source="openalex", **PREPRINT), _rec("s2", **zenodo)])
    assert groups == [("openalex:oa",), ("db:s2",)]


def test_zenodo_deposit_still_merges_with_a_journal_version() -> None:
    zenodo = {**PREPRINT, "doi": "10.5281/zenodo.123", "journal": "Zenodo"}
    [merged] = deduplicate([_rec("z", **zenodo), _rec("p", **PUBLISHED)]).records
    assert (merged.members, merged.record.doi) == (("db:z", "db:p"), PUBLISHED["doi"])


# ------------------------------------------------------- versions of one work


def _merged(*records: Record) -> list[MergedRecord]:
    """Each record on its own, as deduplication leaves versions with different DOIs."""
    return [MergedRecord(r, (r.key,), ()) for r in records]


def test_versions_need_the_same_title_and_an_author_name_in_common() -> None:
    records = _merged(
        _rec("1", doi="10.48550/arxiv.1", authors=("Ma, Wei", "Chen, Li")),
        _rec("2", title="Another title, about something else entirely", authors=("Ma, Wei",)),
        _rec("3", title=TITLE.upper() + "!", doi="10.1/pub", authors=("Li Chen",)),
        _rec("4", doi="10.5281/zenodo.4", authors=("Smith, John",)),
        _rec("5", doi="10.5281/zenodo.5"),
    )
    # 3 matches 1 once folded ("li" and "chen" in both), 4 and 5 share no author name
    assert link_versions(records) == (("db:1", "db:3"),)


def test_versions_are_linked_through_a_shared_record() -> None:
    records = _merged(
        _rec("1", authors=("Ma, Wei",)),
        _rec("2", authors=("Okafor, Ada",)),
        _rec("3", authors=("Okafor, A", "Ma W")),
    )
    assert link_versions(records) == (("db:1", "db:2", "db:3"),)


def test_short_titles_and_one_letter_names_never_link() -> None:
    short = "Editorial note on privacy"  # 25 characters once folded: under 30
    records = _merged(
        _rec("1", title=short, authors=("Ma, Wei",)),
        _rec("2", title=short, authors=("Ma, Wei",)),
        _rec("3", authors=("A",)),
        _rec("4", authors=("A",)),
    )
    assert link_versions(records) == ()


def test_a_merged_record_is_linked_by_its_first_member_key() -> None:
    one = MergedRecord(_rec("1", authors=("Ma, Wei",)), ("db:1", "other:9"), ("doi",))
    two = MergedRecord(_rec("2", authors=("Ma, Wei",)), ("db:2",), ())
    assert link_versions([two, one]) == (("db:2", "db:1"),)


def test_titles_of_exactly_thirty_characters_can_link() -> None:
    title = "Masking secrets in source code!"  # 30 characters once folded
    records = _merged(
        _rec("1", title=title, authors=("Ma, Wei",)), _rec("2", title=title, authors=("Wei Ma",))
    )
    assert link_versions(records) == (("db:1", "db:2"),)


# --------------------------- real pairs left apart in an EEG neurofeedback review (2026)

# OpenAlex and Semantic Scholar write names given name first ("Alycia M. Roberts"); the
# first word was read as the surname, so these exact duplicates were never merged.
REAL_PAIRS = [
    (
        "Randomized Control Study of Neurofeedback With College Students With ADHD",
        2015,
        {"authors": ("Alycia M. Roberts",), "journal": "Scholar Commons"},
        {"authors": ("A. M. Roberts",)},
    ),
    (
        "EFFECTS OF NEUROFEEDBACK TRAINING ON FEMALE STUDENTS WITH ATTENTION DEFICIT AND "
        "HYPERACTIVITY DISORDER",
        2013,
        {"authors": ("Mohammad Narimani", "Soran Rajabi"), "volume": "16", "pages": "91-103"},
        {"authors": ("M. Narimani", "S. Rajabi"), "volume": "16", "pages": "91-103"},
    ),
    (
        "Surveying Effectiveness of Neuro-feedback in Reduction of Attention and "
        "Concentration Deficit Symptoms in ADHD",
        2015,
        {"authors": ("Afarine Madani", "L Heidarinasab"), "volume": "2", "pages": "85-98"},
        {"authors": ("A. Madani", "L. Heidarinasab"), "volume": "2", "pages": "85-98"},
    ),
    (
        "The effectiveness of neurofeedback with computrized training in improving working "
        "memory in adults with attention deficit hyperactivity disorder",
        2016,
        {"authors": ("lila Heydarinasab", "Azam Sadat Madani"), "volume": "18"},
        {"authors": ("L. Heydari-nasab", "A. Madani"), "volume": "18"},
    ),
    (
        "Neurofeedback treatment for Attention Deficit Hyperactivity Disorder in adults",
        2024,
        {"authors": ("Fernández B", "Barros J")},  # Europe PMC, no DOI
        {"authors": ("B. Fernández", "J. M. Barros"), "doi": "10.1192/j.eurpsy.2024.1288"},
    ),
]


@pytest.mark.parametrize(("title", "year", "a", "b"), REAL_PAIRS)
def test_real_duplicates_with_given_name_first_are_merged(
    title: str, year: int, a: dict[str, Any], b: dict[str, Any]
) -> None:
    records = [
        _rec("oa", title=title, source="openalex", year=year, **a),
        _rec("s2", title=title, source="semanticscholar", year=year, **b),
    ]
    result = deduplicate(records)
    assert [(m.members, m.reasons) for m in result.records] == [
        (("openalex:oa", "semanticscholar:s2"), ("title",))
    ]


def test_real_thesis_listing_its_supervisors_is_not_merged() -> None:
    # Semantic Scholar lists the supervisors of Kerstin Mayer's 2013 thesis as its
    # authors: no author in common, so nothing tells it apart from another work.
    title = "Neurofeedback of slow cortical potentials for adults with attention-deficit"
    records = [
        _rec("oa", title=title, year=2013, authors=("Kerstin Mayer",)),
        _rec("s2", title=title, year=2013, authors=("W. Rosenstiel", "M. Hautzinger")),
    ]
    assert _groups(records) == [("db:oa",), ("db:s2",)]


def test_given_name_first_still_refuses_a_different_first_author() -> None:
    records = [
        _rec("1", authors=("Alycia M. Roberts",)),
        _rec("2", authors=("Alycia M. Robinson",)),
    ]
    assert _groups(records) == [("db:1",), ("db:2",)]


# --------------------------------------------------- notices attached to their article

ARTICLE_TITLE = (
    "A randomized-controlled neurofeedback trial in adult attention-deficit/hyperactivity disorder"
)
BARTH: dict[str, Any] = {"authors": ("Barth, Beatrix", "Mayer-Carius, Kerstin")}


def test_real_author_correction_is_counted_with_its_article() -> None:
    # Real case: the Sci Rep 2022 "Author Correction" passed screening as a new study.
    records = [
        _rec("34413344", ARTICLE_TITLE + ".", "pubmed", year=2021, doi="10.1038/a", **BARTH),
        _rec(
            "35440616",
            "Author Correction: " + ARTICLE_TITLE + ".",
            "pubmed",
            year=2022,
            doi="10.1038/s41598-022-10840-6",
            **BARTH,
        ),
        _rec(
            "W4224299757",
            "Author Correction: " + ARTICLE_TITLE,
            "openalex",
            year=2022,
            doi="10.1038/s41598-022-10840-6",
            authors=("Beatrix Barth",),
        ),
    ]
    result = _attached(records)
    assert [(m.members, m.notices) for m in result.records] == [
        (("pubmed:34413344",), (("pubmed:35440616", "openalex:W4224299757"),))
    ]
    assert (result.duplicates_removed, result.notices_linked) == (1, 1)
    assert len(result.merges) == 1  # the attachment is in the merge log


def test_notice_cited_by_doi_is_attached_whatever_its_title() -> None:
    notice = _rec(
        "n",
        title="Correction",
        doi="10.1/n",
        abstract="Correction to: https://doi.org/10.1234/ARTICLE).",
    )
    records = [_rec("a", title="A short one", doi="10.1234/article"), notice]
    assert [(m.members, m.notices) for m in _attached(records).records] == [
        (("db:a",), (("db:n",),))
    ]


def test_notice_citing_its_own_doi_is_not_attached_to_itself() -> None:
    notice = _rec("n", title="Erratum", doi="10.1/n", abstract="See 10.1/n")
    assert [(m.members, m.notices) for m in _attached([notice]).records] == [(("db:n",), ())]


@pytest.mark.parametrize(
    ("authors", "attached"),
    [(("Barth, B",), True), (("Smith, J",), False), ((), True)],
)
def test_notice_cited_by_title_needs_an_author_in_common(
    authors: tuple[str, ...], attached: bool
) -> None:
    records = [
        _rec("a", ARTICLE_TITLE, **BARTH),
        _rec("n", "Erratum to: " + ARTICLE_TITLE, authors=authors),
    ]
    notices = _attached(records).records[0].notices
    assert notices == ((("db:n",),) if attached else ())


def test_notice_is_left_when_two_articles_have_its_title() -> None:
    records = [
        _rec("a", ARTICLE_TITLE, doi="10.1/a", **BARTH),
        _rec("b", ARTICLE_TITLE, doi="10.1/b", **BARTH),
        _rec("n", "Correction: " + ARTICLE_TITLE, **BARTH),
    ]
    assert _attached_groups(records) == [("db:a",), ("db:b",), ("db:n",)]


def test_notice_with_a_short_cited_title_is_left() -> None:
    records = [
        _rec("a", "Short title, 29 characters ok"),
        _rec("n", "Erratum: Short title, 29 characters ok"),
    ]
    assert _attached_groups(records) == [("db:a",), ("db:n",)]


def test_notice_is_never_attached_to_another_notice() -> None:
    records = [
        _rec("r", "Retraction note: " + TITLE),
        _rec("c", "Correction to: Retraction note: " + TITLE),
    ]
    assert _attached_groups(records) == [("db:r",), ("db:c",)]


DEPOSIT_TITLE = (
    "Attention testing before and after neurofeedback training detects no "
    "treatment-specific improvement for adults with ADHD"
)
WANG: dict[str, Any] = {"authors": ("Jinyu Wang", "Benjamin Ultan Cowley")}


@pytest.mark.parametrize(
    "doi", ["10.5281/zenodo.25539525", "10.6084/m9.figshare.1", "10.5061/dryad.x"]
)
def test_real_code_deposit_is_counted_with_its_article(doi: str) -> None:
    records = [
        _rec("art", DEPOSIT_TITLE, doi="10.3389/x", authors=("Cowley, Benjamin",)),
        _rec("dep", "Analysis code for " + DEPOSIT_TITLE, source="openalex", doi=doi, **WANG),
    ]
    assert [(m.members, m.notices) for m in _attached(records).records] == [
        (("db:art",), (("openalex:dep",),))
    ]


def test_real_code_deposit_without_its_article_stays_a_record() -> None:
    # Real case: the article it cites was not among the review's records.
    deposit = _rec("dep", "Analysis code for " + DEPOSIT_TITLE, doi="10.5281/zenodo.1", **WANG)
    other = _rec("pre", "Neural and behavioural measures from attention testing", **WANG)
    assert _attached_groups([deposit, other]) == [("db:dep",), ("db:pre",)]


@pytest.mark.parametrize("doi", ["10.1016/j.x.2020.1", None])
def test_data_prefix_counts_only_on_a_repository_doi(doi: str | None) -> None:
    # "Data for ..." can be the title of an ordinary article.
    title = "Neurofeedback for adults with ADHD in primary care"  # too far for the title pass
    records = [
        _rec("a", title, **WANG),
        _rec("d", "Data for " + title, doi=doi, **WANG),
    ]
    assert _attached_groups(records) == [("db:a",), ("db:d",)]


@pytest.mark.parametrize(
    "prefix", ["Erratum for", "Erratum in:", "Retraction of:", "Correction to:"]
)
def test_connecting_word_after_the_prefix_is_not_part_of_the_cited_title(prefix: str) -> None:
    records = [_rec("a", ARTICLE_TITLE, **BARTH), _rec("n", f"{prefix} {ARTICLE_TITLE}")]
    assert _attached(records).records[0].notices == (("db:n",),)


def test_cited_doi_ending_in_an_issn_check_digit_x() -> None:
    notice = _rec("n", "Erratum", doi="10.9999/n", abstract="Erratum to 10.1234/1234-567X.")
    records = [_rec("a", "Short", doi="10.1234/1234-567x"), notice]
    assert _attached(records).records[0].notices == (("db:n",),)


def test_notice_citing_a_title_of_exactly_thirty_characters_is_attached() -> None:
    title = "Masking secrets in source code!"  # 30 characters once folded
    records = [_rec("a", title), _rec("n", "Erratum: " + title)]
    assert _attached(records).records[0].notices == (("db:n",),)


def test_deduplicate_alone_keeps_every_record_in_a_group() -> None:
    # Callers that match records (citation rounds, imported screening lists) need every
    # input key in one group; only attach_notices takes notices out of the records.
    records = [_rec("a", ARTICLE_TITLE, **BARTH), _rec("n", "Erratum: " + ARTICLE_TITLE, **BARTH)]
    assert _groups(records) == [("db:a",), ("db:n",)]
    assert _attached_groups(records) == [("db:a",)]


HALLUX = "Scarf osteotomy for hallux valgus: surgical technique and early results"


@pytest.mark.parametrize(
    "title",
    [
        "Correction of hallux valgus deformity with scarf osteotomy: a randomised trial",
        "Retraction cord versus paste for gingival displacement before impressions",
        "Retracted publications in orthopaedic surgery: a bibliometric study",
        "Erratum rates in surgical journals over two decades",
    ],
)
def test_an_article_starting_with_a_notice_word_is_not_a_notice(title: str) -> None:
    # Adversarial review: such a study citing another record's DOI was hidden as its notice.
    study = _rec(
        "s", title, abstract="Technique described before (doi:10.1016/j.foot.2015.01.002)."
    )
    records = [_rec("a", HALLUX, doi="10.1016/j.foot.2015.01.002"), study]
    assert [(m.members, m.notices) for m in _attached(records).records] == [
        (("db:a",), ()),
        (("db:s",), ()),
    ]


@pytest.mark.parametrize(
    "title",
    [
        "Erratum",
        "Erratum.",
        "Correction to " + HALLUX,
        "Author Correction : " + HALLUX,
        "RETRACTED ARTICLE: " + HALLUX,
        "Retraction of: " + HALLUX,
        "Correction - " + HALLUX,
    ],
)
def test_notice_forms_that_are_attached(title: str) -> None:
    notice = _rec("n", title, abstract="Correction to doi:10.1016/j.foot.2015.01.002.")
    records = [_rec("a", HALLUX, doi="10.1016/j.foot.2015.01.002"), notice]
    assert _attached(records).records[0].notices == (("db:n",),)


def test_notice_citing_two_articles_by_doi_is_not_attached_by_doi() -> None:
    erratum = _rec(
        "n",
        "Erratum",
        abstract="In doi:10.1016/j.zzz.2020.1, ref 12 should be 10.1016/j.aaa.2019.1.",
    )
    records = [
        _rec(
            "z", "Statins in older adults with chronic kidney disease", doi="10.1016/j.zzz.2020.1"
        ),
        _rec("a", "Aspirin for the primary prevention of stroke", doi="10.1016/j.aaa.2019.1"),
        erratum,
    ]
    assert _attached_groups(records) == [("db:z",), ("db:a",), ("db:n",)]


def test_notice_cited_by_doi_still_needs_an_author_in_common() -> None:
    deposit = _rec(
        "d",
        "Data for: Air pollution and asthma admissions in Lisbon",
        doi="10.5281/zenodo.123",
        authors=("Silva, Ana",),
        abstract="Methods follow 10.1016/j.aaa.2019.1.",
    )
    article = _rec("a", "Aspirin for stroke prevention", doi="10.1016/j.aaa.2019.1", **BARTH)
    assert _attached_groups([article, deposit]) == [("db:a",), ("db:d",)]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("ZHANG WEI", "Wei, Jian"),  # a name in capitals is read family name first
        ("Garcia, Maria", "Garcia Lopez, Juan"),  # two surnames, two people
    ],
)
def test_different_first_authors_are_not_merged(first: str, second: str) -> None:
    # Adversarial review: these pairs were merged; master keeps them apart.
    records = [_rec("1", authors=(first,)), _rec("2", authors=(second,))]
    assert _groups(records) == [("db:1",), ("db:2",)]


def test_real_retraction_signed_by_its_journal_is_attached_by_doi() -> None:
    # Real case (Hindawi, 2023): the notice's only "author" is the journal.
    title = "Effect of Early Low-Calorie Enteral Nutrition Support in Critically Ill Patients"
    notice = _rec(
        "36825036",
        f"Retracted: {title}",
        "pubmed",
        authors=("International, BioMed Research",),
        abstract="[This retracts the article DOI: 10.1155/2022/7478373.].",
    )
    article = _rec("35832844", title, "pubmed", doi="10.1155/2022/7478373", authors=("Li, Wei",))
    assert [(m.members, m.notices) for m in _attached([article, notice]).records] == [
        (("pubmed:35832844",), (("pubmed:36825036",),))
    ]
