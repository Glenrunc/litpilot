"""Expected strings are hand-written from each database's syntax, not from the code.

Checked against documentation: Embase field codes (:ti,ab,kw, /exp, [yyyy-yyyy]/py) and
the Cochrane Library syntax guide (Aug 2024: [mh "..."], :ti,ab,kw, truncation ignored
inside double quotes, NEXT). From working knowledge, still to be confirmed by a librarian
or by running them: PubMed ([tiab], [Mesh], yyyy:yyyy[dp], [la]), Scopus (TITLE-ABS-KEY,
PUBYEAR, LANGUAGE), Web of Science (TS, PY, LA), Embase [language]/lim.
IEEE Xplore: its Command Search and Search Tips help pages (read on 2026-12-02): quoted
"Field Name":value, no OR inside one field, wildcards allowed inside quotes, at most 10
wildcards per search, no year or language in the command string.
"""

import pytest

from sysrev_search.domain.protocol import Concept, Framework, Limits, Protocol
from sysrev_search.domain.query import Database, build_all, build_search

DIABETES = Concept(
    element="Population",
    label="type 2 diabetes",
    free_text=("type 2 diabetes", "T2DM"),
    mesh=("Diabetes Mellitus, Type 2",),
    emtree=("non insulin dependent diabetes mellitus",),
)
EXERCISE = Concept(
    element="Intervention",
    label="exercise",
    free_text=("exercise", "physical activit*"),
    mesh=("Exercise",),
    emtree=("exercise",),
)
FULL = Protocol(
    title="Exercise for type 2 diabetes",
    framework=Framework.PICO,
    concepts=(DIABETES, EXERCISE),
    limits=Limits(year_from=2010, year_to=2024, languages=("english",)),
)


def _with_limits(limits: Limits) -> Protocol:
    return Protocol(title="t", framework=Framework.PICO, concepts=(EXERCISE,), limits=limits)


# ---------------------------------------------------------------- full protocol


def test_pubmed_full() -> None:
    result = build_search(FULL, Database.PUBMED)
    assert result.query == (
        '("Diabetes Mellitus, Type 2"[Mesh] OR "type 2 diabetes"[tiab] OR T2DM[tiab])'
        ' AND ("Exercise"[Mesh] OR exercise[tiab] OR "physical activit*"[tiab])'
        " AND 2010:2024[dp] AND english[la]"
    )
    assert result.notes == (
        "type 2 diabetes: Emtree headings not used in PubMed",
        "exercise: Emtree headings not used in PubMed",
    )


def test_embase_full() -> None:
    result = build_search(FULL, Database.EMBASE)
    assert result.query == (
        "('non insulin dependent diabetes mellitus'/exp"
        " OR ('type 2 diabetes' OR T2DM):ti,ab,kw)"
        " AND ('exercise'/exp OR (exercise OR 'physical activit*'):ti,ab,kw)"
        " AND [2010-2024]/py AND [english]/lim"
    )
    assert result.notes == (
        "type 2 diabetes: MeSH headings not used in Embase (embase.com)",
        "exercise: MeSH headings not used in Embase (embase.com)",
    )


def test_scopus_full() -> None:
    result = build_search(FULL, Database.SCOPUS)
    assert result.query == (
        'TITLE-ABS-KEY("type 2 diabetes" OR T2DM)'
        ' AND TITLE-ABS-KEY(exercise OR "physical activit*")'
        " AND PUBYEAR > 2009 AND PUBYEAR < 2025 AND LANGUAGE(english)"
    )
    assert result.notes == (
        "type 2 diabetes: MeSH and Emtree headings not used in Scopus",
        "exercise: MeSH and Emtree headings not used in Scopus",
    )


def test_wos_full() -> None:
    result = build_search(FULL, Database.WOS)
    assert result.query == (
        'TS=("type 2 diabetes" OR T2DM) AND TS=(exercise OR "physical activit*")'
        " AND PY=(2010-2024) AND LA=(English)"
    )


def test_cochrane_full_uses_next_for_truncated_phrases() -> None:
    result = build_search(FULL, Database.COCHRANE)
    assert result.query == (
        '([mh "Diabetes Mellitus, Type 2"] OR ("type 2 diabetes" OR T2DM):ti,ab,kw)'
        ' AND ([mh "Exercise"] OR (exercise OR physical NEXT activit*):ti,ab,kw)'
    )
    assert result.notes == (
        "type 2 diabetes: Emtree headings not used in Cochrane Library",
        "exercise: Emtree headings not used in Cochrane Library",
        "Year and language limits: apply them in the Cochrane Library interface",
    )


def test_build_all_returns_one_string_per_database_in_fixed_order() -> None:
    assert [s.database for s in build_all(FULL)] == [
        Database.PUBMED,
        Database.EMBASE,
        Database.SCOPUS,
        Database.WOS,
        Database.COCHRANE,
        Database.IEEE,
    ]


# ------------------------------------------------------- concepts without headings

PLAIN = Protocol(
    title="t",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="hospitals", free_text=("hospital*",)),),
)


@pytest.mark.parametrize(
    ("database", "expected"),
    [
        (Database.PUBMED, "(hospital*[tiab])"),
        (Database.EMBASE, "((hospital*):ti,ab,kw)"),
        (Database.SCOPUS, "TITLE-ABS-KEY(hospital*)"),
        (Database.WOS, "TS=(hospital*)"),
        (Database.COCHRANE, "((hospital*):ti,ab,kw)"),
        (
            Database.IEEE,
            '("Document Title":hospital* OR "Abstract":hospital* OR "Index Terms":hospital*)',
        ),
    ],
)
def test_single_concept_without_headings_or_limits(database: Database, expected: str) -> None:
    result = build_search(PLAIN, database)
    assert (result.query, result.notes) == (expected, ())


def test_cochrane_keeps_quotes_for_untruncated_phrase() -> None:
    concept = Concept(element="Context", label="c", free_text=("intensive care unit",))
    protocol = Protocol(title="t", framework=Framework.PCC, concepts=(concept,))
    assert build_search(protocol, Database.COCHRANE).query == '(("intensive care unit"):ti,ab,kw)'


# -------------------------------------------------------------------------- limits


@pytest.mark.parametrize(
    ("limits", "expected_suffix"),
    [
        (Limits(year_from=2015), " AND 2015:3000[dp]"),
        (Limits(year_to=2020), " AND 1800:2020[dp]"),
        (Limits(languages=("english", "french")), " AND (english[la] OR french[la])"),
    ],
)
def test_pubmed_limits(limits: Limits, expected_suffix: str) -> None:
    query = build_search(_with_limits(limits), Database.PUBMED).query
    assert query == '("Exercise"[Mesh] OR exercise[tiab] OR "physical activit*"[tiab])' + (
        expected_suffix
    )


@pytest.mark.parametrize(
    ("limits", "expected_suffix"),
    [
        (Limits(year_from=2015), " AND PUBYEAR > 2014"),
        (Limits(year_to=2020), " AND PUBYEAR < 2021"),
        (Limits(languages=("english", "french")), " AND (LANGUAGE(english) OR LANGUAGE(french))"),
    ],
)
def test_scopus_limits(limits: Limits, expected_suffix: str) -> None:
    query = build_search(_with_limits(limits), Database.SCOPUS).query
    assert query == 'TITLE-ABS-KEY(exercise OR "physical activit*")' + expected_suffix


def test_wos_multiple_languages() -> None:
    query = build_search(_with_limits(Limits(languages=("english", "french"))), Database.WOS).query
    assert query.endswith(" AND LA=(English OR French)")


def test_embase_multiple_languages() -> None:
    protocol = _with_limits(Limits(languages=("english", "french")))
    query = build_search(protocol, Database.EMBASE).query
    assert query.endswith(" AND ([english]/lim OR [french]/lim)")


@pytest.mark.parametrize("database", [Database.EMBASE, Database.WOS])
@pytest.mark.parametrize("limits", [Limits(year_from=2015), Limits(year_to=2020)])
def test_open_ended_years_become_a_note_where_unsupported(
    database: Database, limits: Limits
) -> None:
    result = build_search(_with_limits(limits), database)
    assert "/py" not in result.query
    assert "PY=" not in result.query
    assert result.notes[-1] == (
        "Open-ended year range: set the publication year limit in the interface"
    )


def test_cochrane_language_only_limit_still_gets_note() -> None:
    result = build_search(_with_limits(Limits(languages=("english",))), Database.COCHRANE)
    assert result.notes[-1] == (
        "Year and language limits: apply them in the Cochrane Library interface"
    )


def test_same_protocol_gives_same_strings() -> None:
    rebuilt = Protocol.from_dict(FULL.to_dict())
    assert build_all(rebuilt) == build_all(FULL)


# ------------------------------------------------------------------------ IEEE Xplore


def test_ieee_full_repeats_each_term_per_field_and_notes_limits() -> None:
    result = build_search(FULL, Database.IEEE)
    assert result.query == (
        '("Document Title":"type 2 diabetes" OR "Abstract":"type 2 diabetes"'
        ' OR "Index Terms":"type 2 diabetes"'
        ' OR "Document Title":T2DM OR "Abstract":T2DM OR "Index Terms":T2DM)'
        ' AND ("Document Title":exercise OR "Abstract":exercise OR "Index Terms":exercise'
        ' OR "Document Title":"physical activit*" OR "Abstract":"physical activit*"'
        ' OR "Index Terms":"physical activit*")'
    )
    assert result.notes == (
        "type 2 diabetes: MeSH and Emtree headings not used in IEEE Xplore",
        "exercise: MeSH and Emtree headings not used in IEEE Xplore",
        "Year and language limits: apply them with the IEEE Xplore result filters",
    )


def test_ieee_warns_beyond_ten_wildcards() -> None:
    terms = ("alpha*", "bravo*", "charl*", "delta*")  # 4 terms x 3 fields = 12 wildcards
    concept = Concept(element="Context", label="c", free_text=terms)
    many = Protocol(title="t", framework=Framework.PCC, concepts=(concept,))
    assert build_search(many, Database.IEEE).notes == (
        "IEEE Xplore accepts at most 10 wildcards (*) per search and this string has 12: "
        "split it into several searches or replace truncated terms by their word forms",
    )
    three = Protocol(
        title="t",
        framework=Framework.PCC,
        concepts=(Concept(element="Context", label="c", free_text=(*terms[:3], "echo")),),
    )
    assert build_search(three, Database.IEEE).notes == ()  # 9 wildcards


@pytest.mark.parametrize(
    "limits", [Limits(languages=("english",)), Limits(year_from=2020), Limits(year_to=2020)]
)
def test_ieee_any_limit_alone_gets_the_filter_note(limits: Limits) -> None:
    assert build_search(_with_limits(limits), Database.IEEE).notes == (
        "exercise: MeSH and Emtree headings not used in IEEE Xplore",
        "Year and language limits: apply them with the IEEE Xplore result filters",
    )
