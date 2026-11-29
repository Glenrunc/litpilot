"""Expected queries were checked against the live APIs in November 2026 (see module doc)."""

from sysrev_search.domain.api_queries import build_europepmc, build_openalex
from sysrev_search.domain.protocol import Concept, Framework, Limits, Protocol

DIABETES = Concept(
    element="Population",
    label="type 2 diabetes",
    free_text=("type 2 diabetes", "T2DM"),
    mesh=("Diabetes Mellitus, Type 2",),
)
EXERCISE = Concept(
    element="Intervention", label="exercise", free_text=("exercise", "physical activit*")
)


def _protocol(limits: Limits | None = None, *concepts: Concept) -> Protocol:
    return Protocol(
        title="t",
        framework=Framework.PICO,
        concepts=concepts or (DIABETES, EXERCISE),
        limits=limits or Limits(),
    )


PHRASE_NOTE = (
    "Truncated phrase 'physical activit*' searched as all its words anywhere in "
    "title/abstract (truncation inside phrases is not supported)"
)
HEADING_NOTE_OA = "type 2 diabetes: MeSH/Emtree headings not used in OpenAlex (free text only)"
HEADING_NOTE_EP = "type 2 diabetes: MeSH/Emtree headings not used in Europe PMC (free text only)"

# ---------------------------------------------------------------------- OpenAlex


def test_openalex_full() -> None:
    query = build_openalex(_protocol(Limits(year_from=2010, year_to=2024, languages=("english",))))
    assert query.search == ('("type 2 diabetes" OR T2DM) AND (exercise OR (physical AND activit*))')
    assert query.filter == "publication_year:2010-2024,language:en"
    assert query.notes == (HEADING_NOTE_OA, PHRASE_NOTE)


def test_openalex_without_limits_has_no_filter() -> None:
    query = build_openalex(_protocol(Limits(), EXERCISE))
    assert (query.search, query.filter) == ("(exercise OR (physical AND activit*))", None)


def test_openalex_open_year_ranges() -> None:
    assert build_openalex(_protocol(Limits(year_from=2015))).filter == "publication_year:>2014"
    assert build_openalex(_protocol(Limits(year_to=2020))).filter == "publication_year:<2021"


def test_openalex_languages_and_unknown_language() -> None:
    query = build_openalex(_protocol(Limits(languages=("english", "klingon", "french"))))
    assert query.filter == "language:en|fr"
    assert query.notes[-1] == "Language 'klingon' has no known code: limit not applied"


def test_openalex_all_languages_unknown_gives_no_filter() -> None:
    assert build_openalex(_protocol(Limits(languages=("klingon",)))).filter is None


def test_openalex_untruncated_phrase_stays_quoted() -> None:
    concept = Concept(element="Outcome", label="o", free_text=("blood glucose",))
    query = build_openalex(_protocol(Limits(), concept))
    assert (query.search, query.notes) == ('("blood glucose")', ())


def test_openalex_repeated_note_appears_once() -> None:
    other = Concept(element="Outcome", label="o", free_text=("physical activit*",))
    assert build_openalex(_protocol(Limits(), EXERCISE, other)).notes == (PHRASE_NOTE,)


# -------------------------------------------------------------------- Europe PMC


def test_europepmc_full() -> None:
    query = build_europepmc(_protocol(Limits(year_from=2010, year_to=2024, languages=("english",))))
    assert query.query == (
        'TITLE_ABS:("type 2 diabetes" OR T2DM) AND TITLE_ABS:(exercise OR (physical AND '
        'activit*)) AND PUB_YEAR:[2010 TO 2024] AND LANG:"eng"'
    )
    assert query.notes == (HEADING_NOTE_EP, PHRASE_NOTE)


def test_europepmc_open_year_ranges() -> None:
    from_only = build_europepmc(_protocol(Limits(year_from=2015), EXERCISE)).query
    to_only = build_europepmc(_protocol(Limits(year_to=2020), EXERCISE)).query
    assert from_only.endswith(" AND PUB_YEAR:[2015 TO *]")
    assert to_only.endswith(" AND PUB_YEAR:[* TO 2020]")


def test_europepmc_multiple_and_unknown_languages() -> None:
    query = build_europepmc(_protocol(Limits(languages=("english", "german", "klingon"))))
    assert query.query.endswith(' AND (LANG:"eng" OR LANG:"ger")')
    assert query.notes[-1] == "Language 'klingon' has no known code: limit not applied"


def test_europepmc_without_limits() -> None:
    query = build_europepmc(_protocol(Limits(), EXERCISE))
    assert (query.query, query.notes) == (
        "TITLE_ABS:(exercise OR (physical AND activit*))",
        (PHRASE_NOTE,),
    )
