"""Expected queries were checked against the live APIs in November 2026 (see module doc)."""

from urllib.parse import quote

import pytest

from litpilot.domain.api_queries import (
    ARXIV_MAX_QUERY_BYTES,
    build_arxiv,
    build_clinicaltrials,
    build_europepmc,
    build_openalex,
    build_openalex_authors,
    build_semantic_scholar,
)
from litpilot.domain.protocol import Concept, Framework, Limits, Protocol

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
    "Truncated phrase 'physical activit*': Europe PMC finds nothing with '*' inside a "
    "phrase, so all its words are searched, then each record is kept only if its title or "
    "abstract has the words in this order (any ending where '*' is)"
)
HEADING_NOTE_OA = "type 2 diabetes: MeSH/Emtree headings not used in OpenAlex (free text only)"
HEADING_NOTE_EP = "type 2 diabetes: MeSH/Emtree headings not used in Europe PMC (free text only)"

# ---------------------------------------------------------------------- OpenAlex


OA_DIABETES = 'title_abstract_keywords.search.exact:"type 2 diabetes"|T2DM'
OA_EXERCISE = 'title_abstract_keywords.search.exact:exercise|"physical activit*"'


def test_openalex_full() -> None:
    # One exact (no-stem) filter per concept, ANDed by commas; inside a filter, '|' is OR
    # and '*' truncates, also inside a quoted phrase (checked live, December 2026:
    # "code assistant*" gives 262 works, like "code assistant" OR "code assistants",
    # where the former (code AND assistant*) gave 9,878).
    query = build_openalex(_protocol(Limits(year_from=2010, year_to=2024, languages=("english",))))
    assert query.filter == f"{OA_DIABETES},{OA_EXERCISE},publication_year:2010-2024,language:en"
    assert query.notes == (HEADING_NOTE_OA,)


def test_openalex_without_limits_has_only_concept_filters() -> None:
    query = build_openalex(_protocol(Limits(), EXERCISE))
    assert (query.filter, query.notes) == (OA_EXERCISE, ())


def test_openalex_open_year_ranges() -> None:
    from_2015 = build_openalex(_protocol(Limits(year_from=2015), EXERCISE)).filter
    to_2020 = build_openalex(_protocol(Limits(year_to=2020), EXERCISE)).filter
    assert (from_2015, to_2020) == (
        f"{OA_EXERCISE},publication_year:>2014",
        f"{OA_EXERCISE},publication_year:<2021",
    )


def test_openalex_languages_and_unknown_language() -> None:
    query = build_openalex(_protocol(Limits(languages=("english", "klingon", "french")), EXERCISE))
    assert query.filter == f"{OA_EXERCISE},language:en|fr"
    assert query.notes[-1] == "Language 'klingon' has no known code: limit not applied"


def test_openalex_all_languages_unknown_adds_no_language_filter() -> None:
    query = build_openalex(_protocol(Limits(languages=("klingon",)), EXERCISE))
    assert query.filter == OA_EXERCISE


def test_openalex_quotes_phrases_and_words_with_punctuation() -> None:
    # Unquoted, OpenAlex splits "de-identification" on the hyphen: 148,146 works against
    # 3,356 quoted (checked live). A comma would also end the filter.
    terms = ("de-identification", "GPT-4o", "diabetes, type 2", "blood glucose", "LLM", "anonymi*")
    concept = Concept(element="Outcome", label="o", free_text=terms)
    assert build_openalex(_protocol(Limits(), concept)).filter == (
        'title_abstract_keywords.search.exact:"de-identification"|"GPT-4o"|"diabetes, type 2"'
        '|"blood glucose"|LLM|anonymi*'
    )


def test_openalex_rewrites_truncations_it_cannot_run_and_warns() -> None:
    # Checked live (December 2026): OpenAlex answers HTTP 400 for "grown-up*", "covid-19*"
    # and "abc.de*" (it splits the term on punctuation and needs at least 3 characters
    # before '*' in the last word), and runs "anti-tnf*", "EEG/ERP*" and "non-respon*".
    terms = ("adult*", "grown-up*", "young grown-up*", "covid-19*", "anti-tnf*", "EEG/ERP*")
    concept = Concept(element="Population", label="p", free_text=terms)
    query = build_openalex(_protocol(Limits(), concept))
    assert query.filter == (
        'title_abstract_keywords.search.exact:adult*|"grown-up"|"young grown-up"|"covid-19"'
        '|"anti-tnf*"|"EEG/ERP*"'
    )
    warning = (
        "Truncated term {term!r} searched without truncation as {sent!r}: OpenAlex splits "
        "it at the punctuation and refuses '*' after fewer than 3 characters ({piece!r}); "
        "add the other word forms you need"
    )
    assert query.warnings == (
        warning.format(term="grown-up*", sent="grown-up", piece="up*"),
        warning.format(term="young grown-up*", sent="young grown-up", piece="up*"),
        warning.format(term="covid-19*", sent="covid-19", piece="19*"),
    )
    assert query.notes == ()


def test_openalex_runnable_truncations_give_no_warning() -> None:
    query = build_openalex(_protocol())
    assert query.warnings == ()


def test_openalex_authors_filter_keeps_the_protocol_limits() -> None:
    limits = Limits(year_from=2015, year_to=2024, languages=("english",))
    query = build_openalex_authors(_protocol(limits), ["A5023888391", "A5000000001"])
    assert query.filter == (
        "author.id:A5023888391|A5000000001,publication_year:2015-2024,language:en"
    )
    assert query.notes == ()


def test_openalex_authors_filter_without_limits() -> None:
    assert build_openalex_authors(_protocol(), ["A1"]).filter == "author.id:A1"


@pytest.mark.parametrize("ids", [[], ["A1|A2"], ["W1"], ["A1,x"], ["A"]])
def test_openalex_authors_filter_refuses_anything_but_author_ids(ids: list[str]) -> None:
    with pytest.raises(ValueError, match=r"^Give between 1 and 100 OpenAlex author ids"):
        build_openalex_authors(_protocol(), ids)


def test_openalex_authors_filter_takes_at_most_100_authors() -> None:
    assert build_openalex_authors(_protocol(), [f"A{n}" for n in range(100)]).filter
    with pytest.raises(ValueError, match=r"^Give between 1 and 100"):
        build_openalex_authors(_protocol(), [f"A{n}" for n in range(101)])


# -------------------------------------------------------------------- Europe PMC


def test_europepmc_full() -> None:
    query = build_europepmc(_protocol(Limits(year_from=2010, year_to=2024, languages=("english",))))
    assert query.query == (
        'TITLE_ABS:("type 2 diabetes" OR T2DM) AND TITLE_ABS:(exercise OR (physical AND '
        'activit*)) AND PUB_YEAR:[2010 TO 2024] AND LANG:"eng"'
    )
    assert query.notes == (HEADING_NOTE_EP, PHRASE_NOTE)
    assert query.checks == (("exercise", "physical activit*"),)  # only the exercise concept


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


def test_europepmc_quotes_terms_with_punctuation() -> None:
    # Unquoted, Europe PMC splits "off-task" on the hyphen (TITLE_ABS:(off-task) 9,206
    # hits against 578 quoted, measured by a tester in December 2026).
    wandering = Concept(element="Population", label="mw", free_text=("off-task", "TUT", "EEG/ERP"))
    query = build_europepmc(_protocol(Limits(), wandering))
    assert query.query == 'TITLE_ABS:("off-task" OR TUT OR "EEG/ERP")'


def test_europepmc_truncated_phrases_are_searched_wide_then_checked_on_each_record() -> None:
    # Sent quoted without '*', "spontaneous thought" lost the plurals (a benchmark review
    # fell from 80% to 36% Europe PMC recall); sent as all its words, it matched "is
    # thought to". So the words are searched, and records are checked as phrases.
    thought = Concept(
        element="Population",
        label="mw",
        free_text=("spontaneous thought*", "off-task*", "task-unrelated thought*", "TUT"),
    )
    query = build_europepmc(_protocol(Limits(), thought, EXERCISE))
    assert query.query == (
        'TITLE_ABS:((spontaneous AND thought*) OR off-task* OR ("task-unrelated" AND '
        "thought*) OR TUT) AND TITLE_ABS:(exercise OR (physical AND activit*))"
    )
    assert query.checks == (
        ("spontaneous thought*", "off-task*", "task-unrelated thought*", "TUT"),
        ("exercise", "physical activit*"),
    )
    assert len(query.notes) == 4  # one per term that is checked


def test_europepmc_without_truncated_phrases_checks_nothing() -> None:
    plain = Concept(element="Population", label="p", free_text=("hospital*", "mind wandering"))
    assert build_europepmc(_protocol(Limits(), plain)).checks == ()


# ------------------------------------------------------------- ClinicalTrials.gov


CT_ACTIVITY = (
    '"physical activit" OR "physical activite" OR "physical activits" OR '
    '"physical activites" OR "physical activity" OR "physical activitic" OR '
    '"physical activital" OR "physical activition"'
)


def _ct_note(label: str, terms: str) -> str:
    return (
        f"{label}: ClinicalTrials.gov has no truncation, so each truncated term is searched "
        "as its root and the root with the endings -e, -s, -es, -y, -ic, -al, -ion (the "
        f"registry then stems each word): {terms}; add the word forms these miss"
    )


def _ct_warning(label: str, truncated: int, total: int) -> str:
    return (
        f"{label}: {truncated} of {total} free-text terms rely on truncation, which "
        "ClinicalTrials.gov lacks; they are searched as generated word forms (see notes), "
        "so check that these cover the words you need"
    )


def test_clinicaltrials_full() -> None:
    query = build_clinicaltrials(
        _protocol(Limits(year_from=2010, year_to=2024, languages=("english",)))
    )
    assert query.term == (
        '(AREA[ConditionMeshTerm]"Diabetes Mellitus, Type 2" OR '
        'AREA[InterventionMeshTerm]"Diabetes Mellitus, Type 2" OR "type 2 diabetes" OR T2DM) '
        f"AND (exercise OR {CT_ACTIVITY})"
    )
    assert query.filter == "AREA[StudyFirstPostDate]RANGE[2010-01-01,2024-12-31]"
    assert query.notes == (
        _ct_note("exercise", "physical activit*"),
        "Year limit applied to the date the study was first posted",
        "Language limit not applied: registry records are in English",
    )
    assert query.warnings == ()  # 1 truncated term of 2 is not most of the concept


def test_clinicaltrials_open_year_ranges() -> None:
    from_only = build_clinicaltrials(_protocol(Limits(year_from=2015), EXERCISE)).filter
    to_only = build_clinicaltrials(_protocol(Limits(year_to=2020), EXERCISE)).filter
    assert (from_only, to_only) == (
        "AREA[StudyFirstPostDate]RANGE[2015-01-01,MAX]",
        "AREA[StudyFirstPostDate]RANGE[MIN,2020-12-31]",
    )


def test_clinicaltrials_concept_with_only_truncated_terms_is_searched_and_warned() -> None:
    # Checked live (December 2026): "hyperactiv" finds 0 studies, "hyperactive" and
    # "hyperactivity" 3,442 each (the registry stems them alike). A protocol of a real
    # review fell from 33 trials (word forms typed by hand) to 1 when truncated terms
    # were left out; with these generated forms it finds 51: 32 of those 33 (the other
    # only says "adulthood") and 19 more.
    truncated = Concept(element="Outcome", label="hyperactivity", free_text=("hyperactiv*",))
    query = build_clinicaltrials(_protocol(Limits(), EXERCISE, truncated))
    assert query.term == (
        f"(exercise OR {CT_ACTIVITY}) AND (hyperactiv OR hyperactive OR hyperactivs OR "
        "hyperactives OR hyperactivy OR hyperactivic OR hyperactival OR hyperactivion)"
    )
    assert query.warnings == (_ct_warning("hyperactivity", 1, 1),)


def test_clinicaltrials_warns_only_when_most_terms_are_truncated() -> None:
    most = Concept(element="Outcome", label="most", free_text=("glucose", "glycaem*", "glycem*"))
    half = Concept(element="Outcome", label="half", free_text=("glucose", "glycaem*"))
    headings = Concept(
        element="Population", label="d", free_text=("diabet*",), mesh=("Diabetes Mellitus",)
    )
    query = build_clinicaltrials(_protocol(Limits(), most, half, headings))
    assert query.warnings == (_ct_warning("most", 2, 3), _ct_warning("d", 1, 1))


def test_clinicaltrials_mesh_and_truncated_forms_together() -> None:
    concept = Concept(
        element="Population", label="d", free_text=("diabet*",), mesh=("Diabetes Mellitus",)
    )
    query = build_clinicaltrials(_protocol(Limits(), concept))
    assert query.term == (
        '(AREA[ConditionMeshTerm]"Diabetes Mellitus" OR '
        'AREA[InterventionMeshTerm]"Diabetes Mellitus" OR diabet OR diabete OR diabets OR '
        "diabetes OR diabety OR diabetic OR diabetal OR diabetion)"
    )


def test_clinicaltrials_generated_forms_are_not_repeated() -> None:
    concept = Concept(
        element="Population", label="a", free_text=("adult", "adult*", "grown-up*", "adults")
    )
    query = build_clinicaltrials(_protocol(Limits(), concept))
    assert query.term == (
        "(adult OR adulte OR adults OR adultes OR adulty OR adultic OR adultal OR adultion "
        "OR grown-up OR grown-upe OR grown-ups OR grown-upes OR grown-upy OR grown-upic OR "
        "grown-upal OR grown-upion)"
    )


def test_clinicaltrials_truncation_inside_a_phrase_completes_that_word() -> None:
    concept = Concept(element="Population", label="c", free_text=("child* care",))
    assert build_clinicaltrials(_protocol(Limits(), concept)).term == (
        '("child care" OR "childe care" OR "childs care" OR "childes care" OR "childy care" '
        'OR "childic care" OR "childal care" OR "childion care")'
    )


def test_clinicaltrials_phrase_with_several_truncated_words_completes_only_the_last() -> None:
    # Every combination would be 8^n forms: "school* based* interven*" gave 512 (18 kB,
    # refused by the registry) and 7 truncated words 106 MB. The other words lose '*'.
    concept = Concept(element="Population", label="c", free_text=("school* based* interven*",))
    query = build_clinicaltrials(_protocol(Limits(), concept))
    assert query.term == (
        '("school based interven" OR "school based intervene" OR "school based intervens" OR '
        '"school based intervenes" OR "school based interveny" OR "school based intervenic" OR '
        '"school based intervenal" OR "school based intervenion")'
    )
    assert query.warnings == (
        "c: phrase 'school* based* interven*' has several truncated words; ClinicalTrials.gov "
        "gets endings only on the last one, the others are searched as their root ('school', "
        "'based'): add the word forms you need",
        _ct_warning("c", 1, 1),
    )


def test_clinicaltrials_many_truncated_words_stay_small() -> None:
    concept = Concept(element="Population", label="c", free_text=(" ".join(["abcd*"] * 9),))
    assert build_clinicaltrials(_protocol(Limits(), concept)).term.count(" OR ") == 7


def _ct_size_warning(size: int) -> str:
    return (
        f"The query and its year filter are {size} bytes once URL-encoded, over the 7800 "
        "ClinicalTrials.gov accepts with the rest of the request (a longer one fails with "
        "HTTP 414): remove terms, or replace truncated terms by the word forms you need"
    )


def test_clinicaltrials_query_too_long_for_one_request_is_warned() -> None:
    # Measured December 2026: the registry answers HTTP 414 when the whole request URL
    # passes about 8,190 bytes; the rest of the request (address, fields, page size, page
    # token) takes about 260. "(" and ")" are 3 bytes each encoded, so a 7,794-letter term
    # gives exactly 7,800.
    at_limit = Concept(element="Population", label="p", free_text=("x" * 7794,))
    over = Concept(element="Population", label="p", free_text=("x" * 7795,))
    assert build_clinicaltrials(_protocol(Limits(), at_limit)).warnings == ()
    assert build_clinicaltrials(_protocol(Limits(), over)).warnings == (_ct_size_warning(7801),)


def test_clinicaltrials_year_filter_counts_towards_the_request_size() -> None:
    # A real request with a 7,994-byte term passed without the year filter and failed with
    # it (HTTP 414). The filter "AREA[StudyFirstPostDate]RANGE[2010-01-01,2024-12-31]" is
    # 52 characters, 62 bytes encoded ([, ], and ',' take 3 each): 7,732 + 6 + 62 = 7,800.
    years = Limits(year_from=2010, year_to=2024)
    at_limit = Concept(element="Population", label="p", free_text=("x" * 7732,))
    over = Concept(element="Population", label="p", free_text=("x" * 7733,))
    assert build_clinicaltrials(_protocol(years, at_limit)).warnings == ()
    assert build_clinicaltrials(_protocol(years, over)).warnings == (_ct_size_warning(7801),)


def test_clinicaltrials_without_years_sends_no_filter() -> None:
    assert build_clinicaltrials(_protocol(Limits(), EXERCISE)).filter is None


def test_clinicaltrials_emtree_is_noted() -> None:
    concept = Concept(
        element="Population", label="d", free_text=("diabetes",), emtree=("diabetes mellitus",)
    )
    query = build_clinicaltrials(_protocol(Limits(), concept))
    assert query.notes == ("d: Emtree headings not used in ClinicalTrials.gov",)
    assert query.warnings == ()


def test_clinicaltrials_note_lists_every_truncated_term() -> None:
    concept = Concept(element="Outcome", label="o", free_text=("glucose", "glycaem*", "glycem*"))
    note = build_clinicaltrials(_protocol(Limits(), concept)).notes[0]
    assert note == _ct_note("o", "glycaem*, glycem*")


# ------------------------------------------------------------------------- arXiv
# Checked live (December 2026): arXiv matches word stems and applies '*' to stemmed index
# terms, so 'hospital*' finds 92 records against 4,741 for 'hospital'; '*' inside a
# phrase is ignored ("language model*" = "language model") or matches nothing
# ("physical activit*": 0).

ARXIV_STEM_NOTE = (
    "arXiv matches word stems ('transformer' also finds 'transforms'): results are "
    "broader than the search string"
)
ARXIV_PHRASE_NOTE = (
    "Truncated phrase 'physical activit*' searched as the phrase 'physical activit': arXiv "
    "ignores truncation inside phrases; add the full word forms you need"
)


def test_arxiv_full() -> None:
    query = build_arxiv(_protocol(Limits(year_from=2010, year_to=2024, languages=("english",))))
    assert query.search_query == (
        '(ti:"type 2 diabetes" OR abs:"type 2 diabetes" OR ti:T2DM OR abs:T2DM) AND '
        '(ti:exercise OR abs:exercise OR ti:"physical activit" OR abs:"physical activit") '
        "AND submittedDate:[201001010000 TO 202412312359]"
    )
    assert query.notes == (
        "type 2 diabetes: MeSH/Emtree headings not used in arXiv (free text only)",
        ARXIV_PHRASE_NOTE,
        "Year limit applied to the date the first version was submitted to arXiv",
        "Language limit not applied: arXiv has no language field",
        ARXIV_STEM_NOTE,
    )


def test_arxiv_truncated_word_is_sent_with_and_without_the_wildcard() -> None:
    concept = Concept(element="Population", label="kids", free_text=("child*",))
    query = build_arxiv(_protocol(None, concept))
    assert query.search_query == "(ti:child* OR abs:child* OR ti:child OR abs:child)"
    assert query.notes == (
        "Truncated term 'child*' searched as 'child*' and 'child': arXiv truncation is "
        "unreliable (its index is stemmed); add the full word forms you need",
        ARXIV_STEM_NOTE,
    )


def test_arxiv_hyphenated_word_is_quoted() -> None:
    concept = Concept(element="Population", label="p", free_text=("non-insulin-dependent",))
    query = build_arxiv(_protocol(None, concept))
    assert query.search_query == '(ti:"non-insulin-dependent" OR abs:"non-insulin-dependent")'
    assert query.notes == (ARXIV_STEM_NOTE,)


def test_arxiv_open_year_ranges() -> None:
    since = build_arxiv(_protocol(Limits(year_from=2023), DIABETES))
    until = build_arxiv(_protocol(Limits(year_to=2020), DIABETES))
    assert since.search_query.endswith(" AND submittedDate:[202301010000 TO 999912312359]")
    assert until.search_query.endswith(" AND submittedDate:[199101010000 TO 202012312359]")


# ------------------------------------------------------------- Semantic Scholar
# Checked live (December 2026): '+' AND, '|' OR, quoted phrases, trailing '*' and
# parentheses work; '*' inside a phrase finds almost nothing ("physical therap*": 1, also
# with proximity ~0 or ~1), but phrases are stemmed: "code assistant" and "code assistants"
# both find 671 papers, where (code + assistant*) finds 4,553.

S2_PHRASE_NOTE = (
    "Semantic Scholar cannot truncate inside a phrase: 'physical activit*' searched as the "
    "phrase \"physical activit\" with its stemmed forms (plurals, verb forms); if 'activit' "
    "is not a whole word, add the full word forms you need"
)


def test_semantic_scholar_full() -> None:
    limits = Limits(year_from=2010, year_to=2024, languages=("english",))
    query = build_semantic_scholar(_protocol(limits))
    assert query.query == '("type 2 diabetes" | T2DM) + (exercise | "physical activit")'
    assert query.year == "2010-2024"
    assert query.notes == (
        "type 2 diabetes: MeSH/Emtree headings not used in Semantic Scholar (free text only)",
        S2_PHRASE_NOTE,
        "Language limit not applied: Semantic Scholar has no language filter",
    )


def test_semantic_scholar_open_year_ranges_and_no_limits() -> None:
    since = build_semantic_scholar(_protocol(Limits(year_from=2023), EXERCISE))
    until = build_semantic_scholar(_protocol(Limits(year_to=2020), EXERCISE))
    none = build_semantic_scholar(_protocol(None, EXERCISE))
    assert (since.year, until.year, none.year) == ("2023-", "-2020", None)
    assert none.notes == (S2_PHRASE_NOTE,)


def test_semantic_scholar_truncated_phrase_of_whole_words_relies_on_stemming() -> None:
    concept = Concept(
        element="Population", label="p", free_text=("code assistant*", "AI-assisted program*")
    )
    query = build_semantic_scholar(_protocol(None, concept))
    assert query.query == '("code assistant" | "AI-assisted program")'
    assert len(query.notes) == 2


def test_semantic_scholar_hyphenated_word_is_quoted() -> None:
    concept = Concept(
        element="Population", label="p", free_text=("non-insulin-dependent", "non-insulin*")
    )
    query = build_semantic_scholar(_protocol(None, concept))
    assert query.query == '("non-insulin-dependent" | non-insulin*)'


def test_arxiv_truncated_hyphenated_word_is_not_quoted() -> None:
    concept = Concept(element="Population", label="p", free_text=("non-insulin*",))
    query = build_arxiv(_protocol(None, concept))
    assert query.search_query == (
        "(ti:non-insulin* OR abs:non-insulin* OR ti:non-insulin OR abs:non-insulin)"
    )


def test_semantic_scholar_note_names_the_last_word_as_root() -> None:
    concept = Concept(
        element="Population", label="p", free_text=("low molecular weight heparin*", "pdf LaTeX*")
    )
    query = build_semantic_scholar(_protocol(None, concept))
    assert query.query == '("low molecular weight heparin" | "pdf LaTeX")'
    assert query.notes[0] == (
        "Semantic Scholar cannot truncate inside a phrase: 'low molecular weight heparin*' "
        'searched as the phrase "low molecular weight heparin" with its stemmed forms '
        "(plurals, verb forms); if 'heparin' is not a whole word, add the full word forms "
        "you need"
    )


# ------------------------------------------------------------- arXiv length limit


def _long_protocol(population: int, intervention: int) -> Protocol:
    def concept(element: str, prefix: str, n: int) -> Concept:
        terms = tuple(f"{prefix} long phrase number {i}" for i in range(n))
        return Concept(element=element, label=prefix, free_text=terms)

    return Protocol(
        title="t",
        framework=Framework.PICO,
        concepts=(
            concept("Population", "alpha", population),
            concept("Intervention", "beta", intervention),
        ),
        limits=Limits(year_from=2021, year_to=2026),
    )


def test_short_arxiv_query_is_sent_as_one_request() -> None:
    query = build_arxiv(_protocol(Limits(), EXERCISE))
    assert query.parts == (query.search_query,)
    assert not any("split" in n for n in query.notes)


def test_long_arxiv_query_is_split_into_requests_under_the_limit() -> None:
    query = build_arxiv(_long_protocol(40, 40))
    assert len(query.parts) > 1
    assert all(len(quote(p, safe="")) <= ARXIV_MAX_QUERY_BYTES for p in query.parts)
    assert len(quote(query.search_query, safe="")) > ARXIV_MAX_QUERY_BYTES
    # Every part keeps the year limit and searches one chunk of each concept: together the
    # parts cover every pair of terms the full query covers, and nothing else.
    for part in query.parts:
        assert part.endswith("AND submittedDate:[202101010000 TO 202612312359]")
    pairs = {
        (a, b)
        for part in query.parts
        for a in range(40)
        if f'ti:"alpha long phrase number {a}"' in part
        for b in range(40)
        if f'ti:"beta long phrase number {b}"' in part
    }
    assert pairs == {(a, b) for a in range(40) for b in range(40)}
    assert (
        f"Query split into {len(query.parts)} requests to stay under the arXiv URL length "
        "limit; their results are merged"
    ) in query.notes


def test_arxiv_budget_leaves_room_for_the_rest_of_the_request_line() -> None:
    assert ARXIV_MAX_QUERY_BYTES == 3800  # arXiv refuses request lines over 4094 bytes


def test_a_single_term_too_long_for_one_request_is_refused() -> None:
    concept = Concept(element="Population", label="p", free_text=("x" * 4000,))
    with pytest.raises(ValueError, match=r"^An arXiv search term is too long for one request$"):
        build_arxiv(_protocol(Limits(), concept))


def test_query_of_exactly_the_budget_is_sent_whole_and_one_byte_more_is_split() -> None:
    # Encoded: 52 bytes of syntax plus each term twice (ti: and abs:): 52 + 2 * 1874 = 3800.
    at_limit = Concept(element="Population", label="p", free_text=("x" * 937, "y" * 937))
    over = Concept(element="Population", label="p", free_text=("x" * 937, "y" * 938))
    assert len(build_arxiv(_protocol(Limits(), at_limit)).parts) == 1
    assert len(build_arxiv(_protocol(Limits(), over)).parts) == 2


def test_query_split_in_two_is_noted() -> None:
    query = build_arxiv(_long_protocol(34, 1))
    assert len(query.parts) == 2
    assert (
        "Query split into 2 requests to stay under the arXiv URL length limit; their results "
        "are merged"
    ) in query.notes


def test_openalex_authors_filter_with_several_and_unknown_languages() -> None:
    limits = Limits(languages=("english", "german", "klingon"))
    query = build_openalex_authors(_protocol(limits), ["A1"])
    assert query.filter == "author.id:A1,language:en|de"
    assert query.notes == ("Language 'klingon' has no known code: limit not applied",)
