from collections.abc import Callable

import pytest

from sysrev_search.domain.protocol import (
    FRAMEWORK_ELEMENTS,
    Concept,
    Framework,
    Limits,
    Protocol,
    ProtocolError,
    validate_free_text,
    validate_heading,
)
from sysrev_search.domain.query import Database, build_search

# ------------------------------------------------------------------ free-text terms


def test_free_text_collapses_whitespace() -> None:
    assert validate_free_text("  heart   attack ") == "heart attack"


@pytest.mark.parametrize("term", ["child*", "physical activit*", "heart attack*"])
def test_free_text_accepts_trailing_truncation(term: str) -> None:
    assert validate_free_text(term) == term


def test_free_text_accepts_four_character_truncation_root() -> None:
    assert validate_free_text("chil*") == "chil*"


def test_free_text_rejects_three_character_truncation_root() -> None:
    with pytest.raises(ProtocolError, match="shorter than 4"):
        validate_free_text("chi*")


@pytest.mark.parametrize("term", ["wom*n", "*child", "child**"])
def test_free_text_rejects_non_trailing_truncation(term: str) -> None:
    with pytest.raises(ProtocolError, match="only allowed at a word end"):
        validate_free_text(term)


@pytest.mark.parametrize(
    "term", ['"heart"', "alzheimer's", "a(b)", "x[tiab]", "ti:heart", "wom?n", "{a}"]
)
def test_free_text_rejects_reserved_characters(term: str) -> None:
    with pytest.raises(ProtocolError, match="reserved character"):
        validate_free_text(term)


@pytest.mark.parametrize("term", ["cats and dogs", "heart OR lung", "not this", "a NEXT b"])
def test_free_text_rejects_operator_words(term: str) -> None:
    with pytest.raises(ProtocolError, match="search operator"):
        validate_free_text(term)


@pytest.mark.parametrize("term", ["", "   "])
def test_free_text_rejects_empty(term: str) -> None:
    with pytest.raises(ProtocolError, match="must not be empty"):
        validate_free_text(term)


def test_heading_keeps_commas() -> None:
    assert validate_heading("Diabetes Mellitus, Type 2") == "Diabetes Mellitus, Type 2"


def test_heading_rejects_truncation() -> None:
    with pytest.raises(ProtocolError, match="truncation"):
        validate_heading("Diabet*")


# ------------------------------------------------------------------------- concept


def test_concept_normalises_terms_and_label() -> None:
    concept = Concept(
        element="Population",
        label="  adults ",
        free_text=(" adult*  ",),
        mesh=("Adult ",),
        emtree=(" adult",),
    )
    assert (concept.label, concept.free_text, concept.mesh, concept.emtree) == (
        "adults",
        ("adult*",),
        ("Adult",),
        ("adult",),
    )


def test_concept_requires_free_text() -> None:
    with pytest.raises(ProtocolError, match="at least one free-text term"):
        Concept(element="Population", label="adults", free_text=(), mesh=("Adult",))


def test_concept_requires_label() -> None:
    with pytest.raises(ProtocolError, match="label must not be empty"):
        Concept(element="Population", label=" ", free_text=("adult*",))


def test_concept_validates_headings() -> None:
    with pytest.raises(ProtocolError, match="Heading"):
        Concept(element="Population", label="a", free_text=("adult*",), emtree=("x:y",))


# -------------------------------------------------------------------------- limits


def test_limits_lowercases_languages() -> None:
    assert Limits(languages=(" English", "FRENCH")).languages == ("english", "french")


def test_limits_accepts_single_year_range() -> None:
    limits = Limits(year_from=2020, year_to=2020)
    assert (limits.year_from, limits.year_to) == (2020, 2020)


def test_limits_rejects_inverted_years() -> None:
    with pytest.raises(ProtocolError, match="after year_to"):
        Limits(year_from=2021, year_to=2020)


def test_limits_rejects_multi_word_language() -> None:
    with pytest.raises(ProtocolError, match="single word"):
        Limits(languages=("old english",))


# ------------------------------------------------------------------------ protocol


def _concept(element: str = "Population") -> Concept:
    return Concept(element=element, label="adults", free_text=("adult*",))


def test_protocol_rejects_element_outside_framework() -> None:
    with pytest.raises(ProtocolError, match="not part of PCC"):
        Protocol(title="t", framework=Framework.PCC, concepts=(_concept("Intervention"),))


def test_picoc_has_kitchenhams_five_elements_including_context() -> None:
    # PICOC (Petticrew and Roberts), the framework of software-engineering reviews.
    assert FRAMEWORK_ELEMENTS[Framework.PICOC] == (
        "Population",
        "Intervention",
        "Comparison",
        "Outcome",
        "Context",
    )
    protocol = Protocol(title="t", framework=Framework("PICOC"), concepts=(_concept("Context"),))
    assert protocol.to_dict()["framework"] == "PICOC"


def test_protocol_allows_subset_of_elements() -> None:
    protocol = Protocol(title="t", framework=Framework.PICO, concepts=(_concept(),))
    assert [c.element for c in protocol.concepts] == ["Population"]


def test_protocol_requires_concepts() -> None:
    with pytest.raises(ProtocolError, match="at least one concept"):
        Protocol(title="t", framework=Framework.PICO, concepts=())


def test_protocol_requires_title() -> None:
    with pytest.raises(ProtocolError, match="title must not be empty"):
        Protocol(title="  ", framework=Framework.PICO, concepts=(_concept(),))


def test_protocol_default_limits_are_empty() -> None:
    protocol = Protocol(title="t", framework=Framework.PICO, concepts=(_concept(),))
    assert protocol.limits == Limits(year_from=None, year_to=None, languages=())


EXAMPLE_DICT = {
    "title": "Exercise for type 2 diabetes",
    "framework": "PICO",
    "concepts": [
        {
            "element": "Population",
            "label": "type 2 diabetes",
            "free_text": ["type 2 diabetes", "T2DM"],
            "mesh": ["Diabetes Mellitus, Type 2"],
            "emtree": ["non insulin dependent diabetes mellitus"],
        },
        {
            "element": "Intervention",
            "label": "exercise",
            "free_text": ["exercise"],
            "mesh": [],
            "emtree": [],
        },
    ],
    "limits": {"year_from": 2010, "year_to": None, "languages": ["english"]},
}


def test_from_dict_builds_expected_protocol() -> None:
    protocol = Protocol.from_dict(EXAMPLE_DICT)
    assert protocol == Protocol(
        title="Exercise for type 2 diabetes",
        framework=Framework.PICO,
        concepts=(
            Concept(
                element="Population",
                label="type 2 diabetes",
                free_text=("type 2 diabetes", "T2DM"),
                mesh=("Diabetes Mellitus, Type 2",),
                emtree=("non insulin dependent diabetes mellitus",),
            ),
            Concept(element="Intervention", label="exercise", free_text=("exercise",)),
        ),
        limits=Limits(year_from=2010, languages=("english",)),
    )


def test_to_dict_round_trips() -> None:
    assert Protocol.from_dict(EXAMPLE_DICT).to_dict() == EXAMPLE_DICT


def test_from_dict_defaults_optional_fields() -> None:
    data = {
        "title": "t",
        "framework": "PCC",
        "concepts": [{"element": "Context", "label": "c", "free_text": ["hospital*"]}],
    }
    protocol = Protocol.from_dict(data)
    assert (protocol.concepts[0].mesh, protocol.limits) == ((), Limits())


@pytest.mark.parametrize(
    "data",
    [
        {"framework": "PICO", "concepts": []},
        {"title": "t", "framework": "FOO", "concepts": []},
        {"title": "t", "framework": "PICO", "concepts": [{"label": "x"}]},
        {"title": "t", "framework": "PICO", "concepts": None},
    ],
)
def test_from_dict_rejects_malformed_data(data: dict[str, object]) -> None:
    with pytest.raises(ProtocolError, match="Invalid protocol data"):
        Protocol.from_dict(data)


def test_from_dict_reports_validation_errors_unchanged() -> None:
    data = {
        "title": "t",
        "framework": "PICO",
        "concepts": [{"element": "Population", "label": "x", "free_text": ["chi*"]}],
    }
    with pytest.raises(ProtocolError, match="shorter than 4"):
        Protocol.from_dict(data)


# ------------------------------------------------- checks after the first word, exact messages


@pytest.mark.parametrize("term", ["heart att*", "physical wom*n"])
def test_free_text_checks_truncation_on_every_word(term: str) -> None:
    with pytest.raises(ProtocolError, match=r"Free-text term '.*'"):
        validate_free_text(term)


def test_protocol_normalises_title() -> None:
    protocol = Protocol(
        title="  Exercise   and T2D ", framework=Framework.PICO, concepts=(_concept(),)
    )
    assert protocol.title == "Exercise and T2D"


def _message(exc_info: pytest.ExceptionInfo[ProtocolError]) -> str:
    return str(exc_info.value)


def test_operator_message_is_exact() -> None:
    with pytest.raises(ProtocolError) as exc_info:
        validate_free_text("cats and dogs")
    assert _message(exc_info) == (
        "Free-text term 'cats and dogs' contains the search operator 'and'; "
        "split it into separate terms"
    )


def test_reserved_character_message_names_free_text() -> None:
    with pytest.raises(ProtocolError) as exc_info:
        validate_free_text("a(b)")
    assert _message(exc_info) == (
        "Free-text term 'a(b)' contains a reserved character: \"'()[]{}:?"
    )


def test_reserved_character_message_names_heading() -> None:
    with pytest.raises(ProtocolError) as exc_info:
        validate_heading("a:b")
    assert _message(exc_info) == "Heading 'a:b' contains a reserved character: \"'()[]{}:?"


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (
            lambda: Concept(element="Population", label=" ", free_text=("adult*",)),
            "Concept label must not be empty",
        ),
        (
            lambda: Protocol(title=" ", framework=Framework.PICO, concepts=(_concept(),)),
            "Protocol title must not be empty",
        ),
        (
            lambda: Protocol(title="t", framework=Framework.PICO, concepts=()),
            "Protocol needs at least one concept",
        ),
        (
            lambda: Protocol(title="t", framework=Framework.PCC, concepts=(_concept("Outcome"),)),
            "Element 'Outcome' is not part of PCC; expected one of Population, Concept, Context",
        ),
    ],
)
def test_validation_messages_are_exact(build: Callable[[], object], expected: str) -> None:
    with pytest.raises(ProtocolError) as exc_info:
        build()
    assert _message(exc_info) == expected


# ---------------------------------------- bug: official MeSH headings contain "and"


@pytest.mark.parametrize(
    "heading",
    ["Sleep Initiation and Maintenance Disorders", "Head and Neck Neoplasms", "Not Applicable"],
)
def test_heading_may_contain_operator_words(heading: str) -> None:
    assert validate_heading(heading) == heading


def test_heading_with_and_renders_quoted_in_every_syntax() -> None:
    concept = Concept(
        element="Population",
        label="insomnia",
        free_text=("insomni*",),
        mesh=("Sleep Initiation and Maintenance Disorders",),
        emtree=("sleep disorder and insomnia",),
    )
    protocol = Protocol(title="t", framework=Framework.PICO, concepts=(concept,))
    assert build_search(protocol, Database.PUBMED).query == (
        '("Sleep Initiation and Maintenance Disorders"[Mesh] OR insomni*[tiab])'
    )
    assert build_search(protocol, Database.EMBASE).query == (
        "('sleep disorder and insomnia'/exp OR (insomni*):ti,ab,kw)"
    )
    assert build_search(protocol, Database.COCHRANE).query == (
        '([mh "Sleep Initiation and Maintenance Disorders"] OR (insomni*):ti,ab,kw)'
    )
