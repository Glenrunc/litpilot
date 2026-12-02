import codecs

import pytest

from sysrev_search.domain.protocol import Concept, Framework, Limits, Protocol, ProtocolError
from sysrev_search.entrypoints.web.forms import (
    ConceptFields,
    ProtocolFields,
    decode_upload,
    protocol_from_fields,
)

FORM = {
    "title": "HIIT in T2D",
    "framework": "PICO",
    "year_from": " 2015 ",
    "year_to": "",
    "languages": "english, french;german",
    "c10_label": "ignored blank concept",
    "c10_free_text": "x",
    "c0_element": "Population",
    "c0_label": "type 2 diabetes",
    "c0_free_text": "type 2 diabetes\n\n  T2DM  \n",
    "c0_mesh": "Diabetes Mellitus, Type 2",
    "c0_emtree": "",
    "c1_element": "Intervention",
    "c1_label": "",
    "c1_free_text": " ",
    "c2_element": "Intervention",
    "c2_label": "HIIT",
    "c2_free_text": "HIIT\nhigh intensity interval training",
    "_action": "/reviews",
}


def test_from_form_orders_concepts_numerically() -> None:
    fields = ProtocolFields.from_form(FORM)
    assert [c.label for c in fields.concepts] == [
        "type 2 diabetes",
        "",
        "HIIT",
        "ignored blank concept",
    ]
    assert fields.concepts[3].element == ""


def test_protocol_from_fields_skips_blank_concepts_and_parses_limits() -> None:
    form = {k: v for k, v in FORM.items() if not k.startswith("c10")}
    protocol = protocol_from_fields(ProtocolFields.from_form(form))
    assert protocol == Protocol(
        title="HIIT in T2D",
        framework=Framework.PICO,
        concepts=(
            Concept(
                element="Population",
                label="type 2 diabetes",
                free_text=("type 2 diabetes", "T2DM"),
                mesh=("Diabetes Mellitus, Type 2",),
            ),
            Concept(
                element="Intervention",
                label="HIIT",
                free_text=("HIIT", "high intensity interval training"),
            ),
        ),
        limits=Limits(year_from=2015, languages=("english", "french", "german")),
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("year_from", "2015a", "First year must be a year such as 2010, not '2015a'"),
        ("year_to", "last", "Last year must be a year such as 2010, not 'last'"),
        ("framework", "PECO", "Choose a framework: PICO, PICOC, PCC or SPIDER"),
    ],
)
def test_invalid_fields_give_readable_messages(field: str, value: str, message: str) -> None:
    form = {**FORM, field: value}
    with pytest.raises(ProtocolError) as exc_info:
        protocol_from_fields(ProtocolFields.from_form(form))
    assert str(exc_info.value) == message


def test_concept_element_from_another_framework_is_rejected() -> None:
    form = {**FORM, "framework": "PCC"}
    with pytest.raises(ProtocolError, match="not part of PCC"):
        protocol_from_fields(ProtocolFields.from_form(form))


def test_missing_fields_default_to_blank_pico() -> None:
    fields = ProtocolFields.from_form({})
    assert fields == ProtocolFields(framework="PICO", concepts=())


def test_from_protocol_round_trips() -> None:
    protocol = Protocol(
        title="t",
        framework=Framework.SPIDER,
        concepts=(
            Concept(
                element="Sample",
                label="nurses",
                free_text=("nurse*", "midwi*"),
                mesh=("Nurses",),
                emtree=("nurse",),
            ),
        ),
        limits=Limits(year_from=2000, year_to=2020, languages=("english", "french")),
    )
    fields = ProtocolFields.from_protocol(protocol)
    assert (fields.year_from, fields.year_to, fields.languages, fields.concepts[0].free_text) == (
        "2000",
        "2020",
        "english, french",
        "nurse*\nmidwi*",
    )
    assert protocol_from_fields(fields) == protocol


def test_from_protocol_without_years() -> None:
    protocol = Protocol(
        title="t", framework=Framework.PICO, concepts=(Concept("Population", "p", ("x",)),)
    )
    fields = ProtocolFields.from_protocol(protocol)
    assert (fields.year_from, fields.year_to, fields.languages) == ("", "", "")


@pytest.mark.parametrize(
    ("framework", "elements"),
    [
        ("PICO", ("Population", "Intervention")),
        ("PCC", ("Population", "Concept")),
        ("SPIDER", ("Sample", "Phenomenon of Interest")),
    ],
)
def test_blank_form_starts_with_two_concepts(framework: str, elements: tuple[str, str]) -> None:
    fields = ProtocolFields.blank_for(framework)
    assert (fields.framework, tuple(c.element for c in fields.concepts)) == (framework, elements)


def test_unknown_framework_shows_pico_elements() -> None:
    assert ProtocolFields(framework="nope").elements == (
        "Population",
        "Intervention",
        "Comparator",
        "Outcome",
    )


def test_added_concept_uses_first_unused_element() -> None:
    fields = ProtocolFields.blank_for("PICO").with_concept_added()
    assert [c.element for c in fields.concepts] == ["Population", "Intervention", "Comparator"]


def test_added_concept_falls_back_to_first_element_when_all_used() -> None:
    fields = ProtocolFields(
        framework="PCC",
        concepts=tuple(ConceptFields(element=e) for e in ("Population", "Concept", "Context")),
    )
    assert fields.with_concept_added().concepts[-1] == ConceptFields(element="Population")


def test_removed_concept() -> None:
    fields = ProtocolFields.from_form(FORM).with_concept_removed(1)
    assert [c.label for c in fields.concepts] == [
        "type 2 diabetes",
        "HIIT",
        "ignored blank concept",
    ]


def test_removing_out_of_range_index_changes_nothing() -> None:
    fields = ProtocolFields.from_form(FORM)
    assert fields.with_concept_removed(9) == fields


@pytest.mark.parametrize(
    "concept",
    [
        ConceptFields(element="Population"),
        ConceptFields(label=" ", free_text="\n", mesh="", emtree=""),
    ],
)
def test_blank_concept(concept: ConceptFields) -> None:
    assert concept.blank is True


@pytest.mark.parametrize("name", ["label", "free_text", "mesh", "emtree"])
def test_concept_with_any_content_is_not_blank(name: str) -> None:
    assert ConceptFields(**{name: "x"}).blank is False


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (codecs.BOM_UTF16_LE + "Müller".encode("utf-16-le"), "Müller"),
        (codecs.BOM_UTF16_BE + "Müller".encode("utf-16-be"), "Müller"),
        (codecs.BOM_UTF8 + "Müller".encode(), "Müller"),
        ("Müller".encode(), "Müller"),
        ("Müller".encode("cp1252"), "Müller"),
        (b"\x81", "�"),
    ],
)
def test_decode_upload(data: bytes, expected: str) -> None:
    assert decode_upload(data) == expected


def test_from_form_defaults_missing_concept_fields_to_empty() -> None:
    fields = ProtocolFields.from_form({"c0_label": "only a label", "c0_emtree": "nurse"})
    assert fields.concepts == (ConceptFields(label="only a label", emtree="nurse"),)


def test_from_protocol_joins_several_headings_one_per_line() -> None:
    concept = Concept(
        "Sample", "s", ("nurse*",), mesh=("Nurses", "Midwifery"), emtree=("nurse", "midwife")
    )
    protocol = Protocol(title="t", framework=Framework.SPIDER, concepts=(concept,))
    fields = ProtocolFields.from_protocol(protocol)
    assert (fields.concepts[0].mesh, fields.concepts[0].emtree) == (
        "Nurses\nMidwifery",
        "nurse\nmidwife",
    )
