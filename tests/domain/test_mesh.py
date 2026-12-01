import pytest

from sysrev_search.domain.mesh import MeshSuggestion, free_text_synonyms, mesh_query_text


def _suggestion(heading: str, *entry_terms: str) -> MeshSuggestion:
    return MeshSuggestion(heading=heading, ui="D1", scope_note=None, entry_terms=entry_terms)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("type 2 diabetes", "type 2 diabetes"),
        ('"blue light"[tiab] (lens)', "blue light tiab lens"),
        ("  many   spaces ", "many spaces"),
        ('"[]()', None),
        ("", None),
    ],
)
def test_mesh_query_text_strips_query_syntax(text: str, expected: str | None) -> None:
    assert mesh_query_text(text) == expected


def test_heading_and_plain_entry_terms_become_synonyms() -> None:
    suggestion = _suggestion("Melatonin", "N-Acetyl-5-methoxytryptamine", "Melatonin, Pineal")
    assert free_text_synonyms(suggestion) == ("Melatonin", "N-Acetyl-5-methoxytryptamine")


def test_inverted_and_invalid_terms_are_dropped() -> None:
    suggestion = _suggestion(
        "Diabetes Mellitus, Type 2",
        "NIDDM",
        "MODY (Maturity-onset diabetes of the young)",
        "Exercise and Diet",
        "Type 2 Diabetes",
    )
    assert free_text_synonyms(suggestion) == ("NIDDM", "Type 2 Diabetes")


def test_terms_already_present_are_skipped_ignoring_case() -> None:
    suggestion = _suggestion("Type 2 Diabetes", "NIDDM", "Type 2 Diabetes Mellitus")
    assert free_text_synonyms(suggestion, existing=["type 2 diabetes", "niddm"]) == (
        "Type 2 Diabetes Mellitus",
    )


def test_duplicate_entry_terms_are_kept_once() -> None:
    suggestion = _suggestion("Stroke", "stroke", "Brain  Attack", "brain attack")
    assert free_text_synonyms(suggestion) == ("Stroke", "Brain Attack")
