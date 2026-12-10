import pytest

from litpilot.domain.phrases import mentions_any, passes_checks
from litpilot.domain.record import Record


@pytest.mark.parametrize(
    ("text", "term", "expected"),
    [
        ("Spontaneous thoughts during reading", "spontaneous thought*", True),
        ("spontaneous thought", "spontaneous thought*", True),
        ("Spontaneous activity is thought to rise", "spontaneous thought*", False),
        ("thoughts were spontaneous", "spontaneous thought*", False),  # order matters
        ("spontaneous  \n thoughts", "spontaneous thought*", True),  # any spacing
        ("Off-task thinking", "off-task", True),
        ("off task thinking", "off-task", True),
        ("offtask", "off-task", False),
        ("Inhaled corticosteroids", "inhaled corticosteroid*", True),
        ("Inhaled anti-inflammatory corticosteroids", "inhaled corticosteroid*", False),
        ("central venous catheterisation", "central venous catheter*", True),
        ("Pédiatrie", "pediatri*", True),  # accents are ignored
        ("a hospitalised child", "hospital*", True),
        ("the inhospitable ward", "hospital*", False),  # a word's start, not its middle
        ("mind wandering", "mind wandering", True),
        ("mind wanderings", "mind wandering", False),  # no '*': the word as written
        ("TUT", "TUT", True),
    ],
)
def test_a_term_is_found_as_written(text: str, term: str, expected: bool) -> None:
    assert mentions_any(text, [term]) is expected


def test_any_of_a_concepts_terms_is_enough() -> None:
    assert mentions_any("Task-unrelated thoughts", ["mind wandering", "task-unrelated thought*"])
    assert not mentions_any("Unrelated words", ["mind wandering", "task-unrelated thought*"])


def test_a_term_without_letters_or_digits_never_matches() -> None:
    assert not mentions_any("anything at all", ["*", "--"])


def test_a_record_passes_when_every_checked_concept_occurs_in_title_or_abstract() -> None:
    record = Record(
        "europepmc",
        "MED:1",
        "Spontaneous thoughts in adults",
        abstract="We recorded EEG while participants read.",
    )
    assert passes_checks(record, [["spontaneous thought*"], ["EEG", "electroencephalograph*"]])
    assert not passes_checks(record, [["spontaneous thought*"], ["fMRI"]])
    assert passes_checks(record, [])  # nothing to check


def test_a_record_without_abstract_is_checked_on_its_title() -> None:
    record = Record("europepmc", "MED:2", "Spontaneous thoughts")
    assert passes_checks(record, [["spontaneous thought*"]])


def test_a_phrase_never_spans_the_title_and_the_abstract() -> None:
    record = Record("europepmc", "MED:3", "Waves at rest, spontaneous", abstract="Thoughts on EEG.")
    assert not passes_checks(record, [["spontaneous thought*"]])
