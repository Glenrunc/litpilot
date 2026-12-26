import re
from typing import Any

import pytest

from litpilot.domain.screening import Verdict
from litpilot.domain.screening_prompt import (
    ABSTRACT_ONLY,
    MAX_TEXT_CHARS,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    PriorDecision,
    QuoteNotFoundError,
    RecordText,
    ReplyError,
    build_abstract_prompt,
    build_full_text_prompt,
    build_prompt,
    full_text_schema,
    parse_full_text_reply,
    parse_partial_reply,
    parse_reply,
    quote_found,
    reply_schema,
)

CRITERIA = "Include: studies on AI coding assistants that protect customer data."
ONE = RecordText(
    "openalex:W1", "Redacting secrets before prompting", "We redact.", 2025, "ICSE", ("privacy",)
)
TWO = RecordText("arxiv:2401.1", "A compiler for GPUs", None, None, None, ())


def test_prompt_version_and_system_prompt_are_fixed() -> None:
    assert PROMPT_VERSION == "screening-v1"
    assert "independent reviewer" in SYSTEM_PROMPT
    assert "Category: detail" in SYSTEM_PROMPT


def test_prompt_gives_criteria_and_every_record_field() -> None:
    prompt = build_prompt("title and abstract", CRITERIA, [ONE, TWO])
    assert prompt == (
        "Stage: title and abstract screening.\n\n"
        "Eligibility criteria:\n"
        "Include: studies on AI coding assistants that protect customer data.\n\n"
        "Records (decide on every one):\n\n"
        "record_id: openalex:W1\n"
        "title: Redacting secrets before prompting\n"
        "year: 2025\n"
        "journal: ICSE\n"
        "keywords: privacy\n"
        "abstract: We redact.\n\n"
        "record_id: arxiv:2401.1\n"
        "title: A compiler for GPUs\n"
        "year: unknown\n"
        "journal: unknown\n"
        "keywords: none\n"
        "abstract: (no abstract)\n"
    )


def test_resolver_prompt_shows_both_passes() -> None:
    priors = {
        "openalex:W1": [
            PriorDecision("first", Verdict.INCLUDE, "Fits: redaction tool"),
            PriorDecision("second", Verdict.EXCLUDE, "Wrong population: no assistant"),
        ]
    }
    prompt = build_prompt("title and abstract", CRITERIA, [ONE], priors)
    assert prompt.endswith(
        "abstract: We redact.\n"
        "first reviewer: include (Fits: redaction tool)\n"
        "second reviewer: exclude (Wrong population: no assistant)\n"
        "\nThe two reviewers disagreed on these records: settle each one.\n"
    )


def test_reply_schema_restricts_ids_and_decisions() -> None:
    schema = reply_schema(["a:1", "b:2"])
    item = schema["properties"]["decisions"]["items"]
    assert item["properties"]["record_id"]["enum"] == ["a:1", "b:2"]
    assert item["properties"]["decision"]["enum"] == ["include", "exclude"]
    assert item["properties"]["reason"]["minLength"] == 1
    assert item["required"] == ["record_id", "decision", "reason"]
    assert schema["required"] == ["decisions"]


def _reply(*rows: tuple[str, str, str]) -> dict[str, Any]:
    return {"decisions": [{"record_id": i, "decision": d, "reason": r} for i, d, r in rows]}


def test_parse_reply_returns_one_entry_per_expected_record() -> None:
    reply = _reply(("b:2", "exclude", " Wrong topic: compilers "), ("a:1", "include", "Fits"))
    assert parse_reply(reply, ["a:1", "b:2"]) == [
        ("b:2", Verdict.EXCLUDE, "Wrong topic: compilers"),
        ("a:1", Verdict.INCLUDE, "Fits"),
    ]


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ("not json", "Reply is not a JSON object with a decisions list"),
        ({"decisions": "x"}, "Reply is not a JSON object with a decisions list"),
        ({"decisions": ["x"]}, "Decision 1 is not an object"),
        (_reply(("a:1", "include", "ok")), "No decision for b:2"),
        (
            _reply(("a:1", "include", "ok"), ("a:1", "exclude", "x"), ("b:2", "include", "y")),
            "Two decisions for a:1",
        ),
        (
            _reply(("a:1", "include", "ok"), ("b:2", "include", "y"), ("c:3", "include", "z")),
            "Unexpected record c:3",
        ),
        (_reply(("a:1", "maybe", "ok"), ("b:2", "include", "y")), "Decision 'maybe' for a:1"),
        (_reply(("a:1", "include", "  "), ("b:2", "include", "y")), "No reason for a:1"),
    ],
)
def test_parse_reply_refuses_anything_but_one_valid_decision_per_record(
    reply: object, message: str
) -> None:
    with pytest.raises(ReplyError) as exc_info:
        parse_reply(reply, ["a:1", "b:2"])
    assert str(exc_info.value).startswith(message)


def test_reply_schema_in_full() -> None:
    assert reply_schema(["a:1"]) == {
        "type": "object",
        "properties": {
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "record_id": {"type": "string", "enum": ["a:1"]},
                        "decision": {"type": "string", "enum": ["include", "exclude"]},
                        "reason": {"type": "string", "minLength": 1},
                    },
                    "required": ["record_id", "decision", "reason"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["decisions"],
        "additionalProperties": False,
    }


def test_keywords_are_comma_separated() -> None:
    record = RecordText("a:1", "T", "A", 2024, "J", ("privacy", "LLM"))
    assert "keywords: privacy, LLM\n" in build_prompt("full text", CRITERIA, [record])


def test_reason_absent_and_several_missing_records() -> None:
    no_reason = {"decisions": [{"record_id": "a:1", "decision": "include"}]}
    with pytest.raises(ReplyError, match=r"^No reason for a:1$"):
        parse_reply(no_reason, ["a:1"])
    with pytest.raises(ReplyError, match=r"^No decision for a:1, b:2$"):
        parse_reply({"decisions": []}, ["a:1", "b:2"])


# ------------------------------------------------------------------------ full text

TEXT = (
    "Introduction\nWe study GitHub Copilot in banks. Customer records are pseudo-\n"
    "nymised before   any prompt is sent, using a local proxy."
)


def test_full_text_prompt_gives_the_whole_text() -> None:
    prompt = build_full_text_prompt(CRITERIA, ONE, TEXT)
    assert prompt == (
        "Stage: full text screening.\n\n"
        "Eligibility criteria:\n"
        "Include: studies on AI coding assistants that protect customer data.\n\n"
        "Record:\n\n"
        "record_id: openalex:W1\n"
        "title: Redacting secrets before prompting\n"
        "year: 2025\n"
        "journal: ICSE\n"
        "keywords: privacy\n"
        "abstract: We redact.\n\n"
        "Full text (extracted from the PDF):\n"
        f"{TEXT}\n\n"
        "Quote, word for word, the passage of the full text your decision rests on.\n"
    )


def test_long_full_texts_are_cut_with_a_mark() -> None:
    prompt = build_full_text_prompt(CRITERIA, ONE, "x" * (MAX_TEXT_CHARS + 10))
    assert "x" * MAX_TEXT_CHARS + "\n[... full text cut here ...]\n" in prompt
    assert "x" * (MAX_TEXT_CHARS + 1) not in prompt


def test_full_text_schema_requires_a_quote() -> None:
    item = full_text_schema("a:1")["properties"]["decisions"]["items"]
    assert item["properties"]["quote"] == {"type": "string", "minLength": 20}
    assert item["required"] == ["record_id", "decision", "reason", "quote"]
    assert item["properties"]["record_id"]["enum"] == ["a:1"]


def _ft_reply(quote: object) -> dict[str, Any]:
    return {
        "decisions": [
            {"record_id": "a:1", "decision": "include", "reason": "Fits: proxy", "quote": quote}
        ]
    }


@pytest.mark.parametrize(
    "quote",
    [
        "Customer records are pseudonymised before any prompt",  # hyphenated at line end
        "customer RECORDS are pseudo-nymised, before any prompt",  # case and punctuation
    ],
)
def test_quote_found_despite_pdf_line_breaks_case_and_punctuation(quote: str) -> None:
    assert parse_full_text_reply(_ft_reply(quote), "a:1", TEXT) == (
        [("a:1", Verdict.INCLUDE, f'Fits: proxy | quote: "{quote}"')],
        [],
    )


@pytest.mark.parametrize(
    ("quote", "message"),
    [
        (
            "Customer records are encrypted before any prompt",
            'Quote for a:1 not found in its full text: "Customer records are encrypted before '
            'any prompt"',
        ),
        ("before any", "Quote for a:1 is shorter than 20 characters"),
        (None, "Quote for a:1 is shorter than 20 characters"),
    ],
)
def test_quote_that_is_not_in_the_text_is_refused(quote: object, message: str) -> None:
    with pytest.raises(ReplyError, match=f"^{re.escape(message)}$"):
        parse_full_text_reply(_ft_reply(quote), "a:1", TEXT)


def test_full_text_reply_without_the_decision_reports_it_left_out() -> None:
    assert parse_full_text_reply({"decisions": []}, "a:1", TEXT) == ([], ["a:1"])
    with pytest.raises(ReplyError, match=r"^Unexpected record z:9$"):
        parse_full_text_reply(_reply(("z:9", "include", "x")), "a:1", TEXT)


def test_quote_is_checked_against_the_whole_text_not_the_cut_prompt() -> None:
    long = "y" * (MAX_TEXT_CHARS + 50) + " the decisive sentence about customer data."
    reply = _ft_reply("the decisive sentence about customer data")
    assert parse_full_text_reply(reply, "a:1", long)[0][0][1] == Verdict.INCLUDE


def test_text_of_exactly_the_maximum_is_not_cut() -> None:
    prompt = build_full_text_prompt(CRITERIA, ONE, "x" * MAX_TEXT_CHARS)
    assert "cut here" not in prompt


def test_full_text_resolver_prompt_shows_both_passes() -> None:
    priors = [
        PriorDecision("first", Verdict.INCLUDE, "Fits: proxy"),
        PriorDecision("second", Verdict.EXCLUDE, "No assistant: generic LLM"),
    ]
    prompt = build_full_text_prompt(CRITERIA, ONE, TEXT, priors)
    assert prompt.startswith("Stage: full text screening.\n")
    assert "first reviewer: include (Fits: proxy)\nsecond reviewer: exclude" in prompt
    assert prompt.endswith(
        "passage of the full text your decision rests on.\n"
        "The two reviewers disagreed on this record: settle it.\n"
    )


def test_quote_of_exactly_twenty_characters_is_accepted() -> None:
    quote = "using a local proxy."
    assert len(quote) == 20
    assert parse_full_text_reply(_ft_reply(quote), "a:1", TEXT)[0][0][0] == "a:1"


def test_partial_reply_returns_the_valid_decisions_and_the_left_out_ids() -> None:
    reply = _reply(("b:2", "exclude", "Wrong topic: x"))
    assert parse_partial_reply(reply, ["a:1", "b:2", "c:3"]) == (
        [("b:2", Verdict.EXCLUDE, "Wrong topic: x")],
        ["a:1", "c:3"],
    )


def test_partial_reply_still_refuses_invalid_decisions() -> None:
    with pytest.raises(ReplyError, match=r"^Unexpected record z:9$"):
        parse_partial_reply(_reply(("z:9", "include", "x")), ["a:1"])


# PDF extraction keeps typographic ligatures and mathematical letters as such.
LIGATURES = (
    "We speci\ufb01cally measure how often an e\ufb00ective \ufb02ow of customer data is "
    "o\ufb03cially masked; the set \U0001d446 of secrets is never sent."
)


@pytest.mark.parametrize(
    "quote",
    [
        "We specifically measure how often an effective flow",  # ﬁ ﬀ ﬂ in the text
        "of customer data is officially masked",  # ﬃ in the text
        "the set S of secrets is never sent",  # mathematical italic S in the text
        "We speci\ufb01cally measure how often",  # the ligature in the quote too
    ],
)
def test_quote_found_despite_ligatures_and_mathematical_letters(quote: str) -> None:
    assert quote_found(quote, LIGATURES)


def test_a_quote_absent_from_a_text_with_ligatures_is_still_refused() -> None:
    assert not quote_found("We specifically measure how rarely", LIGATURES)
    with pytest.raises(ReplyError, match=r'^Quote for a:1 not found in its full text: "'):
        parse_full_text_reply(_ft_reply("the set T of secrets is never sent"), "a:1", LIGATURES)


def test_a_long_rejected_quote_is_cut_at_200_characters_in_the_error() -> None:
    quote = "z" * 250
    with pytest.raises(ReplyError) as failed:
        parse_full_text_reply(_ft_reply(quote), "a:1", TEXT)
    assert str(failed.value) == f'Quote for a:1 not found in its full text: "{"z" * 200}…"'


def test_a_quote_of_exactly_200_characters_is_shown_whole_in_the_error() -> None:
    quote = "z" * 200
    with pytest.raises(ReplyError) as failed:
        parse_full_text_reply(_ft_reply(quote), "a:1", TEXT)
    assert str(failed.value) == f'Quote for a:1 not found in its full text: "{quote}"'


def test_full_text_prompt_asked_again_names_the_quotes_not_found() -> None:
    prompt = build_full_text_prompt(
        CRITERIA, ONE, TEXT, rejected=["an invented sentence here", "another wrong one here"]
    )
    assert prompt.endswith(
        "passage of the full text your decision rests on.\n"
        'Your earlier quote was not found word for word in the full text: "an invented '
        'sentence here".\n'
        'Your earlier quote was not found word for word in the full text: "another wrong one '
        'here".\n'
        "Copy the passage exactly as it is written in the full text above.\n"
    )
    assert "earlier quote" not in build_full_text_prompt(CRITERIA, ONE, TEXT)


# ------------------------------------------------------------- abstract only

TRIAL = RecordText(
    "pubmed:1",
    "Neurofeedback for adult ADHD",
    "We randomised 118 adults with ADHD to EEG neurofeedback, sham or group therapy.",
    2017,
    "Lancet Psychiatry",
    (),
)


def test_abstract_prompt_shows_the_abstract_and_says_the_full_text_is_missing() -> None:
    prompt = build_abstract_prompt(CRITERIA, TRIAL)
    assert prompt.startswith(
        "Stage: full text screening, on the abstract only (full text not obtained).\n\n"
        f"Eligibility criteria:\n{CRITERIA}\n\nRecord:\n\nrecord_id: pubmed:1\n"
    )
    assert "abstract: We randomised 118 adults with ADHD" in prompt
    assert "Include it only when the abstract shows that it meets every criterion" in prompt
    assert ABSTRACT_ONLY in prompt
    assert prompt.endswith(
        "Quote, word for word, the passage of the abstract your decision rests on.\n"
    )
    assert "Full text (extracted from the PDF)" not in prompt


def test_abstract_prompt_names_rejected_quotes_and_settles_disagreements() -> None:
    priors = [
        PriorDecision("first", Verdict.INCLUDE, "Fits"),
        PriorDecision("second", Verdict.EXCLUDE, "No"),
    ]
    prompt = build_abstract_prompt(CRITERIA, TRIAL, priors, ["an invented sentence"])
    assert "first reviewer: include (Fits)\nsecond reviewer: exclude (No)\n" in prompt
    assert (
        "your decision rests on.\nThe two reviewers disagreed on this record: settle it.\n"
        "Your earlier quote"
    ) in prompt
    assert prompt.endswith(
        'Your earlier quote was not found word for word in the abstract: "an invented '
        'sentence".\nCopy the passage exactly as it is written in the abstract above.\n'
    )


def test_a_quote_on_the_abstract_is_checked_against_the_abstract() -> None:
    abstract = TRIAL.abstract or ""
    reply = {
        "decisions": [
            {
                "record_id": "pubmed:1",
                "decision": "include",
                "reason": "Fits: adults",
                "quote": "118 adults with ADHD to EEG neurofeedback",
            }
        ]
    }
    assert parse_full_text_reply(reply, "pubmed:1", abstract, "abstract") == (
        [
            (
                "pubmed:1",
                Verdict.INCLUDE,
                'Fits: adults | quote: "118 adults with ADHD to EEG neurofeedback"',
            )
        ],
        [],
    )
    reply["decisions"][0]["quote"] = "children aged 6 to 12 with ADHD"
    with pytest.raises(QuoteNotFoundError) as error:
        parse_full_text_reply(reply, "pubmed:1", abstract, "abstract")
    assert str(error.value) == (
        'Quote for pubmed:1 not found in its abstract: "children aged 6 to 12 with ADHD"'
    )
