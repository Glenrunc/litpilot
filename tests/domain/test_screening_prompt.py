import pytest

from sysrev_search.domain.screening import Verdict
from sysrev_search.domain.screening_prompt import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    PriorDecision,
    RecordText,
    ReplyError,
    build_prompt,
    parse_reply,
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


def _reply(*rows: tuple[str, str, str]) -> dict:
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
