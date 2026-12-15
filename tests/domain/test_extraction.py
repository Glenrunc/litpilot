from collections.abc import Sequence

import pytest

from litpilot.domain.extraction import (
    EXTRACTION_PROMPT_VERSION,
    EXTRACTOR_PROMPT,
    VERIFIER_PROMPT,
    Charted,
    ExtractionError,
    FieldCheck,
    FieldValue,
    FormField,
    build_extraction_prompt,
    build_verification_prompt,
    charting_csv,
    check_form,
    extraction_schema,
    final_value,
    form_sha256,
    parse_extraction,
    parse_verification,
    verification_schema,
)
from litpilot.domain.screening_prompt import MAX_TEXT_CHARS, RecordText

APPROACH = FormField(
    "approach",
    "Technique used to protect the data",
    ("redaction", "pseudonymization", "local model"),
    multiple=True,
)
METRICS = FormField("metrics", "How the approach is evaluated")
FORM = (APPROACH, METRICS)
RECORD = RecordText("openalex:W1", "Redacting secrets before prompting", None, 2025, "ICSE", ())
TEXT = (
    "We propose a tool that replaces customer names with placeholders before the prompt is "
    "sent, a form of pseudonymization. Secrets are removed by redaction.\n"
    "We measure recall of the PII detector on 500 files."
)
PSEUDO = "replaces customer names with placeholders"


def _reply(approach: object, metrics: object) -> dict[str, object]:
    return {"approach": approach, "metrics": metrics}


# ------------------------------------------------------------------------- form


def test_form_is_checked_and_trimmed() -> None:
    form = check_form([FormField(" study_design ", " Design of the study ", (" survey ",))])
    assert form == (FormField("study_design", "Design of the study", ("survey",)),)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ([], "Give at least one field in the charting form"),
        ([FormField("Approach", "d")], "Field name 'Approach': use a-z, 0-9 and _"),
        ([FormField("1st", "d")], "Field name '1st': use a-z, 0-9 and _"),
        ([FormField("a" * 41, "d")], f"Field name '{'a' * 41}': use a-z, 0-9 and _"),
        ([FormField("a", "d"), FormField("a", "e")], "Two fields are named 'a'"),
        ([FormField("a", " ")], "Describe field 'a'"),
        ([FormField("a", "d", ("x", " "))], "Field 'a' has an empty allowed value"),
        ([FormField("a", "d", ("x", "x"))], "Field 'a' allows 'x' twice"),
    ],
)
def test_invalid_forms_are_refused(fields: list[FormField], message: str) -> None:
    with pytest.raises(ExtractionError) as exc_info:
        check_form(fields)
    assert str(exc_info.value) == message


def test_longest_allowed_field_name_and_multiple_kept() -> None:
    [field] = check_form([FormField("a" * 40, "d", multiple=True)])
    assert (field.name, field.multiple) == ("a" * 40, True)


def test_form_hash_changes_with_any_part_of_the_form() -> None:
    base = form_sha256(FORM)
    assert base == form_sha256((APPROACH, METRICS))
    assert len(base) == 64
    changed = [
        (APPROACH, FormField("metrics", "How it is evaluated")),
        (APPROACH, FormField("metric", "How the approach is evaluated")),
        (FormField("approach", APPROACH.description, APPROACH.values), METRICS),
        (FormField("approach", APPROACH.description, ("redaction",), True), METRICS),
        (METRICS, APPROACH),
    ]
    assert len({base, *(form_sha256(f) for f in changed)}) == 6


# ---------------------------------------------------------------------- prompts


def test_prompt_version_and_system_prompts_are_fixed() -> None:
    assert EXTRACTION_PROMPT_VERSION == "extraction-v1"
    assert "never guess" in EXTRACTOR_PROMPT
    assert "word for word" in EXTRACTOR_PROMPT
    assert "checking another reviewer's data charting" in VERIFIER_PROMPT


def test_extraction_prompt_gives_form_record_and_text() -> None:
    assert build_extraction_prompt(FORM, RECORD, "Full.") == (
        "Charting form:\n"
        "- approach: Technique used to protect the data\n"
        "  allowed values (one or more): redaction | pseudonymization | local model\n"
        "- metrics: How the approach is evaluated\n"
        "  free text (one value)\n\n"
        "Study:\n"
        "record_id: openalex:W1\n"
        "title: Redacting secrets before prompting\n"
        "year: 2025\n\n"
        "Full text (extracted from the PDF):\n"
        "Full.\n\n"
        "Fill in every field from the full text only.\n"
    )


def test_form_block_says_how_many_values_each_field_takes() -> None:
    form = (
        FormField("design", "Study design", ("survey", "experiment")),
        FormField("tools", "Tools", multiple=True),
    )
    prompt = build_extraction_prompt(form, RECORD, "Full.")
    assert prompt.startswith(
        "Charting form:\n"
        "- design: Study design\n"
        "  allowed values (one): survey | experiment\n"
        "- tools: Tools\n"
        "  free text (one or more values)\n\n"
    )


def test_prompts_cut_a_long_text() -> None:
    record = RecordText("a:1", "T", None, None, None, ())
    long = "x" * (MAX_TEXT_CHARS + 5)
    extracted = {"approach": FieldValue((), ""), "metrics": FieldValue((), "")}
    for prompt in (
        build_extraction_prompt(FORM, record, long),
        build_verification_prompt(FORM, record, long, extracted),
    ):
        assert "year: unknown\n" in prompt
        assert "x" * MAX_TEXT_CHARS + "\n[... full text cut here ...]" in prompt
        assert "x" * (MAX_TEXT_CHARS + 1) not in prompt


def test_verification_prompt_shows_the_charting_to_check() -> None:
    extracted = {
        "approach": FieldValue(("redaction", "pseudonymization"), PSEUDO),
        "metrics": FieldValue((), ""),
    }
    prompt = build_verification_prompt(FORM, RECORD, "Full.", extracted)
    assert prompt.endswith(
        "Full text (extracted from the PDF):\n"
        "Full.\n\n"
        "Charting to check:\n"
        f'- approach: redaction; pseudonymization (quote: "{PSEUDO}")\n'
        "- metrics: not reported\n\n"
        "Check every field against the full text only.\n"
    )
    assert prompt.startswith("Charting form:\n- approach: Technique used to protect the data\n")


# ---------------------------------------------------------------------- schemas


def test_extraction_schema_requires_every_field_and_limits_values() -> None:
    schema = extraction_schema(FORM)
    assert schema["required"] == ["approach", "metrics"]
    assert schema["additionalProperties"] is False
    approach = schema["properties"]["approach"]
    assert approach == {
        "type": "object",
        "properties": {
            "values": {
                "type": "array",
                "items": {
                    "type": "string",
                    "minLength": 1,
                    "enum": ["redaction", "pseudonymization", "local model"],
                },
            },
            "quote": {"type": "string"},
        },
        "required": ["values", "quote"],
        "additionalProperties": False,
    }
    assert schema["properties"]["metrics"]["properties"]["values"] == {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "maxItems": 1,
    }


def test_verification_schema_adds_correct_and_note() -> None:
    field = verification_schema(FORM)["properties"]["metrics"]
    assert field["required"] == ["correct", "values", "quote", "note"]
    assert field["properties"]["correct"] == {"type": "boolean"}
    assert field["properties"]["note"] == {"type": "string"}
    assert field["properties"]["quote"] == {"type": "string"}
    assert field["properties"]["values"] == {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "maxItems": 1,
    }
    assert field["additionalProperties"] is False
    assert verification_schema(FORM)["required"] == ["approach", "metrics"]


# ------------------------------------------------------------------ extraction


def test_extraction_reply_with_quoted_values_and_an_unreported_field() -> None:
    reply = _reply(
        {"values": ["pseudonymization"], "quote": f"  {PSEUDO.upper()}  "},
        {"values": [], "quote": ""},
    )
    assert parse_extraction(reply, FORM, TEXT) == {
        "approach": FieldValue(("pseudonymization",), PSEUDO.upper()),
        "metrics": FieldValue((), ""),
    }


def test_unreported_field_drops_any_stray_quote() -> None:
    reply = _reply({"values": [], "quote": "anything"}, {"values": [], "quote": ""})
    assert parse_extraction(reply, FORM, TEXT)["approach"] == FieldValue((), "")


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ("text", "Reply is not a JSON object"),
        ({"approach": {"values": [], "quote": ""}}, "No value for metrics"),
        (
            _reply({"values": [], "quote": ""}, {"values": [], "quote": ""})
            | {"x": dict[str, object]()},
            "Unexpected field x",
        ),
        (_reply("redaction", {"values": [], "quote": ""}), "Field approach is not an object"),
        (
            _reply({"values": "redaction", "quote": PSEUDO}, {"values": [], "quote": ""}),
            "Values of approach are not a list of texts",
        ),
        (
            _reply({"values": [" "], "quote": PSEUDO}, {"values": [], "quote": ""}),
            "Values of approach are not a list of texts",
        ),
        (
            _reply({"values": [3], "quote": PSEUDO}, {"values": [], "quote": ""}),
            "Values of approach are not a list of texts",
        ),
        (
            _reply({"values": ["encryption"], "quote": PSEUDO}, {"values": [], "quote": ""}),
            "'encryption' is not an allowed value of approach",
        ),
        (
            _reply({"values": ["redaction", "redaction"], "quote": PSEUDO}, {"values": []}),
            "approach gives 'redaction' twice",
        ),
        (
            _reply({"values": [], "quote": ""}, {"values": ["recall", "F1"], "quote": "recall"}),
            "metrics takes one value, not 2",
        ),
        (
            _reply({"values": ["redaction"], "quote": "short quote"}, {"values": []}),
            "Quote for approach is shorter than 20 characters",
        ),
        (
            _reply({"values": ["redaction"]}, {"values": []}),
            "Quote for approach is shorter than 20 characters",
        ),
        (
            _reply({"values": ["redaction"], "quote": "secrets are encrypted at rest"}, {}),
            "Quote for approach not found in the full text",
        ),
    ],
)
def test_invalid_extraction_replies_are_refused(reply: object, message: str) -> None:
    with pytest.raises(ExtractionError) as exc_info:
        parse_extraction(reply, FORM, TEXT)
    assert str(exc_info.value) == message


def test_quote_of_exactly_twenty_characters_is_enough() -> None:
    reply = _reply({"values": ["redaction"], "quote": "Secrets are removed "}, {"values": []})
    with pytest.raises(ExtractionError, match="shorter than 20"):  # 19 once trimmed
        parse_extraction(reply, FORM, TEXT)
    quote = "are removed by redac"  # 20 characters, in the text
    reply = _reply({"values": ["redaction"], "quote": quote}, {"values": []})
    assert parse_extraction(reply, FORM, TEXT)["approach"].quote == quote


def test_free_text_field_takes_any_value_and_multiple_takes_several() -> None:
    reply = _reply(
        {"values": ["redaction", "pseudonymization"], "quote": PSEUDO},
        {"values": ["recall of the PII detector"], "quote": "measure recall of the PII detector"},
    )
    parsed = parse_extraction(reply, FORM, TEXT)
    assert parsed["approach"].values == ("redaction", "pseudonymization")
    assert parsed["metrics"] == FieldValue(
        ("recall of the PII detector",), "measure recall of the PII detector"
    )


# ---------------------------------------------------------------- verification


def _check(
    correct: object, values: Sequence[str] = (), quote: str = "", note: str = ""
) -> dict[str, object]:
    return {"correct": correct, "values": list(values), "quote": quote, "note": note}


def test_verification_confirms_and_corrects() -> None:
    reply = _reply(
        _check(True, ["ignored"], "ignored", "ignored"),
        _check(False, ["recall"], "We measure recall of the PII", "  Metric left out  "),
    )
    assert parse_verification(reply, FORM, TEXT) == {
        "approach": FieldCheck(True, None, ""),
        "metrics": FieldCheck(
            False, FieldValue(("recall",), "We measure recall of the PII"), "Metric left out"
        ),
    }


def test_verification_may_correct_to_not_reported() -> None:
    reply = _reply(_check(False, note="Not in the text"), _check(True))
    assert parse_verification(reply, FORM, TEXT)["approach"] == FieldCheck(
        False, FieldValue((), ""), "Not in the text"
    )


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (_reply(_check("yes"), _check(True)), "Say whether approach is correct (true or false)"),
        (_reply(_check(False, note=" "), _check(True)), "Explain the correction of approach"),
        (
            _reply({"correct": False, "values": []}, _check(True)),
            "Explain the correction of approach",
        ),
        (
            _reply(_check(False, ["redaction"], "not in this text at all", "n"), _check(True)),
            "Quote for approach not found in the full text",
        ),
        (_reply(_check(True), "x"), "Field metrics is not an object"),
    ],
)
def test_invalid_verifications_are_refused(reply: object, message: str) -> None:
    with pytest.raises(ExtractionError) as exc_info:
        parse_verification(reply, FORM, TEXT)
    assert str(exc_info.value) == message


# ------------------------------------------------------------------ final value


def test_final_value_follows_the_verification() -> None:
    extracted = FieldValue(("redaction",), PSEUDO)
    fixed = FieldValue(("pseudonymization",), PSEUDO)
    assert final_value(extracted, None) == Charted(extracted, "unverified", "")
    assert final_value(extracted, FieldCheck(True, None, "")) == Charted(extracted, "verified", "")
    assert final_value(extracted, FieldCheck(False, fixed, "Wrong technique")) == Charted(
        fixed, "corrected", "Wrong technique"
    )


def test_charting_csv_has_value_quote_and_check_columns_per_field() -> None:
    rows = [
        (
            {"key": "openalex:W1", "title": "Redacting\nsecrets", "year": "2025", "doi": "10.1/a"},
            {
                "approach": Charted(
                    FieldValue(("redaction", "pseudonymization"), "a\nquote"), "corrected", "n"
                ),
                "metrics": Charted(FieldValue((), ""), "verified", ""),
            },
        )
    ]
    assert charting_csv(FORM, rows) == (
        "key,title,year,doi,approach,approach_quote,approach_check,approach_note,"
        "metrics,metrics_quote,metrics_check,metrics_note\r\n"
        "openalex:W1,Redacting secrets,2025,10.1/a,redaction; pseudonymization,a quote,"
        "corrected,n,not reported,,verified,\r\n"
    )
