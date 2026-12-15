"""Data charting (extraction) of included studies from their full texts.

The charting form is fixed before any study is read: each field has a name, a definition
and, optionally, the values it may take. One model session fills in the form for one
study from its full text, and a second session checks it against the same text. Every
reported value must come with a word-for-word quote, accepted only if it really is in the
full text: a value the model cannot quote is refused rather than kept. A field the text
does not report has no values.
"""

import csv
import hashlib
import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from litpilot.domain.json_values import items
from litpilot.domain.screening_prompt import (
    MIN_QUOTE_CHARS,
    RecordText,
    quote_found,
    shown_text,
)

EXTRACTION_PROMPT_VERSION = "extraction-v1"
EXTRACTOR_PROMPT = (
    "You are one reviewer charting data from a study included in a scoping review. Fill "
    "in every field of the charting form using only the full text you are given; do not "
    "use outside knowledge about the work. For each field give the values the text "
    "reports and quote, word for word, the passage they come from. When the text does not "
    "report a field, give no values and an empty quote: never guess. Answer only with the "
    "requested JSON."
)
VERIFIER_PROMPT = (
    "You are the second reviewer of a scoping review, checking another reviewer's data "
    "charting against the study's full text. For each field of the form, say whether the "
    "values given are correct and complete according to the text only. When they are not, "
    "give the correct values with a word-for-word quote of the passage they come from (no "
    "values and an empty quote if the text does not report the field) and a short note "
    "saying what was wrong. Answer only with the requested JSON."
)
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
Check = Literal["unverified", "verified", "corrected"]


class ExtractionError(ValueError):
    """Raised for an invalid charting form or a reply that does not fill it in properly."""


@dataclass(frozen=True)
class FormField:
    name: str  # a-z, 0-9 and _: also a CSV column and a JSON property
    description: str
    values: tuple[str, ...] = ()  # allowed values; empty: free text
    multiple: bool = False  # several values allowed


@dataclass(frozen=True)
class FieldValue:
    values: tuple[str, ...]  # empty: not reported in the text
    quote: str  # where the values come from; empty when not reported


@dataclass(frozen=True)
class FieldCheck:
    correct: bool
    correction: FieldValue | None  # the verifier's values when not correct
    note: str  # what was wrong; empty when correct


@dataclass(frozen=True)
class Charted:
    value: FieldValue
    check: Check
    note: str


def check_form(fields: Sequence[FormField]) -> tuple[FormField, ...]:
    """The form with names, definitions and values trimmed; refused if unusable."""
    if not fields:
        raise ExtractionError("Give at least one field in the charting form")
    form: list[FormField] = []
    for field in fields:
        name = field.name.strip()
        if not _NAME.match(name):
            raise ExtractionError(f"Field name {name!r}: use a-z, 0-9 and _")
        if any(f.name == name for f in form):
            raise ExtractionError(f"Two fields are named {name!r}")
        description = field.description.strip()
        if not description:
            raise ExtractionError(f"Describe field {name!r}")
        values = tuple(v.strip() for v in field.values)
        if "" in values:
            raise ExtractionError(f"Field {name!r} has an empty allowed value")
        if repeated := next((v for v in values if values.count(v) > 1), None):
            raise ExtractionError(f"Field {name!r} allows {repeated!r} twice")
        form.append(FormField(name, description, values, field.multiple))
    return tuple(form)


def form_sha256(form: Sequence[FormField]) -> str:
    """Fingerprint of the form, for the methods section and to detect a changed form."""
    data = [[f.name, f.description, list(f.values), f.multiple] for f in form]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


# ---------------------------------------------------------------------- prompts


def _form_block(form: Sequence[FormField]) -> str:
    lines = ["Charting form:"]
    for field in form:
        lines.append(f"- {field.name}: {field.description}")
        if field.values:
            count = "one or more" if field.multiple else "one"
            lines.append(f"  allowed values ({count}): {' | '.join(field.values)}")
        else:
            lines.append(f"  free text ({'one or more values' if field.multiple else 'one value'})")
    return "\n".join(lines) + "\n"


def _study_block(record: RecordText, text: str) -> str:
    year = record.year if record.year is not None else "unknown"
    return (
        f"Study:\nrecord_id: {record.record_id}\ntitle: {record.title}\nyear: {year}\n\n"
        f"Full text (extracted from the PDF):\n{shown_text(text)}\n\n"
    )


def build_extraction_prompt(form: Sequence[FormField], record: RecordText, text: str) -> str:
    """The user message asking one session to chart one study."""
    return (
        f"{_form_block(form)}\n{_study_block(record, text)}"
        "Fill in every field from the full text only.\n"
    )


def _shown_value(value: FieldValue) -> str:
    if not value.values:
        return "not reported"
    return f'{"; ".join(value.values)} (quote: "{value.quote}")'


def build_verification_prompt(
    form: Sequence[FormField],
    record: RecordText,
    text: str,
    extracted: Mapping[str, FieldValue],
) -> str:
    """The user message asking a second session to check one study's charting."""
    charting = "".join(f"- {f.name}: {_shown_value(extracted[f.name])}\n" for f in form)
    return (
        f"{_form_block(form)}\n{_study_block(record, text)}"
        f"Charting to check:\n{charting}\n"
        "Check every field against the full text only.\n"
    )


# ---------------------------------------------------------------------- schemas


def _values_schema(field: FormField) -> dict[str, Any]:
    item: dict[str, Any] = {"type": "string", "minLength": 1}
    if field.values:
        item["enum"] = list(field.values)
    schema: dict[str, Any] = {"type": "array", "items": item}
    if not field.multiple:
        schema["maxItems"] = 1
    return schema


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def extraction_schema(form: Sequence[FormField]) -> dict[str, Any]:
    """JSON Schema of an extraction: values and quote for every field of the form."""
    return _object(
        {f.name: _object({"values": _values_schema(f), "quote": {"type": "string"}}) for f in form}
    )


def verification_schema(form: Sequence[FormField]) -> dict[str, Any]:
    """JSON Schema of a verification: per field, correct or not, with any correction."""
    return _object(
        {
            f.name: _object(
                {
                    "correct": {"type": "boolean"},
                    "values": _values_schema(f),
                    "quote": {"type": "string"},
                    "note": {"type": "string"},
                }
            )
            for f in form
        }
    )


# ---------------------------------------------------------------------- replies


def _items(reply: object, form: Sequence[FormField]) -> dict[str, dict[str, object]]:
    if not isinstance(reply, dict):
        raise ExtractionError("Reply is not a JSON object")
    fields = cast(dict[str, object], reply)
    names = [f.name for f in form]
    if unexpected := next((k for k in fields if k not in names), None):
        raise ExtractionError(f"Unexpected field {unexpected}")
    found: dict[str, dict[str, object]] = {}
    for name in names:
        if name not in fields:
            raise ExtractionError(f"No value for {name}")
        item = fields[name]
        if not isinstance(item, dict):
            raise ExtractionError(f"Field {name} is not an object")
        found[name] = cast(dict[str, object], item)
    return found


def _field_value(field: FormField, item: Mapping[str, object], text: str) -> FieldValue:
    values = item.get("values")
    given = items(values)
    texts = [v.strip() for v in given if isinstance(v, str) and v.strip()]
    if not isinstance(values, list) or len(texts) != len(given):
        raise ExtractionError(f"Values of {field.name} are not a list of texts")
    cleaned = tuple(texts)
    if field.values and (other := next((v for v in cleaned if v not in field.values), None)):
        raise ExtractionError(f"{other!r} is not an allowed value of {field.name}")
    if repeated := next((v for v in cleaned if cleaned.count(v) > 1), None):
        raise ExtractionError(f"{field.name} gives {repeated!r} twice")
    if not field.multiple and len(cleaned) > 1:
        raise ExtractionError(f"{field.name} takes one value, not {len(cleaned)}")
    if not cleaned:
        return FieldValue((), "")
    quote = str(item.get("quote") or "").strip()
    if len(quote) < MIN_QUOTE_CHARS:
        raise ExtractionError(
            f"Quote for {field.name} is shorter than {MIN_QUOTE_CHARS} characters"
        )
    if not quote_found(quote, text):
        raise ExtractionError(f"Quote for {field.name} not found in the full text")
    return FieldValue(cleaned, quote)


def parse_extraction(reply: object, form: Sequence[FormField], text: str) -> dict[str, FieldValue]:
    """Every field's values, each accepted only with a quote found in the full text."""
    items = _items(reply, form)
    return {f.name: _field_value(f, items[f.name], text) for f in form}


def _field_check(field: FormField, item: Mapping[str, Any], text: str) -> FieldCheck:
    correct = item.get("correct")
    if not isinstance(correct, bool):
        raise ExtractionError(f"Say whether {field.name} is correct (true or false)")
    if correct:
        return FieldCheck(True, None, "")
    note = str(item.get("note") or "").strip()
    if not note:
        raise ExtractionError(f"Explain the correction of {field.name}")
    return FieldCheck(False, _field_value(field, item, text), note)


def parse_verification(
    reply: object, form: Sequence[FormField], text: str
) -> dict[str, FieldCheck]:
    """Every field's check; a correction must be quoted like an extraction."""
    items = _items(reply, form)
    return {f.name: _field_check(f, items[f.name], text) for f in form}


def final_value(extracted: FieldValue, check: FieldCheck | None) -> Charted:
    """The value to report: the extraction, or the verifier's correction."""
    if check is None:
        return Charted(extracted, "unverified", "")
    if check.correction is None:  # the verifier found the field correct
        return Charted(extracted, "verified", "")
    return Charted(check.correction, "corrected", check.note)


# --------------------------------------------------------------------------- CSV


def _one_line(value: str) -> str:
    return " ".join(value.split())


def charting_csv(
    form: Sequence[FormField],
    rows: Sequence[tuple[Mapping[str, str], Mapping[str, Charted]]],
) -> str:
    """One row per study: its identity, then value, quote, check and note per field."""
    out = io.StringIO()
    writer = csv.writer(out)
    columns = ["key", "title", "year", "doi"]
    writer.writerow(
        columns + [f"{f.name}{s}" for f in form for s in ("", "_quote", "_check", "_note")]
    )
    for study, charted in rows:
        line = [_one_line(study[c]) for c in columns]
        for field in form:
            c = charted[field.name]
            shown = "; ".join(c.value.values) or "not reported"
            line += [shown, _one_line(c.value.quote), c.check, _one_line(c.note)]
        writer.writerow(line)
    return out.getvalue()
