"""What an automated screening pass is asked, and the checks on what it answers.

Each batch of records goes to a model run in a fresh context, with a fixed system prompt
(versioned, so a report can name it), the review's eligibility criteria and the records.
The reply must be JSON with exactly one decision per record; anything else is refused
rather than guessed at.
"""

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from litpilot.domain.json_values import at
from litpilot.domain.screening import Verdict

PROMPT_VERSION = "screening-v1"
SYSTEM_PROMPT = (
    "You are one independent reviewer screening bibliographic records for a systematic "
    "review. Judge each record only against the eligibility criteria you are given, using "
    "only the information shown for that record; do not use outside knowledge about the "
    "work. On title and abstract, include a record when it may meet the criteria or when "
    "the information is not enough to decide; exclude it only when it clearly fails a "
    "criterion. Give every decision a short reason written as 'Category: detail' (for "
    "example 'Wrong population: students, not developers'), reusing the same categories. "
    "Answer only with the requested JSON."
)
_MISSING = "Reply is not a JSON object with a decisions list"


@dataclass(frozen=True)
class RecordText:
    record_id: str
    title: str
    abstract: str | None
    year: int | None
    journal: str | None
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class PriorDecision:
    reviewer: str
    verdict: Verdict
    reason: str
    record: str | None = None  # the version decided on, for a work with several records


MAX_SHOWN_QUOTE = 200  # characters of a rejected quote kept in an error message


class ReplyError(ValueError):
    """Raised when a model's reply is not one valid decision per expected record."""


class QuoteNotFoundError(ReplyError):
    """Raised when a full-text decision quotes a passage that is not in the text (the
    full text, or the abstract); the message shows the quote, cut at MAX_SHOWN_QUOTE
    characters."""

    def __init__(self, record_id: str, quote: str, where: str) -> None:
        self.quote = quote
        shown = quote if len(quote) <= MAX_SHOWN_QUOTE else quote[:MAX_SHOWN_QUOTE] + "…"
        super().__init__(f'Quote for {record_id} not found in its {where}: "{shown}"')


_VERSIONS = (
    "Some decisions are on other versions of one work (preprint, published paper, "
    "repository deposit), which got contradictory verdicts: settle the work with one "
    "decision.\n"
)


def _prior_name(prior: PriorDecision) -> str:
    on = f" on {prior.record}" if prior.record else ""
    return f"{prior.reviewer} reviewer{on}"


def _settle_note(priors: Iterable[PriorDecision], disagreed: str) -> str:
    """What the resolver is asked: settle a disagreement, a work's versions, or both."""
    shown = list(priors)
    note = disagreed if any(p.record is None for p in shown) else ""
    return note + (_VERSIONS if any(p.record for p in shown) else "")


def _record_block(record: RecordText, priors: Sequence[PriorDecision]) -> str:
    lines = [
        f"record_id: {record.record_id}",
        f"title: {record.title}",
        f"year: {record.year if record.year is not None else 'unknown'}",
        f"journal: {record.journal or 'unknown'}",
        f"keywords: {', '.join(record.keywords) or 'none'}",
        f"abstract: {record.abstract or '(no abstract)'}",
        *(f"{_prior_name(p)}: {p.verdict} ({p.reason})" for p in priors),
    ]
    return "\n".join(lines) + "\n"


def build_prompt(
    stage: str,
    criteria: str,
    records: Sequence[RecordText],
    priors: Mapping[str, Sequence[PriorDecision]] | None = None,
) -> str:
    """The user message for one batch; priors (for a resolver) adds both passes' views."""
    blocks = "\n".join(_record_block(r, (priors or {}).get(r.record_id, ())) for r in records)
    prompt = (
        f"Stage: {stage} screening.\n\n"
        f"Eligibility criteria:\n{criteria.strip()}\n\n"
        f"Records (decide on every one):\n\n{blocks}"
    )
    if priors:
        prompt += "\n" + _settle_note(
            (p for shown in priors.values() for p in shown),
            "The two reviewers disagreed on these records: settle each one.\n",
        )
    return prompt


def reply_schema(record_ids: Sequence[str]) -> dict[str, Any]:
    """JSON Schema of the reply: one decision object per record."""
    return {
        "type": "object",
        "properties": {
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "record_id": {"type": "string", "enum": list(record_ids)},
                        "decision": {"type": "string", "enum": [v.value for v in Verdict]},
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


def _decisions(reply: object) -> list[dict[str, object]]:
    decisions = at(reply, "decisions")
    if not isinstance(decisions, list):
        raise ReplyError(_MISSING)
    found: list[dict[str, object]] = []
    for position, item in enumerate(cast(list[object], decisions), 1):
        if not isinstance(item, dict):
            raise ReplyError(f"Decision {position} is not an object")
        found.append(cast(dict[str, object], item))
    return found


def parse_reply(reply: object, record_ids: Sequence[str]) -> list[tuple[str, Verdict, str]]:
    """Exactly one valid decision per expected record, in the reply's order."""
    entries, missing = parse_partial_reply(reply, record_ids)
    if missing:
        raise ReplyError(f"No decision for {', '.join(missing)}")
    return entries


def parse_partial_reply(
    reply: object, record_ids: Sequence[str]
) -> tuple[list[tuple[str, Verdict, str]], list[str]]:
    """The valid decisions, and the expected records the reply left out (to ask again).
    Anything invalid (unknown or repeated record, bad decision, no reason) is refused."""
    expected = set(record_ids)
    entries: list[tuple[str, Verdict, str]] = []
    seen: set[str] = set()
    for item in _decisions(reply):
        record_id = str(item.get("record_id"))
        if record_id not in expected:
            raise ReplyError(f"Unexpected record {record_id}")
        if record_id in seen:
            raise ReplyError(f"Two decisions for {record_id}")
        decision = item.get("decision")
        if decision not in {v.value for v in Verdict}:
            raise ReplyError(f"Decision {decision!r} for {record_id}")
        reason = str(item.get("reason") or "").strip()
        if not reason:
            raise ReplyError(f"No reason for {record_id}")
        seen.add(record_id)
        entries.append((record_id, Verdict(decision), reason))
    return entries, [i for i in record_ids if i not in seen]


# ------------------------------------------------------------------------ full text

MAX_TEXT_CHARS = 150_000  # about 40,000 tokens: a long article, well within the context
MIN_QUOTE_CHARS = 20
_CUT_MARK = "\n[... full text cut here ...]"
_NOT_ALNUM = re.compile(r"[^0-9a-z]+")


def shown_text(text: str) -> str:
    """The full text as shown to a model: cut, with a mark, beyond MAX_TEXT_CHARS."""
    return text if len(text) <= MAX_TEXT_CHARS else text[:MAX_TEXT_CHARS] + _CUT_MARK


def build_full_text_prompt(
    criteria: str,
    record: RecordText,
    text: str,
    priors: Sequence[PriorDecision] = (),
    rejected: Sequence[str] = (),
) -> str:
    """The user message for one record's full-text decision (one record per call);
    rejected are the record's earlier quotes that were not found in the text."""
    prompt = (
        "Stage: full text screening.\n\n"
        f"Eligibility criteria:\n{criteria.strip()}\n\n"
        f"Record:\n\n{_record_block(record, priors)}\n"
        f"Full text (extracted from the PDF):\n{shown_text(text)}\n\n"
        "Quote, word for word, the passage of the full text your decision rests on.\n"
    )
    prompt += _settle_note(priors, "The two reviewers disagreed on this record: settle it.\n")
    for quote in rejected:
        prompt += f'Your earlier quote was not found word for word in the full text: "{quote}".\n'
    if rejected:
        prompt += "Copy the passage exactly as it is written in the full text above.\n"
    return prompt


ABSTRACT_ONLY = (
    "The full text of this record could not be obtained: judge it on its title and "
    "abstract only, against the full-text criteria. Include it only when the abstract "
    "shows that it meets every criterion; when the abstract is not enough to decide, "
    "exclude it with the reason 'Not enough information in the abstract: <what is "
    "missing>'.\n"
)


def build_abstract_prompt(
    criteria: str,
    record: RecordText,
    priors: Sequence[PriorDecision] = (),
    rejected: Sequence[str] = (),
) -> str:
    """The user message for one full-text decision made on the abstract of a record
    whose full text was not obtained; the quote must come from the abstract."""
    prompt = (
        "Stage: full text screening, on the abstract only (full text not obtained).\n\n"
        f"Eligibility criteria:\n{criteria.strip()}\n\n"
        f"Record:\n\n{_record_block(record, priors)}\n"
        f"{ABSTRACT_ONLY}"
        "Quote, word for word, the passage of the abstract your decision rests on.\n"
    )
    prompt += _settle_note(priors, "The two reviewers disagreed on this record: settle it.\n")
    for quote in rejected:
        prompt += f'Your earlier quote was not found word for word in the abstract: "{quote}".\n'
    if rejected:
        prompt += "Copy the passage exactly as it is written in the abstract above.\n"
    return prompt


def full_text_schema(record_id: str) -> dict[str, Any]:
    """Like reply_schema, plus a required quote from the full text."""
    schema = reply_schema([record_id])
    item = schema["properties"]["decisions"]["items"]
    item["properties"]["quote"] = {"type": "string", "minLength": MIN_QUOTE_CHARS}
    item["required"] = [*item["required"], "quote"]
    return schema


def _letters(text: str) -> str:
    """Lower-case letters and digits only: ignores case, punctuation, spacing and the
    hyphenation and line breaks PDF extraction leaves in a text. NFKC first turns the
    ligatures ("\ufb01" -> "fi") and mathematical letters of PDFs into plain letters."""
    return _NOT_ALNUM.sub("", unicodedata.normalize("NFKC", text).lower())


def quote_found(quote: str, text: str) -> bool:
    """Whether the quote is in the text, word for word up to case, punctuation, spacing
    and PDF line breaks."""
    return _letters(quote) in _letters(text)


def parse_full_text_reply(
    reply: object, record_id: str, text: str, where: str = "full text"
) -> tuple[list[tuple[str, Verdict, str]], list[str]]:
    """The decision, accepted only if its quote really is in the record's text (where:
    its full text, or its abstract; the quote is kept with the reason), or the record id
    if the reply left it out."""
    entries, missing = parse_partial_reply(reply, [record_id])
    if missing:
        return [], missing
    [(key, verdict, reason)] = entries
    [item] = _decisions(reply)
    quote = str(item.get("quote") or "").strip()
    if len(quote) < MIN_QUOTE_CHARS:
        raise ReplyError(f"Quote for {record_id} is shorter than {MIN_QUOTE_CHARS} characters")
    if not quote_found(quote, text):
        raise QuoteNotFoundError(record_id, quote, where)
    return [(key, verdict, f'{reason} | quote: "{quote}"')], []
