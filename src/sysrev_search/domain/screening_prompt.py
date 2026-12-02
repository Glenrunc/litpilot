"""What an automated screening pass is asked, and the checks on what it answers.

Each batch of records goes to a model run in a fresh context, with a fixed system prompt
(versioned, so a report can name it), the review's eligibility criteria and the records.
The reply must be JSON with exactly one decision per record; anything else is refused
rather than guessed at.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sysrev_search.domain.screening import Verdict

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


class ReplyError(ValueError):
    """Raised when a model's reply is not one valid decision per expected record."""


def _record_block(record: RecordText, priors: Sequence[PriorDecision]) -> str:
    lines = [
        f"record_id: {record.record_id}",
        f"title: {record.title}",
        f"year: {record.year if record.year is not None else 'unknown'}",
        f"journal: {record.journal or 'unknown'}",
        f"keywords: {', '.join(record.keywords) or 'none'}",
        f"abstract: {record.abstract or '(no abstract)'}",
        *(f"{p.reviewer} reviewer: {p.verdict} ({p.reason})" for p in priors),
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
        prompt += "\nThe two reviewers disagreed on these records: settle each one.\n"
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


def parse_reply(reply: object, record_ids: Sequence[str]) -> list[tuple[str, Verdict, str]]:
    """Exactly one valid decision per expected record, in the reply's order."""
    if not isinstance(reply, dict) or not isinstance(reply.get("decisions"), list):
        raise ReplyError(_MISSING)
    expected = set(record_ids)
    entries: list[tuple[str, Verdict, str]] = []
    seen: set[str] = set()
    for position, item in enumerate(reply["decisions"], 1):
        if not isinstance(item, dict):
            raise ReplyError(f"Decision {position} is not an object")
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
    if missing := [i for i in record_ids if i not in seen]:
        raise ReplyError(f"No decision for {', '.join(missing)}")
    return entries
