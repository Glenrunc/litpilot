"""Data charting of the included studies: an extractor fills in the form for each study
from its full text, then a verifier checks each charting against the same text.

Both run study by study, each call in a fresh model session, saving after every study,
like the automated screening passes. The studies are those finally included on full
text whose full text was retrieved. The form is fixed for the whole review: changing it
once studies are charted discards their charting, so that every study is charted with
the same form.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from litpilot.domain.dedup import MergedRecord
from litpilot.domain.extraction import (
    EXTRACTION_PROMPT_VERSION,
    EXTRACTOR_PROMPT,
    VERIFIER_PROMPT,
    Charted,
    ExtractionError,
    FormField,
    build_extraction_prompt,
    build_verification_prompt,
    check_form,
    extraction_schema,
    final_value,
    form_sha256,
    parse_extraction,
    parse_verification,
    verification_schema,
)
from litpilot.domain.screening_prompt import RecordText
from litpilot.services.review import (
    Clock,
    Judge,
    JudgeAnswer,
    Review,
    ScreeningRun,
    SearchStatus,
)
from litpilot.services.screening import Stage, TextStore, included
from litpilot.services.screening_pass import METHOD


class Role(StrEnum):
    EXTRACTOR = "extractor"
    VERIFIER = "verifier"


# Claude Code aliases: the extractor reads every study; the verifier, which settles what
# the review reports, uses the stronger model.
DEFAULT_EXTRACTION_MODELS = {Role.EXTRACTOR: "sonnet", Role.VERIFIER: "opus"}


def _key(merged: MergedRecord) -> str:
    return merged.members[0]


def _studies(review: Review) -> list[MergedRecord]:
    """Studies included on full text, in screening order."""
    return included(review, Stage.FULL_TEXT)


def _with_text(review: Review) -> list[MergedRecord]:
    return [m for m in _studies(review) if (i := review.full_texts.get(_key(m))) and i.retrieved]


def pending_charting(review: Review, role: Role, limit: int | None = None) -> list[MergedRecord]:
    """Studies the role still has to do; limit caps the studies charted in all (pilot)."""
    studies = _with_text(review)
    if role == Role.VERIFIER:
        return [
            m
            for m in studies
            if _key(m) in review.extractions and _key(m) not in review.verifications
        ]
    todo = [m for m in studies if _key(m) not in review.extractions]
    if limit is not None:
        done = len(studies) - len(todo)
        todo = todo[: max(0, limit - done)]
    return todo


def set_form(review: Review, fields: Sequence[FormField], replace: bool = False) -> int:
    """Fix the charting form; returns how many chartings a replaced form discarded."""
    form = check_form(fields)
    if form == review.extraction_form:
        return 0
    if review.extractions and not replace:
        raise ExtractionError(
            f"This form differs from the one used to chart {len(review.extractions)} studies: "
            "pass replace=true to discard their charting and start again with the new form"
        )
    discarded = len(review.extractions)
    review.extraction_form = form
    review.extractions, review.verifications, review.extraction_runs = {}, {}, {}
    return discarded


def _record_text(merged: MergedRecord) -> RecordText:
    r = merged.record
    return RecordText(_key(merged), r.title, r.abstract, r.year, r.journal, r.keywords)


@dataclass(frozen=True)
class ExtractionRunner:
    """Runs the extractor or the verifier over the studies, saving after each one."""

    judge: Judge
    now: Clock
    save: Callable[[Review], None]
    texts: TextStore
    model: str | None = None  # as requested; replaced by the model the replies report

    def begin(self, review: Review, role: Role) -> None:
        """Check a form is set and record a running run; if the review cannot be saved,
        the run is recorded as failed and the error raised."""
        if not review.extraction_form:
            raise ExtractionError(
                "Set the charting form first (set_extraction_form), before reading any study"
            )
        review.extraction_runs[role] = run = ScreeningRun(
            method=METHOD,
            prompt_version=EXTRACTION_PROMPT_VERSION,
            criteria_sha256=form_sha256(review.extraction_form),
            started_at=self.now(),
            model=self.model,
        )
        try:
            self.save(review)
        except Exception as exc:  # no job will run it: it must not stay "running"
            run.status, run.error, run.finished_at = SearchStatus.FAILED, str(exc), self.now()
            raise

    def _chart(self, review: Review, role: Role, merged: MergedRecord) -> JudgeAnswer:
        key = _key(merged)
        text = self.texts.load_text(review.id, key)
        if text is None:
            raise ExtractionError(f"The stored full text of {key} is missing")
        record = _record_text(merged)
        with review.lock:  # released for the model call
            form = review.extraction_form
            extracted = review.extractions[key] if role == Role.VERIFIER else None
        if extracted is None:
            prompt = build_extraction_prompt(form, record, text)
            answer = self.judge.judge(EXTRACTOR_PROMPT, prompt, extraction_schema(form))
            values = parse_extraction(answer.structured, form, text)
            with review.lock:
                review.extractions[key] = values
        else:
            prompt = build_verification_prompt(form, record, text, extracted)
            answer = self.judge.judge(VERIFIER_PROMPT, prompt, verification_schema(form))
            checks = parse_verification(answer.structured, form, text)
            with review.lock:
                review.verifications[key] = checks
        return answer

    def run(self, review: Review, role: Role, limit: int | None = None) -> None:
        """Chart or check the pending studies until none is left or one fails; a failure
        is recorded on the run, and running it again resumes it. The review's lock is held
        to pick a study and to apply and save its charting, never during a model call."""
        with review.lock:
            run = review.extraction_runs[role]
        failure: str | None = None
        try:
            while study := self._next_study(review, role, limit):
                answer = self._chart(review, role, study)
                with review.lock:
                    run.model = answer.model or run.model
                    run.api_equivalent_usd += answer.api_equivalent_usd or 0.0
                    run.batches += 1
                    run.decided += 1
                    self.save(review)
        except Exception as exc:  # a failed study must not leave the run "running"
            failure = str(exc)
        with review.lock:
            if failure is None:
                run.status, run.error = SearchStatus.DONE, None
            else:
                run.status, run.error = SearchStatus.FAILED, failure
            run.finished_at = self.now()
            self.save(review)

    def _next_study(self, review: Review, role: Role, limit: int | None) -> MergedRecord | None:
        with review.lock:
            todo = pending_charting(review, role, limit)
        return todo[0] if todo else None


@dataclass(frozen=True)
class ExtractionStatus:
    studies: int  # included on full text
    without_text: list[str]  # included, but no retrieved full text: cannot be charted
    extracted: int
    verified: int
    corrected_fields: int  # fields the verifier corrected


def extraction_status(review: Review) -> ExtractionStatus:
    studies = _studies(review)
    keys = {_key(m) for m in studies}
    with_text = {_key(m) for m in _with_text(review)}
    checks = [c for k, fields in review.verifications.items() if k in keys for c in fields.values()]
    return ExtractionStatus(
        studies=len(studies),
        without_text=[_key(m) for m in studies if _key(m) not in with_text],
        extracted=sum(1 for k in review.extractions if k in keys),
        verified=sum(1 for k in review.verifications if k in keys),
        corrected_fields=sum(1 for c in checks if not c.correct),
    )


def charting_rows(review: Review) -> list[tuple[dict[str, str], dict[str, Charted]]]:
    """For each charted study: its identity and every field's value to report."""
    rows: list[tuple[dict[str, str], dict[str, Charted]]] = []
    for merged in _studies(review):
        key = _key(merged)
        if key not in review.extractions:
            continue
        r = merged.record
        study = {
            "key": key,
            "title": r.title,
            "year": str(r.year) if r.year is not None else "",
            "doi": r.doi or "",
        }
        checks = review.verifications.get(key, {})
        charted = {
            name: final_value(value, checks.get(name))
            for name, value in review.extractions[key].items()
        }
        rows.append((study, charted))
    return rows
