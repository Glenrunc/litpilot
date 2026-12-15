"""Automated screening passes: each batch judged by a fresh, isolated model session."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

from litpilot.domain.dedup import MergedRecord
from litpilot.domain.screening import Verdict
from litpilot.domain.screening_prompt import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    PriorDecision,
    QuoteNotFoundError,
    RecordText,
    build_full_text_prompt,
    build_prompt,
    full_text_schema,
    parse_full_text_reply,
    parse_partial_reply,
    reply_schema,
)
from litpilot.services.review import Clock, Judge, JudgeAnswer, Review, ScreeningRun, SearchStatus
from litpilot.services.screening import (
    Reviewer,
    ScreeningError,
    Stage,
    TextStore,
    inconsistent_works,
    pass_decisions,
    pending,
    record_decisions,
    stage_records,
)


def _key(merged: MergedRecord) -> str:
    return merged.members[0]


MAX_LEFT_OUT = 3  # a record left out of this many replies stops the pass
MAX_QUOTE_TRIES = 3  # a full-text quote not found this many times stops the pass
METHOD = "claude -p (isolated print session: no tools, no settings, empty folder)"
# Default models (Claude Code aliases): both passes, which judge every record, use the
# cheaper sonnet; the resolver, which only settles disagreements, uses opus.
DEFAULT_MODELS = {Reviewer.FIRST: "sonnet", Reviewer.SECOND: "sonnet", Reviewer.RESOLVER: "opus"}
_STAGE_LABEL = {Stage.TITLE_ABSTRACT: "title and abstract", Stage.FULL_TEXT: "full text"}


def _record_text(merged: MergedRecord) -> RecordText:
    r = merged.record
    return RecordText(_key(merged), r.title, r.abstract, r.year, r.journal, r.keywords)


@dataclass(frozen=True)
class PassRunner:
    """Runs a reviewer's pass batch by batch with a judge, saving after every batch.

    On full text, it judges one record at a time from its stored text, and only the
    records whose full text was retrieved; each decision must quote the text.
    """

    judge: Judge
    now: Clock
    save: Callable[[Review], None]
    batch_size: int = 20
    texts: TextStore | None = None  # needed for full-text passes
    model: str | None = None  # as requested; replaced by the model the replies report

    def begin(self, review: Review, stage: Stage, reviewer: Reviewer, criteria: str) -> None:
        """Check the pass may run, fix the stage's criteria and record a running run."""
        if reviewer == Reviewer.HUMAN:
            raise ScreeningError("The human audit cannot be automated")
        if stage == Stage.FULL_TEXT and self.texts is None:
            raise ScreeningError(
                "Automated full-text screening needs the full texts: retrieve them first "
                "(retrieve_full_texts)"
            )
        text = criteria.strip()
        if not text:
            raise ScreeningError("Give the eligibility criteria the pass must apply")
        if review.screening_criteria.get(stage, text) != text:
            raise ScreeningError(
                "These criteria differ from those already used at this stage: both passes "
                "and the resolver must apply the same criteria"
            )
        review.screening_criteria[stage] = text
        review.screening_runs.setdefault(stage, {})[reviewer] = ScreeningRun(
            method=METHOD,
            prompt_version=PROMPT_VERSION,
            criteria_sha256=hashlib.sha256(text.encode()).hexdigest(),
            started_at=self.now(),
            model=self.model,
        )
        self.save(review)

    def _todo(self, review: Review, stage: Stage, reviewer: Reviewer) -> list[MergedRecord]:
        todo = pending(review, stage, reviewer)
        if stage == Stage.FULL_TEXT:  # records without a retrieved full text are not judged
            retrieved = {k for k, info in review.full_texts.items() if info.retrieved}
            todo = [m for m in todo if _key(m) in retrieved]
        if reviewer == Reviewer.RESOLVER:  # one record per work: its decision covers all
            inconsistent = inconsistent_works(review, stage)
            work_of = {key: work for work in inconsistent for key in work}
            seen: set[tuple[str, ...]] = set()
            kept: list[MergedRecord] = []
            for merged in todo:
                work = work_of.get(_key(merged))
                if work is None or work not in seen:
                    kept.append(merged)
                if work is not None:
                    seen.add(work)
            todo = kept
        if reviewer == Reviewer.SECOND:  # the other order from the first pass
            todo.reverse()
        return todo

    def _priors(
        self, review: Review, stage: Stage, reviewer: Reviewer, merged: MergedRecord
    ) -> list[PriorDecision]:
        if reviewer != Reviewer.RESOLVER:
            return []
        pool = stage_records(review, stage)
        inconsistent = inconsistent_works(review, stage)
        work = next((w for w in inconsistent if _key(merged) in w), None)
        if work is None:
            return [
                PriorDecision(name, d.verdict, d.reason)
                for name, d in pass_decisions(review, stage, merged).items()
            ]
        return [
            PriorDecision(name, d.verdict, d.reason, _key(version))
            for version in pool
            if _key(version) in work
            for name, d in pass_decisions(review, stage, version).items()
        ]

    def _judge_batch(
        self, review: Review, stage: Stage, reviewer: Reviewer, batch: list[MergedRecord]
    ) -> tuple[list[tuple[str, Verdict, str]], list[str], JudgeAnswer]:
        criteria = review.screening_criteria[stage]
        if stage == Stage.FULL_TEXT:
            [merged] = batch
            return self._judge_full_text(review, reviewer, merged)
        records = [_record_text(m) for m in batch]
        ids = [r.record_id for r in records]
        if duplicate := next((i for i in ids if ids.count(i) > 1), None):
            raise ScreeningError(
                f"Two records share the key {duplicate}: rebuild the review with unique ids "
                "(re-import the file) before screening"
            )
        priors_by_key = {_key(m): self._priors(review, stage, reviewer, m) for m in batch}
        prompt = build_prompt(
            _STAGE_LABEL[stage],
            criteria,
            records,
            priors_by_key if reviewer == Reviewer.RESOLVER else None,
        )
        answer = self.judge.judge(SYSTEM_PROMPT, prompt, reply_schema(ids))
        entries, missing = parse_partial_reply(answer.structured, ids)
        return entries, missing, answer

    def _judge_full_text(
        self, review: Review, reviewer: Reviewer, merged: MergedRecord
    ) -> tuple[list[tuple[str, Verdict, str]], list[str], JudgeAnswer]:
        """One record judged from its full text. A quote not found in the text is asked
        for again, naming it, in a new isolated call; the rejected calls are counted on
        the run, and MAX_QUOTE_TRIES rejected quotes stop the pass."""
        stage, key = Stage.FULL_TEXT, _key(merged)
        text = self.texts.load_text(review.id, key) if self.texts else None
        if text is None:
            raise ScreeningError(f"The stored full text of {key} is missing")
        run = review.screening_runs[stage][reviewer]
        priors = self._priors(review, stage, reviewer, merged)
        rejected: list[str] = []
        while True:
            prompt = build_full_text_prompt(
                review.screening_criteria[stage], _record_text(merged), text, priors, rejected
            )
            answer = self.judge.judge(SYSTEM_PROMPT, prompt, full_text_schema(key))
            try:
                entries, missing = parse_full_text_reply(answer.structured, key, text)
            except QuoteNotFoundError as exc:
                run.model = answer.model or run.model
                run.api_equivalent_usd += answer.api_equivalent_usd or 0.0
                rejected.append(exc.quote)
                if len(rejected) == MAX_QUOTE_TRIES:
                    raise ScreeningError(f"{exc} (after {MAX_QUOTE_TRIES} attempts)") from exc
                run.requoted += 1
                continue
            return entries, missing, answer

    def run(self, review: Review, stage: Stage, reviewer: Reviewer) -> None:
        """Judge the pending records until none is left or a batch fails; a failure is
        recorded on the run, and running the pass again resumes it."""
        run = review.screening_runs[stage][reviewer]
        size = 1 if stage == Stage.FULL_TEXT else max(1, self.batch_size)
        left_out: dict[str, int] = {}  # times the model left each record out
        try:
            while todo := self._todo(review, stage, reviewer):
                entries, missing, answer = self._judge_batch(review, stage, reviewer, todo[:size])
                record_decisions(review, stage, reviewer, entries, self.now)
                run.omitted += len(missing)
                for key in missing:  # still pending: asked again in the next batch
                    left_out[key] = left_out.get(key, 0) + 1
                    if left_out[key] == MAX_LEFT_OUT:
                        raise ScreeningError(
                            f"The model left out {key} three times; run the pass again to retry"
                        )
                run.model = answer.model or run.model
                run.api_equivalent_usd += answer.api_equivalent_usd or 0.0
                run.batches += 1
                run.decided += len(entries)
                self.save(review)
        except Exception as exc:  # a failed batch must not leave the run "running"
            run.status, run.error = SearchStatus.FAILED, str(exc)
        else:
            run.status, run.error = SearchStatus.DONE, None
        run.finished_at = self.now()
        self.save(review)
