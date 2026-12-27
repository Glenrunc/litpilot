"""MCP tools. Screening: batches, decisions, status, audit, automated passes, imports."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

from mcp.server.mcpserver.exceptions import ToolError

from litpilot.adapters.review_files import ReviewFileError
from litpilot.domain.dedup import VERSION_RULE
from litpilot.domain.importers import ImportFormatError, parse_export
from litpilot.domain.screening import Verdict
from litpilot.entrypoints.mcp_tools.common import ToolContext, check_round, read_export
from litpilot.entrypoints.mcp_views import (
    agreement_summary,
    convergence_summary,
    job_errors_summary,
    output_summary,
    protocol_summary,
    round_summary,
    run_summary,
    screening_record,
    stopping_summary,
)
from litpilot.services.citations import citation_rounds
from litpilot.services.full_text import full_text_counts
from litpilot.services.outside_screening import IncludedFile, import_included
from litpilot.services.review import SearchStatus
from litpilot.services.screening import (
    Reviewer,
    ScreeningError,
    Stage,
    amendments,
    draw_audit,
    merged_away,
    pass_decisions,
    pending,
    record_audit,
    record_decisions,
    screening_status,
)
from litpilot.services.screening import amend_criteria as amend
from litpilot.services.screening_pass import DEFAULT_MODELS, PassRunner


@dataclass(frozen=True)
class _PassRequest:
    reviewer: Reviewer
    criteria: str
    stage: Stage
    model: str | None
    allow_abstract: bool = False


class ScreeningInput(TypedDict):
    record_id: str  # as given by screening_batch
    decision: Literal["include", "exclude"]
    reason: str  # "Category: detail", e.g. "Wrong population: students, not developers"


class ScreeningTools:
    """Each name in NAMES is one MCP tool."""

    NAMES = (
        "screening_batch",
        "record_screening",
        "screening_status",
        "screening_audit",
        "run_screening_pass",
        "run_abstract_pass",
        "amend_criteria",
        "import_included",
    )

    def __init__(self, context: ToolContext) -> None:
        self.context = context

    def screening_batch(
        self,
        review_id: str,
        reviewer: Literal["first", "second", "resolver", "human"],
        stage: Literal["title_abstract", "full_text"] = "title_abstract",
        size: int = 20,
        round: int | None = None,
    ) -> dict[str, Any]:
        """Next records (at most size, up to 100) the reviewer has not decided yet.

        first and second are independent passes: each sees the records only, never the
        other pass's decisions. resolver gets only the records they disagree on, with both
        decisions and reasons, and the versions of each work whose versions got
        contradictory verdicts (one decision on any of them settles the work). human gets
        the latest audit round's sample (or that of round), without any decision. Judge
        each record against the protocol's eligibility criteria, then call
        record_screening. full_text covers the records included on title and abstract:
        read their full text (DOI or arXiv) before deciding.
        """
        review = self.context.review(review_id)
        with review.lock:
            check_round(reviewer, round)
            try:
                todo = pending(review, Stage(stage), Reviewer(reviewer), round)
            except ScreeningError as exc:
                raise ToolError(str(exc)) from exc
            shown = todo[: max(1, min(size, 100))]
            records: list[dict[str, Any]] = []
            for merged in shown:
                entry = screening_record(merged)
                if reviewer == "resolver":
                    entry["decisions"] = {
                        name: {"decision": d.verdict.value, "reason": d.reason}
                        for name, d in pass_decisions(review, Stage(stage), merged).items()
                    }
                records.append(entry)
            return {
                "stage": stage,
                "reviewer": reviewer,
                "remaining": len(todo),
                "records": records,
            }

    def record_screening(
        self,
        review_id: str,
        reviewer: Literal["first", "second", "resolver", "human"],
        decisions: list[ScreeningInput],
        stage: Literal["title_abstract", "full_text"] = "title_abstract",
        round: int | None = None,
    ) -> dict[str, Any]:
        """Record the reviewer's include/exclude decisions, each with its reason written as
        "Category: detail" (e.g. "Wrong population: students, not developers"); the PRISMA
        flow diagram counts exclusions per category, so reuse the same categories. A record
        decided again keeps the latest decision. The human's decisions go to the latest
        audit round, or to round to correct an earlier one. Returns the stage's screening
        status."""
        review = self.context.review(review_id)
        with review.lock:
            check_round(reviewer, round)
            entries = [(d["record_id"], Verdict(d["decision"]), d["reason"]) for d in decisions]
            try:
                if round is None:
                    record_decisions(
                        review, Stage(stage), Reviewer(reviewer), entries, self.context.now
                    )
                else:
                    record_audit(review, Stage(stage), round, entries, self.context.now)
            except ScreeningError as exc:
                raise ToolError(str(exc)) from exc
            self.context.step_done(review, "record_screening")
            return self.screening_status(review_id, stage)

    def screening_status(
        self, review_id: str, stage: Literal["title_abstract", "full_text"] = "title_abstract"
    ) -> dict[str, Any]:
        """Progress of each pass, agreement and Cohen's kappa between the first and second
        passes, unresolved disagreements, final include/exclude counts, and the human
        audit's agreement with the final verdicts for each round (human_rounds; human is
        round 1).

        Counts are by record; works gives them by study, counting the versions of one
        work (works.rule; works.linked lists them) once. inconsistent_works lists works
        whose versions got contradictory verdicts: they have no final verdict until the
        resolver settles them (run_screening_pass or record_screening with
        reviewer="resolver" on any of their records)."""
        review = self.context.review(review_id)
        with review.lock:
            status = screening_status(review, Stage(stage))
            rescreen = {a.version.number: a.rescreen for a in amendments(review, Stage(stage))}
            return {
                "stage": stage,
                "records": status.records,
                "decided": dict(status.decided),
                "agreement": agreement_summary(status.agreement),
                "unresolved": status.unresolved,
                "included": status.included,
                "excluded": status.excluded,
                "undecided": status.undecided,
                "human": agreement_summary(status.human) if status.human else None,
                "human_rounds": [
                    {"round": n, "sample_size": r.sample, **agreement_summary(r.agreement)}
                    for n, r in enumerate(status.audit_rounds, start=1)
                ],
                "works": {
                    "rule": VERSION_RULE,
                    "count": status.works.count,
                    "included": status.works.included,
                    "excluded": status.works.excluded,
                    "undecided": status.works.undecided,
                    "linked": [list(work) for work in status.works.linked],
                },
                "inconsistent_works": [list(work) for work in status.inconsistent_works],
                "citation_rounds": [round_summary(flow) for flow in citation_rounds(review)],
                "citation_convergence": convergence_summary(review),
                "stopping": stopping_summary(review),
                "protocol": protocol_summary(review),
                "output_folder": output_summary(review) or None,
                "merged_away": [
                    {
                        "key": m.key,
                        "record_id": m.record_id,
                        "data": m.data,
                        "dated": m.dated.isoformat(),
                        "used": m.used,
                    }
                    for m in merged_away(review)
                ],
                "full_texts": full_text_counts(review)._asdict(),
                "job_errors": job_errors_summary(review),
                "runs": {
                    reviewer: {**run_summary(run), "criteria_version": run.criteria_version}
                    for reviewer, run in review.screening_runs.get(stage, {}).items()
                },
                "criteria": [
                    {
                        "version": v.number,
                        "sha256": v.sha256,
                        "adopted_at": v.adopted_at.isoformat() if v.adopted_at else None,
                        "reason": v.reason,
                        "rescreen": rescreen.get(v.number, 0),  # records to judge again
                    }
                    for v in review.criteria_versions.get(stage, [])
                ],
                "amendments": [
                    {
                        "version": a.version.number,
                        "rescreen": a.rescreen,
                        "decided": dict(a.decided),
                        "agreement": agreement_summary(a.agreement),
                        "excluded": a.excluded,
                        "reasons": [list(r) for r in a.reasons],
                    }
                    for a in amendments(review, Stage(stage))
                ],
            }

    def screening_audit(
        self,
        review_id: str,
        stage: Literal["title_abstract", "full_text"] = "title_abstract",
        size: int = 50,
        round: int | None = None,
    ) -> dict[str, Any]:
        """Draw the next round of a human audit: a reproducible random sample of size
        records with a final verdict, none of them in an earlier round (earlier rounds are
        kept). round gives back a round already drawn, unchanged. Show the records to the
        user without the decisions, then record theirs with reviewer="human"."""
        review = self.context.review(review_id)
        with review.lock:
            try:
                sample = draw_audit(review, Stage(stage), size, round)
            except (ScreeningError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
            self.context.step_done(review, "screening_audit")
            number = round or len(review.audit[stage])
            records = [screening_record(m) for m in sample]
            return {"stage": stage, "round": number, "sample_size": len(sample), "records": records}

    def run_screening_pass(
        self,
        review_id: str,
        reviewer: Literal["first", "second", "resolver"],
        criteria: str,
        stage: Literal["title_abstract", "full_text"] = "title_abstract",
        model: str | None = None,
    ) -> dict[str, Any]:
        """Run a whole screening pass in the background, each batch judged by a fresh,
        isolated model session (claude -p: no tools, no settings, no memory), so the pass
        never sees another pass's decisions or this conversation.

        criteria: the protocol's eligibility criteria, verbatim; every pass of a stage must
        use the same text. model: a Claude Code model name or alias; by default both passes
        use "sonnet" (they judge every record) and the resolver "opus" (it only settles
        disagreements); give the second pass another model for two different judges. Run
        reviewer="first" and "second", then "resolver" for the disagreements and the
        works whose versions got contradictory verdicts (judged once, with every
        version's decisions). Follow
        progress with screening_status (runs; api_equivalent_usd is what the calls would
        cost at API prices: with a Claude subscription nothing is billed, they count against
        the plan's usage limits); a failed pass resumes where it stopped when started again.
        stage="full_text" needs retrieve_full_texts first: each record is judged alone from
        its full text, records without a retrieved text are skipped, and every decision must
        quote the text (a quote not found in it stops the pass). Records whose full text
        could not be obtained can then be judged on their abstract with run_abstract_pass.
        """
        request = _PassRequest(Reviewer(reviewer), criteria, Stage(stage), model)
        return self._start_pass(review_id, request)

    def run_abstract_pass(
        self,
        review_id: str,
        reviewer: Literal["first", "second", "resolver"],
        criteria: str,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Run a full-text screening pass, as run_screening_pass with stage="full_text"
        does, that also judges the records whose full text was sought but not retrieved
        (see missing_full_texts) on their title and abstract, quoting the abstract. Use
        it only when those full texts cannot be obtained: the decisions made on an
        abstract are marked as such, reported apart in the PRISMA flow diagram
        ("assessed on abstract only, full text not obtained"), never charted, and
        replaced when the full text is added (add_full_text or add_full_text_folder):
        the record is then judged again on its text. criteria: the full-text criteria,
        verbatim. Run it for "first" and "second", then "resolver"."""
        request = _PassRequest(Reviewer(reviewer), criteria, Stage.FULL_TEXT, model, True)
        return self._start_pass(review_id, request)

    def _start_pass(self, review_id: str, request: _PassRequest) -> dict[str, Any]:
        review = self.context.review(review_id)
        with review.lock:
            stage, reviewer = request.stage, request.reviewer
            if self.context.sources.judge is None:
                raise ToolError("No model is configured for automated screening on this server")
            current = review.screening_runs.get(stage, {}).get(reviewer)
            if current is not None and current.status == SearchStatus.RUNNING:
                raise ToolError(
                    f"The {reviewer} pass is already running at {stage}; follow it with "
                    "screening_status"
                )
            requested = request.model or DEFAULT_MODELS[reviewer]
            judge = self.context.sources.judge(requested)
            runner = PassRunner(
                judge,
                self.context.now,
                self.context.store.save,
                texts=self.context.store,
                model=requested,
                allow_abstract=request.allow_abstract,
            )
            try:
                runner.begin(review, stage, reviewer, request.criteria)
            except (ScreeningError, ReviewFileError, OSError) as exc:  # not saved: not started
                raise ToolError(str(exc)) from exc

            def run_pass() -> None:
                runner.run(review, stage, reviewer)
                self.context.step_done(review, "run_screening_pass")

            self.context.background(review, "run_screening_pass", run_pass)
            return {"stage": stage.value, "reviewer": reviewer.value, "started": True}

    def amend_criteria(
        self,
        review_id: str,
        stage: Literal["title_abstract", "full_text"],
        criteria: str,
        reason: str,
    ) -> dict[str, Any]:
        """Amend a stage's eligibility criteria (a protocol amendment, reported in
        PRISMA): the new text becomes the stage's next criteria version, and reason says
        why. The records the stage includes now, or has judged without a final verdict
        yet, are judged again under it; the excluded ones keep their verdict, and an audit
        decision on a record judged again no longer counts. Then run_screening_pass with
        the new criteria, for reviewer="first", "second", then "resolver": the passes
        judge those records and any not decided yet; earlier decisions are kept as
        history. A record is then included only if included under the new version.
        Refused while a pass of the stage runs."""
        review = self.context.review(review_id)
        with review.lock:
            try:
                version = amend(review, Stage(stage), criteria, reason, self.context.now)
            except ScreeningError as exc:
                raise ToolError(str(exc)) from exc
            self.context.step_done(review, "amend_criteria")
            rescreen = amendments(review, Stage(stage))[-1].rescreen  # records, not source keys
            return {"stage": stage, "version": version.number, "rescreen": rescreen}

    def import_included(
        self,
        review_id: str,
        path: str,
        screened_in: str,
        stage: Literal["title_abstract", "full_text"] = "title_abstract",
    ) -> dict[str, Any]:
        """Take a screening stage done in another tool (Rayyan, Covidence, Zotero...): path
        is that tool's export of the records it included at the stage (RIS, BibTeX, MEDLINE,
        Web of Science, Scopus CSV), and screened_in the tool's name. Every record of the
        file must be in the review (matched by its key from export_records, DOI, PMID or
        title); the stage's other records count as excluded, with no recorded reason. The
        next steps then work as usual: retrieve_full_texts, full-text screening, data
        charting. A stage imported this way takes no decisions made here, and the reverse;
        importing again replaces the stage's earlier import."""
        review = self.context.review(review_id)
        with review.lock:
            try:
                records = parse_export(read_export(path), "included")
                import_included(
                    review,
                    Stage(stage),
                    IncludedFile(screened_in, Path(path).name, records),
                    self.context.now,
                )
            except (ImportFormatError, ScreeningError) as exc:
                raise ToolError(str(exc)) from exc
            self.context.step_done(review, "import_included")
            status = screening_status(review, Stage(stage))
            return {
                "stage": stage,
                "screened_in": screened_in,
                "included": status.included,
                "excluded": status.excluded,
            }
