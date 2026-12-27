"""MCP tools. Data charting of the included studies."""

from typing import Any, Literal, NotRequired, TypedDict

from mcp.server.mcpserver.exceptions import ToolError

from litpilot.adapters.review_files import ReviewFileError
from litpilot.domain.extraction import ExtractionError, FormField, charting_csv
from litpilot.entrypoints.mcp_tools.common import ToolContext, write_file
from litpilot.entrypoints.mcp_views import job_errors_summary, run_summary
from litpilot.services.extraction import (
    DEFAULT_EXTRACTION_MODELS,
    ExtractionRunner,
    Role,
    charting_rows,
    extraction_status,
    set_form,
)
from litpilot.services.review import SearchStatus


class FieldInput(TypedDict):
    name: str  # a-z, 0-9 and _, e.g. "data_type"
    description: str  # what to chart, as defined in the protocol
    values: NotRequired[list[str]]  # allowed values; omit for free text
    multiple: NotRequired[bool]  # several values allowed (default false)


class ExtractionTools:
    """Each name in NAMES is one MCP tool."""

    NAMES = ("set_extraction_form", "run_extraction", "extraction_status", "export_extraction")

    def __init__(self, context: ToolContext) -> None:
        self.context = context

    def set_extraction_form(
        self, review_id: str, form: list[FieldInput], replace: bool = False
    ) -> dict[str, Any]:
        """Fix the charting form for the review's included studies, before reading any
        of them: the protocol's form, each field with a name, a definition and, for
        categories, the allowed values. Giving the same form again changes nothing; a
        different form is refused once studies are charted, unless replace=true, which
        discards all charting done so far (after the pilot, for instance)."""
        review = self.context.review(review_id)
        with review.lock:
            if any(r.status == SearchStatus.RUNNING for r in review.extraction_runs.values()):
                raise ToolError("Charting is running; wait for it to finish (extraction_status)")
            fields = [
                FormField(
                    f["name"],
                    f["description"],
                    tuple(f.get("values", ())),
                    f.get("multiple", False),
                )
                for f in form
            ]
            try:
                discarded = set_form(review, fields, replace)
            except ExtractionError as exc:
                raise ToolError(str(exc)) from exc
            self.context.step_done(review, "set_extraction_form")
            return {"fields": [f.name for f in review.extraction_form], "discarded": discarded}

    def run_extraction(
        self,
        review_id: str,
        role: Literal["extractor", "verifier"],
        model: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Chart the studies included on full text with the form set by
        set_extraction_form, in the background, one study per fresh isolated model session
        (claude -p), saving after each study.

        role="extractor" fills in the form from each study's full text; role="verifier"
        then checks each charting against the same text and corrects it. Every reported
        value must quote the full text word for word: a quote not found in it stops the
        run (running it again resumes). limit: chart at most this many studies in all,
        e.g. 5 for the pilot that tests the form. model: by default "sonnet" for the
        extractor and "opus" for the verifier. Studies without a retrieved full text are
        not charted (extraction_status lists them).
        """
        review = self.context.review(review_id)
        with review.lock:
            if self.context.sources.judge is None:
                raise ToolError("No model is configured for automated charting on this server")
            current = review.extraction_runs.get(role)
            if current is not None and current.status == SearchStatus.RUNNING:
                raise ToolError(f"The {role} is already running; follow it with extraction_status")
            requested = model or DEFAULT_EXTRACTION_MODELS[Role(role)]
            runner = ExtractionRunner(
                self.context.sources.judge(requested),
                self.context.now,
                self.context.store.save,
                self.context.store,
                requested,
            )
            try:
                runner.begin(review, Role(role))
            except (ExtractionError, ReviewFileError, OSError) as exc:  # not saved: not started
                raise ToolError(str(exc)) from exc

            def run_extraction() -> None:
                runner.run(review, Role(role), limit)
                self.context.step_done(review, "run_extraction")

            self.context.background(review, "run_extraction", run_extraction)
            return {"role": role, "started": True}

    def extraction_status(self, review_id: str) -> dict[str, Any]:
        """Progress of data charting: studies included on full text, those without a full
        text (not charted), studies charted and verified, fields the verifier corrected,
        and each run (model, api_equivalent_usd, error)."""
        review = self.context.review(review_id)
        with review.lock:
            status = extraction_status(review)
            return {
                "fields": [f.name for f in review.extraction_form],
                "studies": status.studies,
                "without_text": status.without_text,
                "extracted": status.extracted,
                "verified": status.verified,
                "corrected_fields": status.corrected_fields,
                "runs": {role: run_summary(run) for role, run in review.extraction_runs.items()},
                "job_errors": job_errors_summary(review),
            }

    def export_extraction(
        self, review_id: str, path: str, overwrite: bool = False
    ) -> dict[str, Any]:
        """Write the charting table to an absolute .csv path: one row per charted study,
        and per field its value, the quote it rests on, whether the verifier confirmed
        ("verified") or corrected it ("corrected", with its note) or has not checked it
        yet ("unverified")."""
        review = self.context.review(review_id)
        with review.lock:
            rows = charting_rows(review)
            if not rows:
                raise ToolError(
                    'No study is charted yet: run run_extraction with role="extractor" first'
                )
            text = charting_csv(review.extraction_form, rows)
            return {"path": write_file(path, text, overwrite), "studies": len(rows)}
