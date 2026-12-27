"""MCP tools. Citation searching, in rounds."""

from typing import Any, Literal

from mcp.server.mcpserver.exceptions import ToolError

from litpilot.domain.chasing import Seeds, parse_seeds, seeds_from_records
from litpilot.domain.importers import ImportFormatError, parse_export
from litpilot.entrypoints.mcp_tools.common import ToolContext, read_export, run_now
from litpilot.entrypoints.mcp_views import round_summary, stopping_summary
from litpilot.services.citations import chase_seeds, citation_rounds
from litpilot.services.review import (
    ChaseRoundError,
    NoSeedsError,
    Review,
    StoppingRule,
    drop_last_round,
    start_chase,
)
from litpilot.services.screening import ScreeningError, Stage


class CitationTools:
    """Each name in NAMES is one MCP tool."""

    NAMES = (
        "chase_citations",
        "chase_next_round",
        "drop_last_citation_round",
        "set_stopping_rule",
    )

    def __init__(self, context: ToolContext) -> None:
        self.context = context

    def chase_citations(
        self,
        review_id: str,
        identifiers: list[str] | None = None,
        included_path: str | None = None,
        from_stage: Literal["title_abstract", "full_text"] | None = None,
        exclude: list[str] | None = None,
    ) -> dict[str, Any]:
        """Find works cited by, and citing, the included studies (OpenAlex), as a new
        round of citation searching: its new records are those in neither the searches
        nor an earlier round, and earlier rounds are never changed. For the next round of
        iterative chasing, use chase_next_round.

        Seeds: from_stage takes the records included at that stage of this review, less
        the record ids in exclude; identifiers adds DOIs/PMIDs; included_path adds an
        export of the included studies (another screening tool's, or litpilot's RIS or
        CSV). A round that failed is replaced by the next call; to rerun a round that
        did not fail, drop it first (drop_last_citation_round). Can take several
        minutes. Without an OpenAlex API key (OPENALEX_API_KEY), OpenAlex returns at
        most 100 results, so a large citation search stops with an error.
        """
        review = self.context.review(review_id)
        seeds = parse_seeds(" ".join(identifiers or []))
        try:
            if exclude and from_stage is None:
                raise ScreeningError("exclude is only for from_stage")
            if from_stage is not None:
                with review.lock:
                    chosen = chase_seeds(review, Stage(from_stage), exclude or [])
                seeds = seeds + chosen.seeds
            if included_path:
                text = read_export(included_path)
                seeds = seeds + seeds_from_records(parse_export(text, "included"))
        except (ImportFormatError, ScreeningError) as exc:
            raise ToolError(str(exc)) from exc
        return self._chase_round(review, seeds, (), "chase_citations")

    def chase_next_round(
        self,
        review_id: str,
        from_stage: Literal["title_abstract", "full_text"] = "full_text",
        exclude: list[str] | None = None,
    ) -> dict[str, Any]:
        """The next round of iterative citation chasing: seeded with the records included
        at from_stage that were never seeds of an earlier round, by any of their versions
        (seeds_already_chased lists those left out), less the record ids in exclude.
        Screen each round before the next; stop when a round adds no new include."""
        review = self.context.review(review_id)
        try:
            with review.lock:
                chosen = chase_seeds(review, Stage(from_stage), exclude or [], new_only=True)
        except ScreeningError as exc:
            raise ToolError(str(exc)) from exc
        return self._chase_round(review, chosen.seeds, chosen.already_chased, "chase_next_round")

    def drop_last_citation_round(self, review_id: str) -> dict[str, Any]:
        """Remove the last round of citation searching, e.g. to rerun it with other seeds
        through chase_citations. Refused while it runs and once any of its records has a
        screening decision; earlier rounds are never touched."""
        review = self.context.review(review_id)
        with review.lock:
            try:
                number = drop_last_round(review)
            except ChaseRoundError as exc:
                raise ToolError(str(exc)) from exc
            self.context.step_done(review, "drop_last_citation_round")
            return {"dropped_round": number, "rounds_left": len(review.chases)}

    def _chase_round(
        self, review: Review, seeds: Seeds, already: tuple[str, ...], step: str
    ) -> dict[str, Any]:
        try:  # runs the chase here, a network call: the review is locked only around it
            started = start_chase(
                review, seeds, self.context.sources.chaser, run_now, self.context.now
            )
        except NoSeedsError as exc:
            raise ToolError(str(exc)) from exc
        if not started:
            raise ToolError(
                f"Citation round {len(review.chases)} is still running: wait for it to "
                "finish before starting another"
            )
        with review.lock:
            self.context.step_done(review, step)
            return self._round_report(review, already)

    def _round_report(self, review: Review, already: tuple[str, ...]) -> dict[str, Any]:
        flows = citation_rounds(review)
        last = flows[-1]
        result = last.search.result
        if result is None or last.found is None:
            raise ToolError(last.search.error or "Citation search did not finish")
        return {
            "round": last.number,
            "seeds_given": last.search.seeds.count,
            "seeds_found": len(result.seeds),
            "seeds_already_chased": list(already),
            "unresolved": list(result.unresolved),
            "cited_by_included": len(result.backward),
            "citing_included": len(result.forward),
            "new_records": len(last.found.records),
            "notes": list(result.notes),
            "rounds": [round_summary(flow) for flow in flows],
            "total_new_records": sum(len(f.found.records) for f in flows if f.found),
            "stopping": stopping_summary(review),
        }

    def set_stopping_rule(
        self, review_id: str, last_below: int = 1, max_rounds: int | None = None
    ) -> dict[str, Any]:
        """Set the protocol's stopping rule for iterative citation searching: a round
        that adds fewer than last_below new studies included on full text is the last,
        and there are at most max_rounds rounds (None: no maximum). The default,
        last_below=1, stops at the first round that adds none. Returns the rule and its
        verdict on the last round (also in screening_status, STATUS.md and the PRISMA
        report); the verdict never blocks chase_next_round."""
        review = self.context.review(review_id)
        with review.lock:
            try:
                review.stopping_rule = StoppingRule(last_below, max_rounds)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
            self.context.step_done(review, "set_stopping_rule")
            return stopping_summary(review)
