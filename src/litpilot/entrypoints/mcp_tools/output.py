"""MCP tools. Exports, the output folder and the PRISMA report."""

import os
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver.exceptions import ToolError

from litpilot import __version__
from litpilot.domain.export import to_csv, to_ris
from litpilot.domain.prisma import flow_svg, to_markdown
from litpilot.entrypoints.mcp_tools.common import (
    ToolContext,
    absolute_path,
    data_folder,
    write_file,
)
from litpilot.entrypoints.mcp_views import output_summary
from litpilot.services.citations import citation_records
from litpilot.services.output_folder import FILE_NAMES
from litpilot.services.report import build_report
from litpilot.services.review import OutputFolder, Review
from litpilot.services.screening import Stage, included


class OutputTools:
    """Each name in NAMES is one MCP tool."""

    NAMES = ("export_records", "set_output_folder", "refresh_output_folder", "prisma_report")

    def __init__(self, context: ToolContext) -> None:
        self.context = context

    def export_records(
        self,
        review_id: str,
        path: str,
        which: Literal[
            "search", "citations", "included_title_abstract", "included_full_text"
        ] = "search",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Write records to an absolute .ris or .csv path for screening tools.

        which="search" exports the deduplicated search results; which="citations"
        exports the new records found by chase_citations, every round (the CSV gives
        each record's round); which="included_title_abstract"
        or "included_full_text" exports the records included at that screening stage.
        """
        review = self.context.review(review_id)
        with review.lock:
            suffix = Path(path).suffix.lower()
            if suffix not in {".ris", ".csv"}:
                raise ToolError(f"Path must end in .ris or .csv, not {suffix or 'no extension'!r}")
            rounds: list[int] | None = None
            if which == "search":
                records = review.deduplicate().records
            elif which.startswith("included_"):
                records = included(review, Stage(which.removeprefix("included_")))
            else:
                if review.chase_candidates() is None:
                    raise ToolError("No citation search yet: call chase_citations first")
                records, rounds = citation_records(review)
            text = to_ris(records) if suffix == ".ris" else to_csv(records, rounds)
            return {"path": write_file(path, text, overwrite), "records": len(records)}

    def set_output_folder(self, review_id: str, folder: str | None) -> dict[str, Any]:
        """Keep a folder (absolute path; None turns it off) up to date with the review's
        files. The folder is created when its parent exists (never the parents); it must
        be writable and outside litpilot's own data folder (LITPILOT_REVIEWS_DIR when
        set), which is refused. The files are rewritten under fixed names at the end of
        every step that changes the review: STATUS.md (the review's figures), search.csv,
        citations.csv, included_title_abstract.csv, included_full_text.csv, extraction.csv (once a
        charting form exists), prisma.md, prisma_flow.svg, and the full text of each
        study included on full text as fulltext/<record id>.txt (':' and other
        characters unsafe in a file name become '_'). MANIFEST.json gives the folder's
        format_version, each CSV's columns and which file holds which record's text.
        The files are written at once; litpilot removes the texts it no longer lists from
        fulltext/, never touches other files, and never runs git. Full texts are
        copyrighted: keep the folder out of any public repository. A failed refresh
        never fails the step: screening_status shows it (output_folder)."""
        review = self.context.review(review_id)
        with review.lock:
            if folder is None:
                review.output_folder = None
                self.context.store.save(review)
                return {"output_folder": None, "written": []}
            path = absolute_path(folder)
            data = data_folder().resolve()
            if path.resolve().is_relative_to(data):
                raise ToolError(
                    f"{path} is inside litpilot's own data folder: choose another folder"
                )
            if not path.exists() and path.parent.is_dir():
                try:
                    path.mkdir()
                except OSError as exc:
                    raise ToolError(f"Cannot create {path}: {exc}") from exc
            if not path.is_dir():
                raise ToolError(f"No folder at {path}")
            if not os.access(path, os.W_OK):
                raise ToolError(f"{path} is not writable")
            review.output_folder = OutputFolder(str(path))
            return self._refreshed(review, "set_output_folder")

    def refresh_output_folder(self, review_id: str) -> dict[str, Any]:
        """Rewrite the review's output folder now (see set_output_folder)."""
        review = self.context.review(review_id)
        with review.lock:
            if review.output_folder is None:
                raise ToolError("This review has no output folder: call set_output_folder first")
            return self._refreshed(review, "refresh_output_folder")

    def _refreshed(self, review: Review, step: str) -> dict[str, Any]:
        self.context.step_done(review, step)
        output = output_summary(review)
        written = list(FILE_NAMES) + (["extraction.csv"] if review.extraction_form else [])
        return {"output_folder": output, "written": [] if output["error"] else written}

    def prisma_report(
        self,
        review_id: str,
        markdown_path: str | None = None,
        svg_path: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Return the PRISMA-S search report (Markdown) and optionally write it and the
        PRISMA flow diagram (SVG) to absolute paths. Items the tool cannot know are
        marked [to complete]."""
        review = self.context.review(review_id)
        with review.lock:
            report = build_report(review, self.context.now().date(), __version__)
            markdown = to_markdown(report)
            written: list[str] = []
            if markdown_path:
                written.append(write_file(markdown_path, markdown, overwrite))
            if svg_path:
                written.append(write_file(svg_path, flow_svg(report), overwrite))
            return {"markdown": markdown, "written": written}
