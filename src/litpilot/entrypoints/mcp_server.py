"""MCP server: a literature review, from the search to data charting, as tools for Claude.

Works in Claude Code and Claude Desktop (stdio transport). Run it with
`uv --directory /path/to/litpilot run litpilot-mcp`; see the README for the
registration commands. Tools return summaries, never thousands of records: full record
lists go to files (RIS/CSV) written to absolute paths the caller chooses.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from litpilot.adapters.review_files import ReviewFiles
from litpilot.entrypoints.mcp_tools.citations import CitationTools
from litpilot.entrypoints.mcp_tools.common import ToolContext, in_background, reviews_folder
from litpilot.entrypoints.mcp_tools.extraction import ExtractionTools
from litpilot.entrypoints.mcp_tools.full_text import FullTextTools
from litpilot.entrypoints.mcp_tools.output import OutputTools
from litpilot.entrypoints.mcp_tools.reviews import ReviewTools
from litpilot.entrypoints.mcp_tools.screening import ScreeningTools
from litpilot.entrypoints.mcp_tools.search import SearchTools
from litpilot.entrypoints.production import production_sources
from litpilot.services.review import Clock, ReviewStore, Sources, Submit, utc_now

INSTRUCTIONS = """\
Tools for literature reviews (systematic, scoping, rapid), from the search to the
charting of the included studies. Each step is a separate tool: use only the steps the
review needs, and stop after any of them.
- Search only: steps 0-4, then export_records to screen in Rayyan, Covidence or Zotero.
- Screened elsewhere: import_included with that tool's export of the included records,
  then carry on here (full texts, charting) from that stage.
- Whole review here: every step.
Steps:
0. suggest_terms: MeSH headings and their official synonyms for each concept, from the
   NLM. Offer them to the user; do not add terms they have not agreed to.
1. create_review: describe the question (PICO, PICOC, PCC or SPIDER concepts with free-text
   synonyms and optional MeSH/Emtree headings). Returns search strings for PubMed,
   Embase, Scopus, Web of Science, Cochrane and IEEE Xplore, to run in those databases.
   To correct the protocol later (a term a source refuses, a missing synonym), call
   update_protocol with the whole new protocol and the reason, never a new review: the
   protocol gets a new version, and the results of earlier versions are listed as
   stale until searched again or replaced with import_export(replaces=...).
2. search_sources: searches PubMed, Europe PMC, OpenAlex, ClinicalTrials.gov, Semantic
   Scholar and arXiv directly (choose the sources that fit the topic). It runs in the
   background: call search_status until searching is false. If a source failed, rerun
   it alone with search_sources(sources=[...]); the other results are kept.
   search_authors adds every work of given authors (ORCIDs or OpenAlex ids), e.g. a
   consortium's output, as one more source.
3. import_export: imports exports the user downloaded from licensed databases.
4. deduplicate, then check_known_studies against studies known to be relevant, and
   export_records to a .ris or .csv file for another screening tool.
5. Screening in two independent passes. Automated: run_screening_pass with
   reviewer="first", then "second", then "resolver", giving the protocol's eligibility
   criteria verbatim; each batch is judged by a fresh isolated model session, so the
   passes cannot see each other. By hand or by subagents: loop screening_batch ->
   record_screening for each reviewer, in separate contexts. screening_status gives
   Cohen's kappa and counts by work (versions of one study count once; works whose
   versions got contradictory verdicts are listed for the resolver), and
   screening_audit draws a sample for a human (reviewer="human");
   calling it again draws a new round of other records.
   Then retrieve_full_texts (retry=True seeks failed ones again; a ClinicalTrials.gov
   record gets its registry record as its text). missing_full_texts lists the texts it
   could not get, for the user to request (library, the authors): add_full_text for a
   PDF the user obtains, add_full_text_folder for a folder of them, matched by DOI. Then
   repeat with stage="full_text". Only if some full texts cannot be obtained,
   run_abstract_pass judges those records on their abstract instead, reported apart and
   replaced once their text is added. export_records with
   which="included_full_text" gives the included studies. To change a stage's criteria
   afterwards (a protocol amendment), amend_criteria records the new version, then the
   three passes with the new criteria judge again the records the stage included.
6. chase_citations(from_stage="full_text") from the included studies (exclude=[...]
   leaves records out); its new records join title/abstract screening (or
   export_records with which="citations"). Each call is a new round and earlier rounds
   are kept: for iterative chasing, screen a round, then call chase_next_round, which
   seeds only the included studies never chased before. drop_last_citation_round
   removes a round nobody has screened yet, to rerun it. set_stopping_rule records the
   protocol's stopping rule; screening_status gives each round's convergence (studies
   reached already known) and the rule's verdict: stop, or the next round is due.
7. Data charting of the included studies: set_extraction_form with the protocol's
   charting form, run_extraction with role="extractor" (limit=5 for a pilot), then
   role="verifier"; extraction_status follows them and export_extraction writes the
   charting table (CSV) that the synthesis works from.
8. prisma_report: PRISMA-S search report and PRISMA flow diagram.
set_output_folder keeps a folder up to date with the review's files (STATUS.md, the
exports, the PRISMA report), rewritten after every step; refresh_output_folder rewrites
them on demand. The folder is created if its parent exists and must lie outside
litpilot's own data folder.
Reviews are saved on this computer and survive restarts: list_reviews finds their
review_id. All file paths must be absolute.
"""


TOOL_NAMES = (
    "list_reviews",
    "suggest_terms",
    "create_review",
    "update_protocol",
    "search_sources",
    "search_status",
    "search_authors",
    "import_export",
    "deduplicate",
    "export_records",
    "chase_citations",
    "chase_next_round",
    "drop_last_citation_round",
    "set_stopping_rule",
    "screening_batch",
    "record_screening",
    "screening_status",
    "screening_audit",
    "run_screening_pass",
    "run_abstract_pass",
    "amend_criteria",
    "retrieve_full_texts",
    "add_full_text",
    "add_full_text_folder",
    "missing_full_texts",
    "import_included",
    "set_extraction_form",
    "run_extraction",
    "extraction_status",
    "export_extraction",
    "set_output_folder",
    "refresh_output_folder",
    "prisma_report",
    "check_known_studies",
)


@dataclass(frozen=True)
class Tools:
    """Every tool group of the server, sharing one context."""

    reviews: ReviewTools
    search: SearchTools
    citations: CitationTools
    screening: ScreeningTools
    full_text: FullTextTools
    extraction: ExtractionTools
    output: OutputTools

    @classmethod
    def build(cls, context: ToolContext) -> "Tools":
        return cls(
            ReviewTools(context),
            SearchTools(context),
            CitationTools(context),
            ScreeningTools(context),
            FullTextTools(context),
            ExtractionTools(context),
            OutputTools(context),
        )

    def by_name(self) -> dict[str, Callable[..., dict[str, Any]]]:
        groups = (
            self.reviews,
            self.search,
            self.citations,
            self.screening,
            self.full_text,
            self.extraction,
            self.output,
        )
        return {name: getattr(group, name) for group in groups for name in group.NAMES}


def create_server(
    store: ReviewStore,
    sources: Sources,
    now: Clock = utc_now,
    submit: Submit = in_background,
    sleep: Callable[[float], None] = time.sleep,
) -> MCPServer:
    tools = Tools.build(ToolContext(store, sources, now, submit, sleep)).by_name()
    server = MCPServer("litpilot", instructions=INSTRUCTIONS)
    for name in TOOL_NAMES:  # this order is the order clients list the tools in
        server.tool()(tools[name])
    return server


def main(env_file: Path = Path(".env")) -> None:
    """Entry point of `litpilot-mcp`: stdio server with the real sources."""
    load_dotenv(env_file, override=False)
    # httpx logs every request URL at INFO; NCBI only accepts its API key in the URL.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    store = ReviewStore(archive=ReviewFiles(reviews_folder()))
    create_server(store, production_sources()).run("stdio")
