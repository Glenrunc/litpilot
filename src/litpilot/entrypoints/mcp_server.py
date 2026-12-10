"""MCP server: a literature review, from the search to data charting, as tools for Claude.

Works in Claude Code and Claude Desktop (stdio transport). Run it with
`uv --directory /path/to/litpilot run litpilot-mcp`; see the README for the
registration commands. Tools return summaries, never thousands of records: full record
lists go to files (RIS/CSV) written to absolute paths the caller chooses.
"""

import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from litpilot import __version__
from litpilot.adapters.full_text import MAX_PDF_BYTES, FullTextError, local_pdf, pdf_dois
from litpilot.adapters.output_folder import AtomicFolderWriter
from litpilot.adapters.review_files import ReviewFileError, ReviewFiles
from litpilot.domain.api_queries import (
    build_arxiv,
    build_clinicaltrials,
    build_europepmc,
    build_openalex,
    build_semantic_scholar,
)
from litpilot.domain.chasing import Seeds, parse_seeds, seeds_from_records
from litpilot.domain.dedup import VERSION_RULE, MergedRecord
from litpilot.domain.export import screening_id, to_csv, to_ris
from litpilot.domain.extraction import ExtractionError, FormField, charting_csv
from litpilot.domain.importers import ImportFormatError, parse_export
from litpilot.domain.mesh import free_text_synonyms
from litpilot.domain.prisma import flow_svg, to_markdown
from litpilot.domain.protocol import Protocol, ProtocolError
from litpilot.domain.query import DATABASE_LABELS, build_all
from litpilot.domain.record import Record
from litpilot.domain.screening import Agreement, Verdict
from litpilot.domain.sources import SourceError
from litpilot.domain.validation import check_known_studies
from litpilot.entrypoints.production import production_sources
from litpilot.entrypoints.web.forms import MAX_UPLOAD_BYTES, decode_upload
from litpilot.services.extraction import (
    DEFAULT_EXTRACTION_MODELS,
    ExtractionRunner,
    Role,
    charting_rows,
    extraction_status,
    set_form,
)
from litpilot.services.full_text import (
    LocalPdf,
    add_full_text,
    add_full_texts,
    forget_failed_retrievals,
    full_text_counts,
    retrieve_full_texts,
)
from litpilot.services.output_folder import FILE_NAMES, refresh_output
from litpilot.services.report import build_report
from litpilot.services.review import (
    ChaseRoundError,
    Clock,
    NoSeedsError,
    OutputFolder,
    Review,
    ReviewStore,
    ScreeningRun,
    SearchStatus,
    Sources,
    Submit,
    add_author_search,
    drop_last_round,
    import_export,
    start_chase,
    start_search,
    utc_now,
)
from litpilot.services.screening import (
    DEFAULT_MODELS,
    IncludedFile,
    PassRunner,
    Reviewer,
    RoundFlow,
    ScreeningError,
    Stage,
    chase_seeds,
    citation_rounds,
    draw_audit,
    import_included,
    included,
    merged_away,
    pass_decisions,
    pending,
    record_audit,
    record_decisions,
    screening_status,
)

NO_OPENALEX_KEY = (
    "No OPENALEX_API_KEY is set: OpenAlex returns at most 100 results without a free API "
    "key, so a larger OpenAlex search or citation search stops with an error. Get a key "
    "at openalex.org and set OPENALEX_API_KEY before searching."
)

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
   Then retrieve_full_texts (retry=True seeks failed ones again; add_full_text for PDFs
   the user obtains another way, add_full_text_folder for a folder of them, matched by
   DOI) and
   repeat with stage="full_text"; export_records with
   which="included_full_text" gives the included studies.
6. chase_citations(from_stage="full_text") from the included studies (exclude=[...]
   leaves records out); its new records join title/abstract screening (or
   export_records with which="citations"). Each call is a new round and earlier rounds
   are kept: for iterative chasing, screen a round, then call chase_next_round, which
   seeds only the included studies never chased before. drop_last_citation_round
   removes a round nobody has screened yet, to rerun it.
7. Data charting of the included studies: set_extraction_form with the protocol's
   charting form, run_extraction with role="extractor" (limit=5 for a pilot), then
   role="verifier"; extraction_status follows them and export_extraction writes the
   charting table (CSV) that the synthesis works from.
8. prisma_report: PRISMA-S search report and PRISMA flow diagram.
set_output_folder keeps a folder up to date with the review's files (STATUS.md, the
exports, the PRISMA report), rewritten after every step; refresh_output_folder rewrites
them on demand.
Reviews are saved on this computer and survive restarts: list_reviews finds their
review_id. All file paths must be absolute.
"""


class ConceptInput(TypedDict):
    element: str  # an element of the framework, e.g. "Population" for PICO
    label: str
    free_text: list[str]  # synonyms; trailing * truncates (root of at least 4 letters)
    mesh: NotRequired[list[str]]
    emtree: NotRequired[list[str]]


class ScreeningInput(TypedDict):
    record_id: str  # as given by screening_batch
    decision: Literal["include", "exclude"]
    reason: str  # "Category: detail", e.g. "Wrong population: students, not developers"


class FieldInput(TypedDict):
    name: str  # a-z, 0-9 and _, e.g. "data_type"
    description: str  # what to chart, as defined in the protocol
    values: NotRequired[list[str]]  # allowed values; omit for free text
    multiple: NotRequired[bool]  # several values allowed (default false)


class LimitsInput(TypedDict, total=False):
    year_from: int
    year_to: int
    languages: list[str]


POLL_SECONDS = 1.0
MAX_WAIT_SECONDS = 120


def _run_now(job: Callable[[], None]) -> None:
    job()


def _in_background(job: Callable[[], None]) -> None:
    threading.Thread(target=job, daemon=True).start()


def _absolute(path: str) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        raise ToolError(f"Use an absolute path, not {path!r}")
    return resolved


def _write(path: str, text: str, overwrite: bool) -> str:
    target = _absolute(path)
    if target.exists() and not overwrite:
        raise ToolError(f"{target} already exists; pass overwrite=true to replace it")
    if not target.parent.is_dir():
        raise ToolError(f"Folder {target.parent} does not exist")
    target.write_text(text, encoding="utf-8")
    return str(target)


def _read_export(path: str) -> str:
    source = _absolute(path)
    if not source.is_file():
        raise ToolError(f"No file at {source}")
    data = source.read_bytes()
    if len(data) > MAX_UPLOAD_BYTES:
        raise ToolError(f"{source.name} is larger than 50 MB")
    return decode_upload(data)


def _screening_record(merged: MergedRecord) -> dict[str, Any]:
    r = merged.record
    return {
        "record_id": merged.members[0],
        "title": r.title,
        "abstract": r.abstract,
        "year": r.year,
        "journal": r.journal,
        "keywords": list(r.keywords),
        "doi": r.doi,
        "sources": list(merged.sources),
    }


def _check_round(reviewer: str, audit_round: int | None) -> None:
    if audit_round is not None and reviewer != "human":
        raise ToolError('round is only for reviewer="human"')


def _agreement(agreement: Agreement) -> dict[str, Any]:
    return {
        "compared": agreement.compared,
        "agreed": agreement.agreed,
        "percent": agreement.percent,
        "kappa": agreement.kappa,
        "disagreements": list(agreement.disagreements),
    }


def _output_summary(review: Review) -> dict[str, Any]:
    output = review.output_folder
    if output is None:
        return {}
    return {
        "path": output.path,
        "refreshed_at": output.refreshed_at.isoformat() if output.refreshed_at else None,
        "step": output.step,
        "error": output.error,
    }


def _round_summary(flow: RoundFlow) -> dict[str, Any]:
    search, found = flow.search, flow.found
    result = search.result
    return {
        "round": flow.number,
        "status": search.status.value,
        "searched_on": search.finished_at.date().isoformat() if search.finished_at else None,
        "seeds_given": search.seeds.count,
        "seeds_found": len(result.seeds) if result else 0,
        "cited_by_included": len(result.backward) if result else 0,
        "citing_included": len(result.forward) if result else 0,
        "new_records": len(found.records) if found else 0,
        "title_abstract": flow.title_abstract._asdict(),
        "full_text": flow.full_text._asdict(),
        "error": search.error,
    }


def _run_summary(run: ScreeningRun) -> dict[str, Any]:
    return {
        "status": run.status.value,
        "model": run.model,
        "prompt_version": run.prompt_version,
        "batches": run.batches,
        "decided": run.decided,
        "omitted": run.omitted,
        "requoted": run.requoted,
        "api_equivalent_usd": run.api_equivalent_usd,
        "error": run.error,
    }


def _summary(merged: MergedRecord, position: int) -> dict[str, Any]:
    r = merged.record
    return {
        "id": screening_id(position),
        "title": r.title,
        "year": r.year,
        "doi": r.doi,
        "sources": list(merged.sources),
    }


class ReviewTools:
    """The tool implementations; each public method becomes one MCP tool."""

    def __init__(
        self,
        store: ReviewStore,
        sources: Sources,
        now: Clock = utc_now,
        submit: Submit = _in_background,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.store = store
        self.searchers = sources.searchers
        self.chaser = sources.chaser
        self.author_searcher = sources.author_searcher
        self.openalex_keyed = sources.openalex_keyed
        self.suggester = sources.suggester
        self.judge_for = sources.judge
        self.finder = sources.finder
        self._retrieving: set[str] = set()  # review ids whose full texts are being sought
        self.now = now
        self.submit = submit
        self.sleep = sleep
        self.writer = AtomicFolderWriter()

    def _step_done(self, review: Review, step: str) -> None:
        """Save the review at the end of a step, then refresh its output folder, if it
        has one: a failed refresh is recorded on the review, never raised."""
        self.store.save(review)
        if review.output_folder is not None:
            refresh_output(review, self.writer, self.now, __version__, step)
            self.store.save(review)

    def _review(self, review_id: str) -> Review:
        try:
            review = self.store.get(review_id)
        except ReviewFileError as exc:
            raise ToolError(str(exc)) from exc
        if review is None:
            raise ToolError(
                f"Unknown review_id {review_id!r}: call list_reviews to find saved reviews"
            )
        return review

    def list_reviews(self) -> dict[str, Any]:
        """List saved reviews, most recently changed first, with their review_id."""
        return {
            "reviews": [
                {"review_id": s.id, "title": s.title, "saved_at": s.saved_at.isoformat()}
                for s in self.store.summaries()
            ]
        }

    def suggest_terms(
        self, text: str, existing_free_text: list[str] | None = None
    ) -> dict[str, Any]:
        """Suggest MeSH headings for a concept (e.g. "type 2 diabetes") and the official
        synonyms of each heading usable as free-text terms, minus those in
        existing_free_text. Suggestions only: confirm them with the user."""
        if not text.strip():
            raise ToolError("Give a concept or term to look up")
        try:
            suggestions = self.suggester(text.strip())
        except SourceError as exc:
            raise ToolError(str(exc)) from exc
        existing = existing_free_text or []
        return {
            "text": text.strip(),
            "suggestions": [
                {
                    "heading": s.heading,
                    "ui": s.ui,
                    "scope_note": s.scope_note,
                    "free_text_synonyms": list(free_text_synonyms(s, existing)),
                }
                for s in suggestions
            ],
        }

    def create_review(
        self,
        title: str,
        framework: Literal["PICO", "PICOC", "PCC", "SPIDER"],
        concepts: list[ConceptInput],
        limits: LimitsInput | None = None,
    ) -> dict[str, Any]:
        """Create a review from its question and return the search string for each database.

        framework is PICO, PICOC (PICO plus Context, common outside health), PCC or
        SPIDER. Concepts are combined with AND and the terms of one concept with OR.
        Search strings, and the queries of the open sources searched directly, come with
        notes on what a database cannot express or how litpilot works around it. Run the strings
        in Embase, Scopus, Web of Science, Cochrane or IEEE Xplore yourself, then import the exports
        with import_export.
        """
        data = {"title": title, "framework": framework, "concepts": concepts, "limits": limits}
        try:
            protocol = Protocol.from_dict(data)
        except ProtocolError as exc:
            raise ToolError(str(exc)) from exc
        review = self.store.create(protocol)
        openalex = build_openalex(protocol)
        europepmc = build_europepmc(protocol)
        registry = build_clinicaltrials(protocol)
        semantic_scholar = build_semantic_scholar(protocol)
        arxiv = build_arxiv(protocol)
        return {
            "review_id": review.id,
            "notes": [] if self.openalex_keyed else [NO_OPENALEX_KEY],
            "search_strings": [
                {"database": DATABASE_LABELS[s.database], "query": s.query, "notes": list(s.notes)}
                for s in build_all(protocol)
            ],
            "open_source_queries": {
                "openalex": {"filter": openalex.filter, "notes": list(openalex.notes)},
                "europepmc": {"query": europepmc.query, "notes": list(europepmc.notes)},
                "clinicaltrials": {
                    "term": registry.term,
                    "filter": registry.filter,
                    "notes": list(registry.notes),
                },
                "semanticscholar": {
                    "query": semantic_scholar.query,
                    "year": semantic_scholar.year,
                    "notes": list(semantic_scholar.notes),
                },
                "arxiv": {"search_query": arxiv.search_query, "notes": list(arxiv.notes)},
            },
        }

    def search_sources(
        self, review_id: str, sources: list[str] | None = None, wait_seconds: int = 30
    ) -> dict[str, Any]:
        """Start searching the open sources directly, wait up to wait_seconds (at most
        120), and report each source's status, hits and errors so far.

        sources defaults to all of: pubmed, europepmc, openalex, clinicaltrials,
        semanticscholar, arxiv (arXiv covers preprints in physics, computer science,
        quantitative biology and related fields). Results of sources not listed are
        kept, so a failed source can be rerun alone. A full search can take several
        minutes: while searching is true, call search_status.
        """
        review = self._review(review_id)
        names = sources or list(self.searchers)
        unknown = [n for n in names if n not in self.searchers]
        if unknown:
            raise ToolError(f"Unknown sources {unknown}; choose from {list(self.searchers)}")
        if review.searching:
            raise ToolError("A search is already running for this review; call search_status")

        def submit_and_save(job: Callable[[], None]) -> None:
            def run() -> None:
                job()
                if review.searching:  # other sources still running
                    self.store.save(review)
                else:
                    self._step_done(review, "search_sources")

            self.submit(run)

        start_search(review, {n: self.searchers[n] for n in names}, submit_and_save, self.now)
        self.store.save(review)
        return self._search_report(review, wait_seconds)

    def search_status(self, review_id: str, wait_seconds: int = 60) -> dict[str, Any]:
        """Wait up to wait_seconds (at most 120) for the running search to finish, then
        report each source's status, hits and errors, and the PRISMA counts so far.
        How each source adapted the search is in prisma_report (item 8)."""
        return self._search_report(self._review(review_id), wait_seconds)

    def _wait_while(self, busy: Callable[[], bool], wait_seconds: int) -> None:
        """Poll until busy() is false or wait_seconds (at most MAX_WAIT_SECONDS) passed."""
        waited = 0.0
        while busy() and waited < min(wait_seconds, MAX_WAIT_SECONDS):
            self.sleep(POLL_SECONDS)
            waited += POLL_SECONDS

    def _search_report(self, review: Review, wait_seconds: int) -> dict[str, Any]:
        self._wait_while(lambda: review.searching, wait_seconds)
        results = {
            name: {
                "status": search.status.value,
                "hits": search.result.total if search.result else None,
                "retrieved": len(search.result.records) if search.result else 0,
                "error": search.error,
            }
            for name, search in review.searches.items()
        }
        return {"searching": review.searching, "sources": results, **self._counts(review)}

    def _counts(self, review: Review) -> dict[str, Any]:
        dedup = review.deduplicate()
        return {
            "identified": dict(dedup.identified),
            "duplicates_removed": dedup.duplicates_removed,
            "to_screen": len(dedup.records),
        }

    def search_authors(self, review_id: str, authors: list[str]) -> dict[str, Any]:
        """Search every work of the given authors in OpenAlex, e.g. what a consortium
        published, alongside the topic search: authors are ORCIDs or OpenAlex author ids
        (A123), at most 100; names are refused (homonyms). The protocol's year and
        language limits apply, not its concepts. The works become a source of the review
        ("authors"), deduplicated and screened with the others, and reported in PRISMA-S
        as an OpenAlex author search with the resolved authors; a new call replaces it.
        An unknown author stops the search and leaves the review unchanged."""
        review = self._review(review_id)
        if self.author_searcher is None:
            raise ToolError("No author search is configured on this server")
        try:
            result = self.author_searcher(review.protocol, authors)
        except (SourceError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        add_author_search(review, result, self.now)
        self._step_done(review, "search_authors")
        return {
            "hits": result.total,
            "retrieved": len(result.records),
            "authors": list(result.notes),
            **self._counts(review),
        }

    def import_export(self, review_id: str, path: str, database: str) -> dict[str, Any]:
        """Import an export file from a database (RIS, BibTeX, PubMed MEDLINE, Web of
        Science tab-delimited or Scopus CSV). database names its source, e.g. embase,
        acm or ieee."""
        review = self._review(review_id)
        try:
            imported = import_export(
                review, Path(path).name, database, _read_export(path), self.now
            )
        except ImportFormatError as exc:
            raise ToolError(f"Could not import {path}: {exc}") from exc
        self._step_done(review, "import_export")
        return {
            "file": imported.filename,
            "database": imported.source,
            "format": imported.format,
            "records": imported.count,
            **self._counts(review),
        }

    def deduplicate(self, review_id: str, sample: int = 10) -> dict[str, Any]:
        """Deduplicate every record of the review and return PRISMA counts plus the first
        `sample` records. Use export_records for the full list."""
        review = self._review(review_id)
        dedup = review.deduplicate()
        shown = dedup.records[: max(sample, 0)]
        return {
            **self._counts(review),
            "merged_groups": len(dedup.merges),
            "sample": [_summary(m, i) for i, m in enumerate(shown, 1)],
        }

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
        review = self._review(review_id)
        suffix = Path(path).suffix.lower()
        if suffix not in {".ris", ".csv"}:
            raise ToolError(f"Path must end in .ris or .csv, not {suffix or 'no extension'!r}")
        rounds: list[int] | None = None
        if which == "search":
            records = review.deduplicate().records
        elif which.startswith("included_"):
            records = included(review, Stage(which.removeprefix("included_")))
        else:
            found = [(n, f) for n, f in enumerate(review.chase_rounds(), start=1) if f]
            if not found:
                raise ToolError("No citation search yet: call chase_citations first")
            records = tuple(m for _, f in found for m in f.records)
            rounds = [n for n, f in found for _ in f.records]
        text = to_ris(records) if suffix == ".ris" else to_csv(records, rounds)
        return {"path": _write(path, text, overwrite), "records": len(records)}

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
        review = self._review(review_id)
        _check_round(reviewer, round)
        try:
            todo = pending(review, Stage(stage), Reviewer(reviewer), round)
        except ScreeningError as exc:
            raise ToolError(str(exc)) from exc
        shown = todo[: max(1, min(size, 100))]
        records = []
        for merged in shown:
            entry = _screening_record(merged)
            if reviewer == "resolver":
                entry["decisions"] = {
                    name: {"decision": d.verdict.value, "reason": d.reason}
                    for name, d in pass_decisions(review, Stage(stage), merged).items()
                }
            records.append(entry)
        return {"stage": stage, "reviewer": reviewer, "remaining": len(todo), "records": records}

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
        review = self._review(review_id)
        _check_round(reviewer, round)
        entries = [(d["record_id"], Verdict(d["decision"]), d["reason"]) for d in decisions]
        try:
            if round is None:
                record_decisions(review, Stage(stage), Reviewer(reviewer), entries, self.now)
            else:
                record_audit(review, Stage(stage), round, entries, self.now)
        except ScreeningError as exc:
            raise ToolError(str(exc)) from exc
        self._step_done(review, "record_screening")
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
        review = self._review(review_id)
        status = screening_status(review, Stage(stage))
        return {
            "stage": stage,
            "records": status.records,
            "decided": dict(status.decided),
            "agreement": _agreement(status.agreement),
            "unresolved": status.unresolved,
            "included": status.included,
            "excluded": status.excluded,
            "undecided": status.undecided,
            "human": _agreement(status.human) if status.human else None,
            "human_rounds": [
                {"round": n, "sample_size": r.sample, **_agreement(r.agreement)}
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
            "citation_rounds": [_round_summary(flow) for flow in citation_rounds(review)],
            "output_folder": _output_summary(review) or None,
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
            "runs": {
                reviewer: _run_summary(run)
                for reviewer, run in review.screening_runs.get(stage, {}).items()
            },
        }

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
        quote the text (a quote not found in it stops the pass).
        """
        review = self._review(review_id)
        pass_stage = Stage(stage)
        if self.judge_for is None:
            raise ToolError("No model is configured for automated screening on this server")
        current = review.screening_runs.get(pass_stage, {}).get(reviewer)
        if current is not None and current.status == SearchStatus.RUNNING:
            raise ToolError(
                f"The {reviewer} pass is already running at {stage}; follow it with "
                "screening_status"
            )
        requested = model or DEFAULT_MODELS[Reviewer(reviewer)]
        judge = self.judge_for(requested)
        runner = PassRunner(judge, self.now, self.store.save, texts=self.store, model=requested)
        try:
            runner.begin(review, pass_stage, Reviewer(reviewer), criteria)
        except ScreeningError as exc:
            raise ToolError(str(exc)) from exc

        def run_pass() -> None:
            runner.run(review, pass_stage, Reviewer(reviewer))
            self._step_done(review, "run_screening_pass")

        self.submit(run_pass)
        return {"stage": stage, "reviewer": reviewer, "started": True}

    def retrieve_full_texts(
        self, review_id: str, wait_seconds: int = 30, retry: bool = False
    ) -> dict[str, Any]:
        """Seek the open-access full text (PDF) of every record included on title and
        abstract, in the background, waiting up to wait_seconds (at most 120). Records
        sought before are not sought again, unless retry=True: the records whose
        retrieval failed (a transient HTTP 502 or network error) are then sought again;
        retrieved texts, and those added with add_full_text, are never touched. Returns
        the counts, the records sought again (retried) and, for each record not
        retrieved, why; follow progress with screening_status (full_texts)."""
        review = self._review(review_id)
        if self.finder is None:
            raise ToolError("No full-text finder is configured on this server")
        finder = self.finder
        retried: list[str] = []
        if retry and review.id not in self._retrieving:
            retried = forget_failed_retrievals(review)
            self.store.save(review)
        if review.id not in self._retrieving:
            self._retrieving.add(review.id)

            def job() -> None:
                try:
                    retrieve_full_texts(review, finder, self.store, self.now, self.store.save)
                finally:
                    self._retrieving.discard(review.id)
                    self._step_done(review, "retrieve_full_texts")

            self.submit(job)
        self._wait_while(lambda: review.id in self._retrieving, wait_seconds)
        return {
            "running": review.id in self._retrieving,
            "retried": retried,
            "full_texts": full_text_counts(review)._asdict(),
            "not_retrieved": {
                key: info.reason
                for key in (m.members[0] for m in included(review, Stage.TITLE_ABSTRACT))
                if (info := review.full_texts.get(key)) is not None and not info.retrieved
            },
        }

    def add_full_text_folder(self, review_id: str, folder: str) -> dict[str, Any]:
        """Add every PDF of a folder (absolute path; e.g. a reference manager's export)
        to the records included on title and abstract, matched only by a DOI the PDF
        states in its metadata or on its first page; no title matching. Reports the
        files matched (file -> record_id), unmatched, ambiguous (several records, or
        several files for one record), refused (a text already screened on is never
        replaced) and unreadable."""
        review = self._review(review_id)
        source = _absolute(folder)
        if not source.is_dir():
            raise ToolError(f"No folder at {source}")
        pdfs: list[LocalPdf] = []
        unreadable: dict[str, str] = {}
        for path in sorted(p for p in source.iterdir() if p.suffix.lower() == ".pdf"):
            if path.stat().st_size > MAX_PDF_BYTES:
                unreadable[path.name] = f"{path.name} is larger than 40 MB"
                continue
            data = path.read_bytes()
            try:
                found = local_pdf(data, path.name)  # checks it is a PDF first
                pdfs.append(LocalPdf(path.name, pdf_dois(data), found))
            except FullTextError as exc:
                unreadable[path.name] = str(exc)
        result = add_full_texts(review, pdfs, self.store, self.now)
        self._step_done(review, "add_full_text_folder")
        return {
            "matched": result.matched,
            "unmatched": result.unmatched,
            "ambiguous": result.ambiguous,
            "refused": result.refused,
            "unreadable": unreadable,
            "full_texts": full_text_counts(review)._asdict(),
        }

    def add_full_text(self, review_id: str, record_id: str, path: str) -> dict[str, Any]:
        """Add a full text (PDF) the user obtained themselves (library access, the
        authors) for a record included on title and abstract, such as one
        retrieve_full_texts could not get; record_id is any of the record's keys. It
        replaces a failed retrieval, but never a text already screened on."""
        review = self._review(review_id)
        source = _absolute(path)
        if not source.is_file():
            raise ToolError(f"No file at {source}")
        if source.stat().st_size > MAX_PDF_BYTES:  # checked before reading it into memory
            raise ToolError(f"{source.name} is larger than 40 MB")
        try:
            found = local_pdf(source.read_bytes(), source.name)
            key = add_full_text(review, record_id, found, self.store, self.now)
        except (FullTextError, ScreeningError) as exc:
            raise ToolError(str(exc)) from exc
        self._step_done(review, "add_full_text")
        return {
            "record_id": key,
            "pages": found.pages,
            "chars": len(found.text),
            "full_texts": full_text_counts(review)._asdict(),
        }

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
        review = self._review(review_id)
        try:
            records = parse_export(_read_export(path), "included")
            import_included(
                review, Stage(stage), IncludedFile(screened_in, Path(path).name, records), self.now
            )
        except (ImportFormatError, ScreeningError) as exc:
            raise ToolError(str(exc)) from exc
        self._step_done(review, "import_included")
        status = screening_status(review, Stage(stage))
        return {
            "stage": stage,
            "screened_in": screened_in,
            "included": status.included,
            "excluded": status.excluded,
        }

    def set_extraction_form(
        self, review_id: str, form: list[FieldInput], replace: bool = False
    ) -> dict[str, Any]:
        """Fix the charting form for the review's included studies, before reading any
        of them: the protocol's form, each field with a name, a definition and, for
        categories, the allowed values. Giving the same form again changes nothing; a
        different form is refused once studies are charted, unless replace=true, which
        discards all charting done so far (after the pilot, for instance)."""
        review = self._review(review_id)
        if any(r.status == SearchStatus.RUNNING for r in review.extraction_runs.values()):
            raise ToolError("Charting is running; wait for it to finish (extraction_status)")
        fields = [
            FormField(
                f["name"], f["description"], tuple(f.get("values", ())), f.get("multiple", False)
            )
            for f in form
        ]
        try:
            discarded = set_form(review, fields, replace)
        except ExtractionError as exc:
            raise ToolError(str(exc)) from exc
        self._step_done(review, "set_extraction_form")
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
        review = self._review(review_id)
        if self.judge_for is None:
            raise ToolError("No model is configured for automated charting on this server")
        current = review.extraction_runs.get(role)
        if current is not None and current.status == SearchStatus.RUNNING:
            raise ToolError(f"The {role} is already running; follow it with extraction_status")
        requested = model or DEFAULT_EXTRACTION_MODELS[Role(role)]
        runner = ExtractionRunner(
            self.judge_for(requested), self.now, self.store.save, self.store, requested
        )
        try:
            runner.begin(review, Role(role))
        except ExtractionError as exc:
            raise ToolError(str(exc)) from exc

        def run_extraction() -> None:
            runner.run(review, Role(role), limit)
            self._step_done(review, "run_extraction")

        self.submit(run_extraction)
        return {"role": role, "started": True}

    def extraction_status(self, review_id: str) -> dict[str, Any]:
        """Progress of data charting: studies included on full text, those without a full
        text (not charted), studies charted and verified, fields the verifier corrected,
        and each run (model, api_equivalent_usd, error)."""
        review = self._review(review_id)
        status = extraction_status(review)
        return {
            "fields": [f.name for f in review.extraction_form],
            "studies": status.studies,
            "without_text": status.without_text,
            "extracted": status.extracted,
            "verified": status.verified,
            "corrected_fields": status.corrected_fields,
            "runs": {role: _run_summary(run) for role, run in review.extraction_runs.items()},
        }

    def export_extraction(
        self, review_id: str, path: str, overwrite: bool = False
    ) -> dict[str, Any]:
        """Write the charting table to an absolute .csv path: one row per charted study,
        and per field its value, the quote it rests on, whether the verifier confirmed
        ("verified") or corrected it ("corrected", with its note) or has not checked it
        yet ("unverified")."""
        review = self._review(review_id)
        rows = charting_rows(review)
        if not rows:
            raise ToolError(
                'No study is charted yet: run run_extraction with role="extractor" first'
            )
        text = charting_csv(review.extraction_form, rows)
        return {"path": _write(path, text, overwrite), "studies": len(rows)}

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
        review = self._review(review_id)
        try:
            sample = draw_audit(review, Stage(stage), size, round)
        except (ScreeningError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        self._step_done(review, "screening_audit")
        number = round or len(review.audit[stage])
        records = [_screening_record(m) for m in sample]
        return {"stage": stage, "round": number, "sample_size": len(sample), "records": records}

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
        review = self._review(review_id)
        seeds = parse_seeds(" ".join(identifiers or []))
        try:
            if exclude and from_stage is None:
                raise ScreeningError("exclude is only for from_stage")
            if from_stage is not None:
                seeds = seeds + chase_seeds(review, Stage(from_stage), exclude or []).seeds
            if included_path:
                text = _read_export(included_path)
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
        review = self._review(review_id)
        try:
            chosen = chase_seeds(review, Stage(from_stage), exclude or [], new_only=True)
        except ScreeningError as exc:
            raise ToolError(str(exc)) from exc
        return self._chase_round(review, chosen.seeds, chosen.already_chased, "chase_next_round")

    def drop_last_citation_round(self, review_id: str) -> dict[str, Any]:
        """Remove the last round of citation searching, e.g. to rerun it with other seeds
        through chase_citations. Refused while it runs and once any of its records has a
        screening decision; earlier rounds are never touched."""
        review = self._review(review_id)
        try:
            number = drop_last_round(review)
        except ChaseRoundError as exc:
            raise ToolError(str(exc)) from exc
        self._step_done(review, "drop_last_citation_round")
        return {"dropped_round": number, "rounds_left": len(review.chases)}

    def _chase_round(
        self, review: Review, seeds: Seeds, already: tuple[str, ...], step: str
    ) -> dict[str, Any]:
        try:
            start_chase(review, seeds, self.chaser, _run_now, self.now)
        except NoSeedsError as exc:
            raise ToolError(str(exc)) from exc
        self._step_done(review, step)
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
            "rounds": [_round_summary(flow) for flow in flows],
            "total_new_records": sum(len(f.found.records) for f in flows if f.found),
        }

    def set_output_folder(self, review_id: str, folder: str | None) -> dict[str, Any]:
        """Keep a folder (absolute path; None turns it off) up to date with the review's
        files, rewritten under fixed names at the end of every step that changes the
        review: STATUS.md (the review's figures), search.csv, citations.csv,
        included_title_abstract.csv, included_full_text.csv, extraction.csv (once a
        charting form exists), prisma.md and prisma_flow.svg. The files are written at
        once; other files in the folder are never touched, and git is never run. A
        failed refresh never fails the step: screening_status shows it (output_folder)."""
        review = self._review(review_id)
        if folder is None:
            review.output_folder = None
            self.store.save(review)
            return {"output_folder": None, "written": []}
        path = _absolute(folder)
        if not path.is_dir():
            raise ToolError(f"No folder at {path}")
        if not os.access(path, os.W_OK):
            raise ToolError(f"{path} is not writable")
        data = reviews_folder().parent.resolve()
        if path.resolve().is_relative_to(data):
            raise ToolError(f"{path} is inside litpilot's own data folder: choose another folder")
        review.output_folder = OutputFolder(str(path))
        return self._refreshed(review, "set_output_folder")

    def refresh_output_folder(self, review_id: str) -> dict[str, Any]:
        """Rewrite the review's output folder now (see set_output_folder)."""
        review = self._review(review_id)
        if review.output_folder is None:
            raise ToolError("This review has no output folder: call set_output_folder first")
        return self._refreshed(review, "refresh_output_folder")

    def _refreshed(self, review: Review, step: str) -> dict[str, Any]:
        self._step_done(review, step)
        output = _output_summary(review)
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
        review = self._review(review_id)
        report = build_report(review, self.now().date(), __version__)
        markdown = to_markdown(report)
        written = []
        if markdown_path:
            written.append(_write(markdown_path, markdown, overwrite))
        if svg_path:
            written.append(_write(svg_path, flow_svg(report), overwrite))
        return {"markdown": markdown, "written": written}

    def check_known_studies(self, review_id: str, identifiers: list[str]) -> dict[str, Any]:
        """Check which known relevant studies (DOIs or PMIDs) the review's records contain,
        a recommended way to validate a search strategy."""
        review = self._review(review_id)
        seeds = parse_seeds(" ".join(identifiers))
        if seeds.count == 0:
            raise ToolError("Give at least one DOI or PMID")
        known = [Record("known", d, "", doi=d) for d in seeds.dois]
        known += [Record("known", p, "", pmid=p) for p in seeds.pmids]
        check = check_known_studies(known, review.records())
        return {
            "known": len(known),
            "found": len(check.found),
            "recall": check.recall,
            "missing": [r.doi or r.pmid for r in check.missing],
            "unrecognised": list(seeds.unrecognised),
        }


TOOL_NAMES = (
    "list_reviews",
    "suggest_terms",
    "create_review",
    "search_sources",
    "search_status",
    "search_authors",
    "import_export",
    "deduplicate",
    "export_records",
    "chase_citations",
    "chase_next_round",
    "drop_last_citation_round",
    "screening_batch",
    "record_screening",
    "screening_status",
    "screening_audit",
    "run_screening_pass",
    "retrieve_full_texts",
    "add_full_text",
    "add_full_text_folder",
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


def create_server(
    store: ReviewStore,
    sources: Sources,
    now: Clock = utc_now,
    submit: Submit = _in_background,
    sleep: Callable[[float], None] = time.sleep,
) -> MCPServer:
    tools = ReviewTools(store, sources, now, submit, sleep)
    server = MCPServer("litpilot", instructions=INSTRUCTIONS)
    for name in TOOL_NAMES:
        server.tool()(getattr(tools, name))
    return server


def reviews_folder() -> Path:
    """Where reviews are saved: $XDG_DATA_HOME (default ~/.local/share)/litpilot."""
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(data_home) / "litpilot" / "reviews"


def main(env_file: Path = Path(".env")) -> None:
    """Entry point of `litpilot-mcp`: stdio server with the real sources."""
    load_dotenv(env_file, override=False)
    # httpx logs every request URL at INFO; NCBI only accepts its API key in the URL.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    store = ReviewStore(archive=ReviewFiles(reviews_folder()))
    create_server(store, production_sources()).run("stdio")
