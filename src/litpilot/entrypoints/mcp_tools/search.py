"""MCP tools. Search: open sources, author search, imports, deduplication, known studies."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError

from litpilot.domain.chasing import parse_seeds
from litpilot.domain.importers import ImportFormatError
from litpilot.domain.record import Record
from litpilot.domain.sources import SourceError
from litpilot.domain.validation import check_known_studies
from litpilot.entrypoints.mcp_tools.common import ToolContext, read_export
from litpilot.entrypoints.mcp_views import job_errors_summary, record_summary
from litpilot.services.review import (
    ExportFile,
    ImportReplaceError,
    Review,
    add_author_search,
    import_export,
    replace_import,
    stale_sources,
    start_search,
)


class SearchTools:
    """Each name in NAMES is one MCP tool."""

    NAMES = (
        "search_sources",
        "search_status",
        "search_authors",
        "import_export",
        "deduplicate",
        "check_known_studies",
    )

    def __init__(self, context: ToolContext) -> None:
        self.context = context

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
        review = self.context.review(review_id)
        names = sources or list(self.context.sources.searchers)
        unknown = [n for n in names if n not in self.context.sources.searchers]
        if unknown:
            raise ToolError(
                f"Unknown sources {unknown}; choose from {list(self.context.sources.searchers)}"
            )

        def submit_and_save(job: Callable[[], None]) -> None:
            def run() -> None:
                job()
                with review.lock:
                    if review.searching:  # other sources still running
                        self.context.store.save(review)
                    else:
                        self.context.step_done(review, "search_sources")

            self.context.background(review, "search_sources", run)

        with review.lock:  # checked and started at once: two calls cannot both start
            if review.searching:
                raise ToolError("A search is already running for this review; call search_status")
            start_search(
                review,
                {n: self.context.sources.searchers[n] for n in names},
                submit_and_save,
                self.context.now,
            )
            self.context.store.save(review)
        return self._search_report(review, wait_seconds)

    def search_status(self, review_id: str, wait_seconds: int = 60) -> dict[str, Any]:
        """Wait up to wait_seconds (at most 120) for the running search to finish, then
        report each source's status, hits and errors, the PRISMA counts so far, and
        warnings: per source, the parts of the query it could not search (e.g. a MeSH
        heading PubMed does not know, which it leaves out without an error); tell the
        user and fix the protocol (update_protocol). stale lists the searches and
        imported files run under an earlier protocol version.
        How each source adapted the search is in prisma_report (item 8)."""
        return self._search_report(self.context.review(review_id), wait_seconds)

    def _search_report(self, review: Review, wait_seconds: int) -> dict[str, Any]:
        self.context.wait_while(lambda: review.searching, wait_seconds)
        with review.lock:
            return self._report(review)

    def _report(self, review: Review) -> dict[str, Any]:
        results = {
            name: {
                "status": search.status.value,
                "hits": search.result.total if search.result else None,
                "retrieved": len(search.result.records) if search.result else 0,
                "error": search.error,
            }
            for name, search in review.searches.items()
        }
        warnings = {
            name: list(search.result.warnings)
            for name, search in review.searches.items()
            if search.result is not None and search.result.warnings
        }
        stale = stale_sources(review)
        return {
            "searching": review.searching,
            "sources": results,
            "warnings": warnings,
            # run under an earlier protocol version: search or import them again
            "stale": {"searches": list(stale.searches), "imports": list(stale.imports)},
            "job_errors": job_errors_summary(review),
            **self._counts(review),
        }

    def _counts(self, review: Review) -> dict[str, Any]:
        dedup = review.deduplicate()
        return {
            "identified": dict(dedup.identified),
            "duplicates_removed": dedup.duplicates_removed,
            "notices_linked": dedup.notices_linked,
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
        review = self.context.review(review_id)
        if self.context.sources.author_searcher is None:
            raise ToolError("No author search is configured on this server")
        with review.lock:
            protocol = review.protocol
        try:  # a network call: the review is not locked meanwhile
            result = self.context.sources.author_searcher(protocol, authors)
        except (SourceError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        with review.lock:
            add_author_search(review, result, self.context.now)
            self.context.step_done(review, "search_authors")
            return {
                "hits": result.total,
                "retrieved": len(result.records),
                "authors": list(result.notes),
                **self._counts(review),
            }

    def import_export(
        self, review_id: str, path: str, database: str, replaces: str | None = None
    ) -> dict[str, Any]:
        """Import an export file from a database (RIS, BibTeX, PubMed MEDLINE, Web of
        Science tab-delimited or Scopus CSV). database names its source, e.g. embase,
        acm or ieee. replaces names an earlier import of the same database, by file
        name, whose records the new file replaces: e.g. an export run under an earlier
        protocol version (stale). A replaced record keeps its screening decisions only
        when the new file gives it the same exported id."""
        review = self.context.review(review_id)
        with review.lock:
            try:
                export = ExportFile(Path(path).name, database, read_export(path))
                if replaces is None:
                    imported = import_export(
                        review, export.filename, database, export.text, self.context.now
                    )
                else:
                    imported = replace_import(review, replaces, export, self.context.now)
            except ImportReplaceError as exc:
                raise ToolError(str(exc)) from exc
            except ImportFormatError as exc:
                raise ToolError(f"Could not import {path}: {exc}") from exc
            self.context.step_done(review, "import_export")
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
        review = self.context.review(review_id)
        with review.lock:
            dedup = review.deduplicate()
            shown = dedup.records[: max(sample, 0)]
            return {
                **self._counts(review),
                "merged_groups": len(dedup.merges),
                "sample": [record_summary(m, i) for i, m in enumerate(shown, 1)],
            }

    def check_known_studies(self, review_id: str, identifiers: list[str]) -> dict[str, Any]:
        """Check which known relevant studies (DOIs or PMIDs) the review's records contain,
        a recommended way to validate a search strategy."""
        review = self.context.review(review_id)
        with review.lock:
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
