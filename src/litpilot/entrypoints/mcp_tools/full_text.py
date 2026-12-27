"""MCP tools. Full texts: open-access retrieval and PDFs the user adds."""

from dataclasses import asdict
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError

from litpilot.adapters.full_text import MAX_PDF_BYTES, FullTextError, local_pdf, pdf_dois
from litpilot.entrypoints.mcp_tools.common import ToolContext, absolute_path
from litpilot.services.full_text import (
    LocalPdf,
    add_full_text,
    add_full_texts,
    forget_failed_retrievals,
    full_text_counts,
    missing_full_texts,
    retrieve_full_texts,
)
from litpilot.services.screening import ScreeningError, Stage, included

STEP = "retrieve_full_texts"


class FullTextTools:
    """Each name in NAMES is one MCP tool."""

    NAMES = ("retrieve_full_texts", "add_full_text_folder", "add_full_text", "missing_full_texts")

    def __init__(self, context: ToolContext) -> None:
        self.context = context
        self._retrieving: set[str] = set()  # review ids whose full texts are being sought

    def retrieve_full_texts(
        self, review_id: str, wait_seconds: int = 30, retry: bool = False
    ) -> dict[str, Any]:
        """Seek the open-access full text (PDF) of every record included on title and
        abstract, in the background, waiting up to wait_seconds (at most 120). A
        ClinicalTrials.gov record gets its whole registry record (design, arms,
        enrolment, outcomes, posted results) as its text, marked as a registry text (one
        that failed before this was possible is sought again with retry=True). Records
        sought before are not sought again, unless retry=True: the records whose
        retrieval failed (a transient HTTP 502 or network error) are then sought again;
        retrieved texts, and those added with add_full_text, are never touched. Returns
        the counts, the records sought again (retried) and, for each record not
        retrieved, why; follow progress with screening_status (full_texts)."""
        review = self.context.review(review_id)
        if self.context.sources.finder is None:
            raise ToolError("No full-text finder is configured on this server")
        finder = self.context.sources.finder
        retried: list[str] = []

        def retrieve() -> None:
            store = self.context.store
            retrieve_full_texts(review, finder, store, self.context.now, store.save)
            self.context.step_done(review, STEP)

        def job() -> None:
            # The error is recorded before the run counts as finished, so a caller
            # waiting for it sees the error with "running": false.
            self.context.guarded(review, STEP, retrieve)
            with review.lock:
                self._retrieving.discard(review.id)

        with review.lock:  # checked and started at once: two calls cannot both start
            if review.id not in self._retrieving:
                if retry:
                    retried = forget_failed_retrievals(review)
                    self.context.store.save(review)
                self._retrieving.add(review.id)
                self.context.submit(job)
        self.context.wait_while(lambda: review.id in self._retrieving, wait_seconds)
        with review.lock:
            error = review.job_errors.get(STEP)
            return {
                "running": review.id in self._retrieving,
                "error": error.error if error is not None else None,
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
        review = self.context.review(review_id)
        source = absolute_path(folder)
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
        with review.lock:
            result = add_full_texts(review, pdfs, self.context.store, self.context.now)
            self.context.step_done(review, "add_full_text_folder")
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
        review = self.context.review(review_id)
        source = absolute_path(path)
        if not source.is_file():
            raise ToolError(f"No file at {source}")
        if source.stat().st_size > MAX_PDF_BYTES:  # checked before reading it into memory
            raise ToolError(f"{source.name} is larger than 40 MB")
        try:
            found = local_pdf(source.read_bytes(), source.name)
            with review.lock:
                key = add_full_text(review, record_id, found, self.context.store, self.context.now)
        except (FullTextError, ScreeningError) as exc:
            raise ToolError(str(exc)) from exc
        with review.lock:
            self.context.step_done(review, "add_full_text")
            return {
                "record_id": key,
                "pages": found.pages,
                "chars": len(found.text),
                "full_texts": full_text_counts(review)._asdict(),
            }

    def missing_full_texts(self, review_id: str) -> dict[str, Any]:
        """The full texts to obtain: each record included on title and abstract whose
        full text was sought but not retrieved, with its title, first author, year,
        journal, DOI and doi.org link, PMID, why it failed, whether it has an abstract,
        and its verdict if it was judged on the abstract only. Obtain the PDFs (library,
        the authors) and add them with add_full_text or add_full_text_folder; with an
        output folder, the same list is missing_full_texts.csv."""
        review = self.context.review(review_id)
        with review.lock:
            missing = missing_full_texts(review)
            return {
                "missing": len(missing),
                "records": [{**asdict(m), "doi_url": m.doi_url} for m in missing],
                "full_texts": full_text_counts(review)._asdict(),
            }
