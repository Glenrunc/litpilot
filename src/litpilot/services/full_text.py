"""Full texts of the records included on title and abstract, for full-text screening.

Each included record is sought once (forget_failed_retrievals lets the failed ones be
sought again); the outcome (retrieved, or why not) is kept on the
review with the PDF's link and SHA-256, and the extracted text is stored apart, so the
review file stays small. Records sought but not retrieved are reported in the PRISMA flow
diagram ("reports not retrieved") and listed by missing_full_texts, for the user to obtain
and add. Full-text screening may judge them on their abstract only when asked to (see
screening_pass): those decisions are kept apart, and replaced once the text is added.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import NamedTuple

from litpilot.domain.dedup import MergedRecord
from litpilot.domain.export import MissingText
from litpilot.domain.record import Record
from litpilot.services.review import (
    Clock,
    FoundText,
    FullTextFinder,
    FullTextInfo,
    Review,
)
from litpilot.services.screening import (
    ScreeningError,
    Stage,
    TextStore,
    final_verdicts_at,
    full_text_decided,
    included,
    on_abstract,
    replace_abstract_decisions,
)


class FullTextCounts(NamedTuple):
    sought: int  # records included on title and abstract
    retrieved: int
    not_retrieved: int
    pending: int  # not sought yet


def retrieve_full_texts(
    review: Review,
    finder: FullTextFinder,
    store: TextStore,
    now: Clock,
    save: Callable[[Review], None],
) -> None:
    """Seek the full text of every included record not sought yet, finder.workers at a
    time, saving after each.

    Only the calling thread stores texts and changes and saves the review, under its
    lock, which it never holds while records are sought; the workers only fetch. A
    record that got an outcome while it was sought (a PDF the user added) keeps it: what
    the run found for it is dropped. A record is started once another's outcome is
    saved, so at most finder.workers are being sought. Outcomes are kept in screening
    order whatever order they finish in. A record's failure (finding, reading or storing
    its text) becomes its outcome, "not retrieved" with the reason. A review that cannot
    be saved stops the run: its error is raised, no record is started after it, and the
    outcomes of those still being sought are dropped, to be sought again by the next
    run."""
    with review.lock:
        to_seek = iter(
            [
                m
                for m in included(review, Stage.TITLE_ABSTRACT)
                if m.members[0] not in review.full_texts
            ]
        )
    order: dict[str, int] = {}
    running: dict[Future[FoundText | FullTextInfo], MergedRecord] = {}
    workers = max(1, finder.workers)
    pool = ThreadPoolExecutor(max_workers=workers)

    def start_next() -> None:
        merged = next(to_seek, None)
        if merged is not None:
            order[merged.members[0]] = len(order)
            running[pool.submit(_seek, merged.record, finder, now)] = merged

    try:
        for _ in range(workers):
            start_next()
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in sorted(finished, key=lambda f: order[running[f].members[0]]):
                with review.lock:
                    merged = running.pop(future)
                    key = merged.members[0]
                    if key not in review.full_texts:  # else added meanwhile: kept
                        info = _outcome(review.id, key, future.result(), store, now)
                        _record(review, merged, info, order)
                        save(review)
                start_next()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _record(
    review: Review, merged: MergedRecord, info: FullTextInfo, order: dict[str, int]
) -> None:
    """Keep a record's outcome, after the earlier runs' ones and in this run's order:
    outcomes of this run that finished first but come later are moved after it."""
    key = merged.members[0]
    review.full_texts[key] = info
    for later in [k for k in review.full_texts if order.get(k, -1) > order[key]]:
        review.full_texts[later] = review.full_texts.pop(later)
    if info.retrieved:  # sought again (retry): judged on it, no longer on the abstract
        replace_abstract_decisions(review, merged.members)


def _seek(record: Record, finder: FullTextFinder, now: Clock) -> FoundText | FullTextInfo:
    """The record's text, or the outcome saying why it was not found."""
    try:
        return finder.fetch(record)
    except Exception as exc:  # any failure is an outcome to report, never a crash
        return FullTextInfo(False, now(), reason=str(exc))


def _outcome(
    review_id: str, key: str, sought: FoundText | FullTextInfo, store: TextStore, now: Clock
) -> FullTextInfo:
    """A record's outcome; a text found is stored first."""
    if isinstance(sought, FullTextInfo):
        return sought
    try:
        store.save_text(review_id, key, sought.text)
    except Exception as exc:
        return FullTextInfo(False, now(), reason=f"its text could not be stored: {exc}")
    return _info(sought, now)


def _info(found: FoundText, now: Clock) -> FullTextInfo:
    return FullTextInfo(
        True,
        now(),
        found.url,
        found.sha256,
        found.pages,
        len(found.text),
        kind=found.kind,
        found_by=found.found_by,
    )


def forget_failed_retrievals(review: Review) -> list[str]:
    """Clear the failed retrievals, so that the next retrieval seeks them again (an HTTP
    502 or a network error may not happen twice); returns their keys. Retrieved texts,
    found or added by the user, are kept."""
    failed = [key for key, info in review.full_texts.items() if not info.retrieved]
    for key in failed:
        del review.full_texts[key]
    return failed


def add_full_text(
    review: Review, record_id: str, found: FoundText, store: TextStore, now: Clock
) -> str:
    """Attach a full text the user obtained themselves to a record included on title and
    abstract (any of its source keys); returns the record's key. It replaces a failed or
    earlier retrieval, but never a text already screened on. Decisions made on the
    record's abstract go to the screening history: it is judged again on its text."""
    merged = next(
        (m for m in included(review, Stage.TITLE_ABSTRACT) if record_id in m.members), None
    )
    if merged is None:
        raise ScreeningError(
            f"{record_id!r} is not included on title and abstract: only those need a full text"
        )
    if full_text_decided(review, merged.members):
        raise ScreeningError(
            f"{record_id!r} already has full-text screening decisions: its full text cannot "
            "be replaced"
        )
    key = merged.members[0]
    store.save_text(review.id, key, found.text)
    review.full_texts[key] = _info(found, now)
    replace_abstract_decisions(review, merged.members)
    return key


@dataclass(frozen=True)
class LocalPdf:
    """A PDF from the user's folder, with the DOIs it states about itself."""

    name: str
    dois: frozenset[str]
    found: FoundText


@dataclass(frozen=True)
class FolderMatch:
    matched: dict[str, str]  # file -> the record key its text was attached to
    unmatched: dict[str, str]  # file -> why no record matched
    ambiguous: dict[str, str]  # file -> why it matched more than one way
    refused: dict[str, str]  # file -> why its record's text cannot be replaced


def add_full_texts(
    review: Review, pdfs: Sequence[LocalPdf], store: TextStore, now: Clock
) -> FolderMatch:
    """Attach each PDF to the record included on title and abstract whose DOI the PDF
    states, as add_full_text does; nothing is matched on titles. A PDF whose DOIs match
    several records, or a record matched by several PDFs, is left alone as ambiguous."""
    by_doi = {
        m.record.doi: m.members[0]
        for m in included(review, Stage.TITLE_ABSTRACT)
        if m.record.doi is not None
    }
    unmatched: dict[str, str] = {}
    ambiguous: dict[str, str] = {}
    claims: dict[str, list[str]] = {}
    for pdf in pdfs:
        keys = sorted({by_doi[d] for d in pdf.dois if d in by_doi})
        if not pdf.dois:
            unmatched[pdf.name] = "no DOI found in the PDF"
        elif not keys:
            shown = ", ".join(sorted(pdf.dois))
            unmatched[pdf.name] = f"no included record has its DOI ({shown})"
        elif len(keys) > 1:
            ambiguous[pdf.name] = f"its DOIs match several records: {', '.join(keys)}"
        else:
            claims.setdefault(keys[0], []).append(pdf.name)
    matched: dict[str, str] = {}
    refused: dict[str, str] = {}
    by_name = {pdf.name: pdf for pdf in pdfs}
    for key, names in claims.items():
        if len(names) > 1:
            for name in names:
                ambiguous[name] = f"several files match {key}: {', '.join(names)}"
            continue
        [name] = names
        try:
            matched[name] = add_full_text(review, key, by_name[name].found, store, now)
        except ScreeningError as exc:
            refused[name] = str(exc)
    return FolderMatch(matched, unmatched, ambiguous, refused)


def full_text_counts(review: Review) -> FullTextCounts:
    keys = [m.members[0] for m in included(review, Stage.TITLE_ABSTRACT)]
    outcomes = [review.full_texts.get(key) for key in keys]
    retrieved = sum(1 for o in outcomes if o is not None and o.retrieved)
    not_retrieved = sum(1 for o in outcomes if o is not None and not o.retrieved)
    return FullTextCounts(
        len(keys), retrieved, not_retrieved, len(keys) - retrieved - not_retrieved
    )


def missing_full_texts(review: Review) -> list[MissingText]:
    """The records included on title and abstract whose full text was sought and not
    retrieved, in screening order, with what is needed to request them (library, the
    authors) and their verdict if they were judged on the abstract only."""
    abstract = on_abstract(review)
    final = final_verdicts_at(review, Stage.FULL_TEXT) if abstract else {}
    missing: list[MissingText] = []
    for merged in included(review, Stage.TITLE_ABSTRACT):
        key, r = merged.members[0], merged.record
        info = review.full_texts.get(key)
        if info is None or info.retrieved:
            continue
        verdict = final.get(key) if key in abstract else None
        missing.append(
            MissingText(
                record_id=key,
                title=r.title,
                first_author=r.authors[0] if r.authors else None,
                year=r.year,
                journal=r.journal,
                doi=r.doi,
                pmid=r.pmid,
                reason=info.reason or "",
                has_abstract=bool(r.abstract),
                abstract_verdict=verdict.value if verdict is not None else None,
            )
        )
    return missing
