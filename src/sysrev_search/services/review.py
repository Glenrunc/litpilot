"""A review in progress: its protocol, the open-source searches and the imported exports.

Reviews are kept in memory for now (no accounts yet): they are lost when the server
restarts, which is why the protocol can be downloaded and reloaded as JSON.
"""

import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from sysrev_search.domain.dedup import DedupResult, deduplicate
from sysrev_search.domain.importers import ImportFormatError, detect_format, parse_export
from sysrev_search.domain.protocol import Protocol
from sysrev_search.domain.record import Record
from sysrev_search.domain.sources import SourceError, SourceResult

Searcher = Callable[[Protocol], SourceResult]
Submit = Callable[[Callable[[], None]], object]


class SearchStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class SourceSearch:
    status: SearchStatus = SearchStatus.PENDING
    result: SourceResult | None = None
    error: str | None = None


@dataclass(frozen=True)
class ImportedFile:
    filename: str
    source: str
    format: str
    count: int


@dataclass
class Review:
    id: str
    protocol: Protocol
    searches: dict[str, SourceSearch] = field(default_factory=dict)
    imports: list[ImportedFile] = field(default_factory=list)
    imported_records: list[Record] = field(default_factory=list)

    @property
    def searching(self) -> bool:
        active = {SearchStatus.PENDING, SearchStatus.RUNNING}
        return any(s.status in active for s in self.searches.values())

    def records(self) -> list[Record]:
        searched = [
            r for s in self.searches.values() if s.result is not None for r in s.result.records
        ]
        return searched + self.imported_records

    def deduplicate(self) -> DedupResult:
        return deduplicate(self.records())


class ReviewStore:
    """In-memory reviews, oldest dropped beyond `capacity` to bound memory use."""

    def __init__(
        self, capacity: int = 200, new_id: Callable[[], str] = lambda: uuid.uuid4().hex[:12]
    ) -> None:
        self.capacity = capacity
        self.new_id = new_id
        self._reviews: OrderedDict[str, Review] = OrderedDict()

    def create(self, protocol: Protocol) -> Review:
        review = Review(id=self.new_id(), protocol=protocol)
        self._reviews[review.id] = review
        while len(self._reviews) > self.capacity:
            self._reviews.popitem(last=False)
        return review

    def get(self, review_id: str) -> Review | None:
        return self._reviews.get(review_id)


class ReviewBusyError(RuntimeError):
    """Raised when the protocol is changed while its search is still running."""


def update_protocol(review: Review, protocol: Protocol) -> None:
    """Replace the protocol; earlier search results no longer match it and are dropped."""
    if review.searching:
        raise ReviewBusyError("Wait for the running search to finish before editing")
    review.protocol = protocol
    review.searches = {}


def import_export(review: Review, filename: str, source: str, text: str) -> ImportedFile:
    """Parse one export file into the review; raise ImportFormatError if unreadable."""
    source = source.strip().lower()
    if not source:
        raise ImportFormatError("Name the database the export comes from")
    records = parse_export(text, source)
    imported = ImportedFile(filename, source, detect_format(text), len(records))
    review.imports.append(imported)
    review.imported_records += records
    return imported


def start_search(review: Review, searchers: Mapping[str, Searcher], submit: Submit) -> None:
    """Search every source in the background; one failing source does not stop the others."""
    if review.searching:
        return
    searches = {name: SourceSearch() for name in searchers}
    review.searches = searches
    protocol = review.protocol

    def run() -> None:
        for name, searcher in searchers.items():
            search = searches[name]
            search.status = SearchStatus.RUNNING
            try:
                search.result = searcher(protocol)
            except SourceError as exc:
                search.status, search.error = SearchStatus.FAILED, str(exc)
            except Exception as exc:  # a bug must not leave the search "running" forever
                search.status = SearchStatus.FAILED
                search.error = f"{name}: unexpected error: {exc!r}"
            else:
                search.status = SearchStatus.DONE

    submit(run)
