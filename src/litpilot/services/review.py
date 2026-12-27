"""A review in progress: its protocol, the open-source searches and the imported exports.

Reviews are kept in memory for now (no accounts yet): they are lost when the server
restarts, which is why the protocol can be downloaded and reloaded as JSON.
"""

import dataclasses
import hashlib
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, NamedTuple, cast
from typing import Protocol as Port

from litpilot.domain.chasing import (
    BACKWARD,
    FORWARD,
    ChaseCandidates,
    ChaseResult,
    ReachedWork,
    Seeds,
    round_candidates,
    round_reach,
)
from litpilot.domain.dedup import DedupResult, attach_notices, deduplicate
from litpilot.domain.extraction import FieldCheck, FieldValue, FormField
from litpilot.domain.importers import ImportFormatError, detect_format, parse_export
from litpilot.domain.mesh import MeshSuggestion
from litpilot.domain.protocol import Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceError, SourceResult

Searcher = Callable[[Protocol], SourceResult]
AuthorSearcher = Callable[[Protocol, Sequence[str]], SourceResult]  # authors: ORCIDs or ids
Chaser = Callable[[Seeds], ChaseResult]
Suggester = Callable[[str], list[MeshSuggestion]]
Submit = Callable[[Callable[[], None]], object]
Clock = Callable[[], datetime]


@dataclass(frozen=True)
class ApiKeys:
    """A user's own API keys; None means the server's settings, if any."""

    openalex: str | None = None
    semantic_scholar: str | None = None


class JudgeAnswer(Port):
    @property
    def structured(self) -> object: ...
    @property
    def model(self) -> str | None: ...
    @property
    def api_equivalent_usd(self) -> float | None: ...


class Judge(Port):
    """A model judging one screening batch in a fresh context (port)."""

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> JudgeAnswer: ...


JudgeFor = Callable[[str | None], Judge]  # model name (None: default) -> judge


class FoundText(Port):
    @property
    def url(self) -> str: ...
    @property
    def kind(self) -> "TextKind": ...  # an article, or a trial registry record
    @property
    def sha256(self) -> str: ...
    @property
    def pages(self) -> int: ...
    @property
    def text(self) -> str: ...
    @property
    def found_by(self) -> str | None: ...  # how an id the record lacked was found


class FullTextFinder(Port):
    """Finds and reads a record's open-access full text; raises, with the reason, when it
    cannot (port; see adapters.full_text). fetch may be called from `workers` threads at
    once: the finder keeps each host's rate itself."""

    @property
    def workers(self) -> int: ...
    def fetch(self, record: Record) -> FoundText: ...


@dataclass(frozen=True)
class Sources:
    """The external services a review uses: searchers, citation search, MeSH suggestions,
    and the model that runs automated screening passes."""

    searchers: Mapping[str, Searcher]
    chaser: Chaser
    suggester: Suggester
    judge: JudgeFor | None = None
    finder: FullTextFinder | None = None
    openalex_keyed: bool = True  # False: OpenAlex stops at 100 results (no API key set)
    author_searcher: AuthorSearcher | None = None


def utc_now() -> datetime:
    return datetime.now(UTC)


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
    finished_at: datetime | None = None
    protocol_version: int = 1  # the version of the protocol the search ran
    limits_only: bool = False  # an author search: the protocol's limits apply, not its concepts


@dataclass(frozen=True)
class StoppingRule:
    """When iterative citation searching stops: after a round that adds fewer than
    last_below new studies included on full text, or after max_rounds rounds. The
    default stops at the first round that adds none."""

    last_below: int = 1
    max_rounds: int | None = None

    def __post_init__(self) -> None:
        if self.last_below < 1:
            raise ValueError("last_below must be 1 or more")
        if self.max_rounds is not None and self.max_rounds < 1:
            raise ValueError("max_rounds must be 1 or more")


@dataclass
class CitationSearch:
    seeds: Seeds
    status: SearchStatus = SearchStatus.PENDING
    result: ChaseResult | None = None
    error: str | None = None
    finished_at: datetime | None = None


_ACTIVE = frozenset({SearchStatus.PENDING, SearchStatus.RUNNING})


@dataclass(frozen=True)
class ImportedFile:
    filename: str
    source: str
    format: str
    count: int
    imported_at: datetime
    protocol_version: int = 1  # the version in force: its strategies were run


@dataclass(frozen=True)
class ProtocolAmendment:
    """A change of the review's protocol: when, why, and the protocol it replaced.
    The n-th amendment (1 first) made version n + 1."""

    adopted_at: datetime
    reason: str
    replaced: Protocol


class Basis(StrEnum):
    """What a full-text decision was made on: the full text, or only the title and
    abstract of a record whose full text could not be obtained."""

    FULL_TEXT = "full_text"
    ABSTRACT = "abstract"


@dataclass(frozen=True)
class ScreeningDecision:
    verdict: Verdict
    reason: str
    decided_at: datetime
    criteria_version: int = 1  # the version of the stage's criteria it applied
    basis: Basis = Basis.FULL_TEXT  # ABSTRACT only at full text, without a full text


@dataclass(frozen=True)
class CriteriaVersion:
    """One version of a stage's eligibility criteria. A version after the first is a
    protocol amendment: the records the stage included under the previous version, or
    had judged without a final verdict yet, are judged again under it (rescreen); the
    excluded ones keep their verdict."""

    number: int  # 1 for the original criteria
    text: str
    sha256: str
    adopted_at: datetime | None  # None for criteria saved before versions were kept
    reason: str = ""  # why the criteria were amended; empty for version 1
    rescreen: tuple[str, ...] = ()  # source keys of the records to judge again


@dataclass(frozen=True)
class EarlierRun:
    """A screening pass replaced by a pass under a later version of the criteria."""

    stage: str
    reviewer: str
    run: "ScreeningRun"


class TextKind(StrEnum):
    ARTICLE = "article"  # a report of the study: PDF or Europe PMC full text
    REGISTRY = "registry"  # a trial registry record (ClinicalTrials.gov), not an article


@dataclass(frozen=True)
class FullTextInfo:
    """Outcome of looking for a record's full text; the text itself is stored apart."""

    retrieved: bool
    retrieved_at: datetime
    url: str | None = None
    sha256: str | None = None  # of the PDF file
    pages: int = 0
    chars: int = 0
    reason: str | None = None  # why it was not retrieved
    kind: TextKind = TextKind.ARTICLE  # what the retrieved text is
    found_by: str | None = None  # how an id the record lacked was found, for the audit


@dataclass(frozen=True)
class OutsideScreening:
    """A stage screened in another tool: only its list of included records is known."""

    tool: str  # e.g. "Rayyan"
    filename: str  # the export of the included records that was imported
    included: tuple[str, ...]  # record keys, in screening order
    imported_at: datetime


@dataclass
class OutputFolder:
    """The folder kept up to date with the review's output files (see output_folder)."""

    path: str  # absolute
    refreshed_at: datetime | None = None  # last successful refresh
    step: str | None = None  # the step that triggered the last refresh attempt
    error: str | None = None  # why the last refresh failed; None when it succeeded


@dataclass(frozen=True)
class JobError:
    """An error that escaped a background job: shown by the status tools until the same
    step runs again."""

    at: datetime
    error: str  # "<exception type>: <message>"


@dataclass
class ScreeningRun:
    """How an automated screening pass was run, for the methods section."""

    method: str  # e.g. "claude -p (isolated print session, no tools)"
    prompt_version: str
    criteria_sha256: str  # of the criteria; of the charting form for an extraction run
    started_at: datetime
    model: str | None = None  # as reported by the model's replies
    finished_at: datetime | None = None
    status: SearchStatus = SearchStatus.RUNNING
    error: str | None = None
    batches: int = 0
    decided: int = 0
    omitted: int = 0  # records the model left out of a reply and was asked again
    requoted: int = 0  # full-text decisions asked again: their quote was not in the text
    on_abstract: int = 0  # full-text decisions made on the abstract (full text not obtained)
    # What the calls would cost at API prices, as the CLI reports it; with a Claude
    # subscription nothing is billed, the calls count against the plan's usage limits.
    api_equivalent_usd: float = 0.0
    criteria_version: int = 1  # the version of the stage's criteria the pass applied


class Memo:
    """Results derived from a review, each kept with the inputs it was computed from.

    Inputs are compared by identity: the records, search results and citation-round
    results they hold are immutable and are replaced, never changed, so a new search, an
    import or a round finishing gives new inputs and a fresh result. The objects are kept
    alive with the result, so an identity can never be reused by another object.
    """

    def __init__(self) -> None:
        self._values: dict[str, tuple[tuple[object, ...], object]] = {}

    def get[T](self, name: str, inputs: tuple[object, ...], compute: Callable[[], T]) -> T:
        kept = self._values.get(name)
        if kept is not None and _same(kept[0], inputs):
            return cast("T", kept[1])
        value = compute()
        self._values[name] = (inputs, value)
        return value


_ROUNDS = object()  # separates the records from the rounds in a memo's inputs


def _same(a: tuple[object, ...], b: tuple[object, ...]) -> bool:
    return len(a) == len(b) and all(x is y for x, y in zip(a, b, strict=True))


@dataclass
class Review:
    id: str
    protocol: Protocol
    searches: dict[str, SourceSearch] = field(default_factory=dict[str, SourceSearch])
    imports: list[ImportedFile] = field(default_factory=list[ImportedFile])
    imported_records: list[Record] = field(default_factory=list[Record])
    chases: list[CitationSearch] = field(default_factory=list[CitationSearch])  # round 1 first
    # every change of the protocol, the first first; protocol is the latest version
    protocol_amendments: list[ProtocolAmendment] = field(default_factory=list[ProtocolAmendment])
    stopping_rule: StoppingRule = StoppingRule()
    # stage -> reviewer -> record key -> decision (see services.screening)
    screening: dict[str, dict[str, dict[str, ScreeningDecision]]] = field(
        default_factory=dict[str, dict[str, dict[str, ScreeningDecision]]]
    )
    # stage -> audit rounds, each the record keys drawn for it (round 1 first)
    audit: dict[str, list[list[str]]] = field(default_factory=dict[str, list[list[str]]])
    # stage -> the criteria in force (the text of the latest version)
    screening_criteria: dict[str, str] = field(default_factory=dict[str, str])
    # stage -> every version of its criteria, the first first (see CriteriaVersion)
    criteria_versions: dict[str, list[CriteriaVersion]] = field(
        default_factory=dict[str, list[CriteriaVersion]]
    )
    # stage -> reviewer -> record key -> decisions replaced under a later version
    screening_history: dict[str, dict[str, dict[str, list[ScreeningDecision]]]] = field(
        default_factory=dict[str, dict[str, dict[str, list[ScreeningDecision]]]]
    )
    earlier_runs: list[EarlierRun] = field(default_factory=list[EarlierRun])
    screening_runs: dict[str, dict[str, ScreeningRun]] = field(
        default_factory=dict[str, dict[str, ScreeningRun]]
    )
    # record key -> full-text outcome
    full_texts: dict[str, FullTextInfo] = field(default_factory=dict[str, FullTextInfo])
    # stage -> a screening done in another tool
    outside_screening: dict[str, OutsideScreening] = field(
        default_factory=dict[str, OutsideScreening]
    )
    # Data charting of the included studies (see services.extraction)
    extraction_form: tuple[FormField, ...] = ()
    # record key -> field name -> value
    extractions: dict[str, dict[str, FieldValue]] = field(
        default_factory=dict[str, dict[str, FieldValue]]
    )
    verifications: dict[str, dict[str, FieldCheck]] = field(
        default_factory=dict[str, dict[str, FieldCheck]]
    )
    # role -> run
    extraction_runs: dict[str, ScreeningRun] = field(default_factory=dict[str, ScreeningRun])
    output_folder: OutputFolder | None = None
    # step (e.g. "retrieve_full_texts") -> the error its last background job raised
    job_errors: dict[str, JobError] = field(default_factory=dict[str, JobError])
    # Derived results, never saved or compared: see Memo.
    memo: Memo = field(default_factory=Memo, init=False, repr=False, compare=False)
    # Held by whoever changes, reads or saves the review: tool calls run in threads, and
    # background jobs apply their results from theirs. Never held during a network call,
    # a model call or a wait: only to check, apply a result and save.
    lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False, compare=False
    )

    @property
    def protocol_version(self) -> int:
        """The number of the protocol in force: 1 until it is first changed."""
        return len(self.protocol_amendments) + 1

    @property
    def searching(self) -> bool:
        return any(s.status in _ACTIVE for s in self.searches.values())

    @property
    def chasing(self) -> bool:
        return any(c.status in _ACTIVE for c in self.chases)

    def _record_inputs(self) -> tuple[object, ...]:
        return (*(s.result for s in self.searches.values()), *self.imported_records)

    def chase_rounds(self) -> list[ChaseCandidates | None]:
        """The new records of each citation round (None: no result), in round order."""
        results = [c.result for c in self.chases]
        return self.memo.get(
            "chase_rounds",
            (*self._record_inputs(), _ROUNDS, *results),
            lambda: round_candidates(results, self.records()),
        )

    def chase_reach(self) -> list[tuple[ReachedWork, ...] | None]:
        """The works each citation round found, new or already known (None: no result)."""
        results = [c.result for c in self.chases]
        return self.memo.get(
            "chase_reach",
            (*self._record_inputs(), _ROUNDS, *results),
            lambda: round_reach(results, self.records()),
        )

    def chase_candidates(self) -> ChaseCandidates | None:
        """New records from every citation round together; None before any result."""
        rounds = [r for r in self.chase_rounds() if r is not None]
        if not rounds:
            return None
        return ChaseCandidates(
            identified={d: sum(r.identified[d] for r in rounds) for d in (BACKWARD, FORWARD)},
            records=tuple(m for r in rounds for m in r.records),
        )

    def searched_records(self) -> list[Record]:
        """The records of the searches run from litpilot, imports left out."""
        return [r for s in self.searches.values() if s.result is not None for r in s.result.records]

    def records(self) -> list[Record]:
        return self.searched_records() + self.imported_records

    def deduplicate(self) -> DedupResult:
        return self.memo.get(
            "dedup", self._record_inputs(), lambda: attach_notices(deduplicate(self.records()))
        )


@dataclass(frozen=True)
class ReviewSummary:
    id: str
    title: str
    saved_at: datetime


class ReviewChangedError(Exception):
    """Raised by an archive's save when the saved review changed since this process last
    read or wrote it (another server saved it): nothing was saved."""


class ReviewArchive(Port):
    """Where reviews are saved so that they outlive the process (port)."""

    def save(self, review: Review) -> None: ...
    def load(self, review_id: str) -> Review | None: ...
    def summaries(self) -> list[ReviewSummary]: ...
    def save_text(self, review_id: str, key: str, text: str) -> None: ...
    def load_text(self, review_id: str, key: str) -> str | None: ...


class ReviewStore:
    """In-memory reviews, oldest dropped beyond `capacity` to bound memory use.

    With an archive, every review is also saved there and a review missing from memory
    (after a restart) is loaded back from it. Safe to use from several threads: a review
    is loaded once, and saved under its lock. A review dropped from memory while still in
    use (a background job holds it) is given back as it is, never loaded as a second
    copy. A review whose save was refused because another server saved it
    (ReviewChangedError) is stale: given back while still in use, whose saves stay
    refused, then loaded again as saved.
    """

    def __init__(
        self,
        capacity: int = 200,
        new_id: Callable[[], str] = lambda: uuid.uuid4().hex[:12],
        archive: ReviewArchive | None = None,
    ) -> None:
        self.capacity = capacity
        self.new_id = new_id
        self.archive = archive
        self._reviews: OrderedDict[str, Review] = OrderedDict()
        self._texts: dict[tuple[str, str], str] = {}
        self._lock = threading.Lock()  # tool calls run in threads
        # every review still referenced somewhere, kept or dropped
        self._alive: weakref.WeakValueDictionary[str, Review] = weakref.WeakValueDictionary()
        # reviews whose save was refused, still in use: never kept again
        self._stale: weakref.WeakValueDictionary[str, Review] = weakref.WeakValueDictionary()

    def _keep(self, review: Review) -> None:
        self._reviews[review.id] = review
        self._alive[review.id] = review
        while len(self._reviews) > self.capacity:
            self._reviews.popitem(last=False)

    def create(self, protocol: Protocol) -> Review:
        review = Review(id=self.new_id(), protocol=protocol)
        with self._lock:
            self._keep(review)
        self.save(review)
        return review

    def get(self, review_id: str) -> Review | None:
        with self._lock:  # two calls loading it at once would make two copies
            review = self._alive.get(review_id)  # in memory, or dropped but still in use
            if review is None and (stale := self._stale.get(review_id)) is not None:
                return stale  # a job still holds it: no second copy
            if review is None and self.archive is not None:
                review = self.archive.load(review_id)
            if review is not None:
                self._keep(review)
            return review

    def save(self, review: Review) -> None:
        if self.archive is not None:
            with review.lock:  # no thread changes it while it is written
                try:
                    self.archive.save(review)
                except ReviewChangedError:
                    self._forget(review)
                    raise

    def _forget(self, review: Review) -> None:
        """Mark a review stale: the next call, once it is no longer in use, loads it."""
        with self._lock:
            if self._reviews.get(review.id) is review:
                del self._reviews[review.id]
            if self._alive.get(review.id) is review:
                del self._alive[review.id]
            self._stale[review.id] = review

    def summaries(self) -> list[ReviewSummary]:
        """Saved reviews, most recent first; none without an archive."""
        return self.archive.summaries() if self.archive is not None else []

    def save_text(self, review_id: str, key: str, text: str) -> None:
        """Keep a record's full text: in the archive, or in memory without one."""
        if self.archive is not None:
            self.archive.save_text(review_id, key, text)
        else:
            self._texts[(review_id, key)] = text

    def load_text(self, review_id: str, key: str) -> str | None:
        if self.archive is not None:
            return self.archive.load_text(review_id, key)
        return self._texts.get((review_id, key))


class ReviewBusyError(RuntimeError):
    """Raised when the protocol is changed while a job of the review is still running."""


class ProtocolChangeError(ValueError):
    """Raised when a protocol change has no reason or changes nothing."""


def _running_job(review: Review) -> str | None:
    """The kind of job of the review still running, if any."""
    if review.searching:
        return "search"
    if review.chasing:
        return "citation search"
    runs = [run for by_reviewer in review.screening_runs.values() for run in by_reviewer.values()]
    if any(run.status == SearchStatus.RUNNING for run in runs):
        return "screening pass"
    if any(run.status == SearchStatus.RUNNING for run in review.extraction_runs.values()):
        return "data charting"
    return None


def update_protocol(review: Review, protocol: Protocol, reason: str, now: Clock = utc_now) -> None:
    """Make protocol the review's next version, for the given reason; the replaced one
    is kept. Results of earlier versions are kept, stale until searched or imported
    again (stale_sources). Refused while a search, a citation search, a screening pass
    or data charting runs: it would mix two versions."""
    if job := _running_job(review):
        raise ReviewBusyError(f"Wait for the running {job} to finish before editing")
    reason = " ".join(reason.split())  # one line, as reported in tables
    if not reason:
        raise ProtocolChangeError("Give the reason for changing the protocol")
    if protocol == review.protocol:
        raise ProtocolChangeError("The protocol is unchanged: nothing to amend")
    review.protocol_amendments.append(ProtocolAmendment(now(), reason, review.protocol))
    review.protocol = protocol


def protocol_of(review: Review, version: int) -> Protocol:
    """The protocol of a version of the review, 1 first."""
    if not 1 <= version <= review.protocol_version:
        raise ValueError(f"No protocol version {version}: the review has {review.protocol_version}")
    if version == review.protocol_version:
        return review.protocol
    return review.protocol_amendments[version - 1].replaced


class StaleSources(NamedTuple):
    """Searches (by source name) and imported files (by file name) of an earlier
    protocol version: search or import them again."""

    searches: tuple[str, ...]
    imports: tuple[str, ...]


def search_is_stale(review: Review, search: SourceSearch) -> bool:
    """Whether a search ran a protocol that differs from the current one in what it
    uses: an author search uses only the limits."""
    if search.protocol_version == review.protocol_version:
        return False
    if search.limits_only:
        return protocol_of(review, search.protocol_version).limits != review.protocol.limits
    return True


def stale_sources(review: Review) -> StaleSources:
    current = review.protocol_version
    return StaleSources(
        tuple(n for n, s in review.searches.items() if search_is_stale(review, s)),
        tuple(f.filename for f in review.imports if f.protocol_version < current),
    )


def _unique_ids(records: list[Record], used: set[str], text: str) -> list[Record]:
    """Give every imported record a key not in used: an id that is taken (e.g. the same
    RIS numbering in two files) becomes the DOI, else the id tagged with the file's
    hash. A key still taken means the file was imported before: refused."""
    digest = hashlib.sha256(text.encode()).hexdigest()[:8]
    unique: list[Record] = []
    for record in records:
        if record.key in used:
            renamed = f"doi:{record.doi}" if record.doi else f"{record.source_id}@{digest}"
            if f"{record.source}:{renamed}" in used:
                raise ImportFormatError(
                    f"Record {record.key} is already in the review: was this file imported before?"
                )
            unique.append(dataclasses.replace(record, source_id=renamed))
        else:
            unique.append(record)
        used.add(unique[-1].key)
    return unique


class ImportReplaceError(ValueError):
    """Raised when an import to replace does not exist, is ambiguous or is of another
    database."""


def _replaced(review: Review, filename: str, source: str) -> int:
    """The position, among the review's imports, of the one filename names."""
    positions = [i for i, f in enumerate(review.imports) if f.filename == filename]
    if not positions:
        raise ImportReplaceError(f"No imported file is named {filename!r}")
    if len(positions) > 1:
        raise ImportReplaceError(
            f"Several imported files are named {filename!r}: cannot tell which to replace"
        )
    found = review.imports[positions[0]]
    if found.source != source:
        raise ImportReplaceError(
            f"{filename} is an export of {found.source}, not {source}: it cannot be replaced"
        )
    return positions[0]


@dataclass(frozen=True)
class ExportFile:
    """An export file as read: its name, the database it comes from, its text."""

    filename: str
    source: str
    text: str


def import_export(
    review: Review, filename: str, source: str, text: str, now: Clock = utc_now
) -> ImportedFile:
    """Parse one export file into the review; raise ImportFormatError if unreadable."""
    return _add_import(review, ExportFile(filename, source, text), now, None)


def replace_import(
    review: Review, replaced: str, export: ExportFile, now: Clock = utc_now
) -> ImportedFile:
    """Import export in place of the earlier import of the same database named replaced
    (e.g. one run under an earlier protocol version): its records leave the review. A
    replaced record keeps its key, so its decisions, only when the new file gives it the
    same exported id: a numbered one (#1) gets a new key, since the same number may be
    another work in the new file."""
    source = export.source.strip().lower()
    return _add_import(review, export, now, _replaced(review, replaced, source))


def _add_import(
    review: Review, export: ExportFile, now: Clock, position: int | None
) -> ImportedFile:
    source = export.source.strip().lower()
    if not source:
        raise ImportFormatError("Name the database the export comes from")
    start = sum(f.count for f in review.imports[:position]) if position is not None else 0
    end = start + review.imports[position].count if position is not None else 0
    kept = [*review.imported_records[:start], *review.imported_records[end:]]
    numbered = {r.key for r in review.imported_records[start:end] if r.source_id.startswith("#")}
    used = {r.key for r in [*review.searched_records(), *kept]} | numbered
    records = _unique_ids(parse_export(export.text, source), used, export.text)
    imported = ImportedFile(
        export.filename,
        source,
        detect_format(export.text),
        len(records),
        now(),
        review.protocol_version,
    )
    if position is not None:
        del review.imports[position]
    review.imports.append(imported)
    review.imported_records = [*kept, *records]
    return imported


def _attempt[T](name: str, job: Callable[[], T]) -> tuple[T | None, str | None]:
    """Run a background job; turn any failure into a message so status never hangs."""
    try:
        return job(), None
    except SourceError as exc:
        return None, str(exc)
    except Exception as exc:  # a bug must not leave the job "running" forever
        return None, f"{name}: unexpected error: {exc!r}"


def start_search(
    review: Review, searchers: Mapping[str, Searcher], submit: Submit, now: Clock = utc_now
) -> None:
    """Search the given sources in the background, in parallel; one failing source does
    not stop the others. Results of sources not given are kept, so a failed source can be
    rerun alone."""
    with review.lock:
        if review.searching:
            return
        version = review.protocol_version
        searches = {name: SourceSearch(protocol_version=version) for name in searchers}
        review.searches = {**review.searches, **searches}
        protocol = review.protocol

    def job(name: str, searcher: Searcher, search: SourceSearch) -> Callable[[], None]:
        def run() -> None:
            with review.lock:
                search.status = SearchStatus.RUNNING
            result, error = _attempt(name, lambda: searcher(protocol))
            with review.lock:
                search.result, search.error = result, error
                search.finished_at = now()
                search.status = SearchStatus.FAILED if error else SearchStatus.DONE

        return run

    # One job per source: each source has its own host and rate limit, so they can run
    # at the same time and the search takes as long as the slowest source.
    for name, searcher in searchers.items():
        submit(job(name, searcher, searches[name]))


def add_author_search(review: Review, result: SourceResult, now: Clock = utc_now) -> None:
    """Keep an author search as a source of the review, under its source name: its
    records are deduplicated and screened with the others, and a new author search
    replaces the earlier one."""
    review.searches = {
        **review.searches,
        result.source: SourceSearch(
            SearchStatus.DONE,
            result,
            finished_at=now(),
            protocol_version=review.protocol_version,
            limits_only=True,
        ),
    }


class NoSeedsError(ValueError):
    """Raised when citation searching is started without any DOI or PMID."""


def start_chase(
    review: Review, seeds: Seeds, chaser: Chaser, submit: Submit, now: Clock = utc_now
) -> bool:
    """Search citations of the included studies in the background, as a new round; a
    last round that failed (or was cut off) is replaced instead, since it found nothing.
    Returns False, starting nothing, while a round runs."""
    with review.lock:
        if review.chasing:
            return False
        if seeds.count == 0:
            raise NoSeedsError("Give at least one DOI or PMID of an included study")
        chase = CitationSearch(seeds)
        if review.chases and review.chases[-1].result is None:
            review.chases[-1] = chase
        else:
            review.chases.append(chase)

    def run() -> None:
        with review.lock:
            chase.status = SearchStatus.RUNNING
        result, error = _attempt("citations", lambda: chaser(seeds))
        with review.lock:
            chase.result, chase.error = result, error
            chase.finished_at = now()
            chase.status = SearchStatus.FAILED if error else SearchStatus.DONE

    submit(run)
    return True


class ChaseRoundError(ValueError):
    """Raised when a citation round cannot be removed."""


def drop_last_round(review: Review) -> int:
    """Remove the last citation round, so that the next chase replaces it; returns its
    number. Refused while it runs, and once any of its records has a screening decision:
    those decisions would lose their record."""
    if not review.chases:
        raise ChaseRoundError("No citation round to replace: call chase_citations first")
    number = len(review.chases)
    if review.chasing:
        raise ChaseRoundError(f"Round {number} is still running: wait for it to finish")
    last = review.chase_rounds()[-1]
    records = last.records if last is not None else ()
    decided = {
        k for by_reviewer in review.screening.values() for d in by_reviewer.values() for k in d
    }
    if count := sum(1 for m in records if decided & set(m.members)):
        raise ChaseRoundError(
            f"Round {number} cannot be replaced: {count} of its {len(records)} records "
            "already have screening decisions"
        )
    review.chases.pop()
    return number
