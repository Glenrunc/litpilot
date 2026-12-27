import gc
import hashlib
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from litpilot.domain.chasing import ChaseResult, Seeds
from litpilot.domain.importers import ImportFormatError
from litpilot.domain.protocol import Concept, Framework, Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceError, SourceResult
from litpilot.services.review import (
    ChaseRoundError,
    ImportedFile,
    NoSeedsError,
    Review,
    ReviewBusyError,
    ReviewChangedError,
    ReviewStore,
    ReviewSummary,
    ScreeningDecision,
    Searcher,
    SearchStatus,
    SourceSearch,
    drop_last_round,
    import_export,
    start_chase,
    start_search,
    update_protocol,
)

FIXTURES = Path(__file__).parent.parent / "fixtures"
PROTOCOL = Protocol(
    title="t",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("hospital*",)),),
)
OTHER = Protocol(
    title="other",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("clinic*",)),),
)
TITLE = "Supervised exercise training in adults with type 2 diabetes"
NOON = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
IN = Verdict.INCLUDE


def _review() -> Review:
    return Review(id="r1", protocol=PROTOCOL)


def _result(source: str, *ids: str, title: str = TITLE) -> SourceResult:
    records = tuple(Record(source, i, title) for i in ids)
    return SourceResult(source, "q", len(ids), records)


def _run_now(fn: Callable[[], None]) -> None:
    fn()


# -------------------------------------------------------------------------- store


def test_store_creates_and_gets() -> None:
    ids = iter(["a", "b"])
    store = ReviewStore(new_id=lambda: next(ids))
    first, second = store.create(PROTOCOL), store.create(OTHER)
    assert (first.id, second.id) == ("a", "b")
    assert store.get("a") is first
    assert store.get("missing") is None


def test_store_drops_oldest_beyond_capacity() -> None:
    ids = iter(["a", "b", "c"])
    store = ReviewStore(capacity=2, new_id=lambda: next(ids))
    for _ in range(3):
        store.create(PROTOCOL)
    assert [store.get(i) is not None for i in "abc"] == [False, True, True]


def test_store_default_ids_are_12_hex_characters() -> None:
    review = ReviewStore().create(PROTOCOL)
    assert (len(review.id), all(c in "0123456789abcdef" for c in review.id)) == (12, True)


# -------------------------------------------------------------------- protocol edit


@pytest.mark.parametrize("status", [SearchStatus.PENDING, SearchStatus.RUNNING])
def test_update_protocol_refused_while_searching(status: SearchStatus) -> None:
    review = _review()
    review.searches = {"x": SourceSearch(status)}
    with pytest.raises(ReviewBusyError, match="Wait for the running search"):
        update_protocol(review, OTHER, "fix", lambda: NOON)
    assert review.protocol == PROTOCOL


# --------------------------------------------------------------------------- imports


def test_import_export_adds_records() -> None:
    review = _review()
    text = (FIXTURES / "embase_2records.ris").read_text(encoding="utf-8")
    imported = import_export(review, "embase.ris", "  Embase ", text, now=lambda: NOON)
    assert imported == ImportedFile("embase.ris", "embase", "ris", 2, NOON)
    assert review.imports == [imported]
    assert [r.key for r in review.imported_records] == ["embase:2004270166", "embase:2005123456"]


def test_import_export_requires_source_name() -> None:
    with pytest.raises(ImportFormatError, match="Name the database"):
        import_export(_review(), "f.ris", "  ", "TY  - JOUR\nER  - \n")


def test_import_export_rejects_unknown_format_without_side_effects() -> None:
    review = _review()
    with pytest.raises(ImportFormatError, match="Unrecognised export format"):
        import_export(review, "f.txt", "scopus", "hello")
    assert (review.imports, review.imported_records) == ([], [])


# ---------------------------------------------------------------------------- search


def test_search_runs_every_source_and_isolates_failures() -> None:
    def broken(_: Protocol) -> SourceResult:
        raise SourceError("b: HTTP 500: boom")

    def buggy(_: Protocol) -> SourceResult:
        raise KeyError("meta")

    seen: list[Protocol] = []

    def good(protocol: Protocol) -> SourceResult:
        seen.append(protocol)
        return _result("good", "1")

    review = _review()
    start_search(review, {"b": broken, "x": buggy, "good": good}, _run_now)
    assert {name: (s.status, s.error) for name, s in review.searches.items()} == {
        "b": (SearchStatus.FAILED, "b: HTTP 500: boom"),
        "x": (SearchStatus.FAILED, "x: unexpected error: KeyError('meta')"),
        "good": (SearchStatus.DONE, None),
    }
    assert (seen, review.searching) == ([PROTOCOL], False)


def test_search_marks_sources_pending_until_the_job_runs() -> None:
    jobs: list[Callable[[], None]] = []
    review = _review()
    start_search(review, {"a": lambda _: _result("a", "1")}, jobs.append)
    assert (review.searches["a"].status, review.searching) == (SearchStatus.PENDING, True)
    jobs[0]()
    assert review.searches["a"].status == SearchStatus.DONE


def test_search_status_is_running_while_the_searcher_works() -> None:
    review = _review()
    observed: list[SearchStatus] = []

    def searcher(_: Protocol) -> SourceResult:
        observed.append(review.searches["a"].status)
        return _result("a", "1")

    start_search(review, {"a": searcher}, _run_now)
    assert observed == [SearchStatus.RUNNING]


def test_each_source_is_its_own_job_so_sources_run_in_parallel() -> None:
    jobs: list[Callable[[], None]] = []
    review = _review()
    searchers: dict[str, Searcher] = {
        "a": lambda _: _result("a", "1"),
        "b": lambda _: _result("b", "2"),
    }
    start_search(review, searchers, jobs.append)
    assert len(jobs) == 2
    jobs[1]()
    assert {n: s.status for n, s in review.searches.items()} == {
        "a": SearchStatus.PENDING,
        "b": SearchStatus.DONE,
    }
    assert review.searching is True
    jobs[0]()
    assert [r.key for r in review.records()] == ["a:1", "b:2"]
    assert review.searching is False


def test_search_already_running_is_not_restarted() -> None:
    jobs: list[Callable[[], None]] = []
    review = _review()
    start_search(review, {"a": lambda _: _result("a", "1")}, jobs.append)
    start_search(review, {"a": lambda _: _result("a", "1")}, jobs.append)
    assert len(jobs) == 1


def test_rerunning_some_sources_keeps_the_results_of_the_others() -> None:
    def broken(_: Protocol) -> SourceResult:
        raise SourceError("b: network error")

    review = _review()
    start_search(review, {"a": lambda _: _result("a", "1"), "b": broken}, _run_now)
    start_search(review, {"b": lambda _: _result("b", "2")}, _run_now)
    assert {name: s.status for name, s in review.searches.items()} == {
        "a": SearchStatus.DONE,
        "b": SearchStatus.DONE,
    }
    assert [r.key for r in review.records()] == ["a:1", "b:2"]


def test_records_combine_searches_and_imports_and_deduplicate() -> None:
    review = _review()
    start_search(
        review, {"a": lambda _: _result("a", "1"), "b": lambda _: _result("b", "2")}, _run_now
    )
    review.imported_records.append(Record("embase", "3", TITLE))
    review.searches["c"] = SourceSearch(SearchStatus.FAILED, error="x")
    assert [r.key for r in review.records()] == ["a:1", "b:2", "embase:3"]
    result = review.deduplicate()
    assert [m.members for m in result.records] == [("a:1", "b:2", "embase:3")]


# ------------------------------------------------------------- mutation-testing gaps


def test_second_import_adds_to_the_first() -> None:
    review = _review()
    import_export(review, "a.ris", "embase", (FIXTURES / "embase_2records.ris").read_text("utf-8"))
    import_export(review, "b.txt", "wos", (FIXTURES / "wos_2records.txt").read_text("utf-8"))
    assert len(review.imported_records) == 4
    assert [f.filename for f in review.imports] == ["a.ris", "b.txt"]


class MemoryArchive:
    """Test double of the ReviewArchive port."""

    def __init__(self) -> None:
        self.saved: dict[str, Review] = {}
        self.saves = 0
        self.texts: dict[tuple[str, str], str] = {}

    def save(self, review: Review) -> None:
        self.saved[review.id] = review
        self.saves += 1

    def load(self, review_id: str) -> Review | None:
        return self.saved.get(review_id)

    def summaries(self) -> list[ReviewSummary]:
        return [ReviewSummary(r.id, r.protocol.title, NOON) for r in self.saved.values()]

    def save_text(self, review_id: str, key: str, text: str) -> None:
        self.texts[(review_id, key)] = text

    def load_text(self, review_id: str, key: str) -> str | None:
        return self.texts.get((review_id, key))


def test_store_saves_new_reviews_to_its_archive() -> None:
    archive = MemoryArchive()
    review = ReviewStore(new_id=lambda: "r1", archive=archive).create(PROTOCOL)
    assert (archive.saved, archive.saves) == ({"r1": review}, 1)


def test_store_loads_a_review_missing_from_memory_from_its_archive_once() -> None:
    archive = MemoryArchive()
    archive.saved["old"] = Review(id="old", protocol=OTHER)
    store = ReviewStore(capacity=1, archive=archive)
    loaded = store.get("old")
    del archive.saved["old"]
    assert loaded is not None
    assert loaded.protocol == OTHER
    assert store.get("old") is loaded  # kept in memory after loading
    assert store.get("absent") is None


def test_loaded_reviews_count_towards_capacity() -> None:
    archive = MemoryArchive()
    archive.saved["a"] = Review(id="a", protocol=OTHER)
    store = ReviewStore(capacity=1, new_id=lambda: "b", archive=archive)
    store.create(PROTOCOL)
    store.get("a")
    archive.saved.clear()
    assert (store.get("a") is not None, store.get("b")) == (True, None)


def test_store_save_and_list_use_the_archive() -> None:
    archive = MemoryArchive()
    store = ReviewStore(new_id=lambda: "r1", archive=archive)
    review = store.create(PROTOCOL)
    store.save(review)
    assert archive.saves == 2
    assert store.summaries() == [ReviewSummary("r1", "t", NOON)]


def test_store_without_archive_saves_nothing_and_lists_nothing() -> None:
    store = ReviewStore(new_id=lambda: "r1")
    store.save(store.create(PROTOCOL))
    assert (store.summaries(), store.get("r1") is not None) == ([], True)


def test_default_capacity_is_200() -> None:
    # No reference to the first review is kept: one still in use is never dropped.
    store = ReviewStore()
    first_id = store.create(PROTOCOL).id
    for _ in range(199):
        store.create(PROTOCOL)
    kept = store.get(first_id)
    assert kept is not None
    assert kept.id == first_id
    del kept
    store.create(PROTOCOL)
    gc.collect()
    assert store.get(first_id) is None


def test_exact_error_messages() -> None:
    review = _review()
    review.searches = {"x": SourceSearch(SearchStatus.RUNNING)}
    with pytest.raises(ReviewBusyError) as busy:
        update_protocol(review, OTHER, "fix", lambda: NOON)
    with pytest.raises(ImportFormatError) as unnamed:
        import_export(_review(), "f.ris", "", "TY  - JOUR\nER  - \n")
    assert (str(busy.value), str(unnamed.value)) == (
        "Wait for the running search to finish before editing",
        "Name the database the export comes from",
    )


# ---------------------------------------------------------------- citation searching

SEEDS = Seeds(dois=("10.1/s",))


def _chase_result() -> ChaseResult:
    return ChaseResult(
        seeds=(Record("seed", "W1", "Seed study title long enough to compare", doi="10.1/s"),),
        unresolved=(),
        backward=(Record("backward", "W2", TITLE, doi="10.1/dup"),),
        forward=(Record("forward", "W3", "A brand new citing study title", doi="10.1/new"),),
    )


def test_chase_without_seeds_is_refused() -> None:
    review = _review()
    with pytest.raises(NoSeedsError) as exc_info:
        start_chase(review, Seeds(unrecognised=("foo",)), lambda _: _chase_result(), _run_now)
    assert (str(exc_info.value), review.chases) == (
        "Give at least one DOI or PMID of an included study",
        [],
    )


def test_chase_runs_in_background_and_compares_with_review_records() -> None:
    jobs: list[Callable[[], None]] = []
    seen: list[Seeds] = []

    def chaser(seeds: Seeds) -> ChaseResult:
        seen.append(seeds)
        return _chase_result()

    review = _review()
    review.imported_records.append(Record("embase", "1", TITLE, doi="10.1/dup"))
    start_chase(review, SEEDS, chaser, jobs.append)
    assert (review.chasing, review.chase_candidates()) == (True, None)
    jobs[0]()
    assert (seen, review.chasing) == ([SEEDS], False)
    assert review.chases
    assert (review.chases[-1].status, review.chases[-1].error) == (SearchStatus.DONE, None)
    candidates = review.chase_candidates()
    assert candidates is not None
    assert [m.members for m in candidates.records] == [("forward:W3",)]


def test_chase_status_is_running_while_the_chaser_works() -> None:
    review = _review()
    observed: list[SearchStatus] = []

    def chaser(_: Seeds) -> ChaseResult:
        assert review.chases
        observed.append(review.chases[-1].status)
        return _chase_result()

    start_chase(review, SEEDS, chaser, _run_now)
    assert observed == [SearchStatus.RUNNING]


def test_failed_chase_keeps_the_message() -> None:
    def chaser(_: Seeds) -> ChaseResult:
        raise SourceError("openalex: HTTP 500: boom")

    review = _review()
    start_chase(review, SEEDS, chaser, _run_now)
    assert review.chases
    assert (review.chases[-1].status, review.chases[-1].error, review.chase_candidates()) == (
        SearchStatus.FAILED,
        "openalex: HTTP 500: boom",
        None,
    )


def test_buggy_chaser_fails_instead_of_hanging() -> None:
    def chaser(_: Seeds) -> ChaseResult:
        raise ValueError("bad")

    review = _review()
    start_chase(review, SEEDS, chaser, _run_now)
    assert review.chases
    assert review.chases[-1].error == "citations: unexpected error: ValueError('bad')"


def test_running_chase_is_not_restarted() -> None:
    jobs: list[Callable[[], None]] = []
    review = _review()
    start_chase(review, SEEDS, lambda _: _chase_result(), jobs.append)
    first = review.chases[-1]
    start_chase(review, Seeds(pmids=("1",)), lambda _: _chase_result(), jobs.append)
    assert (len(jobs), review.chases[-1] is first) == (1, True)


# ----------------------------------------------------------------------------- dates


def test_search_records_when_each_source_finished() -> None:
    times = iter([datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 2, tzinfo=UTC)])
    review = _review()
    searchers: dict[str, Searcher] = {
        "a": lambda _: _result("a", "1"),
        "b": lambda _: _result("b", "2"),
    }
    start_search(review, searchers, _run_now, now=lambda: next(times))
    assert [s.finished_at for s in review.searches.values()] == [
        datetime(2026, 1, 1, tzinfo=UTC),
        datetime(2026, 1, 2, tzinfo=UTC),
    ]


def test_failed_search_also_records_its_date() -> None:
    def broken(_: Protocol) -> SourceResult:
        raise SourceError("x")

    review = _review()
    start_search(review, {"a": broken}, _run_now, now=lambda: NOON)
    assert review.searches["a"].finished_at == NOON


def test_pending_search_has_no_date() -> None:
    review = _review()
    start_search(review, {"a": lambda _: _result("a", "1")}, lambda _: None)
    assert review.searches["a"].finished_at is None


def test_chase_records_its_date() -> None:
    review = _review()
    start_chase(review, SEEDS, lambda _: _chase_result(), _run_now, now=lambda: NOON)
    assert review.chases
    assert review.chases[-1].finished_at == NOON


def test_default_clock_is_utc_now() -> None:
    before = datetime.now(UTC)
    review = _review()
    imported = import_export(review, "a.ris", "embase", "TY  - JOUR\nTI  - T\nER  - \n")
    assert before <= imported.imported_at <= datetime.now(UTC)
    assert imported.imported_at.tzinfo is UTC


def test_store_keeps_full_texts_in_its_archive_or_in_memory() -> None:
    archive = MemoryArchive()
    saved = ReviewStore(archive=archive)
    saved.save_text("r1", "a:1", "text one")
    assert archive.texts == {("r1", "a:1"): "text one"}
    assert saved.load_text("r1", "a:1") == "text one"
    memory = ReviewStore()
    memory.save_text("r1", "a:1", "kept in memory")
    assert memory.load_text("r1", "a:1") == "kept in memory"
    assert memory.load_text("r1", "a:2") is None


# ------------------------------------------------------------- unique imported ids

PLAIN_RIS = "TY  - JOUR\nID  - SRS00001\nTI  - {title}\n{doi}ER  - \n\n"


def _ris(title: str, doi: str | None = None) -> str:
    return PLAIN_RIS.format(title=title, doi=f"DO  - {doi}\n" if doi else "")


def test_colliding_imported_ids_are_renamed_by_doi_or_by_file() -> None:
    review = _review()
    import_export(review, "a.ris", "arxiv", _ris("First study title long enough to compare"))
    import_export(
        review, "b.ris", "arxiv", _ris("Second study title long enough to compare", "10.9/b")
    )
    third = _ris("Third study title long enough to compare")
    import_export(review, "c.ris", "arxiv", third)
    digest = hashlib.sha256(third.encode()).hexdigest()[:8]
    assert [r.key for r in review.imported_records] == [
        "arxiv:SRS00001",
        "arxiv:doi:10.9/b",
        f"arxiv:SRS00001@{digest}",
    ]


def test_ids_colliding_within_one_file_are_renamed_too() -> None:
    review = _review()
    text = _ris("First study title long enough to compare", "10.9/a") + _ris(
        "Second study title long enough to compare", "10.9/b"
    )
    import_export(review, "a.ris", "arxiv", text)
    assert [r.key for r in review.imported_records] == ["arxiv:SRS00001", "arxiv:doi:10.9/b"]


def test_importing_the_same_file_twice_is_refused() -> None:
    review = _review()
    text = _ris("First study title long enough to compare") + _ris(
        "Second study title long enough to compare"
    )
    import_export(review, "a.ris", "arxiv", text)
    with pytest.raises(ImportFormatError, match=r"^Record arxiv:SRS00001 is already in the review"):
        import_export(review, "a-again.ris", "arxiv", text)
    assert len(review.imported_records) == 2
    assert len(review.imports) == 1


# ------------------------------------------------------------- iterative rounds


def _round_1() -> ChaseResult:
    return ChaseResult(
        seeds=(Record("seed", "W1", "Seed study title long enough to compare", doi="10.1/s"),),
        unresolved=(),
        backward=(Record("backward", "W2", TITLE, doi="10.1/dup"),),
        forward=(
            Record("forward", "W3", "A brand new citing study title", doi="10.1/new"),
            Record("forward", "W4", "Another citing study, also new here", doi="10.1/w4"),
        ),
    )


def _round_2() -> ChaseResult:
    """Seeded from W3 (a round-1 record); finds W4 again (cited this time) and W5."""
    return ChaseResult(
        seeds=(Record("seed", "W3", "A brand new citing study title", doi="10.1/new"),),
        unresolved=(),
        backward=(
            Record("backward", "W4", "Another citing study, also new here", doi="10.1/w4"),
            Record("backward", "W5", "A study only the second round finds", doi="10.1/w5"),
        ),
        forward=(),
    )


def test_a_second_round_keeps_the_first_rounds_records_and_their_ids() -> None:
    review = _review()
    review.imported_records.append(Record("embase", "1", TITLE, doi="10.1/dup"))
    results = iter([_round_1(), _round_2()])
    start_chase(review, SEEDS, lambda _: next(results), _run_now)
    start_chase(review, Seeds(dois=("10.1/new",)), lambda _: next(results), _run_now)
    candidates = review.chase_candidates()
    assert candidates is not None
    assert [m.members for m in candidates.records] == [
        ("forward:W3",),
        ("forward:W4",),
        ("backward:W5",),  # only the work round 2 adds; W4 is not added again
    ]


def test_a_failed_round_is_replaced_by_the_next_and_leaves_earlier_rounds_alone() -> None:
    review = _review()
    results: list[Callable[[], ChaseResult]] = [_round_1, _boom, _round_2]
    start_chase(review, SEEDS, lambda _: results.pop(0)(), _run_now)
    start_chase(review, Seeds(dois=("10.1/new",)), lambda _: results.pop(0)(), _run_now)
    assert [c.status for c in review.chases] == [SearchStatus.DONE, SearchStatus.FAILED]
    start_chase(review, Seeds(dois=("10.1/new",)), lambda _: results.pop(0)(), _run_now)
    assert [c.status for c in review.chases] == [SearchStatus.DONE, SearchStatus.DONE]
    assert review.chases[0].result == _round_1()
    rounds = review.chase_rounds()
    assert [[m.members for m in r.records] for r in rounds if r] == [
        [("backward:W2",), ("forward:W3",), ("forward:W4",)],  # nothing imported here
        [("backward:W5",)],
    ]
    assert [r.identified for r in rounds if r] == [
        {"backward": 1, "forward": 2},
        {"backward": 2, "forward": 0},  # every record found, W4 included, as PRISMA counts
    ]


def _boom() -> ChaseResult:
    raise SourceError("openalex: HTTP 500: boom")


def test_the_last_round_is_dropped_only_while_none_of_its_records_is_decided() -> None:
    review = _review()
    results = iter([_round_1(), _round_2()])
    with pytest.raises(ChaseRoundError, match=r"^No citation round to replace"):
        drop_last_round(review)
    start_chase(review, SEEDS, lambda _: next(results), _run_now)
    start_chase(review, Seeds(dois=("10.1/new",)), lambda _: next(results), _run_now)
    review.screening = {
        "title_abstract": {"first": {"backward:W5": ScreeningDecision(IN, "fits", NOON)}}
    }
    with pytest.raises(ChaseRoundError) as exc_info:
        drop_last_round(review)
    assert str(exc_info.value) == (
        "Round 2 cannot be replaced: 1 of its 1 records already have screening decisions"
    )
    review.screening = {
        "title_abstract": {"first": {"forward:W3": ScreeningDecision(IN, "fits", NOON)}}
    }
    assert drop_last_round(review) == 2  # round 1's decisions do not block round 2
    assert len(review.chases) == 1


def test_a_running_round_cannot_be_dropped() -> None:
    review = _review()
    start_chase(review, SEEDS, lambda _: _round_1(), lambda _: None)
    with pytest.raises(ChaseRoundError, match=r"^Round 1 is still running: wait for it"):
        drop_last_round(review)


def test_a_failed_first_round_is_replaced_and_can_be_dropped() -> None:
    review = _review()
    start_chase(review, SEEDS, lambda _: _boom(), _run_now)
    assert drop_last_round(review) == 1  # a failed round has no record to protect
    assert review.chases == []
    start_chase(review, SEEDS, lambda _: _boom(), _run_now)
    start_chase(review, SEEDS, lambda _: _round_1(), _run_now)
    assert [c.status for c in review.chases] == [SearchStatus.DONE]


# ------------------------------------------------- results kept until records change


def test_deduplication_is_computed_once_until_the_records_change() -> None:
    review = _review()
    review.searches["pubmed"] = SourceSearch(SearchStatus.DONE, _result("pubmed", "1"))
    first = review.deduplicate()
    assert review.deduplicate() is first  # nothing changed: the same result
    review.imported_records.append(Record("embase", "e1", "A different study title, long enough"))
    after_import = review.deduplicate()
    assert [m.members for m in after_import.records] == [("pubmed:1",), ("embase:e1",)]
    review.searches["openalex"] = SourceSearch(SearchStatus.DONE, _result("openalex", "W1"))
    assert len(review.deduplicate().records) == 2  # same title as pubmed:1: merged
    assert review.deduplicate().records[0].members == ("pubmed:1", "openalex:W1")


def test_a_search_rerun_with_a_new_result_is_seen() -> None:
    review = _review()
    review.searches["pubmed"] = SourceSearch(SearchStatus.DONE, _result("pubmed", "1"))
    assert len(review.deduplicate().records) == 1
    review.searches["pubmed"] = SourceSearch(
        SearchStatus.DONE, _result("pubmed", "1", "2", title="Another, long enough title")
    )
    assert [m.members for m in review.deduplicate().records] == [("pubmed:1",), ("pubmed:2",)]


def test_citation_rounds_follow_a_round_finishing_and_a_new_round() -> None:
    review = _review()
    jobs: list[Callable[[], None]] = []
    start_chase(review, SEEDS, lambda _: _round_1(), jobs.append)
    assert review.chase_rounds() == [None]  # running: no result yet
    jobs.pop()()
    assert [len(r.records) for r in review.chase_rounds() if r] == [3]
    start_chase(review, Seeds(dois=("10.1/new",)), lambda _: _round_2(), _run_now)
    rounds = review.chase_rounds()
    assert [len(r.records) for r in rounds if r] == [3, 1]
    assert review.chase_rounds()[0] is rounds[0]  # kept, not recomputed


def test_a_pending_search_is_not_mistaken_for_a_running_round() -> None:
    review = _review()
    review.searches["pubmed"] = SourceSearch(SearchStatus.DONE, _result("pubmed", "1"))
    review.searches["openalex"] = SourceSearch(SearchStatus.PENDING)  # no result yet
    assert review.chase_rounds() == []
    del review.searches["openalex"]
    start_chase(review, SEEDS, lambda _: _round_1(), lambda _: None)  # running: no result
    assert review.chase_rounds() == [None]


def test_two_threads_getting_a_review_not_in_memory_get_the_same_review() -> None:
    # Each load from the archive makes a new Review: two threads loading it at once
    # would each change their own copy, and the last save would drop the other's changes.
    store: ReviewStore
    loads: list[Review] = []
    other: list[Review | None] = []
    asked: list[bool] = []

    class SlowArchive(MemoryArchive):
        def load(self, review_id: str) -> Review | None:
            if not asked:  # a second tool call asks for the review meanwhile
                asked.append(True)
                thread = threading.Thread(target=lambda: other.append(store.get(review_id)))
                thread.start()
                thread.join(timeout=0.3)
            loads.append(Review(id=review_id, protocol=OTHER))
            return loads[-1]

    store = ReviewStore(archive=SlowArchive())
    first = store.get("old")
    deadline = time.monotonic() + 5
    while not other and time.monotonic() < deadline:
        time.sleep(0.01)
    assert other == [first]
    assert other[0] is first
    assert len(loads) == 1


class _FreshArchive(MemoryArchive):
    """Loads a new copy of review "a" each time, as a file is read again."""

    def __init__(self) -> None:
        super().__init__()
        self.loads = 0

    def load(self, review_id: str) -> Review | None:
        self.loads += 1
        return Review(id=review_id, protocol=OTHER) if review_id == "a" else None


def test_a_review_dropped_from_memory_while_in_use_is_not_loaded_twice() -> None:
    # A review dropped for capacity while a background job still changed it used to be
    # loaded again as a second copy: the job saved one, the tools the other.
    archive = _FreshArchive()
    store = ReviewStore(capacity=1, new_id=lambda: "b", archive=archive)
    in_use = store.get("a")  # e.g. held by a running screening pass
    store.create(PROTOCOL)  # "b" takes its place in memory
    assert store.get("a") is in_use
    assert archive.loads == 1


def test_a_review_dropped_from_memory_and_no_longer_used_is_loaded_again() -> None:
    archive = _FreshArchive()
    store = ReviewStore(capacity=1, new_id=lambda: "b", archive=archive)
    first = store.get("a")
    assert first is not None
    first.screening_criteria = {"title_abstract": "changed in memory only"}
    store.create(PROTOCOL)
    del first
    gc.collect()
    again = store.get("a")
    assert again is not None
    assert (archive.loads, again.screening_criteria) == (2, {})


def test_start_chase_says_whether_it_started_a_round() -> None:
    jobs: list[Callable[[], None]] = []
    review = _review()
    started = start_chase(review, SEEDS, lambda _: _chase_result(), jobs.append)
    again = start_chase(review, Seeds(pmids=("1",)), lambda _: _chase_result(), jobs.append)
    assert (started, again, len(review.chases)) == (True, False, 1)


class _ChangedArchive(_FreshArchive):
    """Refuses every save while changed is set, as when another server wrote the file."""

    def __init__(self) -> None:
        super().__init__()
        self.changed = False

    def save(self, review: Review) -> None:
        if self.changed:
            raise ReviewChangedError("changed by another process")
        super().save(review)


def test_a_review_whose_save_was_refused_is_loaded_again_once_no_longer_used() -> None:
    archive = _ChangedArchive()
    store = ReviewStore(archive=archive)
    stale = store.get("a")
    assert stale is not None
    archive.changed = True
    with pytest.raises(ReviewChangedError):
        store.save(stale)
    archive.changed = False
    del stale
    gc.collect()
    fresh = store.get("a")
    assert fresh is not None
    assert archive.loads == 2
    assert store.get("a") is fresh  # kept again, as any loaded review


def test_a_review_whose_save_was_refused_stays_the_only_copy_while_in_use() -> None:
    # A job still holding the stale copy must not get a fresh twin: its next save would
    # then pass the file check and overwrite what the other server saved.
    archive = _ChangedArchive()
    store = ReviewStore(archive=archive)
    held_by_a_job = store.get("a")
    assert held_by_a_job is not None
    archive.changed = True
    with pytest.raises(ReviewChangedError):
        store.save(held_by_a_job)
    assert store.get("a") is held_by_a_job
    assert store.get("a") is held_by_a_job  # asked again: still not kept for good
    del held_by_a_job
    gc.collect()
    fresh = store.get("a")
    assert fresh is not None
    assert archive.loads == 2
