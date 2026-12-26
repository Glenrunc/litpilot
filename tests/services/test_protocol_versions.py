"""Changing the protocol of a review: versions, the reason kept, earlier results stale."""

import re
from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from litpilot.domain.chasing import Seeds
from litpilot.domain.protocol import Concept, Framework, Limits, Protocol
from litpilot.domain.record import Record
from litpilot.domain.sources import SourceResult
from litpilot.services.review import (
    CitationSearch,
    ImportedFile,
    ProtocolAmendment,
    ProtocolChangeError,
    Review,
    ReviewBusyError,
    ScreeningRun,
    SearchStatus,
    SourceSearch,
    StaleSources,
    add_author_search,
    import_export,
    protocol_of,
    stale_sources,
    start_search,
    update_protocol,
)

V1 = Protocol(
    title="t",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("hospital*",)),),
)
V2 = Protocol(
    title="t",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("clinic*",)),),
)
V3 = Protocol(
    title="t",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("ward*",)),),
)
NOON = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
LATER = datetime(2026, 12, 27, 9, 0, tzinfo=UTC)
RIS = "TY  - JOUR\nTI  - Hospital data protection in practice today\nER  - \n"


def _result(source: str) -> SourceResult:
    return SourceResult(source, "q", 1, (Record(source, "1", "A study of hospital data"),))


def _searched() -> Review:
    review = Review(id="r1", protocol=V1)
    review.searches = {
        "openalex": SourceSearch(SearchStatus.DONE, _result("openalex"), finished_at=NOON),
        "pubmed": SourceSearch(SearchStatus.FAILED, error="down", finished_at=NOON),
    }
    import_export(review, "scopus.ris", "scopus", RIS, lambda: NOON)
    return review


def _run_now(job: Callable[[], None]) -> None:
    job()


def test_a_new_protocol_becomes_version_2_and_keeps_the_first_with_the_reason() -> None:
    review = _searched()
    update_protocol(review, V2, "  grown-up* makes OpenAlex fail  ", lambda: NOON)
    assert (review.protocol, review.protocol_version) == (V2, 2)
    assert review.protocol_amendments == [
        ProtocolAmendment(NOON, "grown-up* makes OpenAlex fail", V1)
    ]
    assert (protocol_of(review, 1), protocol_of(review, 2)) == (V1, V2)


def test_each_version_keeps_the_protocol_it_replaced() -> None:
    review = _searched()
    update_protocol(review, V2, "first fix", lambda: NOON)
    update_protocol(review, V3, "second fix", lambda: LATER)
    assert review.protocol_version == 3
    assert [protocol_of(review, n) for n in (1, 2, 3)] == [V1, V2, V3]
    assert [a.reason for a in review.protocol_amendments] == ["first fix", "second fix"]


def test_results_of_an_earlier_version_are_kept_and_marked_stale() -> None:
    review = _searched()
    update_protocol(review, V2, "fix", lambda: NOON)
    assert review.searches["openalex"].result == _result("openalex")
    assert [r.key for r in review.records()] == ["openalex:1", "scopus:#1"]
    assert stale_sources(review) == StaleSources(("openalex", "pubmed"), ("scopus.ris",))


def test_nothing_is_stale_before_any_change() -> None:
    assert stale_sources(_searched()) == StaleSources((), ())


def test_searching_again_runs_the_current_version_and_clears_the_stale_mark() -> None:
    review = _searched()
    update_protocol(review, V2, "fix", lambda: NOON)
    seen: list[Protocol] = []

    def searcher(protocol: Protocol) -> SourceResult:
        seen.append(protocol)
        return _result("openalex")

    start_search(review, {"openalex": searcher}, _run_now, lambda: LATER)
    assert seen == [V2]
    assert review.searches["openalex"].protocol_version == 2
    assert stale_sources(review) == StaleSources(("pubmed",), ("scopus.ris",))


def test_imports_and_author_searches_record_the_version_in_force() -> None:
    review = _searched()
    update_protocol(review, V2, "fix", lambda: NOON)
    imported = import_export(review, "wos.ris", "wos", RIS, lambda: LATER)
    add_author_search(review, _result("authors"), lambda: LATER)
    assert imported == ImportedFile("wos.ris", "wos", "ris", 1, LATER, protocol_version=2)
    assert review.searches["authors"].protocol_version == 2
    assert stale_sources(review) == StaleSources(("openalex", "pubmed"), ("scopus.ris",))


def _search_running(review: Review) -> None:
    review.searches["openalex"] = SourceSearch(SearchStatus.RUNNING)


def _chase_running(review: Review) -> None:
    review.chases = [CitationSearch(Seeds(dois=("10.1/1",)), SearchStatus.PENDING)]


def _screening_running(review: Review) -> None:
    review.screening_runs = {"full_text": {"second": ScreeningRun("m", "v", "h", NOON)}}


def _charting_running(review: Review) -> None:
    review.extraction_runs = {"extractor": ScreeningRun("m", "v", "h", NOON)}


@pytest.mark.parametrize(
    ("make_busy", "message"),
    [
        (_search_running, "Wait for the running search to finish before editing"),
        (_chase_running, "Wait for the running citation search to finish before editing"),
        (_screening_running, "Wait for the running screening pass to finish before editing"),
        (_charting_running, "Wait for the running data charting to finish before editing"),
    ],
)
def test_the_protocol_cannot_change_while_a_job_runs(
    make_busy: Callable[[Review], None], message: str
) -> None:
    review = _searched()
    make_busy(review)
    with pytest.raises(ReviewBusyError, match=f"^{re.escape(message)}$"):
        update_protocol(review, V2, "fix", lambda: NOON)
    assert (review.protocol, review.protocol_amendments) == (V1, [])


def test_finished_jobs_do_not_hold_the_change() -> None:
    review = _searched()
    review.chases = [CitationSearch(Seeds(dois=("10.1/1",)), SearchStatus.DONE)]
    review.screening_runs = {
        "full_text": {"second": ScreeningRun("m", "v", "h", NOON, status=SearchStatus.DONE)}
    }
    review.extraction_runs = {
        "extractor": ScreeningRun("m", "v", "h", NOON, status=SearchStatus.FAILED)
    }
    update_protocol(review, V2, "fix", lambda: NOON)
    assert review.protocol_version == 2


@pytest.mark.parametrize(
    ("protocol", "reason", "message"),
    [
        (V2, "   ", "Give the reason for changing the protocol"),
        (V1, "fix", "The protocol is unchanged: nothing to amend"),
    ],
)
def test_a_change_needs_a_reason_and_a_different_protocol(
    protocol: Protocol, reason: str, message: str
) -> None:
    review = _searched()
    with pytest.raises(ProtocolChangeError, match=f"^{re.escape(message)}$"):
        update_protocol(review, protocol, reason, lambda: NOON)
    assert (review.protocol, review.protocol_amendments) == (V1, [])


@pytest.mark.parametrize("version", [0, 3])
def test_only_existing_versions_can_be_read(version: int) -> None:
    review = _searched()
    update_protocol(review, V2, "fix", lambda: NOON)
    with pytest.raises(ValueError, match=f"^No protocol version {version}: the review has 2$"):
        protocol_of(review, version)


def test_a_reason_on_several_lines_is_kept_on_one() -> None:
    review = _searched()
    update_protocol(review, V2, "Line one\n\n## Not a heading\tend ", lambda: NOON)
    assert review.protocol_amendments[0].reason == "Line one ## Not a heading end"


# ------------------------------------------------------------------- author searches


def test_an_author_search_goes_stale_only_when_the_limits_change() -> None:
    review = Review(id="r1", protocol=V1)
    add_author_search(review, _result("authors"), lambda: NOON)
    update_protocol(review, V2, "new concept terms", lambda: NOON)
    assert stale_sources(review) == StaleSources((), ())
    limited = Protocol(
        title="t", framework=Framework.PCC, concepts=V2.concepts, limits=Limits(2015)
    )
    update_protocol(review, limited, "since 2015", lambda: NOON)
    assert stale_sources(review) == StaleSources(("authors",), ())
    assert review.searches["authors"].limits_only
