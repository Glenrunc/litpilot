from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest

from litpilot.domain.dedup import MergedRecord
from litpilot.domain.protocol import Concept, Framework, Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceResult
from litpilot.services.outside_screening import IncludedFile, import_included
from litpilot.services.review import (
    JudgeAnswer,
    OutsideScreening,
    Review,
    SearchStatus,
    SourceSearch,
)
from litpilot.services.screening import (
    Reviewer,
    ScreeningError,
    Stage,
    draw_audit,
    exclusion_reasons,
    included,
    pending,
    record_decisions,
    screening_status,
)
from litpilot.services.screening_pass import PassRunner

NOON = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
TA, FT = Stage.TITLE_ABSTRACT, Stage.FULL_TEXT
TITLES = {
    1: "Masking customer names in prompts sent to coding assistants",
    2: "Redacting secrets before code is uploaded to assistants",
    3: "Local language models for private source code",
    4: "Compiler optimisation for embedded processors",
}


def _review() -> Review:
    records = tuple(
        Record("db", str(n), TITLES[n], year=2024, doi=f"10.1/{n}" if n != 3 else None)
        for n in range(1, 5)
    )
    return Review(
        id="r1",
        protocol=Protocol(
            title="t",
            framework=Framework.PCC,
            concepts=(Concept(element="Context", label="c", free_text=("code",)),),
        ),
        searches={"db": SourceSearch(SearchStatus.DONE, SourceResult("db", "q", 4, records))},
    )


def _keys(records: Sequence[MergedRecord]) -> list[str]:
    return [m.members[0] for m in records]


def _import(review: Review, stage: Stage, *found: Record) -> OutsideScreening:
    return import_included(
        review, stage, IncludedFile("Rayyan", "included.ris", found), lambda: NOON
    )


def test_records_are_matched_by_source_key_doi_or_title() -> None:
    review = _review()
    by_key = Record("included", "db:4", "A title the export shortened")  # our export's note
    by_doi = Record("included", "#1", "Different wording of the title", doi="10.1/1")
    by_title = Record("included", "#2", TITLES[3].upper(), year=2024)
    outside = _import(review, TA, by_key, by_doi, by_title)
    assert outside == OutsideScreening("Rayyan", "included.ris", ("db:1", "db:3", "db:4"), NOON)
    assert review.outside_screening == {"title_abstract": outside}
    assert _keys(included(review, TA)) == ["db:1", "db:3", "db:4"]
    status = screening_status(review, TA)
    assert (status.records, status.included, status.excluded, status.undecided) == (4, 3, 1, 0)
    assert status.agreement.compared == 0


def test_full_text_pool_follows_the_imported_title_abstract_list() -> None:
    review = _review()
    _import(review, TA, Record("included", "db:1", "x"), Record("included", "db:2", "y"))
    assert _keys(pending(review, FT, Reviewer.FIRST)) == ["db:1", "db:2"]
    _import(review, FT, Record("included", "db:2", "y"))
    assert _keys(included(review, FT)) == ["db:2"]
    assert exclusion_reasons(review, FT) == [("Reason not recorded (screened in Rayyan)", 1)]


def test_a_new_import_replaces_the_earlier_one_of_its_stage() -> None:
    review = _review()
    _import(review, TA, Record("included", "db:1", "x"))
    _import(review, TA, Record("included", "db:2", "y"))
    assert _keys(included(review, TA)) == ["db:2"]


def test_records_not_in_the_review_refuse_the_whole_import() -> None:
    review = _review()
    stranger = Record("included", "#9", "A study the search never found about weather")
    other = Record("included", "#10", "Another unknown study on soil chemistry")
    with pytest.raises(ScreeningError) as exc_info:
        _import(review, TA, Record("included", "db:1", "x"), stranger, other)
    assert str(exc_info.value) == (
        "2 records of the file are not in the review: 'A study the search never found about "
        "weather', 'Another unknown study on soil chemistry'. Import them with import_export "
        "and deduplicate first, or remove them from the file"
    )
    assert review.outside_screening == {}


def test_only_the_first_five_unknown_titles_are_named() -> None:
    review = _review()
    strangers = [
        Record("included", f"#{n}", f"Unknown study number {n} on weather") for n in range(7)
    ]
    with pytest.raises(ScreeningError) as exc_info:
        _import(review, TA, *strangers)
    message = str(exc_info.value)
    assert message.startswith("7 records of the file are not in the review: ")
    assert "'Unknown study number 4 on weather', ..." in message
    assert "number 5" not in message


def test_full_text_import_takes_only_records_included_on_title_and_abstract() -> None:
    review = _review()
    _import(review, TA, Record("included", "db:1", "x"))
    with pytest.raises(ScreeningError, match=r"^1 records of the file are not in the review"):
        _import(review, FT, Record("included", "db:2", "y"))


def test_an_empty_file_is_refused() -> None:
    with pytest.raises(ScreeningError, match=r"^The file holds no record$"):
        _import(_review(), TA)


def test_a_stage_screened_here_cannot_be_imported_and_the_reverse() -> None:
    review = _review()
    record_decisions(
        review, TA, Reviewer.FIRST, [("db:1", Verdict.INCLUDE, "Fits: x")], lambda: NOON
    )
    with pytest.raises(ScreeningError) as exc_info:
        _import(review, TA, Record("included", "db:1", "x"))
    assert str(exc_info.value) == (
        "title_abstract already has screening decisions made here: an imported list "
        "cannot be mixed with them"
    )
    fresh = _review()
    _import(fresh, TA, Record("included", "db:1", "x"))
    refusal = (
        "title_abstract screening was done outside litpilot (Rayyan): its decisions "
        "cannot be added to here"
    )
    for reviewer in (Reviewer.FIRST, Reviewer.SECOND, Reviewer.RESOLVER):
        with pytest.raises(ScreeningError) as exc_info:
            pending(fresh, TA, reviewer)
        assert str(exc_info.value) == refusal
    with pytest.raises(ScreeningError, match="done outside litpilot"):
        record_decisions(fresh, TA, Reviewer.FIRST, [("db:1", Verdict.EXCLUDE, "x")], lambda: NOON)


def test_human_audit_still_works_on_an_imported_stage() -> None:
    review = _review()
    _import(review, TA, Record("included", "db:1", "x"))
    assert len(draw_audit(review, TA, 10)) == 4
    record_decisions(review, TA, Reviewer.HUMAN, [("db:1", Verdict.INCLUDE, "ok")], lambda: NOON)
    human = screening_status(review, TA).human
    assert human is not None
    assert (human.compared, human.agreed) == (1, 1)


def test_an_automated_pass_on_an_imported_stage_fails_with_the_reason() -> None:
    review = _review()
    _import(review, TA, Record("included", "db:1", "x"))

    class NoJudge:
        def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> JudgeAnswer:
            raise AssertionError("the model must not be called")

    runner = PassRunner(NoJudge(), lambda: NOON, lambda _: None)
    runner.begin(review, TA, Reviewer.FIRST, "criteria")
    runner.run(review, TA, Reviewer.FIRST)
    run = review.screening_runs["title_abstract"]["first"]
    assert (run.status, run.decided) == (SearchStatus.FAILED, 0)
    assert run.error is not None
    assert "done outside litpilot" in run.error


def test_full_text_exclusions_are_counted_and_none_gives_no_reason() -> None:
    review = _review()
    _import(review, TA, *(Record("included", f"db:{n}", "x") for n in (1, 2, 3)))
    _import(review, FT, Record("included", "db:2", "y"))
    assert exclusion_reasons(review, FT) == [("Reason not recorded (screened in Rayyan)", 2)]
    _import(review, FT, *(Record("included", f"db:{n}", "x") for n in (1, 2, 3)))
    assert exclusion_reasons(review, FT) == []


def test_exactly_five_unknown_titles_are_all_named_without_ellipsis() -> None:
    strangers = [
        Record("included", f"#{n}", f"Unknown study number {n} on weather") for n in range(5)
    ]
    with pytest.raises(ScreeningError) as exc_info:
        _import(_review(), TA, *strangers)
    assert "'Unknown study number 4 on weather'. Import them" in str(exc_info.value)


def test_an_erratum_in_the_file_is_reported_as_unknown_not_a_crash() -> None:
    # Regression: deduplication attached the file's erratum to the review's article,
    # leaving it in no group, and matching raised StopIteration.
    erratum = Record("included", "#1", f"Erratum: {TITLES[1]}", year=2024)
    with pytest.raises(ScreeningError, match=r"^1 records of the file are not in the review"):
        _import(_review(), TA, erratum)
