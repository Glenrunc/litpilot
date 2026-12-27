import dataclasses
import hashlib
import json
import os
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from litpilot.adapters.review_files import FORMAT_VERSION, ReviewFileError, ReviewFiles
from litpilot.domain.chasing import ChaseResult, Seeds
from litpilot.domain.extraction import FieldCheck, FieldValue, FormField
from litpilot.domain.protocol import Concept, Framework, Limits, Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceResult
from litpilot.services.full_text import retrieve_full_texts
from litpilot.services.review import (
    Basis,
    CitationSearch,
    CriteriaVersion,
    EarlierRun,
    FullTextInfo,
    ImportedFile,
    JobError,
    OutputFolder,
    OutsideScreening,
    ProtocolAmendment,
    Review,
    ReviewChangedError,
    ReviewStore,
    ReviewSummary,
    ScreeningDecision,
    ScreeningRun,
    SearchStatus,
    SourceSearch,
    StoppingRule,
    TextKind,
)
from litpilot.services.screening import Reviewer, Stage, record_decisions

PROTOCOL = Protocol(
    title="Anonymising client data for LLM coding assistants",
    framework=Framework.PCC,
    concepts=(
        Concept(element="Concept", label="anonymisation", free_text=("anonymi*", "PII")),
        Concept(
            element="Context", label="LLM", free_text=("LLM",), mesh=("Large Language Models",)
        ),
    ),
    limits=Limits(year_from=2022, year_to=2026, languages=("english",)),
)
DAY = datetime(2026, 12, 2, 9, 30, tzinfo=UTC)
FULL = Record(
    source="openalex",
    source_id="W1",
    title="Redacting personal data before prompting",
    authors=("Doe, J", "Roe, R"),
    year=2025,
    journal="J Priv",
    volume="3",
    issue="2",
    pages="10-20",
    doi="10.1/a",
    pmid="123",
    abstract="We redact.",
    keywords=("privacy", "LLM"),
)
SPARSE = Record(source="embase", source_id="#1", title="A sparse record")


def _review(review_id: str = "abc123def456") -> Review:
    seeds = Seeds(dois=("10.1/a",), pmids=("123",), unrecognised=("junk",))
    chase = ChaseResult(
        seeds=(FULL,), unresolved=("junk",), backward=(SPARSE,), forward=(), notes=("n",)
    )
    return Review(
        id=review_id,
        protocol=PROTOCOL,
        searches={
            "openalex": SourceSearch(
                SearchStatus.DONE,
                SourceResult("openalex", "Q", 7, (FULL, SPARSE), ("a note",)),
                finished_at=DAY,
            ),
            "arxiv": SourceSearch(SearchStatus.FAILED, error="arxiv: HTTP 403", finished_at=DAY),
        },
        imports=[ImportedFile("embase.ris", "embase", "ris", 1, DAY)],
        imported_records=[SPARSE],
        chases=[CitationSearch(seeds, SearchStatus.DONE, chase, finished_at=DAY)],
        screening={
            "title_abstract": {
                "first": {"openalex:W1": ScreeningDecision(Verdict.INCLUDE, "on topic", DAY)},
                "second": {"openalex:W1": ScreeningDecision(Verdict.EXCLUDE, "no LLM", DAY)},
            }
        },
        audit={"title_abstract": [["openalex:W1"], ["openalex:W2"]]},  # two rounds
        screening_criteria={"title_abstract": "Include: LLM coding assistants."},
        full_texts={
            "openalex:W1": FullTextInfo(True, DAY, "https://x.test/1.pdf", "ab12", 9, 4000),
            "openalex:W2": FullTextInfo(False, DAY, reason="no open-access PDF found"),
        },
        screening_runs={
            "title_abstract": {
                "first": ScreeningRun(
                    method="claude -p",
                    prompt_version="screening-v1",
                    criteria_sha256="ab12",
                    started_at=DAY,
                    model="claude-opus-5-5",
                    finished_at=DAY,
                    status=SearchStatus.FAILED,
                    error="claude: no answer",
                    batches=3,
                    decided=60,
                    omitted=2,
                    requoted=3,
                    api_equivalent_usd=1.25,
                )
            }
        },
        outside_screening={
            "full_text": OutsideScreening("Rayyan", "included.ris", ("openalex:W1",), DAY)
        },
        extraction_form=(
            FormField("technique", "Protection technique", ("masking", "redaction"), True),
            FormField("metric", "Evaluation metric"),
        ),
        extractions={
            "openalex:W1": {
                "technique": FieldValue(("masking", "redaction"), "we mask and redact data"),
                "metric": FieldValue((), ""),
            }
        },
        verifications={
            "openalex:W1": {
                "technique": FieldCheck(True, None, ""),
                "metric": FieldCheck(False, FieldValue(("recall",), "we report the recall"), "n"),
            }
        },
        extraction_runs={
            "extractor": ScreeningRun(
                "claude -p", "extraction-v1", "cd34", DAY, status=SearchStatus.DONE, decided=1
            )
        },
    )


def test_saved_review_loads_back_identical(tmp_path: Path) -> None:
    review = _review()
    ReviewFiles(tmp_path).save(review)
    assert ReviewFiles(tmp_path).load("abc123def456") == review


def test_review_without_searches_or_chase_loads_back_identical(tmp_path: Path) -> None:
    review = Review(id="r1", protocol=PROTOCOL)
    ReviewFiles(tmp_path).save(review)
    assert ReviewFiles(tmp_path).load("r1") == review


def test_save_writes_the_protocol_on_its_own_and_leaves_no_temporary_file(
    tmp_path: Path,
) -> None:
    files = ReviewFiles(tmp_path)
    files.save(_review())
    files.save(_review())
    folder = tmp_path / "abc123def456"
    assert sorted(p.name for p in folder.iterdir()) == ["protocol.json", "review.json"]
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    assert protocol == PROTOCOL.to_dict()


def test_search_or_chase_cut_off_by_a_stopped_server_loads_as_failed(tmp_path: Path) -> None:
    review = _review()
    review.searches["pubmed"] = SourceSearch(SearchStatus.RUNNING)
    review.searches["europepmc"] = SourceSearch(SearchStatus.PENDING)
    review.chases = [CitationSearch(Seeds(dois=("10.1/a",)), SearchStatus.RUNNING)]
    ReviewFiles(tmp_path).save(review)
    loaded = ReviewFiles(tmp_path).load("abc123def456")
    assert loaded is not None
    interrupted = "interrupted: the server stopped before this search finished; search again"
    assert loaded.searches["pubmed"] == SourceSearch(SearchStatus.FAILED, error=interrupted)
    assert loaded.searches["europepmc"] == SourceSearch(SearchStatus.FAILED, error=interrupted)
    assert loaded.searches["openalex"].status == SearchStatus.DONE
    assert loaded.chases[-1] == CitationSearch(
        Seeds(dois=("10.1/a",)), SearchStatus.FAILED, error=interrupted
    )
    assert (loaded.searching, loaded.chasing) == (False, False)


def test_unknown_review_loads_as_none(tmp_path: Path) -> None:
    assert ReviewFiles(tmp_path / "absent").load("abc123def456") is None


def test_unsafe_review_ids_are_refused(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    for bad in ("../x", "a/b", "", ".", "a b"):
        with pytest.raises(ReviewFileError, match="Invalid review_id"):
            files.load(bad)


def test_unreadable_review_file_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "r1").mkdir()
    (tmp_path / "r1" / "review.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ReviewFileError) as exc_info:
        ReviewFiles(tmp_path).load("r1")
    assert str(exc_info.value) == f"{tmp_path / 'r1' / 'review.json'} is not a readable review"


def test_list_gives_most_recently_saved_first(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    files.save(_review("old"))
    files.save(Review(id="new", protocol=Protocol.from_dict({**PROTOCOL.to_dict(), "title": "N"})))
    (tmp_path / "stray").mkdir()  # a folder without a review is ignored
    os.utime(tmp_path / "old" / "review.json", (1_700_000_000, 1_700_000_000))
    os.utime(tmp_path / "new" / "review.json", (1_800_000_000, 1_800_000_000))
    assert files.summaries() == [
        ReviewSummary("new", "N", datetime.fromtimestamp(1_800_000_000, UTC)),
        ReviewSummary("old", PROTOCOL.title, datetime.fromtimestamp(1_700_000_000, UTC)),
    ]


def test_list_of_missing_folder_is_empty(tmp_path: Path) -> None:
    assert ReviewFiles(tmp_path / "absent").summaries() == []


def test_files_keep_non_ascii_text_readable(tmp_path: Path) -> None:
    title = "Anonymisation des données clients — LLM"
    protocol = Protocol.from_dict({**PROTOCOL.to_dict(), "title": title})
    ReviewFiles(tmp_path).save(Review(id="r1", protocol=protocol))
    for name in ("review.json", "protocol.json"):
        assert title in (tmp_path / "r1" / name).read_text(encoding="utf-8")


def test_list_ignores_a_folder_missing_either_file(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    files.save(Review(id="ok", protocol=PROTOCOL))
    for name, missing in (("no_protocol", "protocol.json"), ("no_review", "review.json")):
        files.save(Review(id=name, protocol=PROTOCOL))
        (tmp_path / name / missing).unlink()
    assert [s.id for s in files.summaries()] == ["ok"]


def test_review_saved_before_screening_existed_loads_with_none(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    files.save(Review(id="r1", protocol=PROTOCOL))
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for name in ("screening", "audit", "screening_criteria", "screening_runs", "full_texts"):
        del data[name]
    for name in ("extraction_form", "extractions", "verifications", "extraction_runs"):
        del data[name]
    del data["outside_screening"]
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = files.load("r1")
    assert loaded is not None
    assert (loaded.screening, loaded.audit) == ({}, {})
    assert (loaded.screening_criteria, loaded.screening_runs, loaded.full_texts) == ({}, {}, {})
    assert (loaded.extraction_form, loaded.extractions) == ((), {})
    assert (loaded.verifications, loaded.extraction_runs) == ({}, {})
    assert loaded.outside_screening == {}


def test_screening_pass_cut_off_by_a_stopped_server_loads_as_failed(tmp_path: Path) -> None:
    review = Review(id="r1", protocol=PROTOCOL)
    review.screening_runs = {
        "title_abstract": {
            "first": ScreeningRun("claude -p", "screening-v1", "ab12", DAY, batches=2, decided=40)
        }
    }
    ReviewFiles(tmp_path).save(review)
    loaded = ReviewFiles(tmp_path).load("r1")
    assert loaded is not None
    run = loaded.screening_runs["title_abstract"]["first"]
    assert (run.status, run.error, run.decided) == (
        SearchStatus.FAILED,
        "interrupted: the server stopped before this search finished; search again",
        40,
    )


def test_run_saved_with_the_old_cost_name_loads(tmp_path: Path) -> None:
    review = Review(id="r1", protocol=PROTOCOL)
    review.screening_runs = {
        "title_abstract": {"first": ScreeningRun("m", "v", "h", DAY, api_equivalent_usd=2.5)}
    }
    files = ReviewFiles(tmp_path)
    files.save(review)
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    run = data["screening_runs"]["title_abstract"]["first"]
    run["cost_usd"] = run.pop("api_equivalent_usd")
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = files.load("r1")
    assert loaded is not None
    assert loaded.screening_runs["title_abstract"]["first"].api_equivalent_usd == 2.5


def test_full_texts_are_stored_next_to_the_review_under_safe_names(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    files.save_text("r1", "openalex:W1/x", "Full text.")
    assert (tmp_path / "r1" / "fulltext" / "openalex_W1_x.txt").read_text(encoding="utf-8") == (
        "Full text."
    )
    assert files.load_text("r1", "openalex:W1/x") == "Full text."
    assert files.load_text("r1", "arxiv:2401.1") is None
    with pytest.raises(ReviewFileError, match="Invalid review_id"):
        files.save_text("../r1", "k", "x")


def test_two_texts_of_one_review_and_a_run_without_any_cost(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    files.save_text("r1", "a:1", "one")
    files.save_text("r1", "a:2", "two")
    assert (files.load_text("r1", "a:1"), files.load_text("r1", "a:2")) == ("one", "two")
    review = Review(id="r2", protocol=PROTOCOL)
    review.screening_runs = {"title_abstract": {"first": ScreeningRun("m", "v", "h", DAY)}}
    files.save(review)
    path = tmp_path / "r2" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["screening_runs"]["title_abstract"]["first"]["api_equivalent_usd"]
    del data["screening_runs"]["title_abstract"]["first"]["omitted"]
    del data["screening_runs"]["title_abstract"]["first"]["requoted"]
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = files.load("r2")
    assert loaded is not None
    run = loaded.screening_runs["title_abstract"]["first"]
    assert (run.api_equivalent_usd, run.omitted, run.requoted) == (0.0, 0, 0)


def test_extraction_run_cut_off_by_a_stopped_server_loads_as_failed(tmp_path: Path) -> None:
    review = Review(id="r1", protocol=PROTOCOL)
    review.extraction_runs = {"verifier": ScreeningRun("m", "extraction-v1", "h", DAY)}
    ReviewFiles(tmp_path).save(review)
    loaded = ReviewFiles(tmp_path).load("r1")
    assert loaded is not None
    run = loaded.extraction_runs["verifier"]
    assert (run.status, run.error) == (
        SearchStatus.FAILED,
        "interrupted: the server stopped before this search finished; search again",
    )


def test_audit_saved_before_rounds_existed_loads_as_round_1(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    files.save(Review(id="r1", protocol=PROTOCOL))
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["audit"] = {"title_abstract": ["openalex:W1", "pubmed:2"], "full_text": []}
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = files.load("r1")
    assert loaded is not None
    assert loaded.audit == {"title_abstract": [["openalex:W1", "pubmed:2"]], "full_text": []}


def test_doi_saved_malformed_loads_normalised(tmp_path: Path) -> None:
    # Reviews saved before normalise_doi kept one DOI only hold a repeated DOI as given.
    files = ReviewFiles(tmp_path)
    files.save(_review())
    path = tmp_path / "abc123def456" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["searches"]["openalex"]["result"]["records"][0]["doi"] = "10.1/A 10.1/A 10.1/A10.1/A"
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = files.load("abc123def456")
    assert loaded is not None
    result = loaded.searches["openalex"].result
    assert result is not None
    assert [r.doi for r in result.records] == ["10.1/a", None]


def test_review_saved_with_one_citation_search_loads_it_as_round_1(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    files.save(_review())
    path = tmp_path / "abc123def456" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["chase"] = data.pop("chases")[0]  # the format before rounds existed
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = files.load("abc123def456")
    assert loaded is not None
    assert loaded.chases == _review().chases
    assert len(loaded.chases) == 1


def test_review_saved_without_any_citation_search_loads_without_rounds(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    files.save(Review(id="r1", protocol=PROTOCOL))
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["chases"]
    data["chase"] = None
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = files.load("r1")
    assert loaded is not None
    assert loaded.chases == []


def test_several_rounds_load_back_in_order(tmp_path: Path) -> None:
    review = _review()
    review.chases.append(CitationSearch(Seeds(pmids=("9",)), SearchStatus.FAILED, error="x"))
    ReviewFiles(tmp_path).save(review)
    loaded = ReviewFiles(tmp_path).load("abc123def456")
    assert loaded is not None
    assert loaded.chases == review.chases


def test_output_folder_loads_back_and_is_none_in_older_reviews(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    review = _review()
    review.output_folder = OutputFolder("/data/out", DAY, "record_screening", "disk full")
    files.save(review)
    loaded = files.load("abc123def456")
    assert loaded is not None
    assert loaded.output_folder == OutputFolder("/data/out", DAY, "record_screening", "disk full")
    path = tmp_path / "abc123def456" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["output_folder"]
    path.write_text(json.dumps(data), encoding="utf-8")
    older = files.load("abc123def456")
    assert older is not None
    assert older.output_folder is None


def test_a_saved_review_states_its_format_version(tmp_path: Path) -> None:
    ReviewFiles(tmp_path).save(_review())
    data = json.loads((tmp_path / "abc123def456" / "review.json").read_text(encoding="utf-8"))
    assert data["format_version"] == FORMAT_VERSION == 5


def test_a_review_saved_before_format_versions_loads_as_version_1(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    files.save(_review())
    path = tmp_path / "abc123def456" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["format_version"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert files.load("abc123def456") == _review()


def test_a_review_from_a_newer_litpilot_is_refused_with_a_clear_message(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    files.save(_review())
    path = tmp_path / "abc123def456" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["format_version"] = 6
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReviewFileError) as exc_info:
        files.load("abc123def456")
    assert str(exc_info.value) == (
        f"{path} was saved by a newer litpilot (review format 6; this one reads up to 5): "
        "update litpilot to open it"
    )


@pytest.mark.parametrize(
    "content", ['{"format_version": "1"}', "[1, 2]", '{"format_version": 1, "id": "r1"}']
)
def test_a_review_file_of_the_wrong_shape_is_unreadable(tmp_path: Path, content: str) -> None:
    (tmp_path / "r1").mkdir()
    (tmp_path / "r1" / "review.json").write_text(content, encoding="utf-8")
    with pytest.raises(ReviewFileError, match=r"is not a readable review$"):
        ReviewFiles(tmp_path).load("r1")


def test_source_warnings_are_saved_and_older_results_load_without_them(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    review = Review(id="r1", protocol=PROTOCOL)
    warned = SourceResult("pubmed", "Q", 1, (FULL,), ("a note",), ("PubMed ignored x",))
    review.searches = {"pubmed": SourceSearch(SearchStatus.DONE, warned, finished_at=DAY)}
    files.save(review)
    loaded = files.load("r1")
    assert loaded is not None
    assert loaded.searches["pubmed"].result == warned
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["searches"]["pubmed"]["result"]["warnings"]  # saved before warnings existed
    path.write_text(json.dumps(data), encoding="utf-8")
    old = files.load("r1")
    assert old is not None
    assert old.searches["pubmed"].result == dataclasses.replace(warned, warnings=())


def test_a_text_that_cannot_be_written_leaves_no_temporary_file(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    with pytest.raises(UnicodeEncodeError):
        files.save_text("r1", "db:1", "lone half " + chr(0xD835))
    assert sorted(p.name for p in (tmp_path / "r1" / "fulltext").iterdir()) == []
    assert files.load_text("r1", "db:1") is None


def test_job_errors_are_saved_and_older_reviews_load_without_them(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    review = Review(id="r1", protocol=PROTOCOL)
    review.job_errors = {"retrieve_full_texts": JobError(DAY, "OSError: disk full")}
    files.save(review)
    loaded = files.load("r1")
    assert loaded is not None
    assert loaded.job_errors == review.job_errors
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["job_errors"]  # saved before job errors were kept
    path.write_text(json.dumps(data), encoding="utf-8")
    old = files.load("r1")
    assert old is not None
    assert old.job_errors == {}


def test_criteria_versions_history_and_earlier_runs_are_saved(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    review = Review(id="r1", protocol=PROTOCOL)
    v1, v2 = "Include A.", "Include A with patients."
    review.screening_criteria = {"full_text": v2}
    review.criteria_versions = {
        "full_text": [
            CriteriaVersion(1, v1, "a" * 64, DAY),
            CriteriaVersion(2, v2, "b" * 64, DAY, "Narrower population", ("db:1", "db:2")),
        ]
    }
    review.screening = {
        "full_text": {"first": {"db:1": ScreeningDecision(Verdict.EXCLUDE, "Wrong: x", DAY, 2)}}
    }
    review.screening_history = {  # a version 2 decision replaced under a version 3
        "full_text": {"first": {"db:1": [ScreeningDecision(Verdict.INCLUDE, "Fits", DAY, 2)]}}
    }
    old_run = ScreeningRun("claude -p", "screening-v1", "a" * 64, DAY)
    review.screening_runs = {
        "full_text": {
            "first": ScreeningRun(
                "claude -p", "v", "b" * 64, DAY, status=SearchStatus.DONE, criteria_version=2
            )
        }
    }
    review.earlier_runs = [EarlierRun("full_text", "first", old_run)]
    files.save(review)
    data = json.loads((tmp_path / "r1" / "review.json").read_text(encoding="utf-8"))
    assert data["format_version"] == 5
    loaded = files.load("r1")
    assert loaded is not None
    assert loaded.criteria_versions == review.criteria_versions
    assert loaded.screening == review.screening
    assert loaded.screening_history == review.screening_history
    assert loaded.screening_runs == review.screening_runs
    [earlier] = loaded.earlier_runs
    assert (earlier.stage, earlier.reviewer, earlier.run.criteria_sha256) == (
        "full_text",
        "first",
        "a" * 64,
    )


def test_a_review_saved_before_criteria_versions_loads_its_criteria_as_version_1(
    tmp_path: Path,
) -> None:
    files = ReviewFiles(tmp_path)
    review = Review(id="r1", protocol=PROTOCOL)
    review.screening = {
        "full_text": {"first": {"db:1": ScreeningDecision(Verdict.INCLUDE, "Fits", DAY)}}
    }
    later = datetime(2026, 12, 3, tzinfo=UTC)
    review.screening_runs = {
        "full_text": {
            "second": ScreeningRun("m", "v", "h", later, status=SearchStatus.DONE),
            "first": ScreeningRun("m", "v", "h", DAY, status=SearchStatus.DONE),
        }
    }
    files.save(review)
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    # As written by format 1: no versions, no history, decisions and runs without version
    data["format_version"] = 1
    data["screening_criteria"] = {"full_text": "Include A."}
    for name in ("criteria_versions", "screening_history", "earlier_runs"):
        del data[name]
    del data["screening"]["full_text"]["first"]["db:1"]["criteria_version"]
    for run in data["screening_runs"]["full_text"].values():
        del run["criteria_version"]
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = files.load("r1")
    assert loaded is not None
    sha = hashlib.sha256(b"Include A.").hexdigest()
    # adopted when the stage's first pass started
    assert loaded.criteria_versions == {"full_text": [CriteriaVersion(1, "Include A.", sha, DAY)]}
    assert loaded.screening["full_text"]["first"]["db:1"].criteria_version == 1
    assert {r.criteria_version for r in loaded.screening_runs["full_text"].values()} == {1}
    assert (loaded.screening_history, loaded.earlier_runs) == ({}, [])


def test_criteria_of_a_stage_without_any_pass_load_as_version_1_with_no_date(
    tmp_path: Path,
) -> None:
    files = ReviewFiles(tmp_path)
    files.save(Review(id="r1", protocol=PROTOCOL))
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["format_version"] = 1
    data["screening_criteria"] = {"title_abstract": "Include B."}
    del data["criteria_versions"]
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = files.load("r1")
    assert loaded is not None
    sha = hashlib.sha256(b"Include B.").hexdigest()
    assert loaded.criteria_versions == {
        "title_abstract": [CriteriaVersion(1, "Include B.", sha, None)]
    }


def test_a_format_1_review_saved_before_screening_existed_has_no_criteria(
    tmp_path: Path,
) -> None:
    files = ReviewFiles(tmp_path)
    files.save(Review(id="r1", protocol=PROTOCOL))
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["format_version"] = 1
    for name in ("criteria_versions", "screening_criteria"):
        del data[name]
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = files.load("r1")
    assert loaded is not None
    assert loaded.criteria_versions == {}


def test_the_stopping_rule_is_saved_and_older_reviews_load_the_default(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    review = Review(id="r1", protocol=PROTOCOL)
    review.stopping_rule = StoppingRule(last_below=5, max_rounds=3)
    files.save(review)
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["stopping_rule"] == {"last_below": 5, "max_rounds": 3}
    loaded = files.load("r1")
    assert loaded is not None
    assert loaded.stopping_rule == StoppingRule(last_below=5, max_rounds=3)
    del data["stopping_rule"]  # saved before stopping rules were kept
    path.write_text(json.dumps(data), encoding="utf-8")
    old = files.load("r1")
    assert old is not None
    assert old.stopping_rule == StoppingRule(last_below=1, max_rounds=None)


def test_registry_texts_are_saved_as_registry_texts(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    review = Review(id="r1", protocol=PROTOCOL)
    review.full_texts = {
        "clinicaltrials:NCT1": FullTextInfo(True, DAY, "u", "h", 0, 900, kind=TextKind.REGISTRY)
    }
    files.save(review)
    data = json.loads((tmp_path / "r1" / "review.json").read_text(encoding="utf-8"))
    assert data["full_texts"]["clinicaltrials:NCT1"]["kind"] == "registry"
    loaded = files.load("r1")
    assert loaded is not None
    assert loaded.full_texts["clinicaltrials:NCT1"].kind is TextKind.REGISTRY


def test_full_texts_saved_before_registry_texts_load_as_articles(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    review = Review(id="r1", protocol=PROTOCOL)
    review.full_texts = {"db:1": FullTextInfo(True, DAY, "u", "h", 3, 40)}
    files.save(review)
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["full_texts"]["db:1"]["kind"]
    path.write_text(json.dumps(data), encoding="utf-8")
    old = files.load("r1")
    assert old is not None
    assert old.full_texts["db:1"].kind is TextKind.ARTICLE


def test_how_a_full_text_id_was_found_is_saved(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    review = Review(id="r1", protocol=PROTOCOL)
    how = "Semantic Scholar paper abc: DOI 10.1/a"
    review.full_texts = {"db:1": FullTextInfo(True, DAY, "u", "h", 3, 40, found_by=how)}
    files.save(review)
    data = json.loads((tmp_path / "r1" / "review.json").read_text(encoding="utf-8"))
    assert data["full_texts"]["db:1"]["found_by"] == how
    loaded = files.load("r1")
    assert loaded is not None
    assert loaded.full_texts["db:1"].found_by == how


def test_full_texts_saved_before_found_by_load_without_it(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    review = Review(id="r1", protocol=PROTOCOL)
    review.full_texts = {"db:1": FullTextInfo(True, DAY, "u", "h", 3, 40, found_by="x")}
    files.save(review)
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["full_texts"]["db:1"]["found_by"]
    data["format_version"] = 4
    path.write_text(json.dumps(data), encoding="utf-8")
    old = files.load("r1")
    assert old is not None
    assert old.full_texts["db:1"] == FullTextInfo(True, DAY, "u", "h", 3, 40)


def test_abstract_decisions_registry_texts_and_abstract_counts_are_saved(
    tmp_path: Path,
) -> None:
    files = ReviewFiles(tmp_path)
    review = Review(id="r1", protocol=PROTOCOL)
    on_abstract = ScreeningDecision(Verdict.INCLUDE, "Fits", DAY, 1, Basis.ABSTRACT)
    review.screening = {"full_text": {"first": {"db:1": on_abstract}}}
    review.screening_history = {"full_text": {"second": {"db:2": [on_abstract]}}}
    review.full_texts = {
        "clinicaltrials:NCT1": FullTextInfo(True, DAY, "u", "h", 0, 900, kind=TextKind.REGISTRY)
    }
    review.screening_runs = {
        "full_text": {"first": ScreeningRun("claude -p", "screening-v1", "ab", DAY, on_abstract=3)}
    }
    files.save(review)
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["screening"]["full_text"]["first"]["db:1"]["basis"] == "abstract"
    assert data["full_texts"]["clinicaltrials:NCT1"]["kind"] == "registry"
    loaded = files.load("r1")
    assert loaded is not None
    assert loaded.screening == review.screening
    assert loaded.screening["full_text"]["first"]["db:1"].basis is Basis.ABSTRACT
    assert loaded.screening_history == review.screening_history
    assert loaded.full_texts["clinicaltrials:NCT1"].kind is TextKind.REGISTRY
    assert loaded.screening_runs["full_text"]["first"].on_abstract == 3


def test_reviews_saved_before_abstract_decisions_load_as_full_text_and_articles(
    tmp_path: Path,
) -> None:
    files = ReviewFiles(tmp_path)
    review = Review(id="r1", protocol=PROTOCOL)
    review.screening = {
        "full_text": {"first": {"db:1": ScreeningDecision(Verdict.EXCLUDE, "No", DAY)}}
    }
    review.full_texts = {"db:1": FullTextInfo(True, DAY, "u", "h", 3, 40)}
    review.screening_runs = {
        "full_text": {"first": ScreeningRun("claude -p", "screening-v1", "ab", DAY)}
    }
    files.save(review)
    path = tmp_path / "r1" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["screening"]["full_text"]["first"]["db:1"]["basis"]
    del data["full_texts"]["db:1"]["kind"]
    del data["screening_runs"]["full_text"]["first"]["on_abstract"]
    path.write_text(json.dumps(data), encoding="utf-8")
    old = files.load("r1")
    assert old is not None
    assert old.screening["full_text"]["first"]["db:1"].basis is Basis.FULL_TEXT
    assert old.full_texts["db:1"].kind is TextKind.ARTICLE
    assert old.screening_runs["full_text"]["first"].on_abstract == 0


OTHER_PROTOCOL = Protocol(
    title="Anonymising client data for LLM coding assistants",
    framework=Framework.PCC,
    concepts=(Concept(element="Concept", label="anonymisation", free_text=("anonymi*",)),),
)


def test_protocol_versions_and_the_version_each_search_ran_are_saved(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    review = _review()
    later = datetime(2026, 12, 3, tzinfo=UTC)
    review.protocol_amendments = [ProtocolAmendment(DAY, "PII matched too much", OTHER_PROTOCOL)]
    review.searches["openalex"] = dataclasses.replace(
        review.searches["openalex"], protocol_version=2
    )
    review.imports.append(ImportedFile("scopus.csv", "scopus", "csv", 0, later, 2))
    files.save(review)
    data = json.loads((tmp_path / "abc123def456" / "review.json").read_text(encoding="utf-8"))
    assert data["protocol_amendments"] == [
        {
            "adopted_at": DAY.isoformat(),
            "reason": "PII matched too much",
            "replaced": OTHER_PROTOCOL.to_dict(),
        }
    ]
    assert [s["protocol_version"] for s in data["searches"].values()] == [2, 1]
    assert [f["protocol_version"] for f in data["imports"]] == [1, 2]
    loaded = files.load("abc123def456")
    assert loaded == review
    assert loaded is not None
    assert loaded.protocol_version == 2


def test_an_author_search_is_saved_as_limits_only_and_older_ones_load_so(
    tmp_path: Path,
) -> None:
    files = ReviewFiles(tmp_path)
    review = _review()
    result = SourceResult("authors", "A1", 1, (FULL,))
    review.searches["authors"] = SourceSearch(SearchStatus.DONE, result, limits_only=True)
    files.save(review)
    # the saved flag wins over the name: a search under another name keeps it
    review.searches["consortium"] = SourceSearch(SearchStatus.DONE, result, limits_only=True)
    files.save(review)
    reloaded = files.load("abc123def456")
    assert reloaded is not None
    assert reloaded.searches["consortium"].limits_only
    del review.searches["consortium"]
    files.save(review)
    path = tmp_path / "abc123def456" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [s["limits_only"] for s in data["searches"].values()] == [False, False, True]
    loaded = files.load("abc123def456")
    assert loaded == review
    for saved in data["searches"].values():  # as saved before format 3
        del saved["limits_only"]
    path.write_text(json.dumps(data), encoding="utf-8")
    older = files.load("abc123def456")
    assert older is not None
    assert {n: s.limits_only for n, s in older.searches.items()} == {
        "openalex": False,
        "arxiv": False,
        "authors": True,
    }


def test_a_format_2_review_loads_with_its_protocol_as_version_1(tmp_path: Path) -> None:
    files = ReviewFiles(tmp_path)
    files.save(_review())
    path = tmp_path / "abc123def456" / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    # As written by format 2: no protocol versions anywhere
    data["format_version"] = 2
    del data["protocol_amendments"]
    for saved in (*data["searches"].values(), *data["imports"]):
        del saved["protocol_version"]
    path.write_text(json.dumps(data), encoding="utf-8")
    loaded = files.load("abc123def456")
    assert loaded is not None
    assert (loaded.protocol, loaded.protocol_amendments, loaded.protocol_version) == (
        PROTOCOL,
        [],
        1,
    )
    assert [s.protocol_version for s in loaded.searches.values()] == [1, 1]
    assert [f.protocol_version for f in loaded.imports] == [1]


def _on_disk(folder: Path) -> tuple[bytes, bytes]:
    return (folder / "review.json").read_bytes(), (folder / "protocol.json").read_bytes()


def test_a_save_after_another_process_changed_the_file_is_refused(tmp_path: Path) -> None:
    ours, theirs = ReviewFiles(tmp_path), ReviewFiles(tmp_path)  # two servers, one folder
    review = _review()
    ours.save(review)
    other = theirs.load(review.id)
    assert other is not None
    other.screening_criteria = {"title_abstract": "Their criteria"}
    theirs.save(other)
    saved = _on_disk(tmp_path / review.id)
    review.screening_criteria = {"title_abstract": "Our criteria"}
    with pytest.raises(ReviewChangedError) as refused:
        ours.save(review)
    assert isinstance(refused.value, ReviewFileError)
    assert str(refused.value) == (
        f"{tmp_path / review.id / 'review.json'} was changed by another process since this "
        "server last read or wrote it (another litpilot server using the same reviews "
        "folder?): this change was not saved, so as not to overwrite it. The review is "
        "loaded again as saved at the next call, once no background job of it runs; use "
        "each reviews folder from one server at a time."
    )
    assert _on_disk(tmp_path / review.id) == saved
    reloaded = ReviewFiles(tmp_path).load(review.id)
    assert reloaded is not None
    assert reloaded.screening_criteria == {"title_abstract": "Their criteria"}


def test_a_new_review_is_not_saved_over_a_file_another_process_wrote(tmp_path: Path) -> None:
    ReviewFiles(tmp_path).save(_review())
    saved = _on_disk(tmp_path / "abc123def456")
    with pytest.raises(ReviewFileError, match="was changed by another process"):
        ReviewFiles(tmp_path).save(_review())
    assert _on_disk(tmp_path / "abc123def456") == saved


def test_a_review_file_removed_since_it_was_written_is_not_written_again(
    tmp_path: Path,
) -> None:
    files = ReviewFiles(tmp_path)
    files.save(_review())
    (tmp_path / "abc123def456" / "review.json").unlink()
    with pytest.raises(ReviewFileError, match="was changed by another process"):
        files.save(_review())
    assert not (tmp_path / "abc123def456" / "review.json").exists()


def test_saving_again_what_this_process_wrote_or_loaded_is_allowed(tmp_path: Path) -> None:
    ReviewFiles(tmp_path).save(_review())
    files = ReviewFiles(tmp_path)  # a restarted server
    loaded = files.load("abc123def456")
    assert loaded is not None
    loaded.screening_criteria = {"title_abstract": "First"}
    files.save(loaded)
    loaded.screening_criteria = {"title_abstract": "Second"}
    files.save(loaded)
    again = ReviewFiles(tmp_path).load("abc123def456")
    assert again is not None
    assert again.screening_criteria == {"title_abstract": "Second"}


class _OneFullText:
    workers = 1

    def fetch(self, record: Record) -> "_Found":
        return _Found(f"https://x.test/{record.source_id}.pdf", "cd" * 32, 3, "Text.")


@dataclasses.dataclass(frozen=True)
class _Found:
    url: str
    sha256: str
    pages: int
    text: str
    kind: TextKind = TextKind.ARTICLE
    found_by: str | None = None


class _Texts:
    """Texts kept in memory: storing one never waits for the review file's lock."""

    def __init__(self) -> None:
        self.texts: dict[tuple[str, str], str] = {}

    def save_text(self, review_id: str, key: str, text: str) -> None:
        self.texts[(review_id, key)] = text

    def load_text(self, review_id: str, key: str) -> str | None:
        return self.texts.get((review_id, key))


def _hooked(text: str, callback: Callable[[], None]) -> str:
    """A text that calls callback when the review's serialisation copies it."""

    class Hooked(str):
        __slots__ = ()

        def __deepcopy__(self, memo: dict[int, object]) -> str:
            callback()
            return str(self)

    return Hooked(text)


def test_a_full_text_found_while_the_review_is_saved_waits_for_the_save(
    tmp_path: Path,
) -> None:
    # A full text found by the background retrieval while another thread serialises the
    # review used to be added mid-serialisation: "dictionary changed size during
    # iteration". It must wait for the save, then be saved itself.
    store = ReviewStore(archive=ReviewFiles(tmp_path))
    records = (
        Record("db", "1", "Redacting personal data before prompting"),
        Record("db", "2", "Synthetic identifiers in clinical notes for code models"),
    )
    review = Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"db": SourceSearch(SearchStatus.DONE, SourceResult("db", "q", 2, records))},
    )
    for reviewer in (Reviewer.FIRST, Reviewer.SECOND):
        entries = [(r.key, Verdict.INCLUDE, "Fits") for r in records]
        record_decisions(review, Stage.TITLE_ABSTRACT, reviewer, entries, lambda: DAY)
    retrieval: list[threading.Thread] = []

    def retrieve_meanwhile() -> None:
        if retrieval:  # the retrieval's own saves copy the text too
            return
        thread = threading.Thread(
            target=retrieve_full_texts,
            args=(review, _OneFullText(), _Texts(), lambda: DAY, store.save),
        )
        retrieval.append(thread)
        thread.start()
        thread.join(timeout=0.3)  # long enough for it to finish if nothing holds it

    review.full_texts["db:1"] = FullTextInfo(
        False, DAY, url=_hooked("https://x.test/old", retrieve_meanwhile), reason="HTTP 502"
    )
    store.save(review)
    retrieval[0].join(timeout=5)
    saved = json.loads((tmp_path / "r1" / "review.json").read_text("utf-8"))
    assert list(saved["full_texts"]) == ["db:1", "db:2"]
    assert saved["full_texts"]["db:2"]["url"] == "https://x.test/2.pdf"


def test_after_a_refused_save_the_next_call_gets_the_review_as_saved(tmp_path: Path) -> None:
    # A refused save used to leave this server with its stale copy: every later save was
    # refused until it restarted.
    ours = ReviewStore(archive=ReviewFiles(tmp_path))
    review = _review()
    ours.save(review)
    theirs = ReviewFiles(tmp_path)
    other = theirs.load(review.id)
    assert other is not None
    other.screening_criteria = {"title_abstract": "Their criteria"}
    theirs.save(other)
    review.screening_criteria = {"title_abstract": "Our criteria"}
    with pytest.raises(ReviewChangedError):
        ours.save(review)
    del review
    fresh = ours.get("abc123def456")
    assert fresh is not None
    assert fresh.screening_criteria == {"title_abstract": "Their criteria"}
    fresh.screening_criteria = {"title_abstract": "Then ours"}
    ours.save(fresh)  # no longer refused
    again = ReviewFiles(tmp_path).load("abc123def456")
    assert again is not None
    assert again.screening_criteria == {"title_abstract": "Then ours"}
