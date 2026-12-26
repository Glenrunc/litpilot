import csv
import io
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from litpilot.domain.chasing import ChaseResult, Seeds
from litpilot.domain.export import CSV_COLUMNS, MISSING_COLUMNS
from litpilot.domain.extraction import FormField
from litpilot.domain.protocol import Concept, Framework, Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceResult
from litpilot.services.output_folder import FILE_NAMES, Refresher, output_files
from litpilot.services.review import (
    CitationSearch,
    CriteriaVersion,
    OutputFolder,
    ProtocolAmendment,
    Review,
    SearchStatus,
    SourceSearch,
    StoppingRule,
)
from litpilot.services.screening import Reviewer, Stage, record_decisions

PROTOCOL = Protocol(
    title="Data protection in code assistants",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("hospital*",)),),
)
NOON = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
IN, OUT = Verdict.INCLUDE, Verdict.EXCLUDE


def _review() -> Review:
    records = tuple(
        Record("db", str(n), f"Distinct study number {n} about hospital data", doi=f"10.1/{n}")
        for n in range(1, 4)
    )
    result = SourceResult("db", "q", 3, records)
    return Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"db": SourceSearch(SearchStatus.DONE, result, finished_at=NOON)},
    )


def _decide(review: Review, stage: Stage, verdicts: Mapping[str, Verdict]) -> None:
    for reviewer in (Reviewer.FIRST, Reviewer.SECOND):
        entries = [(k, v, "Wrong topic: x" if v == OUT else "fits") for k, v in verdicts.items()]
        record_decisions(review, stage, reviewer, entries, lambda: NOON)


def _rows(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text)))


def test_a_new_review_gets_every_file_with_headers_only_where_nothing_exists_yet() -> None:
    files = output_files(_review(), NOON, "1.2.3", "set_output_folder")
    assert sorted(files) == sorted(
        [
            "STATUS.md",
            "search.csv",
            "citations.csv",
            "included_title_abstract.csv",
            "included_full_text.csv",
            "missing_full_texts.csv",
            "prisma.md",
            "prisma_flow.svg",
            "MANIFEST.json",
        ]
    )
    assert [row[1] for row in _rows(files["search.csv"])] == ["record_id", "db:1", "db:2", "db:3"]
    assert len(_rows(files["included_title_abstract.csv"])) == 1  # header only
    assert _rows(files["citations.csv"])[0][-1] == "round"
    assert len(_rows(files["citations.csv"])) == 1
    assert files["prisma_flow.svg"].startswith("<svg")


def test_screening_decisions_change_the_included_files_and_the_status() -> None:
    review = _review()
    _decide(review, Stage.TITLE_ABSTRACT, {"db:1": IN, "db:2": IN, "db:3": OUT})
    _decide(review, Stage.FULL_TEXT, {"db:1": IN, "db:2": OUT})
    files = output_files(review, NOON, "1.2.3", "record_screening")
    assert [row[1] for row in _rows(files["included_title_abstract.csv"])[1:]] == [
        "db:1",
        "db:2",
    ]
    assert [row[1] for row in _rows(files["included_full_text.csv"])[1:]] == ["db:1"]
    assert files["STATUS.md"] == (
        "# Review status\n"
        "\n"
        "- Review: r1, Data protection in code assistants\n"
        "- Refreshed: 2026-12-10 12:00 UTC, after record_screening\n"
        "- litpilot 1.2.3\n"
        "\n"
        "## Screening\n"
        "\n"
        "| | Title and abstract | Full text |\n"
        "|---|---:|---:|\n"
        "| Records | 3 | 2 |\n"
        "| Included | 2 | 1 |\n"
        "| Excluded | 1 | 1 |\n"
        "| Undecided | 0 | 0 |\n"
        "| Works included | 2 | 1 |\n"
        "| Works excluded | 1 | 1 |\n"
        "| Works undecided | 0 | 0 |\n"
        "| Cohen's kappa (first vs second pass) | 1.00 | 1.00 |\n"
        "| Unresolved disagreements | 0 | 0 |\n"
        "| Works with contradictory verdicts | 0 | 0 |\n"
        "\n"
        "## Full texts\n"
        "\n"
        "Sought 2, retrieved 0, not retrieved 0, not sought yet 2.\n"
        "\n"
        "## Citation rounds\n"
        "\n"
        "None yet.\n"
    )


def test_status_lists_each_citation_round_and_the_csv_gives_its_round() -> None:
    review = _review()
    found = ChaseResult(
        (),
        (),
        (Record("backward", "W9", "A cited study with a title long enough", doi="10.9/9"),),
        (Record("forward", "W8", "A citing study with a title long enough", doi="10.9/8"),),
    )
    review.chases = [
        CitationSearch(Seeds(dois=("10.1/1",)), SearchStatus.DONE, found, finished_at=NOON),
        CitationSearch(Seeds(dois=("10.9/9",)), SearchStatus.FAILED, error="HTTP 500"),
    ]
    _decide(review, Stage.TITLE_ABSTRACT, {"backward:W9": IN, "forward:W8": OUT})
    files = output_files(review, NOON, "1.2.3", "chase_citations")
    assert [(row[1], row[-1]) for row in _rows(files["citations.csv"])[1:]] == [
        ("backward:W9", "1"),
        ("forward:W8", "1"),
    ]
    assert files["STATUS.md"].endswith(
        "## Citation rounds\n"
        "\n"
        "| Round | Searched on | Status | Seeds | Cited | Citing | New records "
        "| Included, title and abstract | Included, full text |\n"
        "|---:|---|---|---:|---:|---:|---:|---:|---:|\n"
        "| 1 | 2026-12-10 | done | 1 | 1 | 1 | 2 | 1 | 0 |\n"
        "| 2 | not finished | failed: HTTP 500 | 1 | 0 | 0 | 0 | 0 | 0 |\n"
        "\n"
        "### Convergence\n"
        "\n"
        "Studies each round reached, and how many were already known; saturation is the "
        "share of the included studies reached that were already known.\n"
        "\n"
        "| Round | Studies reached | Already known | Included on full text "
        "| Of them already known | Saturation | New included | Still to judge "
        "| Full text not found |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        "| 1 | 2 | 0 | 0 | 0 | n/a | 0 | 1 | 0 |\n"
        "\n"
        "Stopping rule: citation searching stops at the first round that adds no new "
        "included study; no maximum number of rounds.\n"
        "Verdict: Round 2 has no result: run it again, or drop it with "
        "drop_last_citation_round.\n"
    )


def test_status_gives_the_saturation_and_the_rule_s_verdict_once_a_round_is_settled() -> None:
    review = _review()
    found = ChaseResult(
        (),
        (),
        (Record("backward", "W9", "A cited study with a title long enough", doi="10.9/9"),),
        (Record("forward", "W1", "Distinct study 1", doi="10.1/1"),),  # db:1, already known
    )
    review.chases = [
        CitationSearch(Seeds(dois=("10.1/2",)), SearchStatus.DONE, found, finished_at=NOON)
    ]
    review.stopping_rule = StoppingRule(last_below=5, max_rounds=3)
    _decide(review, Stage.TITLE_ABSTRACT, {"db:1": IN, "backward:W9": IN})
    _decide(review, Stage.FULL_TEXT, {"db:1": IN, "backward:W9": IN})
    status = output_files(review, NOON, "1.2.3", "record_screening")["STATUS.md"]
    assert status.endswith(
        "| 1 | 2 | 1 | 2 | 1 | 50% | 1 | 0 | 0 |\n"
        "\n"
        "Stopping rule: a round that adds fewer than 5 new included studies is the last; at "
        "most 3 rounds.\n"
        "Verdict: Stop: round 1 added 1 new included study, fewer than 5, so it was the last "
        "round.\n"
    )


def test_an_extraction_form_adds_the_charting_table() -> None:
    review = _review()
    review.extraction_form = (FormField("sample", "Participants studied"),)
    files = output_files(review, NOON, "1.2.3", "set_extraction_form")
    assert set(files) == {*FILE_NAMES, "extraction.csv"}
    assert len(_rows(files["extraction.csv"])) == 1  # nothing charted yet: header only


class Recorder:
    def __init__(self, fail: str | None = None) -> None:
        self.calls: list[tuple[Path, list[str]]] = []
        self.files: dict[str, str] = {}
        self.pruned: list[tuple[Path, str, set[str]]] = []
        self.fail = fail

    def write(self, folder: Path, files: Mapping[str, str]) -> None:
        if self.fail:
            raise OSError(self.fail)
        self.calls.append((folder, sorted(files)))
        self.files = dict(files)

    def prune(self, folder: Path, subfolder: str, keep: set[str]) -> None:
        self.pruned.append((folder, subfolder, keep))


def test_a_refresh_writes_into_the_folder_and_records_when() -> None:
    review = _review()
    review.output_folder = OutputFolder("/data/out")
    writer = Recorder()
    Refresher(writer, lambda: NOON, "1.2.3").refresh(review, "import_export")
    assert writer.calls == [(Path("/data/out"), sorted(FILE_NAMES))]
    assert review.output_folder == OutputFolder("/data/out", NOON, "import_export", None)


def test_a_failed_refresh_is_recorded_and_keeps_the_last_success() -> None:
    review = _review()
    earlier = datetime(2026, 12, 9, tzinfo=UTC)
    review.output_folder = OutputFolder("/data/out", earlier, "import_export")
    Refresher(Recorder(fail="disk full"), lambda: NOON, "1").refresh(review, "record_screening")
    assert review.output_folder == OutputFolder(
        "/data/out", earlier, "record_screening", "disk full"
    )


def test_without_an_output_folder_nothing_is_written() -> None:
    writer = Recorder()
    review = _review()
    Refresher(writer, lambda: NOON, "1").refresh(review, "record_screening")
    assert (writer.calls, review.output_folder) == ([], None)


def test_the_refresh_names_the_litpilot_version_in_status_and_prisma() -> None:
    review = _review()
    review.output_folder = OutputFolder("/data/out")
    writer = Recorder()
    Refresher(writer, lambda: NOON, "9.8.7").refresh(review, "import_export")
    assert "- litpilot 9.8.7\n" in writer.files["STATUS.md"]
    assert "9.8.7" in writer.files["prisma.md"]


def test_an_undefined_kappa_is_said_so() -> None:
    status = output_files(_review(), NOON, "1", "set_output_folder")["STATUS.md"]
    assert "| Cohen's kappa (first vs second pass) | not defined | not defined |" in status


class MemoryTexts:
    def __init__(self, texts: Mapping[str, str]) -> None:
        self.texts = dict(texts)

    def save_text(self, review_id: str, key: str, text: str) -> None:
        self.texts[key] = text

    def load_text(self, review_id: str, key: str) -> str | None:
        return self.texts.get(key)


def _manifest(files: Mapping[str, str]) -> dict[str, Any]:
    return json.loads(files["MANIFEST.json"])


def test_the_manifest_gives_the_format_version_and_each_file_s_columns() -> None:
    review = _review()
    review.extraction_form = (FormField("sample", "Participants studied"),)
    files = output_files(review, NOON, "1.2.3", "set_extraction_form")
    manifest = _manifest(files)
    assert {k: manifest[k] for k in ("format_version", "litpilot_version", "review_id")} == {
        "format_version": 1,
        "litpilot_version": "1.2.3",
        "review_id": "r1",
    }
    assert (manifest["refreshed_at"], manifest["step"]) == (
        "2026-12-10T12:00:00+00:00",
        "set_extraction_form",
    )
    columns = {name: entry.get("columns") for name, entry in manifest["files"].items()}
    assert columns["search.csv"] == list(CSV_COLUMNS)
    assert columns["included_full_text.csv"] == [*CSV_COLUMNS, "basis"]
    assert columns["missing_full_texts.csv"] == list(MISSING_COLUMNS)
    assert columns["citations.csv"] == [*CSV_COLUMNS, "round"]
    assert columns["extraction.csv"] == _rows(files["extraction.csv"])[0]
    assert (columns["STATUS.md"], columns["prisma.md"], columns["prisma_flow.svg"]) == (
        None,
        None,
        None,
    )
    assert set(manifest["files"]) == set(files) - {"MANIFEST.json"}


def test_the_full_texts_of_the_studies_included_on_full_text_are_written() -> None:
    review = _review()
    _decide(review, Stage.TITLE_ABSTRACT, {"db:1": IN, "db:2": IN, "db:3": IN})
    _decide(review, Stage.FULL_TEXT, {"db:1": IN, "db:2": OUT, "db:3": IN})
    texts = MemoryTexts({"db:1": "Full text one.", "db:2": "Excluded text."})
    files = output_files(review, NOON, "1", "record_screening", texts)
    assert {name: text for name, text in files.items() if name.startswith("fulltext/")} == {
        "fulltext/db_1.txt": "Full text one."
    }
    manifest = _manifest(files)
    assert manifest["full_texts"] == {"db:1": "fulltext/db_1.txt"}
    assert manifest["full_texts_missing"] == ["db:3"]  # included, but no stored text


def test_without_a_text_store_no_full_text_is_written() -> None:
    review = _review()
    _decide(review, Stage.TITLE_ABSTRACT, {"db:1": IN})
    _decide(review, Stage.FULL_TEXT, {"db:1": IN})
    files = output_files(review, NOON, "1", "record_screening")
    assert not any(name.startswith("fulltext/") for name in files)
    assert (_manifest(files)["full_texts"], _manifest(files)["full_texts_missing"]) == (
        {},
        ["db:1"],
    )


def test_a_refresh_removes_the_full_texts_of_studies_no_longer_included() -> None:
    review = _review()
    _decide(review, Stage.TITLE_ABSTRACT, {"db:1": IN})
    _decide(review, Stage.FULL_TEXT, {"db:1": IN})
    review.output_folder = OutputFolder("/data/out")
    writer = Recorder()
    Refresher(writer, lambda: NOON, "1", MemoryTexts({"db:1": "T"})).refresh(review, "x")
    assert writer.pruned == [(Path("/data/out"), "fulltext", {"db_1.txt"})]


def test_the_manifest_is_indented_json_ending_with_a_newline() -> None:
    manifest = output_files(_review(), NOON, "1.2.3", "set_output_folder")["MANIFEST.json"]
    assert manifest.startswith('{\n  "format_version": 1,\n  "litpilot_version": "1.2.3",\n')
    assert manifest.endswith("\n}\n")


def test_any_failure_of_a_refresh_is_recorded_not_raised() -> None:
    review = _review()
    review.output_folder = OutputFolder("/data/out")

    class Broken(Recorder):
        def write(self, folder: Path, files: Mapping[str, str]) -> None:
            raise ValueError("unexpected")

    Refresher(Broken(), lambda: NOON, "1").refresh(review, "record_screening")
    assert review.output_folder.error == "ValueError: unexpected"


def test_status_lists_the_criteria_amendments_of_each_stage() -> None:
    review = _review()
    _decide(review, Stage.TITLE_ABSTRACT, {"db:1": IN, "db:2": IN, "db:3": OUT})
    review.screening_criteria = {"title_abstract": "A."}
    review.criteria_versions = {
        "title_abstract": [
            CriteriaVersion(1, "A.", "a" * 64, None),
            CriteriaVersion(2, "B.", "b" * 64, None, "Narrower", ("db:1", "db:2")),
        ]
    }
    _decide(review, Stage.TITLE_ABSTRACT, {"db:1": IN, "db:2": OUT})
    status = output_files(review, NOON, "1", "record_screening")["STATUS.md"]
    assert (
        "## Criteria amendments\n"
        "\n"
        "| Stage | Version | Adopted | Reason | Judged again (included or not settled before) "
        "| Judged by both passes | Excluded after the amendment |\n"
        "|---|---:|---|---|---:|---:|---:|\n"
        "| title and abstract | 2 | unknown | Narrower | 2 | 2 | 1 |\n"
        "\n"
        "## Full texts\n"
    ) in status


def test_status_has_no_amendment_section_without_an_amendment() -> None:
    status = output_files(_review(), NOON, "1", "set_output_folder")["STATUS.md"]
    assert "Criteria amendments" not in status


def test_status_lists_the_protocol_versions_and_what_ran_an_earlier_one() -> None:
    review = _review()
    review.searches["fresh"] = SourceSearch(SearchStatus.DONE, protocol_version=2)
    review.protocol_amendments = [ProtocolAmendment(NOON, "Fix a term", PROTOCOL)]
    review.protocol = Protocol(
        title="Data protection in code assistants",
        framework=Framework.PCC,
        concepts=(Concept(element="Context", label="c", free_text=("clinic*",)),),
    )
    status = output_files(review, NOON, "1", "update_protocol")["STATUS.md"]
    assert (
        "## Protocol versions\n"
        "\n"
        "| Version | Adopted | Reason |\n"
        "|---:|---|---|\n"
        "| 1 | unknown | Original protocol |\n"
        "| 2 | 2026-12-10 | Fix a term |\n"
        "\n"
        "Stale, run under an earlier version (search or import them again): searches db.\n"
        "\n"
        "## Screening\n"
    ) in status


def test_status_says_when_nothing_ran_an_earlier_protocol_version() -> None:
    review = _review()
    review.protocol_amendments = [ProtocolAmendment(NOON, "Fix | a term", PROTOCOL)]
    review.searches["db"].protocol_version = 2
    status = output_files(review, NOON, "1", "search_sources")["STATUS.md"]
    assert (
        "| 2 | 2026-12-10 | Fix \\| a term |\n\n"
        "Nothing stale: every search and import ran the current version.\n"
    ) in status


def test_status_has_no_protocol_section_before_any_change() -> None:
    status = output_files(_review(), NOON, "1", "set_output_folder")["STATUS.md"]
    assert "Protocol versions" not in status
