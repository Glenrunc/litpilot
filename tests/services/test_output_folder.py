import csv
import io
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from litpilot.domain.chasing import ChaseResult, Seeds
from litpilot.domain.extraction import FormField
from litpilot.domain.protocol import Concept, Framework, Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceResult
from litpilot.services.output_folder import FILE_NAMES, output_files, refresh_output
from litpilot.services.review import (
    CitationSearch,
    OutputFolder,
    Review,
    SearchStatus,
    SourceSearch,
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
            "prisma.md",
            "prisma_flow.svg",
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
        self.fail = fail

    def write(self, folder: Path, files: Mapping[str, str]) -> None:
        if self.fail:
            raise OSError(self.fail)
        self.calls.append((folder, sorted(files)))
        self.files = dict(files)


def test_a_refresh_writes_into_the_folder_and_records_when() -> None:
    review = _review()
    review.output_folder = OutputFolder("/data/out")
    writer = Recorder()
    refresh_output(review, writer, lambda: NOON, "1.2.3", "import_export")
    assert writer.calls == [(Path("/data/out"), sorted(FILE_NAMES))]
    assert review.output_folder == OutputFolder("/data/out", NOON, "import_export", None)


def test_a_failed_refresh_is_recorded_and_keeps_the_last_success() -> None:
    review = _review()
    earlier = datetime(2026, 12, 9, tzinfo=UTC)
    review.output_folder = OutputFolder("/data/out", earlier, "import_export")
    refresh_output(review, Recorder(fail="disk full"), lambda: NOON, "1", "record_screening")
    assert review.output_folder == OutputFolder(
        "/data/out", earlier, "record_screening", "disk full"
    )


def test_without_an_output_folder_nothing_is_written() -> None:
    writer = Recorder()
    review = _review()
    refresh_output(review, writer, lambda: NOON, "1", "record_screening")
    assert (writer.calls, review.output_folder) == ([], None)


def test_the_refresh_names_the_litpilot_version_in_status_and_prisma() -> None:
    review = _review()
    review.output_folder = OutputFolder("/data/out")
    writer = Recorder()
    refresh_output(review, writer, lambda: NOON, "9.8.7", "import_export")
    assert "- litpilot 9.8.7\n" in writer.files["STATUS.md"]
    assert "9.8.7" in writer.files["prisma.md"]


def test_an_undefined_kappa_is_said_so() -> None:
    status = output_files(_review(), NOON, "1", "set_output_folder")["STATUS.md"]
    assert "| Cohen's kappa (first vs second pass) | not defined | not defined |" in status
