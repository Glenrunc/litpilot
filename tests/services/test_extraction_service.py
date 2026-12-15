import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pytest

from litpilot.domain.extraction import (
    EXTRACTOR_PROMPT,
    VERIFIER_PROMPT,
    Charted,
    ExtractionError,
    FieldCheck,
    FieldValue,
    FormField,
    form_sha256,
)
from litpilot.domain.protocol import Concept, Framework, Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceResult
from litpilot.services.extraction import (
    DEFAULT_EXTRACTION_MODELS,
    ExtractionRunner,
    ExtractionStatus,
    Role,
    charting_rows,
    extraction_status,
    pending_charting,
    set_form,
)
from litpilot.services.review import (
    FullTextInfo,
    Review,
    ScreeningRun,
    SearchStatus,
    SourceSearch,
)
from litpilot.services.screening import Reviewer, Stage, record_decisions

NOON = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
TECHNIQUE = FormField("technique", "Protection technique", ("masking", "redaction"))
METRIC = FormField("metric", "Evaluation metric")
FORM = (TECHNIQUE, METRIC)
TEXTS = {
    "db:1": "The tool masks customer names before prompting. We report recall on 500 files.",
    "db:2": "Secrets are redacted with regular expressions before upload.",
    "db:4": "An excluded study that nobody should chart.",
}
MASKS = "masks customer names before prompting"
TITLES = {
    1: "Masking customer names in prompts",
    2: "Redacting secrets before upload to assistants",
    3: "Local models for private source code",
    4: "Compiler optimisation for embedded targets",
}
REDACTS = "Secrets are redacted with regular expressions"


def _review() -> Review:
    records = tuple(
        Record(
            "db",
            str(n),
            TITLES[n],
            year=2020 + n,
            doi=f"10.1/{n}" if n > 1 else None,
        )
        for n in range(1, 5)
    )
    review = Review(
        id="r1",
        protocol=Protocol(
            title="t",
            framework=Framework.PCC,
            concepts=(Concept(element="Context", label="c", free_text=("data",)),),
        ),
        searches={"db": SourceSearch(SearchStatus.DONE, SourceResult("db", "q", 4, records))},
    )
    keys = ["db:1", "db:2", "db:3", "db:4"]
    both = (Reviewer.FIRST, Reviewer.SECOND)
    for reviewer in both:
        entries = [(k, Verdict.INCLUDE, "Fits: x") for k in keys]
        record_decisions(review, Stage.TITLE_ABSTRACT, reviewer, entries, lambda: NOON)
    final = [(k, Verdict.EXCLUDE if k == "db:4" else Verdict.INCLUDE, "Fits: x") for k in keys]
    for reviewer in both:
        record_decisions(review, Stage.FULL_TEXT, reviewer, final, lambda: NOON)
    review.full_texts = {
        "db:1": FullTextInfo(True, NOON, "u1", "h1", 2, 80),
        "db:2": FullTextInfo(True, NOON, "u2", "h2", 2, 60),
        "db:3": FullTextInfo(False, NOON, reason="no open-access PDF found"),
        "db:4": FullTextInfo(True, NOON, "u4", "h4", 2, 40),
    }
    return review


class TextMemory:
    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts

    def save_text(self, review_id: str, key: str, text: str) -> None:
        self.texts[key] = text

    def load_text(self, review_id: str, key: str) -> str | None:
        return self.texts.get(key) if review_id == "r1" else None


@dataclass(frozen=True)
class Answer:
    structured: object
    model: str | None
    api_equivalent_usd: float | None


class ChartingJudge:
    """Charts db:1 as masking and db:2 wrongly as masking; the verifier corrects db:2."""

    def __init__(self, invent_on: int | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.invent_on = invent_on

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> Answer:
        self.calls.append((system_prompt, prompt))
        second = "Secrets are redacted" in prompt
        if system_prompt == EXTRACTOR_PROMPT:
            quote = REDACTS if second else MASKS
            if self.invent_on == len(self.calls):
                quote = "a sentence the article never says"
            reply: dict[str, Any] = {
                "technique": {"values": ["masking"], "quote": quote},
                "metric": {"values": [], "quote": ""},
            }
        else:
            ok: dict[str, object] = {"correct": True, "values": [], "quote": "", "note": ""}
            fixed = {
                "correct": False,
                "values": ["redaction"],
                "quote": REDACTS,
                "note": "Redaction, not masking",
            }
            reply = {"technique": fixed if second else ok, "metric": ok}
        return Answer(reply, "model-y", 0.25)


def _runner(judge: ChartingJudge, saves: list[int] | None = None) -> ExtractionRunner:
    def save(review: Review) -> None:
        if saves is not None:
            saves.append(len(review.extractions))

    return ExtractionRunner(judge, lambda: NOON, save, TextMemory(dict(TEXTS)), model="sonnet")


def _chart(review: Review, judge: ChartingJudge, role: Role, limit: int | None = None) -> None:
    set_form(review, FORM)
    runner = _runner(judge)
    runner.begin(review, role)
    runner.run(review, role, limit)


def test_default_models() -> None:
    assert DEFAULT_EXTRACTION_MODELS == {Role.EXTRACTOR: "sonnet", Role.VERIFIER: "opus"}


def test_extractor_charts_each_included_study_with_a_text_and_saves_after_each() -> None:
    review, judge = _review(), ChartingJudge()
    saves: list[int] = []
    set_form(review, FORM)
    runner = _runner(judge, saves)
    runner.begin(review, Role.EXTRACTOR)
    runner.run(review, Role.EXTRACTOR)
    # db:3 has no full text and db:4 was excluded on full text: neither is charted.
    assert review.extractions == {
        "db:1": {"technique": FieldValue(("masking",), MASKS), "metric": FieldValue((), "")},
        "db:2": {"technique": FieldValue(("masking",), REDACTS), "metric": FieldValue((), "")},
    }
    assert saves == [0, 1, 2, 2]  # begin, after each study, end
    assert [system for system, _ in judge.calls] == [EXTRACTOR_PROMPT, EXTRACTOR_PROMPT]
    assert TEXTS["db:1"] in judge.calls[0][1]
    assert (
        "record_id: db:1\ntitle: Masking customer names in prompts\nyear: 2021\n"
        in judge.calls[0][1]
    )
    assert review.extraction_form == FORM
    run = review.extraction_runs["extractor"]
    assert run == ScreeningRun(
        method="claude -p (isolated print session: no tools, no settings, empty folder)",
        prompt_version="extraction-v1",
        criteria_sha256=form_sha256(FORM),
        started_at=NOON,
        model="model-y",
        finished_at=NOON,
        status=SearchStatus.DONE,
        batches=2,
        decided=2,
        api_equivalent_usd=0.5,
    )


def test_verifier_checks_the_charting_and_the_rows_carry_its_corrections() -> None:
    review, judge = _review(), ChartingJudge()
    _chart(review, judge, Role.EXTRACTOR)
    _chart(review, judge, Role.VERIFIER)
    assert [system for system, _ in judge.calls[2:]] == [VERIFIER_PROMPT, VERIFIER_PROMPT]
    assert f'- technique: masking (quote: "{MASKS}")' in judge.calls[2][1]
    assert review.verifications["db:2"]["technique"] == FieldCheck(
        False, FieldValue(("redaction",), REDACTS), "Redaction, not masking"
    )
    assert review.extraction_runs["verifier"].decided == 2
    study, charted = charting_rows(review)[1]
    assert study == {
        "key": "db:2",
        "title": "Redacting secrets before upload to assistants",
        "year": "2022",
        "doi": "10.1/2",
    }
    assert charted == {
        "technique": Charted(
            FieldValue(("redaction",), REDACTS), "corrected", "Redaction, not masking"
        ),
        "metric": Charted(FieldValue((), ""), "verified", ""),
    }
    assert extraction_status(review) == ExtractionStatus(
        studies=3, without_text=["db:3"], extracted=2, verified=2, corrected_fields=1
    )


def test_limit_counts_the_studies_charted_in_all_for_a_pilot() -> None:
    review, judge = _review(), ChartingJudge()
    _chart(review, judge, Role.EXTRACTOR, limit=1)
    assert list(review.extractions) == ["db:1"]
    _chart(review, judge, Role.EXTRACTOR, limit=1)
    assert list(review.extractions) == ["db:1"]
    _chart(review, judge, Role.EXTRACTOR, limit=2)
    assert list(review.extractions) == ["db:1", "db:2"]
    assert len(judge.calls) == 2


def test_verifier_checks_only_charted_studies_not_checked_yet() -> None:
    review, judge = _review(), ChartingJudge()
    _chart(review, judge, Role.EXTRACTOR, limit=1)
    assert [m.members[0] for m in pending_charting(review, Role.VERIFIER)] == ["db:1"]
    _chart(review, judge, Role.VERIFIER)
    assert pending_charting(review, Role.VERIFIER) == []
    assert [m.members[0] for m in pending_charting(review, Role.EXTRACTOR)] == ["db:2"]
    rows = charting_rows(review)
    assert [s["key"] for s, _ in rows] == ["db:1"]


def test_rows_skip_a_study_not_charted_and_show_a_missing_doi_as_empty() -> None:
    review = _review()
    _chart(review, ChartingJudge(), Role.EXTRACTOR)
    assert charting_rows(review)[0][0]["doi"] == ""  # db:1 has no DOI
    del review.extractions["db:1"]  # an earlier study not charted does not hide later ones
    assert [study["key"] for study, _ in charting_rows(review)] == ["db:2"]


class FreeJudge(ChartingJudge):
    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> Answer:
        answer = super().judge(system_prompt, prompt, schema)
        return Answer(answer.structured, None, None)


def test_replies_without_model_or_cost_keep_the_requested_model_and_add_nothing() -> None:
    review = _review()
    _chart(review, FreeJudge(), Role.EXTRACTOR)
    run = review.extraction_runs["extractor"]
    assert (run.model, run.api_equivalent_usd, run.decided) == ("sonnet", 0.0, 2)


def test_unverified_charting_is_shown_as_such() -> None:
    review = _review()
    _chart(review, ChartingJudge(), Role.EXTRACTOR, limit=1)
    _, charted = charting_rows(review)[0]
    assert charted["technique"] == Charted(FieldValue(("masking",), MASKS), "unverified", "")
    assert extraction_status(review).verified == 0


def test_invented_quote_stops_the_run_and_a_rerun_resumes() -> None:
    review = _review()
    _chart(review, ChartingJudge(invent_on=2), Role.EXTRACTOR)
    run = review.extraction_runs["extractor"]
    assert (run.status, run.error) == (
        SearchStatus.FAILED,
        "Quote for technique not found in the full text",
    )
    assert (run.decided, list(review.extractions)) == (1, ["db:1"])
    _chart(review, ChartingJudge(), Role.EXTRACTOR)
    assert list(review.extractions) == ["db:1", "db:2"]
    assert review.extraction_runs["extractor"].status == SearchStatus.DONE


def test_missing_stored_text_stops_the_run_with_its_study() -> None:
    review = _review()
    set_form(review, FORM)
    runner = ExtractionRunner(ChartingJudge(), lambda: NOON, lambda _: None, TextMemory({}))
    runner.begin(review, Role.EXTRACTOR)
    runner.run(review, Role.EXTRACTOR)
    assert review.extraction_runs["extractor"].error == "The stored full text of db:1 is missing"


def test_a_changed_form_is_refused_once_studies_are_charted_unless_replaced() -> None:
    review, judge = _review(), ChartingJudge()
    _chart(review, judge, Role.EXTRACTOR, limit=1)
    _chart(review, judge, Role.VERIFIER)
    changed = (TECHNIQUE, FormField("metric", "Metric and its value"))
    with pytest.raises(ExtractionError) as exc_info:
        set_form(review, changed)
    assert str(exc_info.value) == (
        "This form differs from the one used to chart 1 studies: pass replace=true "
        "to discard their charting and start again with the new form"
    )
    assert review.extraction_form == FORM
    assert set_form(review, FORM) == 0  # the same form is accepted and keeps the charting
    assert list(review.extractions) == ["db:1"]
    assert set_form(review, changed, replace=True) == 1
    assert review.extraction_form == changed
    assert (review.extractions, review.verifications, review.extraction_runs) == ({}, {}, {})
    _runner(judge).begin(review, Role.EXTRACTOR)
    assert review.extraction_runs["extractor"].criteria_sha256 == form_sha256(changed)


def test_a_new_form_is_taken_without_replacing_when_nothing_is_charted() -> None:
    review = _review()
    set_form(review, FORM)
    _runner(ChartingJudge()).begin(review, Role.EXTRACTOR)
    assert set_form(review, (METRIC,)) == 0
    assert review.extraction_form == (METRIC,)


def test_a_form_is_needed_and_is_checked() -> None:
    runner = _runner(ChartingJudge())
    with pytest.raises(ExtractionError) as exc_info:
        runner.begin(_review(), Role.VERIFIER)
    assert str(exc_info.value) == (
        "Set the charting form first (set_extraction_form), before reading any study"
    )
    with pytest.raises(ExtractionError, match=r"^Give at least one field in the charting form$"):
        set_form(_review(), ())


def test_hash_of_the_run_identifies_the_form() -> None:
    review = _review()
    set_form(review, FORM)
    _runner(ChartingJudge()).begin(review, Role.EXTRACTOR)
    expected = hashlib.sha256(
        b'[["technique", "Protection technique", ["masking", "redaction"], false], '
        b'["metric", "Evaluation metric", [], false]]'
    ).hexdigest()
    assert review.extraction_runs["extractor"].criteria_sha256 == expected
