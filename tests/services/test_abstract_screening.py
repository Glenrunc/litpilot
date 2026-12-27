"""Full-text screening on the abstract of records whose full text was not obtained."""

import csv
import io
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import pytest

from litpilot.domain.export import MissingText
from litpilot.domain.protocol import Concept, Framework, Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceResult
from litpilot.services.extraction import Role, pending_charting
from litpilot.services.full_text import (
    add_full_text,
    forget_failed_retrievals,
    missing_full_texts,
    retrieve_full_texts,
)
from litpilot.services.output_folder import output_files
from litpilot.services.report import build_report
from litpilot.services.review import (
    Basis,
    FullTextInfo,
    Review,
    ScreeningDecision,
    SearchStatus,
    SourceSearch,
    TextKind,
)
from litpilot.services.screening import (
    Reviewer,
    ScreeningError,
    Stage,
    full_text_decided,
    inconsistent_works,
    on_abstract,
    pending,
    record_abstract_decisions,
    record_decisions,
    replace_abstract_decisions,
)
from litpilot.services.screening_pass import PassRunner

PROTOCOL = Protocol(
    title="t",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("neurofeedback",)),),
)
NOON = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
FT = Stage.FULL_TEXT
FIRST, SECOND = Reviewer.FIRST, Reviewer.SECOND
CRITERIA = "Include randomised trials of EEG neurofeedback in adults with ADHD."
ABSTRACTS = {
    "2": "We randomised adults with ADHD to EEG neurofeedback or sham feedback.",
    "3": "A protocol for a trial, with no outcome reported yet.",
    "5": "Adults with ADHD received EEG neurofeedback in an open study.",
}


TITLES = {
    1: "Theta beta neurofeedback for adult attention deficit",
    2: "Neurofeedback versus sham feedback in adults with ADHD: a randomised trial",
    3: "Slow cortical potential training protocol for adult patients",
    4: "Microstate feedback and impulsivity among university students",
    5: "Open label EEG biofeedback in an adult outpatient clinic",
}


def _record(n: int) -> Record:
    return Record(
        "db",
        str(n),
        TITLES[n],
        authors=("Schonenberg, M", "Wiedemann, E") if n == 2 else (),
        year=2017 if n == 2 else None,
        journal="Lancet Psychiatry" if n == 2 else None,
        doi=f"10.1/{n}" if n != 4 else None,
        pmid="28888" if n == 2 else None,
        abstract=ABSTRACTS.get(str(n)),
    )


def _review() -> Review:
    """db:1 has its full text; db:2 and db:3 were sought in vain and have an abstract;
    db:4 was sought in vain and has none; db:5 was not sought yet. All are included on
    title and abstract."""
    records = tuple(_record(n) for n in range(1, 6))
    review = Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"db": SourceSearch(SearchStatus.DONE, SourceResult("db", "q", 5, records))},
    )
    entries = [(f"db:{n}", Verdict.INCLUDE, "Fits: adults") for n in range(1, 6)]
    for reviewer in (FIRST, SECOND):
        record_decisions(review, Stage.TITLE_ABSTRACT, reviewer, entries, lambda: NOON)
    review.full_texts = {
        "db:1": FullTextInfo(True, NOON, "u1", "h1", 8, 60),
        "db:2": FullTextInfo(False, NOON, reason="no open-access PDF found"),
        "db:3": FullTextInfo(False, NOON, reason="HTTP 403"),
        "db:4": FullTextInfo(False, NOON, reason="no DOI or OpenAlex id"),
    }
    return review


class TextMemory:
    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts

    def save_text(self, review_id: str, key: str, text: str) -> None:
        self.texts[key] = text

    def load_text(self, review_id: str, key: str) -> str | None:
        return self.texts.get(key)


@dataclass(frozen=True)
class JudgeAnswer:
    structured: object
    model: str | None
    api_equivalent_usd: float | None


# record -> (decision, reason, quote): quotes from db:1's text and the abstracts
SCRIPT = {
    "db:1": ("include", "Fits: adult RCT", "EEG neurofeedback reduced inattention"),
    "db:2": ("include", "Fits: adult RCT", "adults with ADHD to EEG neurofeedback"),
    "db:3": (
        "exclude",
        "Not enough information in the abstract: no outcome",
        "no outcome reported yet",
    ),
}


class ScriptedJudge:
    """Answers each record as SCRIPT says, or with a made-up quote for invent."""

    def __init__(
        self,
        invent: str | None = None,
        exclude: frozenset[str] = frozenset(),
        more: dict[str, tuple[str, str, str]] | None = None,
    ) -> None:
        self.prompts: dict[str, list[str]] = {}
        self.invent = invent
        self.exclude = exclude
        self.script = {**SCRIPT, **(more or {})}

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> JudgeAnswer:
        [key] = schema["properties"]["decisions"]["items"]["properties"]["record_id"]["enum"]
        self.prompts.setdefault(key, []).append(prompt)
        decision, reason, quote = self.script[key]
        if key in self.exclude:
            decision, reason = "exclude", "Wrong population: children"
        if key == self.invent:
            quote = "children aged 6 to 12 years were randomised"
        row = {"record_id": key, "decision": decision, "reason": reason, "quote": quote}
        return JudgeAnswer({"decisions": [row]}, "model-x", 0.1)


def _texts() -> TextMemory:
    return TextMemory({"db:1": "In this trial EEG neurofeedback reduced inattention in adults."})


def _pass(
    review: Review,
    reviewer: Reviewer,
    judge: ScriptedJudge,
    texts: TextMemory,
    allow_abstract: bool = True,
) -> None:
    runner = PassRunner(
        judge, lambda: NOON, lambda _: None, 20, texts, allow_abstract=allow_abstract
    )
    runner.begin(review, FT, reviewer, CRITERIA)
    runner.run(review, FT, reviewer)


def _both_passes(review: Review, texts: TextMemory) -> None:
    for reviewer in (FIRST, SECOND):
        _pass(review, reviewer, ScriptedJudge(), texts)


# ---------------------------------------------------------------- the passes


def test_by_default_records_without_a_full_text_are_not_judged() -> None:
    review, judge = _review(), ScriptedJudge()
    _pass(review, FIRST, judge, _texts(), allow_abstract=False)
    assert sorted(review.screening["full_text"]["first"]) == ["db:1"]
    assert sorted(judge.prompts) == ["db:1"]
    assert review.screening_runs["full_text"]["first"].on_abstract == 0


def test_records_sought_in_vain_are_judged_on_their_abstract_when_allowed() -> None:
    review, judge = _review(), ScriptedJudge()
    _pass(review, FIRST, judge, _texts())
    decisions = review.screening["full_text"]["first"]
    # db:4 has no abstract and db:5 was not sought yet: neither is judged
    assert sorted(decisions) == ["db:1", "db:2", "db:3"]
    assert {key: d.basis for key, d in decisions.items()} == {
        "db:1": Basis.FULL_TEXT,
        "db:2": Basis.ABSTRACT,
        "db:3": Basis.ABSTRACT,
    }
    assert decisions["db:2"].reason == (
        'Fits: adult RCT | quote: "adults with ADHD to EEG neurofeedback"'
    )
    [on_db2] = judge.prompts["db:2"]
    assert on_db2.startswith("Stage: full text screening, on the abstract only")
    assert f"abstract: {ABSTRACTS['2']}" in on_db2
    assert "Full text (extracted from the PDF)" not in on_db2
    assert "Full text (extracted from the PDF)" in judge.prompts["db:1"][0]
    run = review.screening_runs["full_text"]["first"]
    assert (run.status, run.decided, run.on_abstract) == (SearchStatus.DONE, 3, 2)


def test_a_quote_not_in_the_abstract_is_refused() -> None:
    review, judge = _review(), ScriptedJudge(invent="db:2")
    _pass(review, FIRST, judge, _texts())
    run = review.screening_runs["full_text"]["first"]
    assert (run.status, run.error) == (
        SearchStatus.FAILED,
        'Quote for db:2 not found in its abstract: "children aged 6 to 12 years were '
        'randomised" (after 3 attempts)',
    )
    assert len(judge.prompts["db:2"]) == 3
    assert judge.prompts["db:2"][1].endswith(
        'Your earlier quote was not found word for word in the abstract: "children aged 6 '
        'to 12 years were randomised".\nCopy the passage exactly as it is written in the '
        "abstract above.\n"
    )
    assert "db:2" not in review.screening["full_text"]["first"]


def test_on_abstract_names_the_records_judged_on_their_abstract() -> None:
    review = _review()
    assert on_abstract(review) == frozenset()
    _pass(review, FIRST, ScriptedJudge(), _texts())
    assert on_abstract(review) == {"db:2", "db:3"}


# ------------------------------------------------------------------- PRISMA


def test_prisma_keeps_the_verdicts_on_abstracts_apart_from_full_text_ones() -> None:
    review = _review()
    _both_passes(review, _texts())
    counts = build_report(review, date(2026, 12, 3), "1.0").screening
    assert counts is not None
    assert (counts.sought, counts.not_retrieved) == (5, 3)
    assert (counts.assessed, counts.assessed_on_abstract, counts.included_on_abstract) == (
        1,
        2,
        1,
    )
    assert (counts.included, counts.excluded_reports) == (2, 0)
    assert counts.excluded_full_text == ()  # db:3, excluded on its abstract, is not counted
    passes = {p.reviewer: p.on_abstract for p in counts.passes}
    assert passes == {"first": 2, "second": 2}


# ----------------------------------------------------- a full text added later


def test_a_full_text_added_later_replaces_the_decisions_on_its_abstract() -> None:
    review, texts = _review(), _texts()
    _both_passes(review, texts)
    assert [m.members[0] for m in pending(review, FT, FIRST)] == ["db:4", "db:5"]
    text = "Methods. We randomised adults with ADHD to EEG neurofeedback or sham feedback."
    add_full_text(review, "db:2", _Found(text), texts, lambda: NOON)
    for reviewer in ("first", "second"):
        assert "db:2" not in review.screening["full_text"][reviewer]
        [earlier] = review.screening_history["full_text"][reviewer]["db:2"]
        assert (earlier.verdict, earlier.basis) == (Verdict.INCLUDE, Basis.ABSTRACT)
    assert [m.members[0] for m in pending(review, FT, FIRST)] == ["db:2", "db:4", "db:5"]
    assert on_abstract(review) == {"db:3"}
    counts = build_report(review, date(2026, 12, 3), "1.0").screening
    assert counts is not None
    assert (counts.assessed, counts.assessed_on_abstract, counts.included_on_abstract) == (
        1,
        1,
        0,
    )
    judge = ScriptedJudge()
    _pass(review, FIRST, judge, texts, allow_abstract=False)  # judged again, on its text
    decision = review.screening["full_text"]["first"]["db:2"]
    assert decision.basis == Basis.FULL_TEXT
    assert judge.prompts["db:2"][0].count(text) == 1


def test_a_full_text_found_on_retry_replaces_the_decisions_on_its_abstract() -> None:
    review, texts = _review(), _texts()
    _both_passes(review, texts)

    class Finder:
        workers = 1

        def fetch(self, record: Record) -> "_Found":
            if record.source_id == "2":
                return _Found("We randomised adults with ADHD to EEG neurofeedback.")
            raise RuntimeError("HTTP 502")

    forget_failed_retrievals(review)
    retrieve_full_texts(review, Finder(), texts, lambda: NOON, lambda _: None)
    assert review.full_texts["db:2"].retrieved
    assert "db:2" not in review.screening["full_text"]["first"]
    assert "db:3" in review.screening["full_text"]["first"]  # still no full text: kept
    assert on_abstract(review) == {"db:3"}


@dataclass(frozen=True)
class _Found:
    text: str
    url: str = "file:library.pdf"
    sha256: str = "cd" * 32
    pages: int = 7
    kind: TextKind = TextKind.ARTICLE
    found_by: str | None = None


# -------------------------------------------------------- PDFs to obtain


def test_missing_full_texts_lists_the_records_sought_in_vain() -> None:
    review = _review()
    _both_passes(review, _texts())
    assert missing_full_texts(review) == [
        MissingText(
            record_id="db:2",
            title=TITLES[2],
            first_author="Schonenberg, M",
            year=2017,
            journal="Lancet Psychiatry",
            doi="10.1/2",
            pmid="28888",
            reason="no open-access PDF found",
            has_abstract=True,
            abstract_verdict="include",
        ),
        MissingText(
            record_id="db:3",
            title=TITLES[3],
            first_author=None,
            year=None,
            journal=None,
            doi="10.1/3",
            pmid=None,
            reason="HTTP 403",
            has_abstract=True,
            abstract_verdict="exclude",
        ),
        MissingText(
            record_id="db:4",
            title=TITLES[4],
            first_author=None,
            year=None,
            journal=None,
            doi=None,
            pmid=None,
            reason="no DOI or OpenAlex id",
            has_abstract=False,
            abstract_verdict=None,
        ),
    ]


def test_without_abstract_decisions_no_verdict_is_given() -> None:
    assert [m.abstract_verdict for m in missing_full_texts(_review())] == [None, None, None]


# ----------------------------------------------------------------- charting


def test_charting_never_reads_an_abstract() -> None:
    review = _review()
    _both_passes(review, _texts())
    assert [m.members[0] for m in pending_charting(review, Role.EXTRACTOR)] == ["db:1"]


# ------------------------------------------------------------- output folder


def _rows(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text)))


def test_the_output_folder_lists_the_missing_texts_and_marks_abstract_verdicts() -> None:
    review = _review()
    _both_passes(review, _texts())
    files = output_files(review, NOON, "1.0", "run_screening_pass")
    missing = _rows(files["missing_full_texts.csv"])
    assert [row[0] for row in missing] == ["record_id", "db:2", "db:3", "db:4"]
    assert missing[1][6] == "https://doi.org/10.1/2"  # doi_url
    included = _rows(files["included_full_text.csv"])
    assert [(row[1], row[-1]) for row in included] == [
        ("record_id", "basis"),
        ("db:1", "full_text"),
        ("db:2", "abstract"),
    ]
    status = files["STATUS.md"]
    assert (
        "3 full texts are missing: missing_full_texts.csv lists them (DOI link, PMID, why "
        "each failed). Obtain the PDFs (library, the authors) and add them with "
        "add_full_text or add_full_text_folder.\n"
    ) in status
    assert (
        "2 of them were judged on the abstract only (1 included): these verdicts are not "
        "full-text verdicts, and are replaced once the full text is added.\n\n"
        "## Citation rounds"
    ) in status
    assert "add_full_text or add_full_text_folder.\n\n2 of them" in status


def test_status_counts_only_the_inclusions_made_on_an_abstract() -> None:
    review = _review()
    for reviewer in (FIRST, SECOND):
        _pass(review, reviewer, ScriptedJudge(exclude=frozenset({"db:1"})), _texts())
    status = output_files(review, NOON, "1.0", "x")["STATUS.md"]
    assert "2 of them were judged on the abstract only (1 included)" in status


def test_status_says_nothing_about_missing_texts_when_none_is_missing() -> None:
    review = _review()
    review.full_texts = {}
    status = output_files(review, NOON, "1.0", "x")["STATUS.md"]
    assert "missing" not in status


def test_a_failure_without_a_reason_and_a_verdict_on_full_text_are_listed_as_such() -> None:
    review = _review()
    review.full_texts["db:3"] = FullTextInfo(False, NOON)
    _pass(review, FIRST, ScriptedJudge(), _texts())  # db:2 and db:3 judged on the abstract
    entries = [("db:4", Verdict.EXCLUDE, "Wrong population: read elsewhere")]
    record_decisions(review, FT, FIRST, entries, lambda: NOON)  # by hand, not on an abstract
    record_decisions(review, FT, SECOND, entries, lambda: NOON)
    by_key = {m.record_id: m for m in missing_full_texts(review)}
    assert by_key["db:3"].reason == ""
    assert by_key["db:4"].abstract_verdict is None


def test_decisions_on_abstracts_are_checked_like_any_others() -> None:
    review = _review()
    with pytest.raises(ScreeningError, match=r"^Unknown record 'db:9' for full_text$"):
        record_abstract_decisions(review, FIRST, [("db:9", Verdict.INCLUDE, "Fits")], lambda: NOON)
    with pytest.raises(ScreeningError, match=r"^'db:2' is neither a disagreement"):
        record_abstract_decisions(
            review, Reviewer.RESOLVER, [("db:2", Verdict.INCLUDE, "Fits")], lambda: NOON
        )
    assert review.screening.get("full_text", {}) == {}


def test_every_source_key_of_a_record_is_cleared_of_abstract_decisions() -> None:
    review = _review()
    _pass(review, FIRST, ScriptedJudge(), _texts())
    replace_abstract_decisions(review, ["db:1", "db:2", "db:3"])  # db:1 was on its full text
    assert sorted(review.screening["full_text"]["first"]) == ["db:1"]
    assert sorted(review.screening_history["full_text"]["first"]) == ["db:2", "db:3"]


# ------------------------------------------------------------- human audit


def test_a_human_audit_of_an_abstract_verdict_does_not_block_the_full_text() -> None:
    review, texts = _review(), _texts()
    _both_passes(review, texts)
    review.audit["full_text"] = [["db:1", "db:2"]]
    audit = [("db:1", Verdict.INCLUDE, "Agree: adults"), ("db:2", Verdict.INCLUDE, "Agree: RCT")]
    record_decisions(review, FT, Reviewer.HUMAN, audit, lambda: NOON)
    assert not full_text_decided(review, ["db:2"])
    add_full_text(review, "db:2", _Found("We randomised adults with ADHD."), texts, lambda: NOON)
    assert sorted(review.screening["full_text"]["human"]) == ["db:1"]  # db:1: its own text
    [checked] = review.screening_history["full_text"]["human"]["db:2"]
    assert checked.reason == "Agree: RCT"


# ------------------------------------------------- versions of one work

TRIAL = "Neurofeedback for adults with ADHD: a randomised controlled trial"


def _versions_review() -> Review:
    """db:6 (preprint, no full text) and db:7 (article, with its text) are versions of
    one work; the passes included db:6 on its abstract and excluded db:7 on its text."""
    records = (
        Record(
            "db",
            "6",
            TRIAL,
            authors=("Smith, J",),
            year=2019,
            doi="10.1/6",
            abstract=ABSTRACTS["2"],
        ),
        Record(
            "db",
            "7",
            TRIAL,
            authors=("Smith, J",),
            year=2021,
            doi="10.1/7",
            abstract=ABSTRACTS["2"],
        ),
    )
    review = Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"db": SourceSearch(SearchStatus.DONE, SourceResult("db", "q", 2, records))},
    )
    included = [(key, Verdict.INCLUDE, "Fits") for key in ("db:6", "db:7")]
    for reviewer in (FIRST, SECOND):
        record_decisions(review, Stage.TITLE_ABSTRACT, reviewer, included, lambda: NOON)
    review.full_texts = {
        "db:6": FullTextInfo(False, NOON, reason="HTTP 403"),
        "db:7": FullTextInfo(True, NOON, "u7", "h7", 9, 70),
    }
    for reviewer in (FIRST, SECOND):
        record_abstract_decisions(
            review, reviewer, [("db:6", Verdict.INCLUDE, "Fits")], lambda: NOON
        )
        record_decisions(
            review, FT, reviewer, [("db:7", Verdict.EXCLUDE, "Wrong design: x")], lambda: NOON
        )
    return review


def test_the_resolver_settles_a_work_on_the_version_that_has_a_full_text() -> None:
    review = _versions_review()
    assert inconsistent_works(review, FT) == (("db:6", "db:7"),)
    judge = ScriptedJudge(more={"db:7": ("exclude", "Wrong design: x", "only one arm was studied")})
    _pass(review, Reviewer.RESOLVER, judge, TextMemory({"db:7": "Only one arm was studied."}))
    assert sorted(judge.prompts) == ["db:7"]
    resolver = review.screening["full_text"]["resolver"]
    assert {key: d.basis for key, d in resolver.items()} == {
        "db:6": Basis.FULL_TEXT,
        "db:7": Basis.FULL_TEXT,
    }
    assert on_abstract(review) == frozenset()  # the work's verdict rests on a full text
    assert review.screening_runs["full_text"]["resolver"].on_abstract == 0


def test_a_work_without_any_full_text_is_settled_on_an_abstract_for_every_version() -> None:
    review = _versions_review()
    review.full_texts["db:7"] = FullTextInfo(False, NOON, reason="HTTP 404")
    record_abstract_decisions(
        review, Reviewer.RESOLVER, [("db:7", Verdict.INCLUDE, "Fits")], lambda: NOON
    )
    resolver = review.screening["full_text"]["resolver"]
    assert {key: d.basis for key, d in resolver.items()} == {
        "db:6": Basis.ABSTRACT,
        "db:7": Basis.ABSTRACT,
    }
    assert on_abstract(review) == {"db:6", "db:7"}


def test_a_resolver_decision_made_on_another_version_s_text_is_kept() -> None:
    review = _review()
    on_text = ScreeningDecision(Verdict.EXCLUDE, "Wrong design: x", NOON, 1, Basis.FULL_TEXT)
    on_abstract_ = ScreeningDecision(Verdict.INCLUDE, "Fits", NOON, 1, Basis.ABSTRACT)
    review.screening["full_text"] = {
        "first": {"db:2": on_abstract_, "db:3": on_abstract_},
        "resolver": {"db:2": on_text, "db:3": on_abstract_},
    }
    replace_abstract_decisions(review, ["db:2", "db:3"])
    assert review.screening["full_text"] == {"first": {}, "resolver": {"db:2": on_text}}
    assert sorted(review.screening_history["full_text"]["resolver"]) == ["db:3"]


# ----------------------------------------- a text that changes during a model call


class ChangingJudge(ScriptedJudge):
    """Runs change, once, while it judges record key: as if the user added a text or
    retried the retrievals during the model call. That call reports another model and
    no cost."""

    def __init__(self, key: str, change: Callable[[], object]) -> None:
        super().__init__()
        self.key, self.change = key, change

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> JudgeAnswer:
        answer = super().judge(system_prompt, prompt, schema)
        if self.key in self.prompts and len(self.prompts[self.key]) == 1:
            self.change()
            return JudgeAnswer(answer.structured, "model-of-the-changed-call", None)
        return answer


def test_a_full_text_added_while_its_abstract_is_judged_is_judged_again_on_the_text() -> None:
    # The decision made on the abstract used to be recorded as a full-text decision.
    review, texts = _review(), _texts()
    added = _Found("Here we randomised adults with ADHD to EEG neurofeedback.")
    judge = ChangingJudge("db:2", lambda: add_full_text(review, "db:2", added, texts, lambda: NOON))
    _pass(review, FIRST, judge, texts)
    decisions = review.screening["full_text"]["first"]
    assert {key: d.basis for key, d in decisions.items()} == {
        "db:1": Basis.FULL_TEXT,
        "db:2": Basis.FULL_TEXT,
        "db:3": Basis.ABSTRACT,
    }
    first, second = judge.prompts["db:2"]
    assert first.startswith("Stage: full text screening, on the abstract only")
    assert added.text in second
    assert "db:2" not in review.screening_history.get("full_text", {}).get("first", {})
    run = review.screening_runs["full_text"]["first"]
    # the dropped call is counted too: it was made, and reported no cost
    assert (run.decided, run.on_abstract, run.api_equivalent_usd) == (3, 1, pytest.approx(0.3))


def test_a_record_whose_failed_retrieval_is_forgotten_while_judged_gets_no_decision() -> None:
    # Retrying the retrievals during the call left the record without any full-text
    # outcome: its decision on the abstract used to be recorded as a full-text one.
    review = _review()
    judge = ChangingJudge("db:2", lambda: forget_failed_retrievals(review))
    _pass(review, FIRST, judge, _texts())
    assert sorted(review.screening["full_text"]["first"]) == ["db:1"]
    run = review.screening_runs["full_text"]["first"]
    assert (run.status, run.decided, run.on_abstract) == (SearchStatus.DONE, 1, 0)
    # the last call, dropped, still names the model and adds no cost
    assert (run.model, run.api_equivalent_usd) == ("model-of-the-changed-call", 0.1)


def test_a_full_text_replaced_while_it_is_judged_is_judged_again_on_the_new_one() -> None:
    # The decision quoting the old text used to be recorded against the new one.
    review, texts = _review(), _texts()
    new = _Found("In the new version EEG neurofeedback reduced inattention, again.")
    judge = ChangingJudge("db:1", lambda: add_full_text(review, "db:1", new, texts, lambda: NOON))
    _pass(review, FIRST, judge, texts, allow_abstract=False)
    old, again = judge.prompts["db:1"]
    assert "In this trial EEG neurofeedback reduced inattention" in old
    assert new.text in again
    assert review.screening["full_text"]["first"]["db:1"].basis == Basis.FULL_TEXT
    assert review.screening_runs["full_text"]["first"].decided == 1
