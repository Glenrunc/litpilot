from dataclasses import dataclass
from datetime import UTC, datetime

import pytest

from litpilot.domain.export import MissingText
from litpilot.domain.protocol import Concept, Framework, Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceResult
from litpilot.services.full_text import (
    FolderMatch,
    LocalPdf,
    add_full_text,
    add_full_texts,
    forget_failed_retrievals,
    full_text_counts,
    missing_full_texts,
    retrieve_full_texts,
)
from litpilot.services.output_folder import output_files
from litpilot.services.review import (
    FullTextInfo,
    Review,
    SearchStatus,
    SourceSearch,
    TextKind,
)
from litpilot.services.screening import Reviewer, ScreeningError, Stage, record_decisions

PROTOCOL = Protocol(
    title="t",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("hospital*",)),),
)
NOON = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
IN = Verdict.INCLUDE


@dataclass(frozen=True)
class Found:
    url: str
    sha256: str
    pages: int
    text: str
    kind: TextKind = TextKind.ARTICLE
    found_by: str | None = None


class FakeFinder:
    """db:1 has a PDF; any other record raises with a reason. Records every lookup."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def fetch(self, record: Record) -> Found:
        self.asked.append(record.source_id)
        if record.source_id == "1":
            return Found("https://x.test/1.pdf", "ab" * 32, 9, "Full text of study one.")
        raise RuntimeError("no open-access PDF found")


class MemoryStore:
    def __init__(self) -> None:
        self.texts: dict[tuple[str, str], str] = {}

    def save_text(self, review_id: str, key: str, text: str) -> None:
        self.texts[(review_id, key)] = text

    def load_text(self, review_id: str, key: str) -> str | None:
        return self.texts.get((review_id, key))


def _review(included: tuple[str, ...]) -> Review:
    records = tuple(
        Record("db", str(n), f"Distinct study number {n} about hospital records", doi=f"10.1/{n}")
        for n in range(1, 4)
    )
    review = Review(
        id="r1",
        protocol=PROTOCOL,
        searches={"db": SourceSearch(SearchStatus.DONE, SourceResult("db", "q", 3, records))},
    )
    verdicts = [
        (f"db:{n}", Verdict.INCLUDE if f"db:{n}" in included else Verdict.EXCLUDE, "r")
        for n in range(1, 4)
    ]
    for reviewer in (Reviewer.FIRST, Reviewer.SECOND):
        record_decisions(review, Stage.TITLE_ABSTRACT, reviewer, verdicts, lambda: NOON)
    return review


def test_full_texts_are_sought_for_included_records_only_and_stored() -> None:
    review = _review(("db:1", "db:2"))
    finder, store = FakeFinder(), MemoryStore()
    saves: list[Review] = []
    retrieve_full_texts(review, finder, store, lambda: NOON, saves.append)
    assert finder.asked == ["1", "2"]
    assert review.full_texts == {
        "db:1": FullTextInfo(
            retrieved=True,
            retrieved_at=NOON,
            url="https://x.test/1.pdf",
            sha256="ab" * 32,
            pages=9,
            chars=len("Full text of study one."),
        ),
        "db:2": FullTextInfo(retrieved=False, retrieved_at=NOON, reason="no open-access PDF found"),
    }
    assert store.texts == {("r1", "db:1"): "Full text of study one."}
    assert len(saves) == 2  # after each record


def test_how_a_missing_id_was_found_is_kept_with_the_full_text() -> None:
    review = _review(("db:1",))
    how = "OpenAlex title lookup: W1 (same title, year 2015, first author roberts)"

    class Finder:
        def fetch(self, record: Record) -> Found:
            return Found("https://x.test/1.pdf", "ab" * 32, 9, "Text.", found_by=how)

    retrieve_full_texts(review, Finder(), MemoryStore(), lambda: NOON, lambda _: None)
    assert review.full_texts["db:1"].found_by == how


def test_records_already_sought_are_not_sought_again() -> None:
    review = _review(("db:1", "db:2"))
    finder = FakeFinder()
    retrieve_full_texts(review, finder, MemoryStore(), lambda: NOON, lambda _: None)
    retrieve_full_texts(review, finder, MemoryStore(), lambda: NOON, lambda _: None)
    assert finder.asked == ["1", "2"]


def test_counts_for_prisma() -> None:
    review = _review(("db:1", "db:2", "db:3"))
    assert full_text_counts(review) == (3, 0, 0, 3)  # sought, retrieved, not, pending
    retrieve_full_texts(review, FakeFinder(), MemoryStore(), lambda: NOON, lambda _: None)
    assert full_text_counts(review) == (3, 1, 2, 0)


def test_a_record_already_sought_does_not_stop_the_others_and_the_review_is_saved() -> None:
    review = _review(("db:1", "db:2"))
    review.full_texts["db:1"] = FullTextInfo(False, NOON, reason="tried earlier")
    finder = FakeFinder()
    saves: list[Review] = []
    retrieve_full_texts(review, finder, MemoryStore(), lambda: NOON, saves.append)
    assert finder.asked == ["2"]
    assert saves == [review]
    assert saves[0] is review


SUPPLIED = Found("file:two.pdf", "ef" * 32, 12, "Full text of study two, from the library.")


def test_a_pdf_supplied_for_a_record_not_retrieved_replaces_the_failure() -> None:
    review = _review(("db:1", "db:2"))
    store = MemoryStore()
    retrieve_full_texts(review, FakeFinder(), store, lambda: NOON, lambda _: None)
    later = datetime(2026, 12, 8, 9, 0, tzinfo=UTC)
    assert add_full_text(review, "db:2", SUPPLIED, store, lambda: later) == "db:2"
    assert review.full_texts["db:2"] == FullTextInfo(
        retrieved=True,
        retrieved_at=later,
        url="file:two.pdf",
        sha256="ef" * 32,
        pages=12,
        chars=len("Full text of study two, from the library."),
    )
    assert store.texts[("r1", "db:2")] == "Full text of study two, from the library."
    assert full_text_counts(review) == (2, 2, 0, 0)


def test_a_record_not_sought_yet_can_get_a_supplied_pdf_and_is_then_not_sought() -> None:
    review = _review(("db:1", "db:2"))
    add_full_text(review, "db:2", SUPPLIED, MemoryStore(), lambda: NOON)
    finder = FakeFinder()
    retrieve_full_texts(review, finder, MemoryStore(), lambda: NOON, lambda _: None)
    assert finder.asked == ["1"]


def test_a_pdf_is_refused_for_a_record_not_included_on_title_and_abstract() -> None:
    review = _review(("db:1",))
    store = MemoryStore()
    for key in ("db:3", "x:9"):
        message = rf"^'{key}' is not included on title and abstract: only those need a full text$"
        with pytest.raises(ScreeningError, match=message):
            add_full_text(review, key, SUPPLIED, store, lambda: NOON)
    assert (review.full_texts, store.texts) == ({}, {})


def test_a_full_text_already_screened_on_is_not_replaced() -> None:
    review = _review(("db:1", "db:2"))
    store = MemoryStore()
    retrieve_full_texts(review, FakeFinder(), store, lambda: NOON, lambda _: None)
    record_decisions(
        review, Stage.FULL_TEXT, Reviewer.SECOND, [("db:1", Verdict.INCLUDE, "r")], lambda: NOON
    )
    before = review.full_texts["db:1"]
    with pytest.raises(
        ScreeningError,
        match=r"^'db:1' already has full-text screening decisions: its full text cannot be "
        r"replaced$",
    ):
        add_full_text(review, "db:1", SUPPLIED, store, lambda: NOON)
    assert review.full_texts["db:1"] == before
    assert store.texts[("r1", "db:1")] == "Full text of study one."


def test_failed_retrievals_are_forgotten_so_they_are_sought_again() -> None:
    review = _review(("db:1", "db:2", "db:3"))
    review.full_texts = {
        "db:1": FullTextInfo(True, NOON, "https://x.test/1.pdf", "ab" * 32, 9, 22),
        "db:2": FullTextInfo(False, NOON, reason="HTTP 502"),
        "db:3": FullTextInfo(True, NOON, "file:mine.pdf", "cd" * 32, 4, 10),  # added by hand
    }
    assert forget_failed_retrievals(review) == ["db:2"]
    assert sorted(review.full_texts) == ["db:1", "db:3"]
    finder = FakeFinder()
    retrieve_full_texts(review, finder, MemoryStore(), lambda: NOON, lambda _: None)
    assert finder.asked == ["2"]  # only the failed one is sought again
    assert review.full_texts["db:2"].reason == "no open-access PDF found"
    assert review.full_texts["db:3"].url == "file:mine.pdf"


# ------------------------------------------------------- a folder of PDFs


def _pdf(name: str, *dois: str) -> LocalPdf:
    return LocalPdf(name, frozenset(dois), Found(f"file:{name}", "ef" * 32, 2, f"Text of {name}."))


def test_folder_pdfs_are_matched_to_included_records_by_doi_only() -> None:
    review = _review(("db:1", "db:2", "db:3"))
    store = MemoryStore()
    record_decisions(review, Stage.FULL_TEXT, Reviewer.FIRST, [("db:3", IN, "r")], lambda: NOON)
    result = add_full_texts(
        review,
        [
            _pdf("one.pdf", "10.1/1", "10.9999/cited"),  # a DOI of no record is ignored
            _pdf("both.pdf", "10.1/1", "10.1/2"),
            _pdf("none.pdf"),
            _pdf("other.pdf", "10.9999/x"),
            _pdf("screened.pdf", "10.1/3"),
        ],
        store,
        lambda: NOON,
    )
    assert result == FolderMatch(
        matched={"one.pdf": "db:1"},
        unmatched={
            "none.pdf": "no DOI found in the PDF",
            "other.pdf": "no included record has its DOI (10.9999/x)",
        },
        ambiguous={"both.pdf": "its DOIs match several records: db:1, db:2"},
        refused={
            "screened.pdf": "'db:3' already has full-text screening decisions: its full text "
            "cannot be replaced"
        },
    )
    assert store.texts == {("r1", "db:1"): "Text of one.pdf."}
    assert review.full_texts["db:1"].url == "file:one.pdf"


def test_two_files_for_one_record_are_both_ambiguous() -> None:
    review = _review(("db:1", "db:2"))
    store = MemoryStore()
    result = add_full_texts(
        review, [_pdf("a.pdf", "10.1/1"), _pdf("b.pdf", "10.1/1")], store, lambda: NOON
    )
    reason = "several files match db:1: a.pdf, b.pdf"
    assert (result.matched, result.ambiguous) == ({}, {"a.pdf": reason, "b.pdf": reason})
    assert store.texts == {}


def test_excluded_records_are_not_matched() -> None:
    review = _review(("db:1",))
    result = add_full_texts(review, [_pdf("two.pdf", "10.1/2")], MemoryStore(), lambda: NOON)
    assert result.unmatched == {"two.pdf": "no included record has its DOI (10.1/2)"}


def test_folder_reports_every_unknown_doi_and_matches_after_an_ambiguous_record() -> None:
    review = _review(("db:1", "db:2"))
    store = MemoryStore()
    result = add_full_texts(
        review,
        [
            _pdf("a.pdf", "10.1/1"),
            _pdf("b.pdf", "10.1/1"),
            _pdf("c.pdf", "10.1/2"),
            _pdf("d.pdf", "10.9999/y", "10.9999/x"),
        ],
        store,
        lambda: NOON,
    )
    assert result.matched == {"c.pdf": "db:2"}
    assert result.unmatched == {"d.pdf": "no included record has its DOI (10.9999/x, 10.9999/y)"}


class AllFound:
    """Every record has a PDF."""

    def fetch(self, record: Record) -> Found:
        return Found(f"https://x.test/{record.source_id}.pdf", "cd" * 32, 1, "Text.")


class StoreFailingOn(MemoryStore):
    def __init__(self, key: str) -> None:
        super().__init__()
        self.failing = key

    def save_text(self, review_id: str, key: str, text: str) -> None:
        if key == self.failing:
            raise UnicodeEncodeError("utf-8", "x", 0, 1, "surrogates not allowed")
        super().save_text(review_id, key, text)


def test_a_record_whose_text_cannot_be_stored_does_not_stop_the_next_ones() -> None:
    review = _review(("db:1", "db:2", "db:3"))
    store = StoreFailingOn("db:2")
    retrieve_full_texts(review, AllFound(), store, lambda: NOON, lambda _: None)
    assert review.full_texts["db:2"] == FullTextInfo(
        retrieved=False,
        retrieved_at=NOON,
        reason="its text could not be stored: 'utf-8' codec can't encode character "
        "'\\x78' in position 0: surrogates not allowed",
    )
    assert (review.full_texts["db:1"].retrieved, review.full_texts["db:3"].retrieved) == (
        True,
        True,
    )
    assert sorted(key for _, key in store.texts) == ["db:1", "db:3"]


def test_a_review_that_cannot_be_saved_stops_the_run() -> None:
    review = _review(("db:1", "db:2"))
    finder = FakeFinder()

    def failing_save(_: Review) -> None:
        raise OSError("disk full")

    with pytest.raises(OSError, match=r"^disk full$"):
        retrieve_full_texts(review, finder, MemoryStore(), lambda: NOON, failing_save)
    assert finder.asked == ["1"]  # stopped after the first record


def test_a_registry_text_is_kept_as_a_registry_text() -> None:
    review = _review(("db:1",))

    class RegistryFinder:
        def fetch(self, record: Record) -> Found:
            return Found("https://ct.test/NCT1", "ab" * 32, 0, "Registry record", TextKind.REGISTRY)

    retrieve_full_texts(review, RegistryFinder(), MemoryStore(), lambda: NOON, lambda _: None)
    assert review.full_texts["db:1"].kind is TextKind.REGISTRY


# ---------------------------------------------------------------- texts to obtain


def test_missing_full_texts_lists_the_records_sought_in_vain_only() -> None:
    review = _review(("db:1", "db:2", "db:3"))
    assert missing_full_texts(review) == []  # nothing sought yet
    retrieve_full_texts(review, FakeFinder(), MemoryStore(), lambda: NOON, lambda _: None)
    review.full_texts["db:3"] = FullTextInfo(False, NOON)  # failed without a reason
    assert missing_full_texts(review) == [
        MissingText(
            record_id="db:2",
            title="Distinct study number 2 about hospital records",
            first_author=None,
            year=None,
            journal=None,
            doi="10.1/2",
            pmid=None,
            reason="no open-access PDF found",
            has_abstract=False,
        ),
        MissingText(
            record_id="db:3",
            title="Distinct study number 3 about hospital records",
            first_author=None,
            year=None,
            journal=None,
            doi="10.1/3",
            pmid=None,
            reason="",
            has_abstract=False,
        ),
    ]


def test_the_output_folder_lists_the_texts_to_obtain_and_status_points_to_them() -> None:
    review = _review(("db:1", "db:2"))
    before = output_files(review, NOON, "1.0", "x")
    assert before["missing_full_texts.csv"] == (
        "record_id,title,first_author,year,journal,doi,doi_url,pmid,reason,has_abstract,"
        "abstract_verdict\n"
    )
    assert "missing" not in before["STATUS.md"]
    retrieve_full_texts(review, FakeFinder(), MemoryStore(), lambda: NOON, lambda _: None)
    files = output_files(review, NOON, "1.0", "retrieve_full_texts")
    assert files["missing_full_texts.csv"].splitlines()[1] == (
        "db:2,Distinct study number 2 about hospital records,,,,10.1/2,https://doi.org/10.1/2,"
        ",no open-access PDF found,no,"
    )
    assert (
        "Sought 2, retrieved 1, not retrieved 1, not sought yet 0.\n\n"
        "1 full texts are missing: missing_full_texts.csv lists them (DOI link, PMID, why "
        "each failed). Obtain the PDFs (library, the authors) and add them with "
        "add_full_text or add_full_text_folder.\n\n## "
    ) in files["STATUS.md"]
