"""Full texts of the records included on title and abstract, for full-text screening.

Each included record is sought once; the outcome (retrieved, or why not) is kept on the
review with the PDF's link and SHA-256, and the extracted text is stored apart, so the
review file stays small. Records sought but not retrieved are reported in the PRISMA flow
diagram ("reports not retrieved") instead of being screened on their abstract.
"""

from collections.abc import Callable
from typing import NamedTuple
from typing import Protocol as Port

from sysrev_search.domain.record import Record
from sysrev_search.services.review import Clock, FullTextInfo, Review
from sysrev_search.services.screening import Stage, included


class FoundText(Port):
    @property
    def url(self) -> str: ...
    @property
    def sha256(self) -> str: ...
    @property
    def pages(self) -> int: ...
    @property
    def text(self) -> str: ...


class FullTextFinder(Port):
    """Finds and reads a record's open-access full text; raises, with the reason, when it
    cannot (port; see adapters.full_text)."""

    def fetch(self, record: Record) -> FoundText: ...


class TextStore(Port):
    """Where extracted full texts are kept, apart from the review (port)."""

    def save_text(self, review_id: str, key: str, text: str) -> None: ...
    def load_text(self, review_id: str, key: str) -> str | None: ...


class FullTextCounts(NamedTuple):
    sought: int  # records included on title and abstract
    retrieved: int
    not_retrieved: int
    pending: int  # not sought yet


def retrieve_full_texts(
    review: Review,
    finder: FullTextFinder,
    store: TextStore,
    now: Clock,
    save: Callable[[Review], None],
) -> None:
    """Seek the full text of every included record not sought yet, saving after each."""
    for merged in included(review, Stage.TITLE_ABSTRACT):
        key = merged.members[0]
        if key in review.full_texts:
            continue
        try:
            found = finder.fetch(merged.record)
        except Exception as exc:  # any failure is an outcome to report, never a crash
            review.full_texts[key] = FullTextInfo(False, now(), reason=str(exc))
        else:
            store.save_text(review.id, key, found.text)
            review.full_texts[key] = FullTextInfo(
                True, now(), found.url, found.sha256, found.pages, len(found.text)
            )
        save(review)


def full_text_counts(review: Review) -> FullTextCounts:
    keys = [m.members[0] for m in included(review, Stage.TITLE_ABSTRACT)]
    outcomes = [review.full_texts.get(key) for key in keys]
    retrieved = sum(1 for o in outcomes if o is not None and o.retrieved)
    not_retrieved = sum(1 for o in outcomes if o is not None and not o.retrieved)
    return FullTextCounts(
        len(keys), retrieved, not_retrieved, len(keys) - retrieved - not_retrieved
    )
