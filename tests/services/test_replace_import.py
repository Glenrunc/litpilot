"""Replacing an earlier import with a new export of the same database."""

import re
from datetime import UTC, datetime

import pytest

from litpilot.domain.importers import ImportFormatError
from litpilot.domain.protocol import Concept, Framework, Protocol
from litpilot.services.review import (
    ExportFile,
    ImportedFile,
    ImportReplaceError,
    Review,
    StaleSources,
    import_export,
    replace_import,
    stale_sources,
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
NOON = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
LATER = datetime(2026, 12, 27, 9, 0, tzinfo=UTC)
RIS = "TY  - JOUR\nTI  - Hospital data protection in practice today\nER  - \n"

ONE = "TY  - JOUR\nTI  - Hospital data protection in practice today\nDO  - 10.5/a\nER  - \n"
TWO = (
    "TY  - JOUR\nTI  - Hospital data protection in practice today\nDO  - 10.5/a\nER  - \n"
    "TY  - JOUR\nTI  - Another hospital privacy study for tests\nER  - \n"
)


def _imported(text: str = ONE) -> Review:
    review = Review(id="r1", protocol=V1)
    import_export(review, "scopus.ris", "scopus", text, lambda: NOON)
    import_export(review, "wos.ris", "wos", RIS, lambda: NOON)
    update_protocol(review, V2, "fix", lambda: NOON)
    return review


def test_a_new_export_replaces_a_stale_import_and_its_records() -> None:
    review = _imported()
    new = replace_import(
        review, "scopus.ris", ExportFile("scopus.ris", "scopus", TWO), lambda: LATER
    )
    assert review.imports == [
        ImportedFile("wos.ris", "wos", "ris", 1, NOON),
        ImportedFile("scopus.ris", "scopus", "ris", 2, LATER, protocol_version=2),
    ]
    assert new == review.imports[1]
    # A numbered record never takes the number of a replaced one: it could be another work
    assert [r.key for r in review.imported_records] == [
        "wos:#1",
        "scopus:doi:10.5/a",
        "scopus:#2",
    ]
    assert stale_sources(review) == StaleSources((), ("wos.ris",))


def test_a_replaced_record_with_the_same_exported_id_keeps_its_key() -> None:
    with_id = "TY  - JOUR\nID  - S1\nTI  - Hospital data protection in practice today\nER  - \n"
    review = _imported(with_id)
    replace_import(
        review, "scopus.ris", ExportFile("scopus-v2.ris", "scopus", with_id), lambda: LATER
    )
    assert [r.key for r in review.imported_records] == ["wos:#1", "scopus:S1"]


@pytest.mark.parametrize(
    ("replaces", "database", "message"),
    [
        ("pubmed.ris", "scopus", "No imported file is named 'pubmed.ris'"),
        ("wos.ris", "scopus", "wos.ris is an export of wos, not scopus: it cannot be replaced"),
    ],
)
def test_only_an_import_of_the_same_database_can_be_replaced(
    replaces: str, database: str, message: str
) -> None:
    review = _imported()
    before = (list(review.imports), list(review.imported_records))
    with pytest.raises(ImportReplaceError, match=f"^{re.escape(message)}$"):
        replace_import(review, replaces, ExportFile("new.ris", database, TWO), lambda: LATER)
    assert (review.imports, review.imported_records) == before


def test_a_name_imported_twice_cannot_be_replaced_without_ambiguity() -> None:
    review = _imported()
    import_export(review, "scopus.ris", "scopus", TWO.replace("10.5/a", "10.5/c"), lambda: LATER)
    message = "Several imported files are named 'scopus.ris': cannot tell which to replace"
    with pytest.raises(ImportReplaceError, match=f"^{re.escape(message)}$"):
        replace_import(review, "scopus.ris", ExportFile("x.ris", "scopus", TWO), lambda: LATER)


def test_an_unreadable_replacement_leaves_the_review_unchanged() -> None:
    review = _imported()
    before = (list(review.imports), list(review.imported_records))
    with pytest.raises(ImportFormatError):
        replace_import(
            review, "scopus.ris", ExportFile("x.ris", "scopus", "not an export"), lambda: LATER
        )
    assert (review.imports, review.imported_records) == before


def test_an_import_after_others_is_replaced_with_its_own_records() -> None:
    review = _imported()
    wos = "TY  - JOUR\nTI  - A new Web of Science record for hospital data\nER  - \n"
    replace_import(review, "wos.ris", ExportFile("wos-v2.ris", "wos", wos), lambda: LATER)
    assert [f.filename for f in review.imports] == ["scopus.ris", "wos-v2.ris"]
    assert [(r.source, r.title) for r in review.imported_records] == [
        ("scopus", "Hospital data protection in practice today"),
        ("wos", "A new Web of Science record for hospital data"),
    ]
