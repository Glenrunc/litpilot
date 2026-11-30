import pytest

from sysrev_search.domain.record import Record
from sysrev_search.domain.validation import KnownStudiesCheck, check_known_studies

TITLE_A = "Inhaled fluticasone in adults with bronchiectasis: a randomised trial"
TITLE_B = "Budesonide for non-cystic fibrosis bronchiectasis, a placebo controlled study"
TITLE_C = "A completely unrelated study about something else entirely"

KNOWN_BY_PMID = Record("pubmed", "1", TITLE_A, pmid="1")
KNOWN_BY_DOI = Record("pubmed", "2", TITLE_B, pmid="2", doi="10.1/b")
KNOWN_MISSING = Record("pubmed", "3", TITLE_C, pmid="3")


def test_known_studies_found_by_pmid_doi_or_title() -> None:
    retrieved = [
        Record("europepmc", "MED:1", "Different title formatting", pmid="1"),
        Record("openalex", "W2", "Another rendering", doi="10.1/b"),  # producers normalise DOIs
        Record("other", "x", "Unrelated record with a sufficiently long title"),
    ]
    check = check_known_studies([KNOWN_BY_PMID, KNOWN_BY_DOI, KNOWN_MISSING], retrieved)
    assert check == KnownStudiesCheck(found=(KNOWN_BY_PMID, KNOWN_BY_DOI), missing=(KNOWN_MISSING,))
    assert check.recall == pytest.approx(2 / 3)


def test_known_study_found_by_title_only() -> None:
    retrieved = [Record("openalex", "W1", TITLE_A.upper() + ".")]
    known = Record("pubmed", "9", TITLE_A, pmid="9")
    assert check_known_studies([known], retrieved).found == (known,)


def test_known_studies_do_not_find_each_other() -> None:
    # Two known records for the same study must not count as retrieved on their own.
    twin = Record("pubmed", "4", TITLE_A, pmid="1")
    check = check_known_studies([KNOWN_BY_PMID, twin], [])
    assert (check.found, check.missing, check.recall) == ((), (KNOWN_BY_PMID, twin), 0.0)


def test_retrieved_record_matching_two_known_twins_finds_both() -> None:
    twin = Record("embase", "e", TITLE_A, pmid="1")
    check = check_known_studies([KNOWN_BY_PMID, twin], [Record("x", "1", "t", pmid="1")])
    assert check.found == (KNOWN_BY_PMID, twin)


def test_known_record_keeps_its_original_source_in_the_result() -> None:
    check = check_known_studies([KNOWN_BY_PMID], [Record("x", "y", "z", pmid="1")])
    assert check.found[0].key == "pubmed:1"


@pytest.mark.parametrize(
    ("known", "expected"),
    [([], None), ([KNOWN_MISSING], 0.0)],
)
def test_recall_edge_cases(known: list[Record], expected: float | None) -> None:
    assert check_known_studies(known, []).recall == expected


def test_full_recall() -> None:
    check = check_known_studies([KNOWN_BY_DOI], [Record("x", "1", "t", doi="10.1/b")])
    assert (check.recall, check.missing) == (1.0, ())
