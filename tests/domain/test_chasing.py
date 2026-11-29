from sysrev_search.domain.chasing import (
    BACKWARD,
    FORWARD,
    ChaseResult,
    Seeds,
    new_candidates,
    parse_seeds,
    seeds_from_records,
)
from sysrev_search.domain.record import Record

LONG = "A study title that is comfortably longer than thirty characters"


def test_parse_seeds_recognises_dois_and_pmids() -> None:
    text = """
        10.1056/NEJMoa2001017,
        https://doi.org/10.1/ABC
        doi:10.1/abc;
        31978945
        PMID:123  pmid456
        not-an-id 10.1056
    """
    assert parse_seeds(text) == Seeds(
        dois=("10.1056/nejmoa2001017", "10.1/abc"),
        pmids=("31978945", "123", "456"),
        unrecognised=("not-an-id", "10.1056"),
    )


def test_parse_seeds_of_blank_text() -> None:
    assert parse_seeds("  \n ") == Seeds()


def test_parse_seeds_ignores_lone_separators() -> None:
    assert parse_seeds(", ;") == Seeds()


def test_seeds_from_records_prefers_doi_then_pmid_then_title() -> None:
    records = [
        Record("x", "1", "With DOI", doi="10.1/a", pmid="1"),
        Record("x", "2", "With PMID", pmid="2"),
        Record("x", "3", "Only a title"),
        Record("x", "4", ""),
        Record("x", "5", "Same DOI again", doi="10.1/a"),
    ]
    assert seeds_from_records(records) == Seeds(
        dois=("10.1/a",), pmids=("2",), unrecognised=("Only a title", "x:4")
    )


def test_adding_seeds_removes_repeats_and_counts_identifiers() -> None:
    total = Seeds(("10.1/a",), ("1",), ("t",)) + Seeds(("10.1/a", "10.1/b"), ("2",), ("t",))
    assert total == Seeds(("10.1/a", "10.1/b"), ("1", "2"), ("t",))
    assert total.count == 4


def test_new_candidates_keep_only_records_not_already_found() -> None:
    chase = ChaseResult(
        seeds=(Record("seed", "W1", LONG + " seed one", doi="10.1/s1"),),
        unresolved=(),
        backward=(
            Record(BACKWARD, "W2", LONG + " in the database results", doi="10.1/db"),
            Record(BACKWARD, "W3", LONG + " also a seed", doi="10.1/s1"),
            Record(BACKWARD, "W4", LONG + " cited and citing", doi="10.1/both"),
            Record(BACKWARD, "W5", LONG + " only cited", doi="10.1/new"),
        ),
        forward=(Record(FORWARD, "W4", LONG + " cited and citing", doi="10.1/both"),),
    )
    existing = [Record("pubmed", "9", LONG + " in the database results", doi="10.1/db")]
    candidates = new_candidates(chase, existing)
    assert [(m.members, m.sources) for m in candidates.records] == [
        (("backward:W4", "forward:W4"), ("backward", "forward")),
        (("backward:W5",), ("backward",)),
    ]
    assert (candidates.identified, candidates.removed) == ({BACKWARD: 4, FORWARD: 1}, 3)


def test_new_candidates_of_empty_chase() -> None:
    candidates = new_candidates(ChaseResult((), (), (), ()), [Record("pubmed", "1", LONG)])
    assert (candidates.records, candidates.identified, candidates.removed) == (
        (),
        {BACKWARD: 0, FORWARD: 0},
        0,
    )


def test_parse_seeds_keeps_doi_ending_in_x() -> None:
    assert parse_seeds("10.1/ABX, 10.2/X;").dois == ("10.1/abx", "10.2/x")
