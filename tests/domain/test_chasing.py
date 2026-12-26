from litpilot.domain.chasing import (
    BACKWARD,
    FORWARD,
    ChaseCandidates,
    ChaseResult,
    ReachedWork,
    Seeds,
    new_candidates,
    parse_seeds,
    round_candidates,
    round_reach,
    seeds_from_records,
)
from litpilot.domain.record import Record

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


# ------------------------------------------------------------- iterative rounds


def _found(*records: Record) -> ChaseResult:
    backward = tuple(r for r in records if r.source == BACKWARD)
    forward = tuple(r for r in records if r.source == FORWARD)
    return ChaseResult(seeds=(), unresolved=(), backward=backward, forward=forward)


def test_each_round_only_adds_works_no_earlier_round_found() -> None:
    short = Record(BACKWARD, "W7", "Short title")  # no DOI, too short to compare titles
    long_title = "A study about leaking source code to chat assistants at work"
    rounds = round_candidates(
        [
            _found(
                short,
                Record(FORWARD, "W6", "Tiny"),
                Record(FORWARD, "W8", long_title, doi="10.9/8"),
            ),
            None,  # a round without a result adds nothing and does not stop the others
            _found(
                Record(FORWARD, "W7", "Short title"),
                Record(BACKWARD, "W6", "Tiny"),
                Record(BACKWARD, "W9", "Other"),
            ),
            _found(Record(BACKWARD, "W80", long_title, doi="10.9/8")),  # round 1's W8
        ],
        existing=[],
    )
    assert [[m.members for m in r.records] if r else None for r in rounds] == [
        [("backward:W7",), ("forward:W6",), ("forward:W8",)],
        None,
        [("backward:W9",)],
        [],
    ]
    assert rounds[3] is not None
    assert rounds[3].identified == {BACKWARD: 1, FORWARD: 0}


# ---------------------------------------------------- what each round reached


TITLE_A = "Masking customer identifiers before prompting a code assistant"
TITLE_B = "A survey of developers sharing proprietary code with chatbots"
TITLE_C = "Local language models for confidential software repositories"
TITLE_D = "Secret leakage through autonomous coding agents in practice"


def test_round_reach_tells_each_reached_work_from_the_records_it_already_matches() -> None:
    existing = [Record("db", "1", TITLE_A, doi="10.1/1")]
    rounds = round_reach(
        [
            _found(
                Record(BACKWARD, "W1", TITLE_A, doi="10.1/1"),  # a search record
                Record(BACKWARD, "W2", TITLE_B, doi="10.9/2"),
                Record(FORWARD, "W2", TITLE_B, doi="10.9/2"),  # same work, both directions
                Record(FORWARD, "W3", TITLE_C),
            ),
            None,  # a round without a result reached nothing
            _found(
                Record(BACKWARD, "W3", "Short"),  # round 1's W3, by its OpenAlex id
                Record(BACKWARD, "W20", TITLE_B, doi="10.9/2"),  # round 1's W2, by its DOI
                Record(FORWARD, "W4", TITLE_D, doi="10.9/4"),
            ),
        ],
        existing=existing,
    )
    assert rounds == [
        (
            ReachedWork(("backward:W1",), ("db:1",)),
            ReachedWork(("backward:W2", "forward:W2"), ()),
            ReachedWork(("forward:W3",), ()),
        ),
        None,
        (
            ReachedWork(("backward:W3",), ("forward:W3",)),
            ReachedWork(("backward:W20",), ("backward:W2", "forward:W2")),
            ReachedWork(("forward:W4",), ()),
        ),
    ]


def test_an_earlier_record_is_matched_by_an_id_holding_a_colon() -> None:
    first = Record(FORWARD, "oai:x:1", "Short")
    again = Record(BACKWARD, "oai:x:1", "Tiny")  # too short to compare titles, no DOI
    assert round_reach([_found(first), _found(again)], existing=[])[1] == (
        ReachedWork(("backward:oai:x:1",), ("forward:oai:x:1",)),
    )


def test_a_work_that_is_one_of_the_round_s_own_seeds_is_already_known() -> None:
    # A seed given by DOI from outside the review: the round's candidates leave it out too.
    seed = Record("seed", "W77", TITLE_D, doi="10.7/77")
    found = ChaseResult((seed,), (), (), (Record(FORWARD, "W78", TITLE_D, doi="10.7/77"),))
    assert round_reach([found], existing=[]) == [(ReachedWork(("forward:W78",), ("seed:W77",)),)]
    assert round_candidates([found], existing=[])[0] == ChaseCandidates(
        identified={BACKWARD: 0, FORWARD: 1}, records=()
    )


def _new_works(reach: tuple[ReachedWork, ...] | None) -> list[tuple[str, ...]]:
    return [w.found for w in reach or () if not w.known]


def _candidates(rounds: list[ChaseCandidates | None]) -> list[list[tuple[str, ...]]]:
    return [[m.members for m in r.records] if r else [] for r in rounds]


def test_a_work_whose_metadata_changed_is_new_exactly_when_round_candidates_says_so() -> None:
    # OpenAlex gave W5 a DOI after round 1; W6 shares W5's title with another DOI.
    first = _found(Record(BACKWARD, "W5", TITLE_A, year=2024))
    second = _found(
        Record(BACKWARD, "W5", TITLE_A, year=2024, doi="10.2/a"),
        Record(BACKWARD, "W6", TITLE_A, year=2024, doi="10.2/b"),
    )
    reach = round_reach([first, second], existing=[])
    assert reach[1] == (
        ReachedWork(("backward:W5",), ("backward:W5",)),
        ReachedWork(("backward:W6",), ("backward:W5",)),
    )
    assert [_new_works(r) for r in reach] == _candidates(
        round_candidates([first, second], existing=[])
    )


def test_a_record_sharing_the_doi_of_a_known_id_is_new_when_round_candidates_says_so() -> None:
    # W5's title changed since round 1; W6 has W5's current title and DOI.
    first = _found(Record(BACKWARD, "W5", "An old placeholder title of the same work", year=2024))
    second = _found(
        Record(BACKWARD, "W5", TITLE_A, year=2024, doi="10.2/a"),
        Record(BACKWARD, "W6", TITLE_A, year=2024, doi="10.2/a"),
    )
    reach = round_reach([first, second], existing=[])
    assert reach[1] == (
        ReachedWork(("backward:W5",), ("backward:W5",)),
        ReachedWork(("backward:W6",), ()),
    )
    assert [_new_works(r) for r in reach] == _candidates(
        round_candidates([first, second], existing=[])
    )


def test_a_work_found_again_by_id_points_to_the_review_s_record_it_was() -> None:
    # Round 1 seeds from the review's db:1 and finds db:2 again; round 2 finds both by id.
    existing = [Record("db", "1", TITLE_A, doi="10.1/1"), Record("db", "2", TITLE_B, doi="10.1/2")]
    first = ChaseResult(
        (Record("seed", "W1", TITLE_A, doi="10.1/1"),),
        (),
        (Record(BACKWARD, "W2", TITLE_B, doi="10.1/2"),),
        (),
    )
    second = _found(Record(FORWARD, "W1", "Short"), Record(FORWARD, "W2", "Tiny"))
    assert round_reach([first, second], existing=existing)[1] == (
        ReachedWork(("forward:W1",), ("db:1",)),
        ReachedWork(("forward:W2",), ("db:2",)),
    )


def test_an_outside_seed_found_again_by_id_in_a_later_round_is_known() -> None:
    first = ChaseResult((Record("seed", "W77", TITLE_D, doi="10.7/77"),), (), (), ())
    second = _found(Record(BACKWARD, "W77", "Short"))
    assert round_reach([first, second], existing=[])[1] == (
        ReachedWork(("backward:W77",), ("seed:W77",)),
    )


def test_an_earlier_record_with_a_colon_in_its_id_is_matched_by_its_doi() -> None:
    first = _found(Record(FORWARD, "oai:x:1", TITLE_C, doi="10.5/1"))
    second = _found(Record(BACKWARD, "W51", TITLE_C, doi="10.5/1"))
    assert round_reach([first, second], existing=[])[1] == (
        ReachedWork(("backward:W51",), ("forward:oai:x:1",)),
    )


def test_a_round_that_reached_nothing_has_no_works() -> None:
    assert round_reach([_found()], existing=[]) == [()]


def test_a_correction_reached_in_two_rounds_is_a_work_of_its_own() -> None:
    # Regression: deduplication attached the correction to the review's article, so
    # round 2 found no record for it and raised KeyError.
    correction = Record(BACKWARD, "W9", f"Correction to: {LONG}", doi="10.9/c")
    rounds = round_reach(
        [_found(correction), _found(correction)],
        existing=[Record("db", "1", LONG, doi="10.1/1")],
    )
    assert rounds == [
        (ReachedWork(("backward:W9",), ()),),
        (ReachedWork(("backward:W9",), ("backward:W9",)),),
    ]
