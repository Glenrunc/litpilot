import pytest

from litpilot.adapters.openalex import TitleMatchError, match_title, same_surname
from litpilot.domain.record import Record

TITLE = "Neurofeedback \u2013 How Attention Takes Flight"


def _work(work_id: str, year: int | None, *authors: str, title: str = TITLE) -> Record:
    return Record("openalex", work_id, title, authors=authors, year=year)


def _record(year: int | None = 2011, *authors: str) -> Record:
    return Record("semanticscholar", "s2", TITLE, authors=authors, year=year)


def test_the_title_is_compared_folded() -> None:
    work = _work("W1", 2011, "Petra Walther", title="neurofeedback: how ATTENTION takes flight")
    assert match_title(_record(2011, "P. Walther"), [work]) == work


@pytest.mark.parametrize(
    ("year", "accepted"), [(2010, True), (2012, True), (2009, False), (2013, False)]
)
def test_the_year_may_differ_by_one_at_most(year: int, accepted: bool) -> None:
    work = _work("W1", year, "Petra Walther")
    if accepted:
        assert match_title(_record(2011, "P. Walther"), [work]) == work
    else:
        with pytest.raises(TitleMatchError, match=r"another first author or year: W1 \(walther"):
            match_title(_record(2011, "P. Walther"), [work])


def test_a_work_without_a_year_does_not_confirm_a_record_with_one() -> None:
    with pytest.raises(
        TitleMatchError, match=r"another first author or year: W1 \(walther, None\)"
    ):
        match_title(_record(2011, "P. Walther"), [_work("W1", None, "Petra Walther")])


def test_a_record_without_a_year_is_confirmed_by_its_first_author() -> None:
    work = _work("W1", None, "Petra Walther")
    assert match_title(_record(None, "P. Walther"), [work]) == work


def test_a_work_without_authors_does_not_confirm_a_record_with_some() -> None:
    with pytest.raises(TitleMatchError, match=r"another first author or year: W1 \(None, 2011\)"):
        match_title(_record(2011, "P. Walther"), [_work("W1", 2011)])


def test_only_the_works_with_the_title_are_compared() -> None:
    other = _work("W2", 2011, "Petra Walther", title="Neurofeedback and attention")
    work = _work("W1", 2011, "Petra Walther")
    assert match_title(_record(2011, "P. Walther"), [other, work]) == work
    with pytest.raises(TitleMatchError, match=r"^no work with this title$"):
        match_title(_record(2011, "P. Walther"), [other])


def test_several_matching_works_are_ambiguous_but_one_left_out_by_its_author_is_not() -> None:
    first, second = _work("W1", 2011, "P Walther"), _work("W2", 2012, "Petra Walther")
    other_author = _work("W3", 2011, "Hans Müller")
    assert match_title(_record(2011, "P. Walther"), [first, other_author]) == first
    with pytest.raises(TitleMatchError) as exc_info:
        match_title(_record(2011, "P. Walther"), [first, second, other_author])
    assert str(exc_info.value) == (
        "ambiguous: W1 (walther, 2011), W2 (walther, 2012) have this title, year and first author"
    )


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (Record("ris", "#1", " \u2013 ", year=2011), "no title to look up"),
        (Record("ris", "#1", TITLE), "no year or first author to confirm a title match"),
    ],
)
def test_a_record_that_cannot_be_confirmed_is_not_looked_up(record: Record, reason: str) -> None:
    with pytest.raises(TitleMatchError) as exc_info:
        match_title(record, [_work("W1", 2011, "Petra Walther")])
    assert str(exc_info.value) == reason


def test_every_work_refused_with_the_title_is_named() -> None:
    works = [_work("W1", 2011, "Hans Müller"), _work("W2", 2020, "Petra Walther")]
    with pytest.raises(TitleMatchError) as exc_info:
        match_title(_record(2011, "P. Walther"), works)
    assert str(exc_info.value) == (
        "this title but another first author or year: W1 (muller, 2011), W2 (walther, 2020)"
    )


@pytest.mark.parametrize(
    ("record_author", "work_author"),
    [
        ("van der Berg, A.", "A. van der Berg"),  # particles lost given name first
        ("Garcia Lopez, M.", "Maria Garcia Lopez"),  # first surname lost likewise
        ("L. Heydari-nasab", "Leila Heydarinasab"),  # hyphen written or not
        ("A. van der Berg", "van der Berg, A."),
    ],
)
def test_a_surname_written_another_way_is_the_same_first_author(
    record_author: str, work_author: str
) -> None:
    work = _work("W1", 2011, work_author)
    assert match_title(_record(2011, record_author), [work]) == work


@pytest.mark.parametrize(
    ("one", "other", "same"),
    [
        ("berg", "van der berg", True),
        ("van der berg", "berg", True),
        ("heydari nasab", "heydarinasab", True),
        ("heydarinasab", "heydari nasab", True),
        ("berg", "bergman", False),
        ("van der berg", "van den berg", False),
        ("garcia", "garcia lopez", False),  # a first word alone is not a family name
        ("lopez garcia", "garcia lopez", False),
        ("berg", None, False),
    ],
)
def test_same_surname(one: str, other: str | None, same: bool) -> None:
    assert same_surname(one, other) is same
