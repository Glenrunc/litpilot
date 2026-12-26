import pytest

from litpilot.domain.record import (
    Record,
    clean,
    first_author_surnames,
    first_page,
    fold,
    join_pages,
    normalise_doi,
    normalise_pmid,
    parse_year,
    text_file_name,
)


def test_key_combines_source_and_id() -> None:
    assert Record(source="scopus", source_id="2-s2.0-1", title="t").key == "scopus:2-s2.0-1"


@pytest.mark.parametrize(
    ("value", "expected"),
    [("  a   b ", "a b"), ("   ", None), ("", None), (None, None)],
)
def test_clean(value: str | None, expected: str | None) -> None:
    assert clean(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("10.1056/NEJMoa2001017", "10.1056/nejmoa2001017"),
        ("https://doi.org/10.1056/NEJMoa2001017", "10.1056/nejmoa2001017"),
        ("http://dx.doi.org/10.1/X", "10.1/x"),
        ("HTTPS://DOI.ORG/10.1/x", "10.1/x"),
        ("doi: 10.1/x.", "10.1/x"),
        ("DOI:10.1/x", "10.1/x"),
        # Semantic Scholar sometimes gives one DOI repeated, partly run together
        (
            "10.1145/3744916.3787843 10.1145/3744916.3787843 "
            "10.1145/3744916.378784310.1145/3744916.3787843 10.11",
            "10.1145/3744916.3787843",
        ),
        ("https://doi.org/10.1/X https://doi.org/10.1/X", "10.1/x"),
        ("10.1/x\t10.2/y", "10.1/x"),
        ("https://doi.org/", None),  # OpenAlex sometimes gives the resolver alone
        ("doi: ", None),
        ("10.1056", None),
        ("not a doi", None),
        ("11.1/x", None),
        ("  ", None),
        (None, None),
    ],
)
def test_normalise_doi(value: str | None, expected: str | None) -> None:
    assert normalise_doi(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"), [("123", "123"), (" 12 ", "12"), ("12a", None), ("", None), (None, None)]
)
def test_normalise_pmid(value: str | None, expected: str | None) -> None:
    assert normalise_pmid(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2020 Feb 20", 2020),
        ("2020///", 2020),
        ("2020/02/20/", 2020),
        ("Spring 1999", 1999),
        ("1500", 1500),
        ("2999", 2999),
        ("1499", None),
        ("3000", None),
        ("12020", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_year(value: str | None, expected: int | None) -> None:
    assert parse_year(value) == expected


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("727", "733", "727-733"),
        ("19", "19", "19"),
        (" 1 ", " 2 ", "1-2"),
        ("727-733", "733", "727-733"),
        ("727-733", None, "727-733"),
        ("727", None, "727"),
        (None, "733", "733"),
        ("", "", None),
        (None, None, None),
    ],
)
def test_join_pages(start: str | None, end: str | None, expected: str | None) -> None:
    assert join_pages(start, end) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Müller, K.", "muller k"),
        ('High-Intensity  Training: the "HIIT" cohort.', "high intensity training the hiit cohort"),
        ("Covid-19", "covid 19"),
        ("", ""),
    ],
)
def test_fold(text: str, expected: str) -> None:
    assert fold(text) == expected


NO_NAME: set[str] = set()


@pytest.mark.parametrize(
    ("authors", "expected"),
    [
        (("Zhu, Na", "Zhang, D"), {"zhu"}),
        (("Zhu N",), {"zhu"}),
        (("Zhu N.",), {"zhu"}),
        (("van der Berg, A",), {"van der berg"}),
        (("Müller K.",), {"muller"}),
        (("Wyckoff SN",), {"wyckoff"}),
        (("van der Berg A",), {"van der berg"}),
        # Given name first, as OpenAlex and Semantic Scholar write names
        (("Alycia M. Roberts",), {"roberts"}),
        (("A. M. Roberts",), {"roberts"}),
        (("Kerstin Mayer\u2010Carius",), {"mayer carius"}),  # OpenAlex writes U+2010
        (("Mohammad NARIMANI",), {"narimani"}),
        # Europe PMC patents: the family name in capitals, then given names, affiliation
        (("JAIN Rajesh Panacea Biotec Ltd B-1 Extn./A-27",), {"jain"}),
        (("BERNSTEIN Lawrence Richard Dr.",), {"bernstein"}),
        (("LI Wei Peking University",), {"li"}),
        (("Rajesh A.B. Kumar",), {"kumar"}),  # dotted capitals are initials
        # All in capitals: the order is unknown, initials are left out
        (("FREDERICK P. GAY",), {"frederick", "gay"}),
        (("BERNSTEIN LAWRENCE R",), {"bernstein", "lawrence"}),
        (("LONGLEY B. J",), {"longley"}),
        (("J. LI",), {"li"}),
        (("J.K. ROWLING",), {"rowling"}),
        (("A. B.",), NO_NAME),
        (("Roberts",), {"roberts"}),
        # Name suffixes and titles are not names
        (("John Smith Jr.",), {"smith"}),
        (("Martin Luther King III",), {"king"}),
        (("Widmer Ulrich Dr.",), {"ulrich"}),  # Europe PMC patent: still ambiguous
        (("WIDMER ULRICH",), {"widmer", "ulrich"}),
        (("Prof. Jan Novak",), {"novak"}),
        (("Jr.",), {"jr"}),
        (("Smith, John, Jr.",), {"smith"}),
        (("   ",), NO_NAME),
        (("--",), NO_NAME),
        ((), NO_NAME),
    ],
)
def test_first_author_surnames(authors: tuple[str, ...], expected: set[str]) -> None:
    assert first_author_surnames(authors) == expected


@pytest.mark.parametrize(
    ("pages", "expected"),
    [
        ("727-733", "727"),
        ("e0265432", "265432"),
        ("0012", "12"),
        ("000", "0"),
        ("S1-S10", "1"),
        ("abc", None),
        (None, None),
    ],
)
def test_first_page(pages: str | None, expected: str | None) -> None:
    assert first_page(pages) == expected


@pytest.mark.parametrize(
    ("key", "name"),
    [
        ("pubmed:123", "pubmed_123.txt"),
        ("europepmc:MED:1", "europepmc_MED_1.txt"),
        ("arxiv:hep-th/9901001", "arxiv_hep-th_9901001.txt"),
        ("openalex:W1.v2", "openalex_W1.v2.txt"),
    ],
)
def test_a_record_key_gives_a_safe_text_file_name(key: str, name: str) -> None:
    assert text_file_name(key) == name
