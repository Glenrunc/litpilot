from pathlib import Path

import httpx
import pytest

from sysrev_search.adapters.arxiv import PAGE_SIZE, arxiv_id, search_arxiv
from sysrev_search.adapters.http import Throttle
from sysrev_search.domain.api_queries import ArxivQuery
from sysrev_search.domain.sources import SourceError, TooManyResultsError

FIXTURES = Path(__file__).parent.parent / "fixtures" / "api"
QUERY = ArxivQuery('ti:"systematic review" AND abs:screening', ("a note",))
FEED = (
    '<feed xmlns="http://www.w3.org/2005/Atom" '
    'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" '
    'xmlns:arxiv="http://arxiv.org/schemas/atom">'
    "<opensearch:totalResults>{total}</opensearch:totalResults>{entries}</feed>"
)


def _entry(identifier: str) -> str:
    entry_id = f"http://arxiv.org/abs/{identifier}v1"
    return f"<entry><id>{entry_id}</id><title>T {identifier}</title></entry>"


def _feed(total: int, *identifiers: str) -> str:
    return FEED.format(total=total, entries="".join(_entry(i) for i in identifiers))


def _serve(*pages: str) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    queue = list(pages)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=queue.pop(0))

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def _throttle() -> Throttle:
    return Throttle(0, sleep=lambda _: None)


@pytest.mark.parametrize(
    ("entry_id", "expected"),
    [
        ("http://arxiv.org/abs/2307.06464v1", "2307.06464"),
        ("http://arxiv.org/abs/2307.06464v12", "2307.06464"),
        ("http://arxiv.org/abs/hep-th/9901001v2", "hep-th/9901001"),
        ("http://arxiv.org/abs/solv-int/9901001", "solv-int/9901001"),
        ("http://arxiv.org/abs/solv-int/9901001v1", "solv-int/9901001"),
        ("http://arxiv.org/abs/2307.06464", "2307.06464"),
    ],
)
def test_arxiv_id_drops_the_version(entry_id: str, expected: str) -> None:
    assert arxiv_id(entry_id) == expected


def test_maps_recorded_feed_to_records() -> None:
    rest = _feed(33, *(f"9.{i}" for i in range(31)))
    client, seen = _serve((FIXTURES / "arxiv_page1.xml").read_text(encoding="utf-8"), rest)
    result = search_arxiv(QUERY, client, _throttle(), max_records=100)
    first, second = result.records[:2]
    assert (first.key, first.title, first.year, first.journal, first.doi) == (
        "arxiv:2307.06464",
        "Assessing the Ability of ChatGPT to Screen Articles for Systematic Reviews",
        2023,
        "arXiv",
        "10.1016/j.cola.2024.101287",
    )
    assert first.authors == ("Eugene Syriani", "Istvan David", "Gauransh Kumar")
    assert first.abstract is not None
    assert first.abstract.startswith("By organizing knowledge within a research field,")
    assert first.abstract.endswith("integrating ChatGPT into their SR tools.")
    # No journal DOI: the arXiv DOI (DataCite) is used.
    assert (second.source_id, second.doi) == ("2308.06610", "10.48550/arxiv.2308.06610")
    # The recorded page holds 2 of the 33 results; the next page starts at offset 2.
    assert [r.url.params["start"] for r in seen] == ["0", "2"]
    assert len(result.records) == 33
    assert (result.source, result.query, result.total, result.notes) == (
        "arxiv",
        'ti:"systematic review" AND abs:screening',
        33,
        ("a note",),
    )
    assert dict(seen[0].url.params) == {
        "search_query": 'ti:"systematic review" AND abs:screening',
        "start": "0",
        "max_results": "1000",
        "sortBy": "submittedDate",
        "sortOrder": "ascending",
    }


def test_pages_by_offset_until_the_total() -> None:
    first = [f"1.{i}" for i in range(PAGE_SIZE)]
    client, seen = _serve(_feed(1002, *first), _feed(1002, "2.1", "2.2"))
    result = search_arxiv(QUERY, client, _throttle())
    assert [r.url.params["start"] for r in seen] == ["0", "1000"]
    assert len(result.records) == 1002
    assert result.records[-1].source_id == "2.2"


def test_no_results_makes_one_request() -> None:
    client, seen = _serve(_feed(0))
    result = search_arxiv(QUERY, client, _throttle())
    assert (len(seen), result.total, result.records) == (1, 0, ())


def test_empty_page_before_the_total_is_an_error() -> None:
    client, _ = _serve(_feed(5, "1.1", "1.2"), _feed(5))
    with pytest.raises(SourceError) as exc_info:
        search_arxiv(QUERY, client, _throttle())
    assert str(exc_info.value) == (
        "arxiv: empty page at result 2 of 5; arXiv sometimes returns empty pages, search again"
    )


def test_too_many_results() -> None:
    client, _ = _serve(_feed(501))
    with pytest.raises(TooManyResultsError) as exc_info:
        search_arxiv(QUERY, client, _throttle(), max_records=500)
    assert (exc_info.value.source, exc_info.value.total, exc_info.value.limit) == (
        "arxiv",
        501,
        500,
    )


def test_limit_boundary_is_inclusive() -> None:
    client, _ = _serve(_feed(2, "1.1", "1.2"))
    assert search_arxiv(QUERY, client, _throttle(), max_records=2).total == 2


def test_arxiv_serves_at_most_30000_results() -> None:
    client, _ = _serve(_feed(30_001))
    with pytest.raises(TooManyResultsError) as exc_info:
        search_arxiv(QUERY, client, _throttle(), max_records=50_000)
    assert exc_info.value.limit == 30_000


def test_forbidden_is_explained_instead_of_showing_the_html_page() -> None:
    # Body arXiv actually returned on 2026-12-02 after a day of heavy testing.
    page = (
        '<!doctype html><meta charset="utf-8"><meta name=viewport '
        'content="width=device-width, initial-scale=1"><title>403</title>403 Forbidden'
    )
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403, text=page)))
    with pytest.raises(SourceError) as exc_info:
        search_arxiv(QUERY, client, _throttle())
    assert str(exc_info.value) == (
        "arxiv: access refused (HTTP 403); arXiv temporarily blocks addresses that sent "
        "too many requests: search arXiv again later"
    )


def test_invalid_query_is_a_source_error() -> None:
    error = (FIXTURES / "arxiv_error.xml").read_text(encoding="utf-8")
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400, text=error)))
    with pytest.raises(SourceError) as exc_info:
        search_arxiv(QUERY, client, _throttle())
    assert str(exc_info.value).startswith("arxiv: HTTP 400: <?xml")


def test_entry_without_title_or_authors_maps_to_empty_values() -> None:
    feed = FEED.format(total=1, entries="<entry><id>http://arxiv.org/abs/1.1v1</id></entry>")
    client, _ = _serve(feed)
    [record] = search_arxiv(QUERY, client, _throttle()).records
    assert (record.title, record.authors, record.year, record.abstract) == ("", (), None, None)


def test_feed_without_a_total_counts_as_no_results() -> None:
    client, seen = _serve(
        FEED.format(total="", entries="").replace(
            "<opensearch:totalResults></opensearch:totalResults>", ""
        )
    )
    result = search_arxiv(QUERY, client, _throttle())
    assert (len(seen), result.total, result.records) == (1, 0, ())


def test_split_query_sends_each_part_and_merges_without_duplicates() -> None:
    query = ArxivQuery("WHOLE", ("a note",), ("part one", "part two"))
    client, seen = _serve(
        _feed(2, "2101.00001", "2101.00002"),
        _feed(2, "2101.00002", "2101.00003"),
    )
    result = search_arxiv(query, client, _throttle())
    assert [r.url.params["search_query"] for r in seen] == ["part one", "part two"]
    assert [r.source_id for r in result.records] == ["2101.00001", "2101.00002", "2101.00003"]
    assert (result.source, result.total, result.query, result.notes) == (
        "arxiv",
        3,
        "part one\npart two",
        ("a note",),
    )


def test_each_part_is_held_to_the_result_limit() -> None:
    query = ArxivQuery("WHOLE", (), ("part one", "part two"))
    client, _ = _serve(_feed(1, "2101.00001"), _feed(5, "2101.00002"))
    with pytest.raises(TooManyResultsError):
        search_arxiv(query, client, _throttle(), max_records=4)
