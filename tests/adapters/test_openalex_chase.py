from typing import Any

import httpx
import pytest

from sysrev_search.adapters.http import Throttle
from sysrev_search.adapters.openalex import SELECT, chase_openalex
from sysrev_search.domain.chasing import Seeds
from sysrev_search.domain.sources import TooManyResultsError


def _work(work_id: str, **fields: object) -> dict[str, Any]:
    return {"id": f"https://openalex.org/{work_id}", "display_name": f"Work {work_id}", **fields}


class FakeOpenAlex:
    """Answers each filter from a table; every answer fits on one page."""

    def __init__(
        self, answers: dict[str, list[dict[str, Any]]], counts: dict[str, int] | None = None
    ) -> None:
        self.answers = answers
        self.counts = counts or {}
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        works = self.answers.get(request.url.params["filter"], [])
        count = self.counts.get(request.url.params["filter"], len(works))
        return httpx.Response(
            200, json={"meta": {"count": count, "next_cursor": None}, "results": works}
        )

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def filters(self) -> list[str]:
        return [r.url.params["filter"] for r in self.requests]


def _throttle() -> Throttle:
    return Throttle(0, sleep=lambda _: None)


SEED_DOI = _work(
    "W1",
    doi="https://doi.org/10.1/a",
    referenced_works=[
        "https://openalex.org/W2",
        "https://openalex.org/W3",
        "https://openalex.org/W5",
    ],
)
SEED_PMID = _work(
    "W5",
    ids={"pmid": "https://pubmed.ncbi.nlm.nih.gov/5"},
    referenced_works=["https://openalex.org/W3"],
)


def test_chase_finds_seeds_references_and_citing_works() -> None:
    fake = FakeOpenAlex(
        {
            "doi:10.1/a|10.1/missing": [SEED_DOI],
            "pmid:5|6": [SEED_PMID],
            "openalex_id:W2|W3": [_work("W2"), _work("W3")],
            "cites:W1|W5": [_work("W7"), _work("W8")],
        }
    )
    seeds = Seeds(
        dois=("10.1/a", "10.1/missing", "10.1/x,y"), pmids=("5", "6"), unrecognised=("foo",)
    )
    result = chase_openalex(seeds, fake.client(), _throttle(), api_key="k")
    assert fake.filters() == [
        "doi:10.1/a|10.1/missing",
        "pmid:5|6",
        "openalex_id:W2|W3",
        "cites:W1|W5",
    ]
    selects = [r.url.params["select"] for r in fake.requests]
    assert selects == [SELECT + ",referenced_works"] * 2 + [SELECT] * 2
    assert [r.key for r in result.seeds] == ["seed:W1", "seed:W5"]
    assert [r.key for r in result.backward] == ["backward:W2", "backward:W3"]
    assert [r.key for r in result.forward] == ["forward:W7", "forward:W8"]
    assert result.unresolved == ("foo", "10.1/x,y", "10.1/missing", "6")
    assert result.notes == ("10.1/x,y: contains ',' or '|', which OpenAlex filters cannot match",)


def test_seed_found_by_doi_and_pmid_counts_once() -> None:
    both = _work(
        "W1", doi="https://doi.org/10.1/a", ids={"pmid": "https://pubmed.ncbi.nlm.nih.gov/5"}
    )
    fake = FakeOpenAlex({"doi:10.1/a": [both], "pmid:5": [both]})
    result = chase_openalex(Seeds(dois=("10.1/a",), pmids=("5",)), fake.client(), _throttle())
    assert ([r.key for r in result.seeds], result.unresolved) == (["seed:W1"], ())


def test_nothing_found_makes_no_reference_or_citation_requests() -> None:
    fake = FakeOpenAlex({})
    result = chase_openalex(Seeds(dois=("10.1/a",)), fake.client(), _throttle())
    assert (fake.filters(), result.unresolved, result.backward, result.forward) == (
        ["doi:10.1/a"],
        ("10.1/a",),
        (),
        (),
    )


def test_identifiers_are_sent_in_batches_of_100() -> None:
    dois = tuple(f"10.1/{i}" for i in range(101))
    fake = FakeOpenAlex({})
    chase_openalex(Seeds(dois=dois), fake.client(), _throttle())
    assert [len(f.split("|")) for f in fake.filters()] == [100, 1]


def test_work_returned_by_two_batches_is_kept_once() -> None:
    seeds = [_work(f"S{i}", doi=f"https://doi.org/10.1/{i}") for i in range(101)]
    fake = FakeOpenAlex(
        {
            "doi:" + "|".join(f"10.1/{i}" for i in range(100)): seeds[:100],
            "doi:10.1/100": seeds[100:],
            "cites:" + "|".join(f"S{i}" for i in range(100)): [_work("C1")],
            "cites:S100": [_work("C1"), _work("C2")],
        }
    )
    result = chase_openalex(
        Seeds(dois=tuple(f"10.1/{i}" for i in range(101))), fake.client(), _throttle()
    )
    assert [r.source_id for r in result.forward] == ["C1", "C2"]


def test_limit_applies_to_all_batches_together() -> None:
    seeds = [_work(f"S{i}", doi=f"https://doi.org/10.1/{i}") for i in range(101)]
    fake = FakeOpenAlex(
        {
            "doi:" + "|".join(f"10.1/{i}" for i in range(100)): seeds[:100],
            "doi:10.1/100": seeds[100:],
            "cites:" + "|".join(f"S{i}" for i in range(100)): [_work(f"C{i}") for i in range(3)],
            "cites:S100": [_work(f"D{i}") for i in range(102)],
        }
    )
    with pytest.raises(TooManyResultsError) as exc_info:
        chase_openalex(
            Seeds(dois=tuple(f"10.1/{i}" for i in range(101))),
            fake.client(),
            _throttle(),
            api_key="k",
            max_records=104,
        )
    # The limit is per direction: 3 citing works from the first batch plus 102 from the
    # second make 105 > 104. (The 101 seeds themselves fit within the limit.)
    assert (exc_info.value.total, exc_info.value.limit) == (105, 104)


def test_api_key_is_sent_with_every_chase_request() -> None:
    fake = FakeOpenAlex({"doi:10.1/a": [SEED_DOI], "openalex_id:W2|W3|W5": [_work("W2")]})
    chase_openalex(Seeds(dois=("10.1/a",)), fake.client(), _throttle(), api_key="secret")
    assert [r.headers.get("Authorization") for r in fake.requests] == ["Bearer secret"] * 3
    assert all("secret" not in str(r.url) for r in fake.requests)


def test_default_limit_is_50000_and_error_names_openalex() -> None:
    fake = FakeOpenAlex({"doi:10.1/a": [SEED_DOI]}, counts={"cites:W1": 50_001})
    with pytest.raises(TooManyResultsError) as exc_info:
        chase_openalex(Seeds(dois=("10.1/a",)), fake.client(), _throttle(), api_key="k")
    assert (exc_info.value.source, exc_info.value.total, exc_info.value.limit) == (
        "openalex",
        50_001,
        50_000,
    )
