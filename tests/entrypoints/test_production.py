import datetime
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from litpilot.adapters.claude_cli import ClaudeCli
from litpilot.adapters.http import HostThrottles, Throttle
from litpilot.adapters.mesh import MeshClient
from litpilot.domain.api_queries import (
    build_arxiv,
    build_clinicaltrials,
    build_europepmc,
    build_openalex,
    build_semantic_scholar,
)
from litpilot.domain.chasing import ChaseResult, Seeds
from litpilot.domain.mesh import MeshSuggestion
from litpilot.domain.protocol import Concept, Framework, Limits, Protocol
from litpilot.domain.query import Database, build_search
from litpilot.domain.record import Record
from litpilot.domain.sources import SourceResult
from litpilot.entrypoints import production as main
from litpilot.services.review import ApiKeys

PROTOCOL = Protocol(
    title="t",
    framework=Framework.PCC,
    concepts=(Concept(element="Context", label="c", free_text=("hospital*",)),),
)
RESULT = SourceResult("x", "q", 0, ())
SIX_SOURCES = ["pubmed", "europepmc", "openalex", "clinicaltrials", "semanticscholar", "arxiv"]


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}

    def spy(name: str) -> Callable[..., SourceResult]:
        def record(*args: object, **kwargs: object) -> SourceResult:
            seen[name] = {"args": args, "kwargs": kwargs}
            return RESULT

        return record

    names = (
        "search_pubmed",
        "search_europepmc",
        "search_openalex",
        "search_clinicaltrials",
        "search_semantic_scholar",
        "search_arxiv",
    )
    for name in names:
        monkeypatch.setattr(main, name, spy(name))
    return seen


def test_searchers_are_wired_with_queries_and_keys(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, dict[str, Any]]
) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", "oa-key")
    monkeypatch.setenv("NCBI_API_KEY", "ncbi-key")
    monkeypatch.setenv("NCBI_EMAIL", "me@example.org")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "s2-key")
    searchers = main.production_searchers()
    assert list(searchers) == SIX_SOURCES
    assert [searchers[name](PROTOCOL) for name in searchers] == [RESULT] * 6

    pubmed = calls["search_pubmed"]
    term, client = pubmed["args"]
    assert term == build_search(PROTOCOL, Database.PUBMED).query
    assert (client.identity, client.throttle.min_interval) == (
        {"tool": "litpilot", "api_key": "ncbi-key", "email": "me@example.org"},
        0.11,
    )
    assert pubmed["kwargs"] == {"current_year": datetime.date.today().year}

    query, _, throttle = calls["search_europepmc"]["args"]
    assert (query, throttle.min_interval) == (build_europepmc(PROTOCOL), 0.2)

    openalex = calls["search_openalex"]
    assert openalex["args"][0] == build_openalex(PROTOCOL)
    assert openalex["kwargs"] == {"api_key": "oa-key"}

    query, _, throttle = calls["search_clinicaltrials"]["args"]
    # The rate limit is undocumented: stay under about 50 requests a minute.
    assert (query, throttle.min_interval) == (build_clinicaltrials(PROTOCOL), 1.3)

    s2 = calls["search_semantic_scholar"]
    query, _, throttle = s2["args"]
    # 1 request per second with a key.
    assert (query, throttle.min_interval) == (build_semantic_scholar(PROTOCOL), 1.1)
    assert s2["kwargs"] == {"api_key": "s2-key"}

    query, _, throttle = calls["search_arxiv"]["args"]
    # arXiv asks for one request every 3 seconds.
    assert (query, throttle.min_interval) == (build_arxiv(PROTOCOL), 3.0)


def test_missing_keys_use_slower_ncbi_rate_and_no_openalex_key(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, dict[str, Any]]
) -> None:
    for name in ("OPENALEX_API_KEY", "NCBI_API_KEY", "NCBI_EMAIL", "SEMANTIC_SCHOLAR_API_KEY"):
        monkeypatch.setenv(name, "")
    searchers = main.production_searchers()
    searchers["pubmed"](PROTOCOL)
    searchers["openalex"](PROTOCOL)
    searchers["semanticscholar"](PROTOCOL)
    assert calls["search_semantic_scholar"]["kwargs"] == {"api_key": None}
    client = calls["search_pubmed"]["args"][1]
    assert (client.identity, client.throttle.min_interval) == ({"tool": "litpilot"}, 0.34)
    assert calls["search_openalex"]["kwargs"] == {"api_key": None}


def test_clients_have_timeout_and_openalex_throttle(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, dict[str, Any]]
) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", "")
    searchers = main.production_searchers()
    for name in searchers:
        searchers[name](PROTOCOL)
    pubmed_http = calls["search_pubmed"]["args"][1].client
    europepmc_http = calls["search_europepmc"]["args"][1]
    openalex_query, openalex_http, openalex_throttle = calls["search_openalex"]["args"]
    registry_http = calls["search_clinicaltrials"]["args"][1]
    s2_http = calls["search_semantic_scholar"]["args"][1]
    arxiv_http = calls["search_arxiv"]["args"][1]
    for http in (pubmed_http, europepmc_http, openalex_http, registry_http, s2_http, arxiv_http):
        assert isinstance(http, httpx.Client)
        assert http.timeout == httpx.Timeout(60.0)
    # 2 searches/s allowed when a query has more than 5 boolean operators.
    assert (openalex_query.filter, openalex_throttle.min_interval) == (
        "title_abstract_keywords.search.exact:hospital*",
        0.5,
    )


def test_chaser_is_wired_with_openalex_key(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[object, ...]] = []
    result = ChaseResult((), (), (), ())

    def spy(*args: object, **kwargs: object) -> ChaseResult:
        seen.append((*args, kwargs))
        return result

    monkeypatch.setattr(main, "chase_openalex", spy)
    monkeypatch.setenv("OPENALEX_API_KEY", "oa-key")
    seeds = Seeds(dois=("10.1/a",))
    assert main.production_chaser()(seeds) is result
    passed_seeds, http, throttle, kwargs = seen[0]
    assert (passed_seeds, kwargs) == (seeds, {"api_key": "oa-key"})
    assert isinstance(http, httpx.Client)
    assert http.timeout == httpx.Timeout(60.0)
    assert isinstance(throttle, Throttle)
    assert throttle.min_interval == 0.05


@pytest.mark.parametrize(
    ("key", "email", "identity", "interval"),
    [
        ("ncbi-key", "me@example.org", {"api_key": "ncbi-key", "email": "me@example.org"}, 0.11),
        ("", "", {}, 0.34),
    ],
)
def test_suggester_is_wired_with_ncbi_identity_and_rate(
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    email: str,
    identity: dict[str, str],
    interval: float,
) -> None:
    seen: list[tuple[object, ...]] = []
    suggestion = MeshSuggestion("Melatonin", "D008550", None, ())

    def spy(*args: object) -> list[MeshSuggestion]:
        seen.append(args)
        return [suggestion]

    monkeypatch.setattr(main, "suggest_mesh", spy)
    monkeypatch.setenv("NCBI_API_KEY", key)
    monkeypatch.setenv("NCBI_EMAIL", email)
    assert main.production_suggester()("melatonin") == [suggestion]
    [(text, mesh)] = seen
    assert isinstance(mesh, MeshClient)
    assert (text, mesh.identity, mesh.throttle.min_interval) == (
        "melatonin",
        {"tool": "litpilot", **identity},
        interval,
    )
    assert mesh.client.timeout == httpx.Timeout(60.0)


def test_production_sources_bundle_the_searchers_chaser_and_suggester(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def suggest(text: str, mesh: object) -> list[str]:
        return [text]

    def chase(*args: object, **kwargs: object) -> str:
        return "chased"

    monkeypatch.setattr(main, "suggest_mesh", suggest)
    monkeypatch.setattr(main, "chase_openalex", chase)
    sources = main.production_sources()
    assert list(sources.searchers) == SIX_SOURCES
    assert sources.chaser(Seeds(dois=("10.1/a",))) == "chased"
    assert sources.suggester("x") == ["x"]


def test_a_user_key_overrides_the_server_key(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, dict[str, Any]]
) -> None:
    chased: list[object] = []

    def chase(*args: object, **kwargs: object) -> None:
        chased.append(kwargs["api_key"])

    monkeypatch.setattr(main, "chase_openalex", chase)
    monkeypatch.setenv("OPENALEX_API_KEY", "server-key")
    user = main.production_sources(ApiKeys(openalex="user-key"))
    user.searchers["openalex"](PROTOCOL)
    assert calls["search_openalex"]["kwargs"] == {"api_key": "user-key"}
    user.chaser(Seeds(dois=("10.1/a",)))
    server = main.production_sources()
    server.searchers["openalex"](PROTOCOL)
    server.chaser(Seeds(dois=("10.1/a",)))
    assert chased == ["user-key", "server-key"]
    assert calls["search_openalex"]["kwargs"] == {"api_key": "server-key"}


def test_a_user_semantic_scholar_key_overrides_the_server_key(
    monkeypatch: pytest.MonkeyPatch, calls: dict[str, dict[str, Any]]
) -> None:
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "server-key")
    main.production_sources(ApiKeys(semantic_scholar="user-key")).searchers["semanticscholar"](
        PROTOCOL
    )
    assert calls["search_semantic_scholar"]["kwargs"] == {"api_key": "user-key"}
    main.production_sources(ApiKeys(openalex="other")).searchers["semanticscholar"](PROTOCOL)
    assert calls["search_semantic_scholar"]["kwargs"] == {"api_key": "server-key"}


def test_production_judge_is_the_isolated_claude_cli() -> None:
    judge_for = main.production_sources().judge
    assert judge_for is not None
    assert judge_for("claude-opus-5-5") == ClaudeCli(model="claude-opus-5-5")
    assert judge_for(None) == ClaudeCli()


def test_open_access_finder_keeps_the_key_on_the_openalex_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[httpx.Client, httpx.Client, HostThrottles, str | None, httpx.Client]] = []

    class SpyFetcher:
        def __init__(
            self,
            openalex: httpx.Client,
            web: httpx.Client,
            throttles: HostThrottles,
            key: str | None,
            *,
            europepmc: httpx.Client,
        ) -> None:
            seen.append((openalex, web, throttles, key, europepmc))

        def fetch(self, record: Record) -> str:
            return f"fetched {record.source_id}"

    monkeypatch.setattr(main, "FullTextFetcher", SpyFetcher)
    finder = main.OpenAccessFinder("the-key")
    assert finder.fetch(Record("db", "1", "t")) == "fetched 1"
    [(openalex, web, _, key, europepmc)] = seen
    assert openalex is not web
    assert europepmc is web  # Europe PMC needs no key: it never gets the OpenAlex one
    assert key == "the-key"


def test_full_texts_fail_fast_and_keep_each_hosts_rate_across_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[httpx.Client, httpx.Client, HostThrottles]] = []

    class SpyFetcher:
        def __init__(
            self,
            openalex: httpx.Client,
            web: httpx.Client,
            throttles: HostThrottles,
            key: str | None,
            *,
            europepmc: httpx.Client,
        ) -> None:
            seen.append((openalex, web, throttles))

        def fetch(self, record: Record) -> str:
            return record.source_id

    monkeypatch.setattr(main, "FullTextFetcher", SpyFetcher)
    finder = main.OpenAccessFinder(None)
    finder.fetch(Record("db", "1", "t"))
    finder.fetch(Record("db", "2", "t"))
    (openalex, web, throttles), (_, _, again) = seen
    assert again is throttles  # one throttle per host for every record sought
    assert openalex.timeout == web.timeout == httpx.Timeout(20.0, connect=10.0)
    intervals = {
        url: throttles.for_url(url).min_interval
        for url in (
            "https://arxiv.org/pdf/1",
            "https://export.arxiv.org/pdf/2",
            "https://api.openalex.org/works/doi:10.1/a",
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            "https://clinicaltrials.gov/api/v2/studies/NCT1",
            "https://www.nature.com/articles/a.pdf",
        )
    }
    assert list(intervals.values()) == [3.0, 3.0, 0.1, 0.2, 1.3, 1.0]
    assert throttles.for_url("https://www.nature.com/b.pdf").retries == 1
    assert finder.workers == 6
    assert main.OpenAccessFinder(None).throttles is not throttles  # not a shared default


def test_production_finder_uses_the_users_openalex_key() -> None:
    sources = main.production_sources(ApiKeys(openalex="user-key"))
    assert sources.finder == main.OpenAccessFinder("user-key")


def test_production_sources_say_whether_an_openalex_key_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    assert main.production_sources().openalex_keyed is False
    assert main.production_sources(ApiKeys(openalex="user-key")).openalex_keyed is True
    monkeypatch.setenv("OPENALEX_API_KEY", "env-key")
    assert main.production_sources().openalex_keyed is True


def test_production_author_search_builds_the_protocol_query_with_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[list[str], str, float, str | None]] = []
    clients: list[httpx.Client] = []

    def spy(
        authors: list[str],
        build: Callable[[list[str]], Any],
        client: httpx.Client,
        throttle: Throttle,
        api_key: str | None,
    ) -> SourceResult:
        clients.append(client)
        seen.append((list(authors), build(["A1"]).filter, throttle.min_interval, api_key))
        return SourceResult("authors", "q", 0, ())

    monkeypatch.setattr(main, "search_openalex_authors", spy)
    protocol = Protocol(
        title="t",
        framework=Framework.PCC,
        concepts=(Concept(element="Context", label="c", free_text=("x",)),),
        limits=Limits(year_from=2020),
    )
    searcher = main.production_sources(ApiKeys(openalex="user-key")).author_searcher
    assert searcher is not None
    assert searcher(protocol, ["0000-0002-1825-0097"]).source == "authors"
    assert seen == [
        (["0000-0002-1825-0097"], "author.id:A1,publication_year:>2019", 0.05, "user-key")
    ]
    assert isinstance(clients[0], httpx.Client)
    assert clients[0].timeout == httpx.Timeout(60.0)
