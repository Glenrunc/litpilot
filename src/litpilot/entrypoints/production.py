"""Production wiring shared by the entry points: real HTTP clients and API keys.

Environment (all optional): OPENALEX_API_KEY, SEMANTIC_SCHOLAR_API_KEY, NCBI_API_KEY,
NCBI_EMAIL. Keys given by a user (web interface) take precedence over the environment.
"""

import datetime
import os
from collections.abc import Sequence
from dataclasses import dataclass, field

import httpx

from litpilot.adapters.arxiv import search_arxiv
from litpilot.adapters.claude_cli import ClaudeCli
from litpilot.adapters.clinicaltrials import search_clinicaltrials
from litpilot.adapters.europepmc import search_europepmc
from litpilot.adapters.full_text import FullText, FullTextFetcher
from litpilot.adapters.http import HostThrottles, Throttle
from litpilot.adapters.mesh import MeshClient, suggest_mesh
from litpilot.adapters.openalex import chase_openalex, search_openalex, search_openalex_authors
from litpilot.adapters.pubmed import PubMedClient, search_pubmed
from litpilot.adapters.semanticscholar import search_semantic_scholar
from litpilot.domain.api_queries import (
    OpenAlexQuery,
    build_arxiv,
    build_clinicaltrials,
    build_europepmc,
    build_openalex,
    build_openalex_authors,
    build_semantic_scholar,
)
from litpilot.domain.chasing import ChaseResult, Seeds
from litpilot.domain.mesh import MeshSuggestion
from litpilot.domain.protocol import Protocol
from litpilot.domain.query import Database, build_search
from litpilot.domain.record import Record
from litpilot.domain.sources import SourceResult
from litpilot.services.review import (
    ApiKeys,
    AuthorSearcher,
    Chaser,
    Searcher,
    Sources,
    Suggester,
)

TIMEOUT = 60.0
# OpenAlex allows 2 requests/s for searches with more than 5 boolean operators (most
# protocols) and 30/s for filter-only requests such as citation searching.
OPENALEX_SEARCH_INTERVAL = 0.5
OPENALEX_FILTER_INTERVAL = 0.05
# ClinicalTrials.gov's rate limit is not stated in its API docs (not verified); stay
# under about 50 requests a minute.
CLINICALTRIALS_INTERVAL = 1.3
# arXiv asks for one request every 3 seconds; Semantic Scholar allows 1 per second with
# a key (requests without a key share a pool that is often saturated).
ARXIV_INTERVAL = 3.0
SEMANTIC_SCHOLAR_INTERVAL = 1.1

# Full texts: several records are sought at once, each host keeping its own rate. arXiv
# asks for 3 s; OpenAlex allows 10 requests/s for single works; Semantic Scholar 1/s
# with a key; Europe PMC states no limit (not verified): the rate of its searches is
# kept. Publishers state none either: one request a second to each is polite. A
# publisher that is slow or down should cost a record seconds, not minutes: shorter
# timeouts and one retry, against 60 s and three for the searches, which keep theirs.
FULL_TEXT_WORKERS = 6
FULL_TEXT_INTERVALS = {
    "arxiv.org": ARXIV_INTERVAL,
    "api.openalex.org": 0.1,
    "ebi.ac.uk": 0.2,
    "clinicaltrials.gov": CLINICALTRIALS_INTERVAL,
    "api.semanticscholar.org": SEMANTIC_SCHOLAR_INTERVAL,
}
PUBLISHER_INTERVAL = 1.0
FULL_TEXT_TIMEOUT = httpx.Timeout(20.0, connect=10.0)
FULL_TEXT_RETRIES = 1


def _env(name: str) -> str | None:
    return os.environ.get(name) or None


def _openalex_key(keys: ApiKeys | None) -> str | None:
    return (keys and keys.openalex) or _env("OPENALEX_API_KEY")


def _semantic_scholar_key(keys: ApiKeys | None) -> str | None:
    return (keys and keys.semantic_scholar) or _env("SEMANTIC_SCHOLAR_API_KEY")


def production_searchers(keys: ApiKeys | None = None) -> dict[str, Searcher]:
    openalex_key = _openalex_key(keys)
    s2_key = _semantic_scholar_key(keys)
    ncbi_key, ncbi_email = _env("NCBI_API_KEY"), _env("NCBI_EMAIL")

    def pubmed(protocol: Protocol) -> SourceResult:
        term = build_search(protocol, Database.PUBMED).query
        with httpx.Client(timeout=TIMEOUT) as client:
            ncbi = PubMedClient(client, Throttle(_ncbi_interval(ncbi_key)), ncbi_key, ncbi_email)
            return search_pubmed(term, ncbi, current_year=datetime.date.today().year)

    def europepmc(protocol: Protocol) -> SourceResult:
        with httpx.Client(timeout=TIMEOUT) as client:
            return search_europepmc(build_europepmc(protocol), client, Throttle(0.2))

    def openalex(protocol: Protocol) -> SourceResult:
        with httpx.Client(timeout=TIMEOUT) as client:
            query = build_openalex(protocol)
            throttle = Throttle(OPENALEX_SEARCH_INTERVAL)
            return search_openalex(query, client, throttle, api_key=openalex_key)

    def clinicaltrials(protocol: Protocol) -> SourceResult:
        with httpx.Client(timeout=TIMEOUT) as client:
            query = build_clinicaltrials(protocol)
            return search_clinicaltrials(query, client, Throttle(CLINICALTRIALS_INTERVAL))

    def arxiv(protocol: Protocol) -> SourceResult:
        with httpx.Client(timeout=TIMEOUT) as client:
            return search_arxiv(build_arxiv(protocol), client, Throttle(ARXIV_INTERVAL))

    def semanticscholar(protocol: Protocol) -> SourceResult:
        with httpx.Client(timeout=TIMEOUT) as client:
            query = build_semantic_scholar(protocol)
            throttle = Throttle(SEMANTIC_SCHOLAR_INTERVAL)
            return search_semantic_scholar(query, client, throttle, api_key=s2_key)

    return {
        "pubmed": pubmed,
        "europepmc": europepmc,
        "openalex": openalex,
        "clinicaltrials": clinicaltrials,
        "semanticscholar": semanticscholar,
        "arxiv": arxiv,
    }


def production_author_searcher(keys: ApiKeys | None = None) -> AuthorSearcher:
    openalex_key = _openalex_key(keys)

    def search(protocol: Protocol, authors: Sequence[str]) -> SourceResult:
        def build(author_ids: list[str]) -> OpenAlexQuery:
            return build_openalex_authors(protocol, author_ids)

        with httpx.Client(timeout=TIMEOUT) as client:
            throttle = Throttle(OPENALEX_FILTER_INTERVAL)
            return search_openalex_authors(authors, build, client, throttle, openalex_key)

    return search


def production_chaser(keys: ApiKeys | None = None) -> Chaser:
    openalex_key = _openalex_key(keys)

    def chase(seeds: Seeds) -> ChaseResult:
        with httpx.Client(timeout=TIMEOUT) as client:
            throttle = Throttle(OPENALEX_FILTER_INTERVAL)
            return chase_openalex(seeds, client, throttle, api_key=openalex_key)

    return chase


def _ncbi_interval(api_key: str | None) -> float:
    # NCBI allows 3 requests/s without an API key and 10/s with one.
    return 0.11 if api_key else 0.34


def production_suggester() -> Suggester:
    ncbi_key, ncbi_email = _env("NCBI_API_KEY"), _env("NCBI_EMAIL")

    def suggest(text: str) -> list[MeshSuggestion]:
        with httpx.Client(timeout=TIMEOUT) as client:
            mesh = MeshClient(client, Throttle(_ncbi_interval(ncbi_key)), ncbi_key, ncbi_email)
            return suggest_mesh(text, mesh)

    return suggest


def production_sources(keys: ApiKeys | None = None) -> Sources:
    """Real sources; a user's own keys override the environment's."""
    return Sources(
        production_searchers(keys),
        production_chaser(keys),
        production_suggester(),
        judge=lambda model: ClaudeCli(model=model),
        finder=OpenAccessFinder(_openalex_key(keys), _semantic_scholar_key(keys)),
        openalex_keyed=_openalex_key(keys) is not None,
        author_searcher=production_author_searcher(keys),
    )


def full_text_throttles() -> HostThrottles:
    return HostThrottles(FULL_TEXT_INTERVALS, PUBLISHER_INTERVAL, FULL_TEXT_RETRIES)


@dataclass(frozen=True)
class OpenAccessFinder:
    """Open-access full texts through OpenAlex and arXiv, then Europe PMC, with fresh
    clients per record: one for OpenAlex (with its key), one for Semantic Scholar (with
    its key), one for publishers and Europe PMC (never with a key). Its host throttles
    are shared by every record it seeks, FULL_TEXT_WORKERS at a time."""

    api_key: str | None
    semantic_scholar_key: str | None = None
    workers: int = FULL_TEXT_WORKERS
    throttles: HostThrottles = field(default_factory=full_text_throttles, compare=False)

    def fetch(self, record: Record) -> FullText:
        timeout = FULL_TEXT_TIMEOUT
        with (
            httpx.Client(timeout=timeout) as openalex,
            httpx.Client(timeout=timeout) as web,
            httpx.Client(timeout=timeout) as semanticscholar,
        ):
            fetcher = FullTextFetcher(
                openalex,
                web,
                self.throttles,
                self.api_key,
                europepmc=web,
                semanticscholar=semanticscholar,
                semanticscholar_key=self.semantic_scholar_key,
            )
            return fetcher.fetch(record)
