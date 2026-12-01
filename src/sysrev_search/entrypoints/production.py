"""Production wiring shared by the entry points: real HTTP clients and API keys.

Environment (all optional): OPENALEX_API_KEY, NCBI_API_KEY, NCBI_EMAIL. An OpenAlex key
given by a user (web interface) takes precedence over OPENALEX_API_KEY.
"""

import datetime
import os

import httpx

from sysrev_search.adapters.clinicaltrials import search_clinicaltrials
from sysrev_search.adapters.europepmc import search_europepmc
from sysrev_search.adapters.http import Throttle
from sysrev_search.adapters.mesh import MeshClient, suggest_mesh
from sysrev_search.adapters.openalex import chase_openalex, search_openalex
from sysrev_search.adapters.pubmed import PubMedClient, search_pubmed
from sysrev_search.domain.api_queries import (
    build_clinicaltrials,
    build_europepmc,
    build_openalex,
)
from sysrev_search.domain.chasing import ChaseResult, Seeds
from sysrev_search.domain.mesh import MeshSuggestion
from sysrev_search.domain.protocol import Protocol
from sysrev_search.domain.query import Database, build_search
from sysrev_search.domain.sources import SourceResult
from sysrev_search.services.review import Chaser, Searcher, Sources, Suggester

TIMEOUT = 60.0
# OpenAlex allows 2 requests/s for searches with more than 5 boolean operators (most
# protocols) and 30/s for filter-only requests such as citation searching.
OPENALEX_SEARCH_INTERVAL = 0.5
OPENALEX_FILTER_INTERVAL = 0.05
# ClinicalTrials.gov's rate limit is not stated in its API docs (not verified); stay
# under about 50 requests a minute.
CLINICALTRIALS_INTERVAL = 1.3


def _env(name: str) -> str | None:
    return os.environ.get(name) or None


def production_searchers(openalex_key: str | None = None) -> dict[str, Searcher]:
    openalex_key = openalex_key or _env("OPENALEX_API_KEY")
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

    return {
        "pubmed": pubmed,
        "europepmc": europepmc,
        "openalex": openalex,
        "clinicaltrials": clinicaltrials,
    }


def production_chaser(openalex_key: str | None = None) -> Chaser:
    openalex_key = openalex_key or _env("OPENALEX_API_KEY")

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


def production_sources(openalex_key: str | None = None) -> Sources:
    """Real sources; openalex_key (a user's own key) overrides OPENALEX_API_KEY."""
    return Sources(
        production_searchers(openalex_key),
        production_chaser(openalex_key),
        production_suggester(),
    )
