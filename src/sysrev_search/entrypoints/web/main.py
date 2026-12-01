"""Production wiring: real HTTP clients, API keys from the environment, a thread pool.

Environment (all optional): OPENALEX_API_KEY, NCBI_API_KEY, NCBI_EMAIL.
Run: `uv run python -m sysrev_search` (or `uv run uvicorn sysrev_search.entrypoints.web.main:app`).
"""

import datetime
import os
from concurrent.futures import ThreadPoolExecutor

import httpx

from sysrev_search.adapters.clinicaltrials import search_clinicaltrials
from sysrev_search.adapters.europepmc import search_europepmc
from sysrev_search.adapters.http import Throttle
from sysrev_search.adapters.openalex import chase_openalex, search_openalex
from sysrev_search.adapters.pubmed import PubMedClient, search_pubmed
from sysrev_search.domain.api_queries import (
    build_clinicaltrials,
    build_europepmc,
    build_openalex,
)
from sysrev_search.domain.chasing import ChaseResult, Seeds
from sysrev_search.domain.protocol import Protocol
from sysrev_search.domain.query import Database, build_search
from sysrev_search.domain.sources import SourceResult
from sysrev_search.entrypoints.web.app import create_app
from sysrev_search.services.review import Chaser, ReviewStore, Searcher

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


def production_searchers() -> dict[str, Searcher]:
    openalex_key = _env("OPENALEX_API_KEY")
    ncbi_key, ncbi_email = _env("NCBI_API_KEY"), _env("NCBI_EMAIL")

    def pubmed(protocol: Protocol) -> SourceResult:
        term = build_search(protocol, Database.PUBMED).query
        with httpx.Client(timeout=TIMEOUT) as client:
            ncbi = PubMedClient(client, Throttle(0.11 if ncbi_key else 0.34), ncbi_key, ncbi_email)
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


def production_chaser() -> Chaser:
    openalex_key = _env("OPENALEX_API_KEY")

    def chase(seeds: Seeds) -> ChaseResult:
        with httpx.Client(timeout=TIMEOUT) as client:
            throttle = Throttle(OPENALEX_FILTER_INTERVAL)
            return chase_openalex(seeds, client, throttle, api_key=openalex_key)

    return chase


executor = ThreadPoolExecutor(max_workers=4)
app = create_app(ReviewStore(), production_searchers(), production_chaser(), executor.submit)
