from fastapi import FastAPI

from sysrev_search.entrypoints.web import main
from sysrev_search.services.review import ApiKeys


def test_web_app_is_wired_with_the_six_production_sources() -> None:
    assert isinstance(main.app, FastAPI)
    assert list(main.app.state.deps.sources(ApiKeys()).searchers) == [
        "pubmed",
        "europepmc",
        "openalex",
        "clinicaltrials",
        "semanticscholar",
        "arxiv",
    ]
    assert main.app.state.deps.submit == main.executor.submit
