from fastapi import FastAPI

from sysrev_search.entrypoints.web import main


def test_web_app_is_wired_with_the_four_production_sources() -> None:
    assert isinstance(main.app, FastAPI)
    assert list(main.app.state.deps.sources(None).searchers) == [
        "pubmed",
        "europepmc",
        "openalex",
        "clinicaltrials",
    ]
    assert main.app.state.deps.submit == main.executor.submit
