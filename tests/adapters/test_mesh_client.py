import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from sysrev_search.adapters.http import Throttle
from sysrev_search.adapters.mesh import MeshClient, suggest_mesh
from sysrev_search.domain.mesh import free_text_synonyms
from sysrev_search.domain.sources import SourceError

FIXTURES = Path(__file__).parent.parent / "fixtures" / "api"


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeNcbi:
    def __init__(self, exact: str, relevance: str, summary: str) -> None:
        self.answers = {"exact": exact, "relevance": relevance, "summary": summary}
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("esummary.fcgi"):
            return httpx.Response(200, text=self.answers["summary"])
        key = "exact" if request.url.params["term"].endswith("[MH]") else "relevance"
        return httpx.Response(200, text=self.answers[key])

    def mesh(self, **identity: str) -> MeshClient:
        client = httpx.Client(transport=httpx.MockTransport(self.handler))
        return MeshClient(client, Throttle(0, sleep=lambda _: None), **identity)


def _recorded() -> FakeNcbi:
    return FakeNcbi(
        _fixture("mesh_esearch_exact.json"),
        _fixture("mesh_esearch_relevance.json"),
        _fixture("mesh_esummary.json"),
    )


def _esearch(*ids: str) -> str:
    return json.dumps({"esearchresult": {"idlist": list(ids)}})


def _esummary(**summaries: dict[str, Any]) -> str:
    return json.dumps({"result": {"uids": list(summaries), **summaries}})


def test_recorded_type_2_diabetes_maps_to_its_descriptor_only() -> None:
    fake = _recorded()
    [suggestion] = suggest_mesh("type 2 diabetes", fake.mesh())
    assert (suggestion.heading, suggestion.ui) == ("Diabetes Mellitus, Type 2", "D003924")
    assert suggestion.scope_note is not None
    assert suggestion.scope_note.startswith("A subclass of DIABETES MELLITUS that is not INSULIN")
    assert len(suggestion.entry_terms) == 31
    assert suggestion.entry_terms[:2] == (
        "Diabetes Mellitus, Adult-Onset",
        "Adult-Onset Diabetes Mellitus",
    )
    assert free_text_synonyms(suggestion) == (
        "Adult-Onset Diabetes Mellitus",
        "Ketosis-Resistant Diabetes Mellitus",
        "NIDDM",
        "Non-Insulin-Dependent Diabetes Mellitus",
        "Slow-Onset Diabetes Mellitus",
        "Stable Diabetes Mellitus",
        "Maturity-Onset Diabetes",
        "Maturity Onset Diabetes",
        "Maturity-Onset Diabetes Mellitus",
        "Maturity Onset Diabetes Mellitus",
        "Noninsulin-Dependent Diabetes Mellitus",
        "Noninsulin Dependent Diabetes Mellitus",
        "Type 2 Diabetes",
        "Type 2 Diabetes Mellitus",
    )


def test_requests_exact_then_relevance_then_one_summary() -> None:
    fake = _recorded()
    suggest_mesh('type 2 "diabetes"', fake.mesh(api_key="k", email="a@b.c"), limit=4)
    params = [dict(r.url.params) for r in fake.requests]
    identity = {"db": "mesh", "retmode": "json", "tool": "sysrev-search", "api_key": "k"}
    identity["email"] = "a@b.c"
    assert params == [
        {**identity, "term": '"type 2 diabetes"[MH]', "retmax": "1"},
        {**identity, "term": "type 2 diabetes", "retmax": "4"},
        {**identity, "id": "68003924,67564219"},
    ]
    assert [r.url.path.rsplit("/", 1)[1] for r in fake.requests] == [
        "esearch.fcgi",
        "esearch.fcgi",
        "esummary.fcgi",
    ]


def test_identity_omits_missing_key_and_email() -> None:
    fake = _recorded()
    suggest_mesh("type 2 diabetes", fake.mesh())
    assert {k for k in fake.requests[0].url.params if k not in {"term", "retmax"}} == {
        "db",
        "retmode",
        "tool",
    }


def test_exact_match_comes_first_and_limit_applies() -> None:
    descriptor = {"ds_recordtype": "descriptor"}
    fake = FakeNcbi(
        _esearch("3"),
        _esearch("1", "2", "3"),
        _esummary(
            **{
                "1": {**descriptor, "ds_meshterms": ["One"], "ds_meshui": "D1"},
                "2": {**descriptor, "ds_meshterms": ["Two", " Second  name "]},
                "3": {**descriptor, "ds_meshterms": ["Three"], "ds_scopenote": "  "},
            }
        ),
    )
    suggestions = suggest_mesh("x", fake.mesh(), limit=2)
    assert [(s.heading, s.ui, s.scope_note) for s in suggestions] == [
        ("Three", "", None),
        ("One", "D1", None),
    ]
    assert fake.requests[2].url.params["id"] == "3,1,2"


def test_records_without_terms_or_not_descriptors_are_skipped() -> None:
    fake = FakeNcbi(
        _esearch(),
        _esearch("1", "2", "3", "4"),
        _esummary(
            **{
                "1": {"ds_recordtype": "supplemental-record", "ds_meshterms": ["Supp"]},
                "2": {"ds_recordtype": "descriptor", "ds_meshterms": []},
                "4": {"ds_recordtype": "descriptor", "ds_meshterms": ["Kept", "Other"]},
            }
        ),
    )
    [suggestion] = suggest_mesh("x", fake.mesh())
    assert (suggestion.heading, suggestion.entry_terms) == ("Kept", ("Other",))


def test_no_ids_makes_no_summary_request() -> None:
    fake = FakeNcbi(_esearch(), _esearch(), "unused")
    assert suggest_mesh("blue light filtering lens", fake.mesh()) == []
    assert len(fake.requests) == 2


def test_blank_text_makes_no_request() -> None:
    fake = _recorded()
    assert suggest_mesh(' "[]" ', fake.mesh()) == []
    assert fake.requests == []


def test_control_characters_in_json_are_tolerated() -> None:
    summary = (
        _esummary(
            **{"1": {"ds_recordtype": "descriptor", "ds_meshterms": ["A"], "ds_scopenote": "@@"}}
        )
        .replace("@@", "line\\nnext")
        .replace("\\n", "\n")
    )
    fake = FakeNcbi(_esearch("1"), _esearch(), summary)
    [suggestion] = suggest_mesh("x", fake.mesh())
    assert suggestion.scope_note == "line next"


def test_http_error_names_mesh() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400, text="bad")))
    mesh = MeshClient(client, Throttle(0, sleep=lambda _: None))
    with pytest.raises(SourceError) as exc_info:
        suggest_mesh("x", mesh)
    assert str(exc_info.value) == "mesh: HTTP 400: bad"


def test_default_limit_is_five() -> None:
    ids = [str(i) for i in range(1, 8)]
    descriptor = {"ds_recordtype": "descriptor"}
    fake = FakeNcbi(
        _esearch(),
        _esearch(*ids),
        _esummary(**{i: {**descriptor, "ds_meshterms": [f"H{i}"]} for i in ids}),
    )
    suggestions = suggest_mesh("x", fake.mesh())
    assert fake.requests[1].url.params["retmax"] == "5"
    assert [s.heading for s in suggestions] == ["H1", "H2", "H3", "H4", "H5"]
