import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import litpilot.entrypoints.web.app as web
from litpilot import __version__
from litpilot.domain.chasing import ChaseResult, Seeds
from litpilot.domain.mesh import MeshSuggestion
from litpilot.domain.protocol import Protocol
from litpilot.domain.record import Record
from litpilot.domain.sources import SourceError, SourceResult
from litpilot.entrypoints.web.app import create_app
from litpilot.services.review import ApiKeys, ReviewStore, Searcher, Sources

FIXTURES = Path(__file__).parent.parent / "fixtures"
TITLE = "Supervised exercise training in adults with type 2 diabetes"
FORM = {
    "title": "HIIT in T2D",
    "framework": "PICO",
    "c0_element": "Population",
    "c0_label": "type 2 diabetes",
    "c0_free_text": "type 2 diabetes\nT2DM",
    "c0_mesh": "Diabetes Mellitus, Type 2",
    "c1_element": "Intervention",
    "c1_label": "HIIT",
    "c1_free_text": "HIIT",
}
PUBMED_STRING = (
    '("Diabetes Mellitus, Type 2"[Mesh] OR "type 2 diabetes"[tiab] OR T2DM[tiab]) AND (HIIT[tiab])'
)


def _searcher(source: str, *ids: str) -> Searcher:
    def search(_: Protocol) -> SourceResult:
        records = tuple(Record(source, i, TITLE, doi=f"10.1/{i}") for i in ids)
        return SourceResult(source, "q", len(ids), records, ("a note",))

    return search


def _failing(_: Protocol) -> SourceResult:
    raise SourceError("openalex: 584 results need a free API key")


T2D = MeshSuggestion(
    heading="Diabetes Mellitus, Type 2",
    ui="D003924",
    scope_note="A subclass of DIABETES MELLITUS that is not INSULIN-responsive.",
    entry_terms=("Diabetes Mellitus, Adult-Onset", "NIDDM", "Type 2 Diabetes", "T2DM"),
)
HIIT = MeshSuggestion(
    heading="High-Intensity Interval Training",
    ui="D000072696",
    scope_note=None,
    entry_terms=("Sprint Interval Training",),
)
SUGGESTIONS = {"type 2 diabetes": [T2D], "HIIT": [HIIT, T2D]}


def _suggest(text: str) -> list[MeshSuggestion]:
    if text == "fail":
        raise SourceError("mesh: HTTP 500: boom")
    return SUGGESTIONS.get(text, [])


def _chaser(seeds: Seeds) -> ChaseResult:
    seed = Record("seed", "W1", TITLE, doi="10.1/1")
    backward = (
        Record("backward", "W2", "A cited study that is long enough to compare", doi="10.1/2"),
        Record("backward", "W3", TITLE, doi="10.1/1"),
    )
    forward = (Record("forward", "W4", "A citing study that is long enough to compare"),)
    unresolved = (*seeds.pmids, *seeds.unrecognised)
    return ChaseResult((seed,), unresolved, backward, forward, ("a chase note",))


def _fixed(sources: Sources) -> Callable[[ApiKeys], Sources]:
    """The same sources whatever OpenAlex key the user gives."""
    return lambda _key: sources


def _run_now(fn: Callable[[], None]) -> None:
    fn()


@pytest.fixture
def store() -> ReviewStore:
    ids = iter(f"r{i}" for i in range(1, 100))
    return ReviewStore(new_id=lambda: next(ids))


@pytest.fixture
def client(store: ReviewStore) -> Iterator[TestClient]:
    searchers = {"pubmed": _searcher("pubmed", "1"), "openalex": _failing}
    with TestClient(
        create_app(store, _fixed(Sources(searchers, _chaser, _suggest)), _run_now)
    ) as test_client:
        yield test_client


def _create(client: TestClient) -> str:
    response = client.post("/reviews", data=FORM, follow_redirects=False)
    assert response.status_code == 303
    return response.headers["location"]


# ------------------------------------------------------------------- protocol form


def test_home_shows_blank_pico_form(client: TestClient) -> None:
    page = client.get("/").text
    assert 'action="/reviews"' in page
    assert 'name="c1_element"' in page
    assert 'name="c2_element"' not in page


def test_static_stylesheet_is_served(client: TestClient) -> None:
    response = client.get("/static/style.css")
    assert (response.status_code, response.headers["content-type"]) == (
        200,
        "text/css; charset=utf-8",
    )


def test_form_fragment_adds_and_removes_concepts_keeping_values(client: TestClient) -> None:
    added = client.post("/protocol-form?add=1", data=FORM).text
    assert 'name="c2_element"' in added
    assert 'value="HIIT in T2D"' in added
    assert "<option selected>Comparator</option>" in added
    removed = client.post("/protocol-form?remove=0", data=FORM).text
    assert 'name="c1_element"' not in removed
    assert 'value="HIIT"' in removed


def test_form_fragment_keeps_edit_action(client: TestClient) -> None:
    page = client.post("/protocol-form", data={**FORM, "_action": "/reviews/r9/protocol"}).text
    assert 'action="/reviews/r9/protocol"' in page


def test_framework_change_updates_element_options(client: TestClient) -> None:
    page = client.post("/protocol-form", data={**FORM, "framework": "SPIDER"}).text
    assert "<option>Phenomenon of Interest</option>" in page
    assert "Intervention</option>" not in page
    picoc = client.post("/protocol-form", data={**FORM, "framework": "PICOC"}).text
    assert '<option value="PICOC" selected>PICOC</option>' in picoc
    assert "<option>Context</option>" in picoc


def test_create_review_redirects_and_shows_strings(client: TestClient) -> None:
    location = _create(client)
    assert location == "/reviews/r1"
    page = client.get(location).text
    assert "HIIT in T2D" in page
    assert PUBMED_STRING.replace('"', "&#34;") in page


def test_invalid_protocol_is_redisplayed_with_message(client: TestClient) -> None:
    response = client.post("/reviews", data={**FORM, "c1_free_text": "chi*"})
    assert response.status_code == 422
    assert "truncated root &#39;chi&#39; is shorter than 4 characters" in response.text
    assert 'value="HIIT in T2D"' in response.text


def test_unknown_review_is_404(client: TestClient) -> None:
    response = client.get("/reviews/nope")
    assert (response.status_code, response.json()["detail"]) == (
        404,
        "Review not found (reviews are lost when the server restarts)",
    )


def test_edit_and_save_protocol(client: TestClient, store: ReviewStore) -> None:
    location = _create(client)
    edit = client.get(f"{location}/edit").text
    assert 'action="/reviews/r1/protocol"' in edit
    assert "Diabetes Mellitus, Type 2</textarea>" in edit
    assert '<input name="reason" value="" required' in edit
    saved = client.post(
        f"{location}/protocol",
        data={**FORM, "title": "Renamed", "reason": "Clearer title"},
        follow_redirects=False,
    )
    assert (saved.status_code, saved.headers["location"]) == (303, "/reviews/r1")
    review = store.get("r1")
    assert review is not None
    assert (review.protocol.title, review.protocol_version) == ("Renamed", 2)
    assert review.protocol_amendments[0].reason == "Clearer title"


def test_saving_a_protocol_needs_a_reason(client: TestClient) -> None:
    location = _create(client)
    response = client.post(f"{location}/protocol", data={**FORM, "title": "Renamed"})
    assert response.status_code == 422
    assert "Give the reason for changing the protocol" in response.text
    assert "Edit protocol" in response.text


def test_the_new_review_form_asks_for_no_reason(client: TestClient) -> None:
    assert 'name="reason"' not in client.get("/").text


def test_save_invalid_protocol_shows_edit_form(client: TestClient) -> None:
    location = _create(client)
    response = client.post(f"{location}/protocol", data={**FORM, "year_from": "abc"})
    assert response.status_code == 422
    assert "First year must be a year such as 2010" in response.text
    assert "Edit protocol" in response.text


def test_download_and_reload_protocol(client: TestClient) -> None:
    location = _create(client)
    download = client.get(f"{location}/protocol.json")
    assert download.headers["content-disposition"] == 'attachment; filename="protocol.json"'
    data = download.json()
    assert (data["title"], [c["label"] for c in data["concepts"]]) == (
        "HIIT in T2D",
        ["type 2 diabetes", "HIIT"],
    )
    files = {"file": ("protocol.json", json.dumps(data).encode(), "application/json")}
    reloaded = client.post("/reviews/load", files=files, follow_redirects=False)
    assert reloaded.headers["location"] == "/reviews/r2"
    assert client.get("/reviews/r2/protocol.json").json() == data


@pytest.mark.parametrize("content", [b"not json", b'{"title": "x"}'])
def test_load_invalid_protocol(client: TestClient, content: bytes) -> None:
    response = client.post("/reviews/load", files={"file": ("p.json", content, "application/json")})
    assert response.status_code == 422
    assert "Could not load p.json:" in response.text


# --------------------------------------------------------------------------- search


def test_search_shows_status_and_results(client: TestClient) -> None:
    location = _create(client)
    fragment = client.post(f"{location}/search").text
    assert '<span class="status done">done</span>' in fragment
    assert "openalex: 584 results need a free API key" in fragment
    assert "a note" in fragment
    assert 'id="results" hx-swap-oob="true"' in fragment
    assert "hx-trigger" not in fragment
    status = client.get(f"{location}/search/status").text
    assert "Search again" in status


def test_running_search_polls(store: ReviewStore) -> None:
    jobs: list[Callable[[], None]] = []
    app = create_app(
        store, _fixed(Sources({"pubmed": _searcher("pubmed", "1")}, _chaser, _suggest)), jobs.append
    )
    with TestClient(app) as test_client:
        location = _create(test_client)
        fragment = test_client.post(f"{location}/search").text
    assert 'hx-trigger="every 2s"' in fragment
    assert "hx-swap-oob" not in fragment


def test_review_page_does_not_duplicate_results_section(client: TestClient) -> None:
    location = _create(client)
    client.post(f"{location}/search")
    page = client.get(location).text
    assert page.count('id="results"') == 1


# ---------------------------------------------------------------- imports, exports


def _upload(client: TestClient, location: str, name: str, source: str) -> int:
    content = (FIXTURES / name).read_bytes()
    response = client.post(
        f"{location}/imports",
        files={"file": (name, content, "text/plain")},
        data={"source": source},
        follow_redirects=False,
    )
    return response.status_code


def test_import_then_export(client: TestClient) -> None:
    location = _create(client)
    assert _upload(client, location, "embase_2records.ris", "embase") == 303
    assert _upload(client, location, "scopus_3records.csv", "scopus") == 303
    page = client.get(location).text
    assert "<td>scopus_3records.csv</td><td>scopus</td><td>scopus_csv</td>" in page
    ris = client.get(f"{location}/export.ris")
    assert ris.headers["content-disposition"] == 'attachment; filename="litpilot-r1.ris"'
    assert ris.text.count("TY  - JOUR") == 3
    csv_text = client.get(f"{location}/export.csv").text
    assert csv_text.splitlines()[0].startswith("id,record_id,title,authors")
    assert len(csv_text.splitlines()) == 4


def test_unreadable_import_shows_error(client: TestClient) -> None:
    location = _create(client)
    response = client.post(
        f"{location}/imports",
        files={"file": ("x.txt", b"hello", "text/plain")},
        data={"source": "wos"},
    )
    assert response.status_code == 422
    assert "Could not import x.txt: Unrecognised export format" in response.text


def test_oversized_import_is_refused(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web, "MAX_UPLOAD_BYTES", 10)
    location = _create(client)
    response = client.post(
        f"{location}/imports",
        files={"file": ("big.ris", b"x" * 11, "text/plain")},
        data={"source": "wos"},
    )
    assert (response.status_code, "big.ris is larger than 50 MB" in response.text) == (422, True)


def test_import_at_size_limit_is_parsed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = b"TY  - JOUR\nTI  - T\nER  - \n"
    monkeypatch.setattr(web, "MAX_UPLOAD_BYTES", len(body))
    location = _create(client)
    response = client.post(
        f"{location}/imports",
        files={"file": ("ok.ris", body, "text/plain")},
        data={"source": "wos"},
        follow_redirects=False,
    )
    assert response.status_code == 303


def test_unknown_export_format_is_404(client: TestClient) -> None:
    location = _create(client)
    assert client.get(f"{location}/export.xml").status_code == 404


# ------------------------------------------------------------- mutation-testing gaps


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_api_documentation_is_not_exposed(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 404


def test_pages_render_with_status_200(client: TestClient) -> None:
    home = client.get("/")
    location = _create(client)
    review = client.get(location)
    edit = client.get(f"{location}/edit")
    assert [home.status_code, review.status_code, edit.status_code] == [200, 200, 200]
    assert "Search phase of a systematic review, in one place" in home.text
    assert "Search phase of a systematic review" not in edit.text


def test_review_page_shows_open_source_queries(client: TestClient) -> None:
    page = client.get(_create(client)).text
    assert (
        "title_abstract_keywords.search.exact:&#34;type 2 diabetes&#34;|T2DM,"
        "title_abstract_keywords.search.exact:HIIT" in page
    )
    assert "TITLE_ABS:(&#34;type 2 diabetes&#34; OR T2DM) AND TITLE_ABS:(HIIT)" in page


def test_fragments_render_with_status_200(client: TestClient) -> None:
    location = _create(client)
    statuses = [
        client.post("/protocol-form", data=FORM).status_code,
        client.post(f"{location}/search").status_code,
        client.get(f"{location}/search/status").status_code,
    ]
    assert statuses == [200, 200, 200]


# ---------------------------------------------------------------- citation searching


def test_review_page_has_citation_section(client: TestClient) -> None:
    page = client.get(_create(client)).text
    assert "5. Citation searching" in page
    assert 'hx-post="/reviews/r1/chase"' in page
    assert 'id="chase-status"' in page


def test_chase_from_pasted_identifiers(client: TestClient) -> None:
    location = _create(client)
    fragment = client.post(f"{location}/chase", data={"seeds_text": "10.1/1\n999\nfoo"}).text
    assert "1 of 2 included studies found in OpenAlex." in fragment
    assert "<li>999</li><li>foo</li>" in fragment
    assert "a chase note" in fragment
    numbers = ["2</span> cited by", "1</span> citing", "1</span> already", "2</span> new records"]
    assert all(f'<span class="big">{n}' in fragment for n in numbers)
    ris = client.get(f"{location}/citations.ris")
    assert ris.headers["content-disposition"] == 'attachment; filename="litpilot-r1-citations.ris"'
    assert ris.text.count("TY  - JOUR") == 2
    assert client.get(f"{location}/chase/status").status_code == 200


def test_chase_from_uploaded_export(client: TestClient) -> None:
    location = _create(client)
    content = (FIXTURES / "embase_2records.ris").read_bytes()
    fragment = client.post(
        f"{location}/chase", files={"file": ("included.ris", content, "text/plain")}
    ).text
    # embase fixture: one record with a DOI, one with only a title.
    assert "1 of 1 included studies found in OpenAlex." in fragment
    assert (
        "Supervised exercise training in adults with type 2 diabetes: a randomised trial"
        in fragment
    )


@pytest.mark.parametrize(
    ("data", "files", "message"),
    [
        ({"seeds_text": "foo"}, None, "Give at least one DOI or PMID of an included study"),
        ({}, None, "Give at least one DOI or PMID of an included study"),
        ({}, {"file": ("x.txt", b"hello", "text/plain")}, "Unrecognised export format"),
    ],
)
def test_chase_input_errors_are_shown_in_the_fragment(
    client: TestClient, data: dict[str, str], files: dict[str, Any] | None, message: str
) -> None:
    location = _create(client)
    response = client.post(f"{location}/chase", data=data, files=files)
    assert (response.status_code, message in response.text) == (200, True)


def test_oversized_seed_file_is_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(web, "MAX_UPLOAD_BYTES", 10)
    location = _create(client)
    response = client.post(
        f"{location}/chase", files={"file": ("big.ris", b"x" * 11, "text/plain")}
    )
    assert "big.ris is larger than 50 MB" in response.text


def test_running_chase_polls_and_disables_button(store: ReviewStore) -> None:
    jobs: list[Callable[[], None]] = []
    app = create_app(store, _fixed(Sources({}, _chaser, _suggest)), jobs.append)
    with TestClient(app) as test_client:
        location = _create(test_client)
        fragment = test_client.post(f"{location}/chase", data={"seeds_text": "10.1/1"}).text
        page = test_client.get(location).text
    assert 'hx-get="/reviews/r1/chase/status" hx-trigger="every 2s"' in fragment
    assert "Searching the citations of 1 included studies" in fragment
    assert "Search citations</button>" in page
    assert "disabled>Search citations" in page


def test_failed_chase_shows_error(store: ReviewStore) -> None:
    def failing(_: Seeds) -> ChaseResult:
        raise SourceError("openalex: HTTP 500: boom")

    with TestClient(
        create_app(store, _fixed(Sources({}, failing, _suggest)), _run_now)
    ) as test_client:
        location = _create(test_client)
        fragment = test_client.post(f"{location}/chase", data={"seeds_text": "10.1/1"}).text
    assert "openalex: HTTP 500: boom" in fragment


def test_citation_export_before_any_chase_is_empty(client: TestClient) -> None:
    location = _create(client)
    assert client.get(f"{location}/citations.ris").text == ""
    assert client.get(f"{location}/citations.csv").text.count("\n") == 1
    assert client.get(f"{location}/citations.xml").status_code == 404


def test_citation_results_survive_a_page_reload(client: TestClient) -> None:
    location = _create(client)
    client.post(f"{location}/chase", data={"seeds_text": "10.1/1"})
    page = client.get(location).text
    assert '<span class="big">2</span> new records to screen' in page


def test_download_content_types_and_unknown_format_message(client: TestClient) -> None:
    location = _create(client)
    client.post(f"{location}/chase", data={"seeds_text": "10.1/1"})
    types = [
        client.get(f"{location}/{name}").headers["content-type"]
        for name in ("export.ris", "export.csv", "citations.ris", "citations.csv")
    ]
    assert types == [
        "application/x-research-info-systems",
        "text/csv; charset=utf-8",
        "application/x-research-info-systems",
        "text/csv; charset=utf-8",
    ]
    unknown = client.get(f"{location}/citations.xml")
    assert unknown.json() == {"detail": "Unknown export format"}


# ----------------------------------------------------------------- PRISMA-S report


def test_report_and_diagram_downloads(store: ReviewStore) -> None:
    fixed = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
    app = create_app(
        store,
        _fixed(Sources({"pubmed": _searcher("pubmed", "1")}, _chaser, _suggest)),
        _run_now,
        now=lambda: fixed,
    )
    with TestClient(app) as test_client:
        location = _create(test_client)
        test_client.post(f"{location}/search")
        report = test_client.get(f"{location}/report.md")
        diagram = test_client.get(f"{location}/prisma.svg")
        page = test_client.get(location).text
    assert report.headers["content-disposition"] == 'attachment; filename="litpilot-r1-prisma-s.md"'
    assert report.headers["content-type"] == "text/markdown; charset=utf-8"
    assert report.text.startswith(
        f"# Search report: HIIT in T2D\n\nGenerated by litpilot {__version__} on"
    )
    assert "on 2026-11-02, following the PRISMA-S checklist" in report.text
    assert (
        "| PubMed | NCBI E-utilities API, searched by litpilot | 2026-11-02 | 1 | 1 |"
        in report.text
    )
    assert (diagram.headers["content-type"], diagram.headers["cache-control"]) == (
        "image/svg+xml",
        "no-store",
    )
    assert "Records identified from databases (n = 1)" in diagram.text
    assert 'href="/reviews/r1/report.md"' in page
    assert '<img class="flow" src="/reviews/r1/prisma.svg"' in page


def test_report_of_empty_review(client: TestClient) -> None:
    location = _create(client)
    report = client.get(f"{location}/report.md").text
    assert "| **Total from databases** | **0** |" in report
    assert "report.md" not in client.get(location).text


def test_report_of_unknown_review_is_404(client: TestClient) -> None:
    assert client.get("/reviews/nope/report.md").status_code == 404
    assert client.get("/reviews/nope/prisma.svg").status_code == 404


def test_review_page_shows_registry_query_and_search_button(client: TestClient) -> None:
    page = client.get(_create(client)).text
    assert "<strong>ClinicalTrials.gov</strong> (trial registry, all fields)" in page
    assert "AREA[ConditionMeshTerm]&#34;Diabetes Mellitus, Type 2&#34;" in page
    assert "Search the open sources" in page
    assert "<strong>Semantic Scholar</strong> (title and abstract)" in page
    assert "<strong>arXiv</strong> (title and abstract, preprints)" in page
    assert "(&#34;type 2 diabetes&#34; | T2DM) + (HIIT)" in page
    assert "(ti:HIIT OR abs:HIIT)" in page


def test_review_page_shows_registry_word_forms_of_truncated_terms(client: TestClient) -> None:
    form = {**FORM, "c0_free_text": "diabet*", "c0_mesh": "", "c1_free_text": "hiit*"}
    page = client.get(
        client.post("/reviews", data=form, follow_redirects=False).headers["location"]
    ).text
    assert "(diabet OR diabete OR diabets OR diabetes OR diabety OR diabetic" in page
    assert "(no searchable term)" not in page


# ------------------------------------------------------------- MeSH suggestions


def _suggest_form(**changes: str) -> dict[str, str]:
    return {**FORM, **changes}


def test_form_has_a_suggestion_button_and_target_per_concept(client: TestClient) -> None:
    page = client.get("/").text
    assert 'hx-post="/suggest?concept=0"' in page
    assert 'hx-post="/suggest?concept=1"' in page
    assert 'id="suggestions-1"' in page
    assert '<script src="/static/app.js" defer></script>' in page


def test_suggestions_offer_heading_and_new_synonyms_only(client: TestClient) -> None:
    response = client.post(
        "/suggest?concept=0", data=_suggest_form(c0_mesh="", c0_free_text="t2dm")
    )
    assert response.status_code == 200
    html = response.text
    assert 'data-target="c0_mesh" data-term="Diabetes Mellitus, Type 2"' in html
    assert 'data-target="c0_free_text" data-term="NIDDM"' in html
    assert 'data-target="c0_free_text" data-term="Type 2 Diabetes"' in html
    # Inverted forms are useless in title/abstract; T2DM is already a free-text term.
    assert "Adult-Onset" not in html
    assert 'data-term="T2DM"' not in html
    assert "D003924" in html
    assert "A subclass of DIABETES MELLITUS" in html


def test_heading_already_in_protocol_is_shown_as_added(client: TestClient) -> None:
    html = client.post("/suggest?concept=0", data=_suggest_form()).text
    assert 'data-term="Diabetes Mellitus, Type 2" disabled' in html


def test_suggestions_use_the_requested_concept(client: TestClient) -> None:
    html = client.post("/suggest?concept=1", data=_suggest_form()).text
    assert 'data-target="c1_mesh" data-term="High-Intensity Interval Training"' in html
    assert 'data-target="c1_free_text" data-term="Sprint Interval Training"' in html
    assert 'data-target="c1_mesh" data-term="Diabetes Mellitus, Type 2"' in html
    assert "c0_" not in html


def test_blank_label_falls_back_to_the_first_free_text_term(client: TestClient) -> None:
    html = client.post(
        "/suggest?concept=0", data=_suggest_form(c0_label=" ", c0_free_text="\nHIIT\nx")
    ).text
    assert 'data-term="High-Intensity Interval Training"' in html


def test_nothing_to_look_up(client: TestClient) -> None:
    html = client.post("/suggest?concept=0", data=_suggest_form(c0_label="", c0_free_text="")).text
    assert "Type a label or a free-text term first" in html
    assert "data-term" not in html


def test_no_heading_found(client: TestClient) -> None:
    html = client.post("/suggest?concept=0", data=_suggest_form(c0_label="blue light")).text
    assert "No MeSH heading found for" in html
    assert "blue light" in html


def test_suggestion_error_is_shown_in_the_fragment(client: TestClient) -> None:
    response = client.post("/suggest?concept=0", data=_suggest_form(c0_label="fail"))
    assert response.status_code == 200
    assert "mesh: HTTP 500: boom" in response.text


def test_script_is_served(client: TestClient) -> None:
    response = client.get("/static/app.js")
    assert response.status_code == 200
    assert "chip.dataset.target" in response.text


# ------------------------------------------------- per-user OpenAlex API key


class KeyedSources:
    """Records the OpenAlex key each request asked for."""

    def __init__(self) -> None:
        self.keys: list[ApiKeys] = []

    def __call__(self, key: ApiKeys) -> Sources:
        self.keys.append(key)
        return Sources({"openalex": _searcher("openalex", "1")}, _chaser, _suggest)


def test_review_page_has_a_key_field_sent_with_search_and_chase(client: TestClient) -> None:
    page = client.get(_create(client)).text
    assert '<input type="password" id="openalex-key" name="openalex_key"' in page
    assert 'id="semantic-scholar-key" name="semantic_scholar_key"' in page
    assert 'hx-include="#openalex-key, #semantic-scholar-key"' in page
    assert 'hx-encoding="multipart/form-data" hx-include="#openalex-key"' in page


def test_search_and_chase_use_the_key_the_user_gave(store: ReviewStore) -> None:
    keyed = KeyedSources()
    with TestClient(create_app(store, keyed, _run_now)) as test_client:
        url = _create(test_client)
        searched = test_client.post(
            f"{url}/search",
            data={"openalex_key": " user-key ", "semantic_scholar_key": "s2-user-key"},
        )
        chased = test_client.post(
            f"{url}/chase", data={"seeds_text": "10.1/1", "openalex_key": "user-key"}
        )
        page = test_client.get(url).text
    assert keyed.keys == [ApiKeys("user-key", "s2-user-key"), ApiKeys(openalex="user-key")]
    # The key is never sent back to the browser nor kept with the review.
    for html in (searched.text, chased.text, page):
        assert "user-key" not in html
        assert "s2-user-key" not in html
    review = store.get("r1")
    assert review is not None
    assert "user-key" not in json.dumps(review.protocol.to_dict())


def test_blank_key_falls_back_to_the_server_settings(store: ReviewStore) -> None:
    keyed = KeyedSources()
    with TestClient(create_app(store, keyed, _run_now)) as test_client:
        url = _create(test_client)
        test_client.post(f"{url}/search", data={"openalex_key": "  "})
        test_client.post(f"{url}/search")
        test_client.post(f"{url}/chase", data={"seeds_text": "10.1/1"})
        test_client.post("/suggest?concept=0", data=FORM)
    assert keyed.keys == [ApiKeys()] * 4


def test_script_remembers_the_key_in_this_browser_only(client: TestClient) -> None:
    script = client.get("/static/app.js").text
    assert "localStorage.setItem(name, field.value.trim())" in script


def test_search_shows_a_source_warning(store: ReviewStore) -> None:
    def warned(_: Protocol) -> SourceResult:
        record = Record("pubmed", "1", TITLE, doi="10.1/1")
        return SourceResult("pubmed", "q", 1, (record,), (), ("PubMed ignored x",))

    sources = Sources({"pubmed": warned}, _chaser, _suggest)
    with TestClient(create_app(store, _fixed(sources), _run_now)) as test_client:
        fragment = test_client.post(f"{_create(test_client)}/search").text
    assert '<div class="warning-text">Warning: PubMed ignored x</div>' in fragment


def test_review_page_shows_open_source_warnings_outside_the_folded_queries(
    client: TestClient,
) -> None:
    form = {**FORM, "c1_free_text": "grown-up*"}
    page = client.get(
        client.post("/reviews", data=form, follow_redirects=False).headers["location"]
    ).text
    openalex = (
        "Warning (OpenAlex): Truncated term &#39;grown-up*&#39; searched without truncation "
        "as &#39;grown-up&#39;"
    )
    registry = "Warning (ClinicalTrials.gov): HIIT: 1 of 1 free-text terms rely on truncation"
    folded = page.index("<summary>Queries sent</summary>")
    assert page.index("<h2>2. Search open sources") < page.index(openalex) < folded
    assert page.index(openalex) < page.index(registry) < folded


def test_review_page_without_warnings_shows_none(client: TestClient) -> None:
    page = client.get(
        client.post("/reviews", data=FORM, follow_redirects=False).headers["location"]
    ).text
    assert "Warning (" not in page
