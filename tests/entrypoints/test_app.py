import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import sysrev_search.entrypoints.web.app as web
from sysrev_search.domain.protocol import Protocol
from sysrev_search.domain.record import Record
from sysrev_search.domain.sources import SourceError, SourceResult
from sysrev_search.entrypoints.web.app import create_app
from sysrev_search.services.review import ReviewStore, Searcher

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


def _run_now(fn: Callable[[], None]) -> None:
    fn()


@pytest.fixture
def store() -> ReviewStore:
    ids = iter(f"r{i}" for i in range(1, 100))
    return ReviewStore(new_id=lambda: next(ids))


@pytest.fixture
def client(store: ReviewStore) -> Iterator[TestClient]:
    searchers = {"pubmed": _searcher("pubmed", "1"), "openalex": _failing}
    with TestClient(create_app(store, searchers, _run_now)) as test_client:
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
    saved = client.post(
        f"{location}/protocol", data={**FORM, "title": "Renamed"}, follow_redirects=False
    )
    assert (saved.status_code, saved.headers["location"]) == (303, "/reviews/r1")
    review = store.get("r1")
    assert review is not None
    assert review.protocol.title == "Renamed"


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
    app = create_app(store, {"pubmed": _searcher("pubmed", "1")}, jobs.append)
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
    assert ris.headers["content-disposition"] == 'attachment; filename="sysrev-r1.ris"'
    assert ris.text.count("TY  - JOUR") == 3
    csv_text = client.get(f"{location}/export.csv").text
    assert csv_text.splitlines()[0].startswith("id,title,authors")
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
    assert "(&#34;type 2 diabetes&#34; OR T2DM) AND (HIIT)" in page
    assert "TITLE_ABS:(&#34;type 2 diabetes&#34; OR T2DM) AND TITLE_ABS:(HIIT)" in page


def test_fragments_render_with_status_200(client: TestClient) -> None:
    location = _create(client)
    statuses = [
        client.post("/protocol-form", data=FORM).status_code,
        client.post(f"{location}/search").status_code,
        client.get(f"{location}/search/status").status_code,
    ]
    assert statuses == [200, 200, 200]
