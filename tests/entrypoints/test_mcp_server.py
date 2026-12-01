"""End-to-end tests through a real MCP client connected in memory to the server."""

import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer

from sysrev_search.domain.chasing import ChaseResult, Seeds
from sysrev_search.domain.protocol import Protocol
from sysrev_search.domain.record import Record
from sysrev_search.domain.sources import SourceError, SourceResult
from sysrev_search.entrypoints import mcp_server
from sysrev_search.entrypoints.mcp_server import TOOL_NAMES, create_server
from sysrev_search.services.review import ReviewStore

FIXTURES = Path(__file__).parent.parent / "fixtures"
TITLE = "Supervised exercise training in adults with type 2 diabetes"
NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
PROTOCOL = {
    "title": "HIIT in T2D",
    "framework": "PICO",
    "concepts": [
        {
            "element": "Population",
            "label": "type 2 diabetes",
            "free_text": ["type 2 diabetes", "T2DM"],
            "mesh": ["Diabetes Mellitus, Type 2"],
        },
        {"element": "Intervention", "label": "HIIT", "free_text": ["HIIT"]},
    ],
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _pubmed(_: Protocol) -> SourceResult:
    records = (Record("pubmed", "1", TITLE, doi="10.1/a", pmid="11"),)
    return SourceResult("pubmed", "PUBMED Q", 5, records, ("a note",))


def _openalex(_: Protocol) -> SourceResult:
    records = (
        Record("openalex", "W1", TITLE, doi="10.1/a"),
        Record("openalex", "W2", "Another study title long enough to compare", doi="10.1/b"),
    )
    return SourceResult("openalex", "OA Q", 2, records)


def _failing(_: Protocol) -> SourceResult:
    raise SourceError("europepmc: HTTP 500: down")


def _chaser(seeds: Seeds) -> ChaseResult:
    seed = Record("seed", "W1", TITLE, doi="10.1/a")
    forward = (Record("forward", "W9", "A citing study title long enough to compare"),)
    return ChaseResult((seed,), seeds.unrecognised, (), forward, ("chase note",))


def _server() -> MCPServer:
    ids = iter(f"r{i}" for i in range(1, 50))
    store = ReviewStore(new_id=lambda: next(ids))
    searchers = {"pubmed": _pubmed, "openalex": _openalex, "europepmc": _failing}
    return create_server(store, searchers, _chaser, now=lambda: NOON)


async def _call(client: Client, tool: str, **arguments: object) -> dict[str, Any]:
    result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


async def _error(client: Client, tool: str, **arguments: object) -> str:
    result = await client.call_tool(tool, arguments)
    assert result.is_error
    text = result.content[0]
    assert text.type == "text"
    return text.text


@pytest.mark.anyio
async def test_lists_the_eight_tools_with_instructions() -> None:
    async with Client(_server()) as client:
        names = [t.name for t in (await client.list_tools()).tools]
        instructions = client.instructions
    assert names == list(TOOL_NAMES)
    assert instructions is not None
    assert instructions.startswith("Tools for the search phase of a systematic review.")


@pytest.mark.anyio
async def test_create_review_returns_strings_for_every_database() -> None:
    async with Client(_server()) as client:
        created = await _call(client, "create_review", **PROTOCOL)
    assert created["review_id"] == "r1"
    databases = [s["database"] for s in created["search_strings"]]
    assert databases == [
        "PubMed",
        "Embase (embase.com)",
        "Scopus",
        "Web of Science Core Collection",
        "Cochrane Library",
    ]
    assert created["search_strings"][0]["query"] == (
        '("Diabetes Mellitus, Type 2"[Mesh] OR "type 2 diabetes"[tiab] OR T2DM[tiab]) '
        "AND (HIIT[tiab])"
    )
    assert created["open_source_queries"]["openalex"] == {
        "search": '("type 2 diabetes" OR T2DM) AND (HIIT)',
        "filter": None,
    }


@pytest.mark.anyio
async def test_invalid_protocol_and_unknown_review_are_tool_errors() -> None:
    bad = {**PROTOCOL, "concepts": [{"element": "Population", "label": "x", "free_text": ["chi*"]}]}
    async with Client(_server()) as client:
        protocol_error = await _error(client, "create_review", **bad)
        unknown = await _error(client, "deduplicate", review_id="nope")
        framework = await _error(client, "create_review", **{**PROTOCOL, "framework": "PECO"})
    assert "truncated root 'chi' is shorter than 4 characters" in protocol_error
    assert "Unknown review_id 'nope': reviews are lost when the server restarts" in unknown
    assert "PECO" in framework


@pytest.mark.anyio
async def test_search_reports_each_source_and_isolates_failures() -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        searched = await _call(client, "search_sources", review_id="r1")
    assert searched["sources"] == {
        "pubmed": {"status": "done", "hits": 5, "retrieved": 1, "error": None, "notes": ["a note"]},
        "openalex": {"status": "done", "hits": 2, "retrieved": 2, "error": None, "notes": []},
        "europepmc": {
            "status": "failed",
            "hits": None,
            "retrieved": 0,
            "error": "europepmc: HTTP 500: down",
            "notes": [],
        },
    }
    assert (searched["identified"], searched["duplicates_removed"], searched["to_screen"]) == (
        {"pubmed": 1, "openalex": 2},
        1,
        2,
    )


@pytest.mark.anyio
async def test_search_selected_sources_and_unknown_source() -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        searched = await _call(client, "search_sources", review_id="r1", sources=["pubmed"])
        unknown = await _error(client, "search_sources", review_id="r1", sources=["scopus"])
    assert list(searched["sources"]) == ["pubmed"]
    assert unknown == (
        "Error executing tool search_sources: Unknown sources ['scopus']; "
        "choose from ['pubmed', 'openalex', 'europepmc']"
    )


@pytest.mark.anyio
async def test_import_deduplicate_and_export(tmp_path: Path) -> None:
    embase = str(FIXTURES / "embase_2records.ris")
    out = tmp_path / "records.ris"
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1", sources=["pubmed"])
        imported = await _call(
            client, "import_export", review_id="r1", path=embase, database="Embase"
        )
        deduped = await _call(client, "deduplicate", review_id="r1", sample=1)
        exported = await _call(client, "export_records", review_id="r1", path=str(out))
        again = await _error(client, "export_records", review_id="r1", path=str(out))
        csv_out = await _call(
            client, "export_records", review_id="r1", path=str(tmp_path / "r.csv"), overwrite=True
        )
    assert (imported["file"], imported["database"], imported["format"], imported["records"]) == (
        "embase_2records.ris",
        "embase",
        "ris",
        2,
    )
    assert (deduped["to_screen"], deduped["merged_groups"], len(deduped["sample"])) == (3, 0, 1)
    assert deduped["sample"][0] == {
        "id": "SRS00001",
        "title": TITLE,
        "year": None,
        "doi": "10.1/a",
        "sources": ["pubmed"],
    }
    assert exported == {"path": str(out), "records": 3}
    assert out.read_text().count("TY  - JOUR") == 3
    assert f"{out} already exists; pass overwrite=true to replace it" in again
    assert csv_out["records"] == 3


@pytest.mark.anyio
async def test_file_path_errors(tmp_path: Path) -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        relative = await _error(client, "export_records", review_id="r1", path="out.ris")
        extension = await _error(
            client, "export_records", review_id="r1", path=str(tmp_path / "x.txt")
        )
        no_dir = await _error(
            client, "export_records", review_id="r1", path=str(tmp_path / "no/x.ris")
        )
        missing = await _error(
            client, "import_export", review_id="r1", path=str(tmp_path / "none.ris"), database="x"
        )
        (tmp_path / "bad.txt").write_text("hello")
        unreadable = await _error(
            client, "import_export", review_id="r1", path=str(tmp_path / "bad.txt"), database="x"
        )
    assert "Use an absolute path, not 'out.ris'" in relative
    assert "Path must end in .ris or .csv, not '.txt'" in extension
    assert f"Folder {tmp_path / 'no'} does not exist" in no_dir
    assert f"No file at {tmp_path / 'none.ris'}" in missing
    assert "Could not import" in unreadable
    assert "Unrecognised export format" in unreadable


@pytest.mark.anyio
async def test_oversized_import_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "MAX_UPLOAD_BYTES", 3)
    (tmp_path / "big.ris").write_text("TY  - JOUR\n")
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        message = await _error(
            client, "import_export", review_id="r1", path=str(tmp_path / "big.ris"), database="x"
        )
    assert "big.ris is larger than 50 MB" in message


@pytest.mark.anyio
async def test_chase_citations_and_export_candidates(tmp_path: Path) -> None:
    included = str(FIXTURES / "embase_2records.ris")
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        before = await _error(
            client,
            "export_records",
            review_id="r1",
            path=str(tmp_path / "c.ris"),
            which="citations",
        )
        chased = await _call(
            client,
            "chase_citations",
            review_id="r1",
            identifiers=["10.1/a", "foo"],
            included_path=included,
        )
        exported = await _call(
            client,
            "export_records",
            review_id="r1",
            path=str(tmp_path / "c.ris"),
            which="citations",
        )
        no_seeds = await _error(client, "chase_citations", review_id="r1", identifiers=["foo"])
    assert "No citation search yet: call chase_citations first" in before
    assert chased == {
        "seeds_given": 2,
        "seeds_found": 1,
        "unresolved": [
            "foo",
            "Supervised exercise training in adults with type 2 diabetes: a randomised trial",
        ],
        "cited_by_included": 0,
        "citing_included": 1,
        "new_records": 1,
        "notes": ["chase note"],
    }
    assert exported["records"] == 1
    assert "Give at least one DOI or PMID of an included study" in no_seeds


@pytest.mark.anyio
async def test_failed_chase_is_a_tool_error() -> None:
    def failing(_: Seeds) -> ChaseResult:
        raise SourceError("openalex: HTTP 500: boom")

    server = create_server(ReviewStore(new_id=lambda: "r1"), {}, failing)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        message = await _error(client, "chase_citations", review_id="r1", identifiers=["10.1/a"])
    assert "openalex: HTTP 500: boom" in message


@pytest.mark.anyio
async def test_prisma_report_returned_and_written(tmp_path: Path) -> None:
    md, svg = tmp_path / "report.md", tmp_path / "flow.svg"
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1", sources=["pubmed"])
        report = await _call(
            client, "prisma_report", review_id="r1", markdown_path=str(md), svg_path=str(svg)
        )
        only_text = await _call(client, "prisma_report", review_id="r1")
    assert report["markdown"].startswith("# Search report: HIIT in T2D\n")
    assert (
        "| PubMed | NCBI E-utilities API, searched by sysrev-search | 2026-12-01 | 5 | 1 |"
        in report["markdown"]
    )
    assert report["written"] == [str(md), str(svg)]
    assert md.read_text() == report["markdown"]
    assert svg.read_text().startswith("<svg ")
    assert only_text["written"] == []


@pytest.mark.anyio
async def test_check_known_studies() -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        check = await _call(
            client,
            "check_known_studies",
            review_id="r1",
            identifiers=["10.1/b", "PMID:11", "99", "x"],
        )
        none = await _error(client, "check_known_studies", review_id="r1", identifiers=["x"])
    assert check == {
        "known": 3,
        "found": 2,
        "recall": pytest.approx(2 / 3),
        "missing": ["99"],
        "unrecognised": ["x"],
    }
    assert "Give at least one DOI or PMID" in none


def test_main_loads_env_and_runs_stdio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs: list[str] = []
    monkeypatch.setattr(
        MCPServer, "run", lambda self, transport="stdio", **_: runs.append(transport)
    )
    monkeypatch.delenv("SYSREV_MCP_TEST", raising=False)
    env = tmp_path / ".env"
    env.write_text("SYSREV_MCP_TEST=loaded\n")
    mcp_server.main(env)
    assert (runs, os.environ["SYSREV_MCP_TEST"]) == (["stdio"], "loaded")
    monkeypatch.delenv("SYSREV_MCP_TEST")


def test_main_keeps_http_request_logs_quiet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # httpx logs full URLs at INFO, and NCBI only accepts its API key in the URL.
    monkeypatch.setattr(MCPServer, "run", lambda self, transport="stdio", **_: None)
    logging.getLogger("httpx").setLevel(logging.NOTSET)
    mcp_server.main(tmp_path / "absent.env")
    assert logging.getLogger("httpx").level == logging.WARNING
