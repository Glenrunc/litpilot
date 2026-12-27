"""End-to-end tests through a real MCP client connected in memory to the server."""

import csv
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pdf_maker import make_pdf

from litpilot import __version__
from litpilot.adapters.full_text import MAX_PDF_BYTES
from litpilot.adapters.review_files import ReviewFiles
from litpilot.domain.chasing import ChaseResult, Seeds
from litpilot.domain.dedup import VERSION_RULE
from litpilot.domain.extraction import FormField
from litpilot.domain.mesh import MeshSuggestion
from litpilot.domain.protocol import Protocol
from litpilot.domain.record import Record
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceError, SourceResult
from litpilot.entrypoints import mcp_server
from litpilot.entrypoints.mcp_server import TOOL_NAMES, create_server
from litpilot.entrypoints.mcp_tools import common
from litpilot.entrypoints.mcp_tools.common import ToolContext
from litpilot.entrypoints.mcp_tools.extraction import FieldInput
from litpilot.entrypoints.mcp_tools.screening import ScreeningInput
from litpilot.services.review import (
    FullTextInfo,
    JobError,
    Review,
    ReviewStore,
    ReviewSummary,
    SearchStatus,
    Sources,
    SourceSearch,
    TextKind,
)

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


@pytest.fixture(autouse=True)
def _no_reviews_in_the_real_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main() saves reviews under XDG_DATA_HOME: keep test reviews out of the user's."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))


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


T2D = MeshSuggestion(
    heading="Diabetes Mellitus, Type 2",
    ui="D003924",
    scope_note="A subclass of DIABETES MELLITUS.",
    entry_terms=("Diabetes Mellitus, Adult-Onset", "NIDDM", "Type 2 Diabetes", "T2DM"),
)


def _suggest(text: str) -> list[MeshSuggestion]:
    if text == "fail":
        raise SourceError("mesh: HTTP 500: boom")
    return [T2D] if text == "type 2 diabetes" else []


def _chaser(seeds: Seeds) -> ChaseResult:
    seed = Record("seed", "W1", TITLE, doi="10.1/a")
    forward = (Record("forward", "W9", "A citing study title long enough to compare"),)
    return ChaseResult((seed,), seeds.unrecognised, (), forward, ("chase note",))


def _no_run(self: MCPServer, transport: str = "stdio", **_: object) -> None:
    """Stands in for MCPServer.run: main() must not start a real stdio server."""


def _run_now(job: Callable[[], None]) -> None:
    job()


def _server() -> MCPServer:
    ids = iter(f"r{i}" for i in range(1, 50))
    store = ReviewStore(new_id=lambda: next(ids))
    searchers = {"pubmed": _pubmed, "openalex": _openalex, "europepmc": _failing}
    return create_server(
        store, Sources(searchers, _chaser, _suggest), now=lambda: NOON, submit=_run_now
    )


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
async def test_lists_the_thirty_four_tools_with_instructions() -> None:
    async with Client(_server()) as client:
        names = [t.name for t in (await client.list_tools()).tools]
        instructions = client.instructions
    assert names == list(TOOL_NAMES)
    assert names == [
        "list_reviews",
        "suggest_terms",
        "create_review",
        "update_protocol",
        "search_sources",
        "search_status",
        "search_authors",
        "import_export",
        "deduplicate",
        "export_records",
        "chase_citations",
        "chase_next_round",
        "drop_last_citation_round",
        "set_stopping_rule",
        "screening_batch",
        "record_screening",
        "screening_status",
        "screening_audit",
        "run_screening_pass",
        "run_abstract_pass",
        "amend_criteria",
        "retrieve_full_texts",
        "add_full_text",
        "add_full_text_folder",
        "missing_full_texts",
        "import_included",
        "set_extraction_form",
        "run_extraction",
        "extraction_status",
        "export_extraction",
        "set_output_folder",
        "refresh_output_folder",
        "prisma_report",
        "check_known_studies",
    ]
    assert instructions is not None
    assert instructions.startswith("Tools for literature reviews (systematic, scoping, rapid)")
    for tool in TOOL_NAMES:  # every tool is part of the described workflow
        assert tool in instructions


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
        "IEEE Xplore",
    ]
    assert created["search_strings"][0]["query"] == (
        '("Diabetes Mellitus, Type 2"[Mesh] OR "type 2 diabetes"[tiab] OR T2DM[tiab]) '
        "AND (HIIT[tiab])"
    )
    assert created["open_source_queries"]["openalex"]["filter"] == (
        'title_abstract_keywords.search.exact:"type 2 diabetes"|T2DM,'
        "title_abstract_keywords.search.exact:HIIT"
    )


@pytest.mark.anyio
async def test_invalid_protocol_and_unknown_review_are_tool_errors() -> None:
    bad = {**PROTOCOL, "concepts": [{"element": "Population", "label": "x", "free_text": ["chi*"]}]}
    async with Client(_server()) as client:
        protocol_error = await _error(client, "create_review", **bad)
        unknown = await _error(client, "deduplicate", review_id="nope")
        framework = await _error(client, "create_review", **{**PROTOCOL, "framework": "PECO"})
        picoc = await _call(client, "create_review", **{**PROTOCOL, "framework": "PICOC"})
    assert "truncated root 'chi' is shorter than 4 characters" in protocol_error
    assert "Unknown review_id 'nope': call list_reviews to find saved reviews" in unknown
    assert "PECO" in framework
    assert picoc["review_id"] == "r1"


@pytest.mark.anyio
async def test_search_reports_each_source_and_isolates_failures() -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        searched = await _call(client, "search_sources", review_id="r1")
        report = (await _call(client, "prisma_report", review_id="r1"))["markdown"]
    # Notes are not repeated in every status reply; the PRISMA report keeps them.
    assert searched["sources"] == {
        "pubmed": {"status": "done", "hits": 5, "retrieved": 1, "error": None},
        "openalex": {"status": "done", "hits": 2, "retrieved": 2, "error": None},
        "europepmc": {
            "status": "failed",
            "hits": None,
            "retrieved": 0,
            "error": "europepmc: HTTP 500: down",
        },
    }
    assert "```\n\n- a note\n" in report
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
    monkeypatch.setattr(common, "MAX_UPLOAD_BYTES", 3)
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
        "round": 1,
        "seeds_given": 2,
        "seeds_found": 1,
        "seeds_already_chased": [],
        "unresolved": [
            "foo",
            "Supervised exercise training in adults with type 2 diabetes: a randomised trial",
        ],
        "cited_by_included": 0,
        "citing_included": 1,
        "new_records": 1,
        "notes": ["chase note"],
        "rounds": [
            {
                "round": 1,
                "status": "done",
                "searched_on": "2026-12-01",  # the server's clock: NOON
                "seeds_given": 2,
                "seeds_found": 1,
                "cited_by_included": 0,
                "citing_included": 1,
                "new_records": 1,
                "title_abstract": {"included": 0, "excluded": 0, "undecided": 1},
                "full_text": {"included": 0, "excluded": 0, "undecided": 0},
                "error": None,
            }
        ],
        "total_new_records": 1,
        "stopping": {
            "last_below": 1,
            "max_rounds": None,
            "due": None,
            "verdict": "Round 1 is not fully screened: 1 of its records still to judge",
        },
    }
    assert exported["records"] == 1
    assert "Give at least one DOI or PMID of an included study" in no_seeds


@pytest.mark.anyio
async def test_failed_chase_is_a_tool_error() -> None:
    def failing(_: Seeds) -> ChaseResult:
        raise SourceError("openalex: HTTP 500: boom")

    server = create_server(ReviewStore(new_id=lambda: "r1"), Sources({}, failing, _suggest))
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
        "| PubMed | NCBI E-utilities API, searched by litpilot | 2026-12-01 | 5 | 1 |"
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

    def run(self: MCPServer, transport: str = "stdio", **_: object) -> None:
        runs.append(transport)

    monkeypatch.setattr(MCPServer, "run", run)
    monkeypatch.delenv("LITPILOT_MCP_TEST", raising=False)
    env = tmp_path / ".env"
    env.write_text("LITPILOT_MCP_TEST=loaded\n")
    mcp_server.main(env)
    assert (runs, os.environ["LITPILOT_MCP_TEST"]) == (["stdio"], "loaded")
    monkeypatch.delenv("LITPILOT_MCP_TEST")


def test_main_keeps_http_request_logs_quiet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # httpx logs full URLs at INFO, and NCBI only accepts its API key in the URL.
    monkeypatch.setattr(MCPServer, "run", _no_run)
    logging.getLogger("httpx").setLevel(logging.NOTSET)
    mcp_server.main(tmp_path / "absent.env")
    assert logging.getLogger("httpx").level == logging.WARNING


# ------------------------------------------------------------ mutation-testing gaps

OTHER_DAY = datetime(2020, 1, 2, 9, 0, tzinfo=UTC)  # not today, so a wrong clock shows


def _many(_: Protocol) -> SourceResult:
    titles = [f"Distinct study number {i:02d} with a long enough title" for i in range(12)]
    records = tuple(Record("pubmed", str(i), t, doi=f"10.9/{i}") for i, t in enumerate(titles))
    return SourceResult("pubmed", "Q", 12, records)


def _dated_server() -> MCPServer:
    store = ReviewStore(new_id=lambda: "r1")
    sources = Sources({"pubmed": _many}, _chaser, _suggest)
    return create_server(store, sources, now=lambda: OTHER_DAY, submit=_run_now)


@pytest.mark.anyio
async def test_injected_clock_dates_searches_imports_and_chases() -> None:
    embase = str(FIXTURES / "embase_2records.ris")
    async with Client(_dated_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        await _call(client, "import_export", review_id="r1", path=embase, database="embase")
        await _call(client, "chase_citations", review_id="r1", identifiers=["10.9/1"])
        report = (await _call(client, "prisma_report", review_id="r1"))["markdown"]
    assert "Generated by litpilot " + __version__ + " on 2020-01-02" in report
    assert (
        "**13. Dates of searches.** PubMed: 2020-01-02; Embase (embase.com): 2020-01-02." in report
    )
    assert "run on 2020-01-02 through the OpenAlex API" in report


@pytest.mark.anyio
async def test_server_name_limits_and_full_open_source_queries() -> None:
    limited = {**PROTOCOL, "limits": {"year_from": 2015, "year_to": 2020}}
    async with Client(_server()) as client:
        name = client.server_info.name if client.server_info else None
        created = await _call(client, "create_review", **limited)
    assert name == "litpilot"
    assert created["search_strings"][2]["notes"] == [
        "type 2 diabetes: MeSH headings not used in Scopus"
    ]
    assert created["search_strings"][0]["query"].endswith(" AND 2015:2020[dp]")
    headings = "type 2 diabetes: MeSH/Emtree headings not used in {} (free text only)"
    assert created["open_source_queries"] == {
        "openalex": {
            "filter": 'title_abstract_keywords.search.exact:"type 2 diabetes"|T2DM,'
            "title_abstract_keywords.search.exact:HIIT,publication_year:2015-2020",
            "notes": [headings.format("OpenAlex")],
        },
        "europepmc": {
            "query": 'TITLE_ABS:("type 2 diabetes" OR T2DM) AND TITLE_ABS:(HIIT) '
            "AND PUB_YEAR:[2015 TO 2020]",
            "notes": [headings.format("Europe PMC")],
        },
        "clinicaltrials": {
            "term": '(AREA[ConditionMeshTerm]"Diabetes Mellitus, Type 2" OR '
            'AREA[InterventionMeshTerm]"Diabetes Mellitus, Type 2" OR "type 2 diabetes" OR '
            "T2DM) AND (HIIT)",
            "filter": "AREA[StudyFirstPostDate]RANGE[2015-01-01,2020-12-31]",
            "notes": ["Year limit applied to the date the study was first posted"],
        },
        "semanticscholar": {
            "query": '("type 2 diabetes" | T2DM) + (HIIT)',
            "year": "2015-2020",
            "notes": [headings.format("Semantic Scholar")],
        },
        "arxiv": {
            "search_query": '(ti:"type 2 diabetes" OR abs:"type 2 diabetes" OR ti:T2DM OR '
            "abs:T2DM) AND (ti:HIIT OR abs:HIIT) AND submittedDate:[201501010000 TO 202012312359]",
            "notes": [
                headings.format("arXiv"),
                "Year limit applied to the date the first version was submitted to arXiv",
                "arXiv matches word stems ('transformer' also finds 'transforms'): results are "
                "broader than the search string",
            ],
        },
    }


@pytest.mark.anyio
async def test_default_sample_is_ten_and_zero_gives_none() -> None:
    async with Client(_dated_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        default = await _call(client, "deduplicate", review_id="r1")
        none = await _call(client, "deduplicate", review_id="r1", sample=0)
    assert (len(default["sample"]), none["sample"]) == (10, [])


@pytest.mark.anyio
async def test_files_are_never_overwritten_by_default(tmp_path: Path) -> None:
    md, ris, csv = tmp_path / "r.md", tmp_path / "r.ris", tmp_path / "r.csv"
    for existing in (md, ris):
        existing.write_text("keep me")
    async with Client(_dated_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        refused = await _error(client, "prisma_report", review_id="r1", markdown_path=str(md))
        replaced = await _call(
            client, "prisma_report", review_id="r1", markdown_path=str(md), overwrite=True
        )
        refused_ris = await _error(client, "export_records", review_id="r1", path=str(ris))
        await _call(client, "export_records", review_id="r1", path=str(ris), overwrite=True)
        await _call(client, "export_records", review_id="r1", path=str(csv))
    assert f"{md} already exists; pass overwrite=true to replace it" in refused
    assert f"{ris} already exists" in refused_ris
    assert md.read_text() == replaced["markdown"]
    assert ris.read_text().startswith("TY  - JOUR")
    assert csv.read_text().startswith("id,record_id,title,authors,")


@pytest.mark.anyio
async def test_import_at_the_size_limit_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = "TY  - JOUR\nTI  - T\nER  - \n"
    monkeypatch.setattr(common, "MAX_UPLOAD_BYTES", len(body.encode()))
    (tmp_path / "ok.ris").write_text(body)
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        imported = await _call(
            client, "import_export", review_id="r1", path=str(tmp_path / "ok.ris"), database="x"
        )
    assert imported["records"] == 1


@pytest.mark.anyio
async def test_exact_error_messages(tmp_path: Path) -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        unknown = await _error(client, "deduplicate", review_id="zz")
        no_ext = await _error(client, "export_records", review_id="r1", path=str(tmp_path / "x"))
        no_chase = await _error(
            client,
            "export_records",
            review_id="r1",
            path=str(tmp_path / "c.ris"),
            which="citations",
        )
        no_known = await _error(client, "check_known_studies", review_id="r1", identifiers=["x"])
    prefix = "Error executing tool "
    assert unknown == (
        f"{prefix}deduplicate: Unknown review_id 'zz': call list_reviews to find saved reviews"
    )
    assert no_ext == f"{prefix}export_records: Path must end in .ris or .csv, not 'no extension'"
    assert no_chase == f"{prefix}export_records: No citation search yet: call chase_citations first"
    assert no_known == f"{prefix}check_known_studies: Give at least one DOI or PMID"


@pytest.mark.anyio
async def test_included_record_without_identifiers_is_reported_by_key(tmp_path: Path) -> None:
    (tmp_path / "inc.ris").write_text("TY  - JOUR\nER  - \n")
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        chased = await _call(
            client,
            "chase_citations",
            review_id="r1",
            identifiers=["10.1/a"],
            included_path=str(tmp_path / "inc.ris"),
        )
    assert chased["unresolved"] == ["included:#1"]


@pytest.mark.anyio
async def test_main_wires_a_working_store_and_the_production_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    servers: list[MCPServer] = []

    def run(self: MCPServer, transport: str = "stdio", **_: object) -> None:
        servers.append(self)

    monkeypatch.setattr(MCPServer, "run", run)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    mcp_server.main(tmp_path / "absent.env")
    async with Client(servers[0]) as client:
        created = await _call(client, "create_review", **PROTOCOL)
    saved = tmp_path / "data" / "litpilot" / "reviews" / created["review_id"]
    assert sorted(p.name for p in saved.iterdir()) == ["protocol.json", "review.json"]
    async with Client(servers[0]) as client:
        sources = await _error(
            client, "search_sources", review_id=created["review_id"], sources=["x"]
        )
    assert (
        "choose from ['pubmed', 'europepmc', 'openalex', 'clinicaltrials', "
        "'semanticscholar', 'arxiv']" in sources
    )


def test_main_keeps_existing_environment_over_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MCPServer, "run", _no_run)
    monkeypatch.setenv("LITPILOT_MCP_TEST", "from-environment")
    env = tmp_path / ".env"
    env.write_text("LITPILOT_MCP_TEST=from-file\n")
    mcp_server.main(env)
    assert os.environ["LITPILOT_MCP_TEST"] == "from-environment"


# Defaults seen by MCP clients come from the JSON schema built from the signature; these
# direct calls check the Python defaults themselves.


def _tools() -> mcp_server.Tools:
    tools = mcp_server.Tools.build(
        ToolContext(
            ReviewStore(new_id=lambda: "r1"),
            Sources({"pubmed": _many}, _chaser, _suggest),
            submit=_run_now,
        )
    )
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    tools.search.search_sources("r1")
    return tools


def test_direct_defaults_never_overwrite(tmp_path: Path) -> None:
    tools = _tools()
    (tmp_path / "a.ris").write_text("keep")
    (tmp_path / "a.md").write_text("keep")
    with pytest.raises(ToolError, match="already exists"):
        tools.output.export_records("r1", str(tmp_path / "a.ris"))
    with pytest.raises(ToolError, match="already exists"):
        tools.output.prisma_report("r1", markdown_path=str(tmp_path / "a.md"))
    assert (tmp_path / "a.ris").read_text() == "keep"


def test_direct_defaults_export_search_records_and_sample_ten(tmp_path: Path) -> None:
    tools = _tools()
    exported = tools.output.export_records("r1", str(tmp_path / "s.ris"))
    assert exported["records"] == 12
    assert len(tools.search.deduplicate("r1")["sample"]) == 10


def test_svg_is_overwritten_only_when_asked(tmp_path: Path) -> None:
    tools = _tools()
    svg = tmp_path / "f.svg"
    svg.write_text("old")
    tools.output.prisma_report("r1", svg_path=str(svg), overwrite=True)
    assert svg.read_text().startswith("<svg ")


@pytest.mark.anyio
async def test_main_uses_the_production_chaser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    servers: list[MCPServer] = []

    def run(self: MCPServer, transport: str = "stdio", **_: object) -> None:
        servers.append(self)

    monkeypatch.setattr(MCPServer, "run", run)
    real = mcp_server.production_sources()
    monkeypatch.setattr(
        mcp_server, "production_sources", lambda: Sources(real.searchers, _chaser, real.suggester)
    )
    mcp_server.main(tmp_path / "absent.env")
    async with Client(servers[0]) as client:
        created = await _call(client, "create_review", **PROTOCOL)
        chased = await _call(
            client, "chase_citations", review_id=created["review_id"], identifiers=["10.1/a"]
        )
    assert (chased["seeds_found"], chased["notes"]) == (1, ["chase note"])


# ------------------------------------------------------------- MeSH suggestions


@pytest.mark.anyio
async def test_suggest_terms_returns_headings_and_new_synonyms() -> None:
    async with Client(_server()) as client:
        result = await _call(
            client, "suggest_terms", text="type 2 diabetes", existing_free_text=["t2dm"]
        )
    assert result == {
        "text": "type 2 diabetes",
        "suggestions": [
            {
                "heading": "Diabetes Mellitus, Type 2",
                "ui": "D003924",
                "scope_note": "A subclass of DIABETES MELLITUS.",
                "free_text_synonyms": ["NIDDM", "Type 2 Diabetes"],
            }
        ],
    }


@pytest.mark.anyio
async def test_suggest_terms_without_existing_terms_and_without_match() -> None:
    async with Client(_server()) as client:
        found = await _call(client, "suggest_terms", text="type 2 diabetes")
        none = await _call(client, "suggest_terms", text="blue light lens")
    assert found["suggestions"][0]["free_text_synonyms"] == ["NIDDM", "Type 2 Diabetes", "T2DM"]
    assert none == {"text": "blue light lens", "suggestions": []}


@pytest.mark.anyio
async def test_suggest_terms_errors_are_tool_errors() -> None:
    async with Client(_server()) as client:
        failed = await _error(client, "suggest_terms", text="fail")
        blank = await _error(client, "suggest_terms", text="  ")
    assert failed == "Error executing tool suggest_terms: mesh: HTTP 500: boom"
    assert blank == "Error executing tool suggest_terms: Give a concept or term to look up"


# ------------------------------------------------------------- background searching


class Deferred:
    """Holds submitted jobs; after `finish_after` sleeps, they all run, like time passing."""

    def __init__(self, finish_after: int = 1) -> None:
        self.jobs: list[Callable[[], None]] = []
        self.slept: list[float] = []
        self.finish_after = finish_after

    def submit(self, job: Callable[[], None]) -> None:
        self.jobs.append(job)

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        if len(self.slept) >= self.finish_after:
            while self.jobs:
                self.jobs.pop(0)()


def _deferred_server(deferred: Deferred) -> MCPServer:
    store = ReviewStore(new_id=lambda: "r1")
    searchers = {"pubmed": _pubmed, "openalex": _openalex, "europepmc": _failing}
    sources = Sources(searchers, _chaser, _suggest)
    return create_server(store, sources, submit=deferred.submit, sleep=deferred.sleep)


@pytest.mark.anyio
async def test_search_runs_in_background_and_status_waits_for_it() -> None:
    deferred = Deferred(finish_after=3)
    async with Client(_deferred_server(deferred)) as client:
        await _call(client, "create_review", **PROTOCOL)
        started = await _call(client, "search_sources", review_id="r1", wait_seconds=0)
        busy = await _error(client, "search_sources", review_id="r1")
        status = await _call(client, "search_status", review_id="r1", wait_seconds=10)
    assert started["searching"] is True
    assert {n: s["status"] for n, s in started["sources"].items()} == {
        "pubmed": "pending",
        "openalex": "pending",
        "europepmc": "pending",
    }
    assert started["identified"] == {}
    assert busy == (
        "Error executing tool search_sources: A search is already running for this review; "
        "call search_status"
    )
    assert deferred.slept == [1.0, 1.0, 1.0]
    assert status["searching"] is False
    assert status["sources"]["europepmc"]["error"] == "europepmc: HTTP 500: down"
    assert (status["identified"], status["to_screen"]) == ({"pubmed": 1, "openalex": 2}, 2)


@pytest.mark.anyio
async def test_status_stops_waiting_after_wait_seconds_capped_at_120() -> None:
    deferred = Deferred(finish_after=1000)
    async with Client(_deferred_server(deferred)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1", wait_seconds=3)
        after_three = len(deferred.slept)
        status = await _call(client, "search_status", review_id="r1", wait_seconds=500)
    assert after_three == 3
    assert len(deferred.slept) == 3 + 120
    assert status["searching"] is True


@pytest.mark.anyio
async def test_default_waits_are_30_seconds_to_start_and_60_for_status() -> None:
    deferred = Deferred(finish_after=1000)
    async with Client(_deferred_server(deferred)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        after_start = len(deferred.slept)
        await _call(client, "search_status", review_id="r1")
    assert (after_start, len(deferred.slept)) == (30, 90)


@pytest.mark.anyio
async def test_finished_search_is_reported_without_waiting() -> None:
    deferred = Deferred()
    async with Client(_deferred_server(deferred)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1", wait_seconds=5)
        slept_during_search = len(deferred.slept)
        status = await _call(client, "search_status", review_id="r1", wait_seconds=60)
    assert (slept_during_search, len(deferred.slept)) == (1, 1)
    assert status["searching"] is False


@pytest.mark.anyio
async def test_rerunning_one_source_keeps_the_others() -> None:
    calls = {"europepmc": 0}

    def flaky(protocol: Protocol) -> SourceResult:
        calls["europepmc"] += 1
        if calls["europepmc"] == 1:
            return _failing(protocol)
        records = (Record("europepmc", "E1", "A third study title long enough to compare"),)
        return SourceResult("europepmc", "EP Q", 1, records)

    store = ReviewStore(new_id=lambda: "r1")
    searchers = {"pubmed": _pubmed, "openalex": _openalex, "europepmc": flaky}
    server = create_server(store, Sources(searchers, _chaser, _suggest), submit=_run_now)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        rerun = await _call(client, "search_sources", review_id="r1", sources=["europepmc"])
    assert {n: s["status"] for n, s in rerun["sources"].items()} == {
        "pubmed": "done",
        "openalex": "done",
        "europepmc": "done",
    }
    assert rerun["identified"] == {"pubmed": 1, "openalex": 2, "europepmc": 1}


def test_default_submit_runs_the_job_in_another_thread() -> None:
    ran_in: list[threading.Thread] = []
    finished = threading.Event()

    def job() -> None:
        ran_in.append(threading.current_thread())
        finished.set()

    common.in_background(job)
    assert finished.wait(5)
    assert ran_in[0] is not threading.current_thread()
    assert ran_in[0].daemon is True


def test_direct_default_waits_are_30_and_60_seconds() -> None:
    deferred = Deferred(finish_after=1000)
    tools = mcp_server.Tools.build(
        ToolContext(
            ReviewStore(new_id=lambda: "r1"),
            Sources({"pubmed": _many}, _chaser, _suggest),
            submit=deferred.submit,
            sleep=deferred.sleep,
        )
    )
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    tools.search.search_sources("r1")
    after_start = len(deferred.slept)
    tools.search.search_status("r1")
    assert (after_start, len(deferred.slept)) == (30, 90)


# ------------------------------------------------------------------ saved reviews


def test_reviews_folder_follows_xdg_data_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", "/data/home")
    assert mcp_server.reviews_folder() == Path("/data/home/litpilot/reviews")
    monkeypatch.setenv("XDG_DATA_HOME", "")
    expected = Path.home() / ".local" / "share" / "litpilot" / "reviews"
    assert mcp_server.reviews_folder() == expected
    monkeypatch.delenv("XDG_DATA_HOME")
    assert mcp_server.reviews_folder() == expected


def _saving_server(folder: Path, deferred: Deferred | None = None) -> MCPServer:
    store = ReviewStore(new_id=lambda: "r1", archive=ReviewFiles(folder))
    searchers = {"pubmed": _pubmed, "openalex": _openalex, "europepmc": _failing}
    sources = Sources(searchers, _chaser, _suggest)
    if deferred is None:
        return create_server(store, sources, now=lambda: NOON, submit=_run_now)
    return create_server(store, sources, submit=deferred.submit, sleep=deferred.sleep)


@pytest.mark.anyio
async def test_a_restarted_server_finds_and_continues_a_saved_review(tmp_path: Path) -> None:
    embase = str(FIXTURES / "embase_2records.ris")
    async with Client(_saving_server(tmp_path)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        await _call(client, "import_export", review_id="r1", path=embase, database="embase")
        await _call(client, "chase_citations", review_id="r1", identifiers=["10.1/a"])
        before = await _call(client, "deduplicate", review_id="r1", sample=0)
    async with Client(_saving_server(tmp_path)) as client:  # a new server process
        listed = await _call(client, "list_reviews")
        after = await _call(client, "deduplicate", review_id="r1", sample=0)
        report = (await _call(client, "prisma_report", review_id="r1"))["markdown"]
    [entry] = listed["reviews"]
    saved_at = datetime.fromisoformat(entry.pop("saved_at"))
    assert entry == {"review_id": "r1", "title": "HIIT in T2D"}
    assert saved_at.tzinfo is not None
    assert abs((datetime.now(UTC) - saved_at).total_seconds()) < 60
    assert after == before
    assert after["identified"] == {"pubmed": 1, "openalex": 2, "embase": 2}
    assert "Citation searching" in report


@pytest.mark.anyio
async def test_each_finished_source_is_saved_before_the_search_ends(tmp_path: Path) -> None:
    deferred = Deferred(finish_after=1000)
    async with Client(_saving_server(tmp_path, deferred)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1", wait_seconds=0)
        saved_at_start = ReviewFiles(tmp_path).load("r1")
        deferred.jobs.pop(0)()
    saved_after_job = ReviewFiles(tmp_path).load("r1")
    assert saved_at_start is not None
    assert saved_after_job is not None
    # Saved while pending, a search reloads as interrupted; once run, with its result.
    assert {n: s.status.value for n, s in saved_at_start.searches.items()} == {
        "pubmed": "failed",
        "openalex": "failed",
        "europepmc": "failed",
    }
    assert saved_after_job.searches["pubmed"].status.value == "done"


@pytest.mark.anyio
async def test_unreadable_saved_review_is_a_tool_error(tmp_path: Path) -> None:
    (tmp_path / "r9").mkdir()
    (tmp_path / "r9" / "review.json").write_text("{broken", encoding="utf-8")
    async with Client(_saving_server(tmp_path)) as client:
        broken = await _error(client, "deduplicate", review_id="r9")
        unsafe = await _error(client, "deduplicate", review_id="../r9")
    assert broken == (
        f"Error executing tool deduplicate: {tmp_path / 'r9' / 'review.json'} is not a "
        "readable review"
    )
    assert unsafe == "Error executing tool deduplicate: Invalid review_id '../r9'"


@pytest.mark.anyio
async def test_list_reviews_without_saved_reviews_is_empty() -> None:
    async with Client(_server()) as client:
        listed = await _call(client, "list_reviews")
    assert listed == {"reviews": []}


# ------------------------------------------------------------------------ screening
# _server() gives two records to screen: pubmed:1 (merged with openalex:W1) and
# openalex:W2.


async def _screen(client: Client, reviewer: str, decisions: dict[str, str]) -> dict[str, Any]:
    entries = [
        {"record_id": key, "decision": verdict, "reason": f"{reviewer} on {key}"}
        for key, verdict in decisions.items()
    ]
    return await _call(
        client, "record_screening", review_id="r1", reviewer=reviewer, decisions=entries
    )


@pytest.mark.anyio
async def test_double_pass_screening_with_resolver_audit_and_export(tmp_path: Path) -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        batch = await _call(client, "screening_batch", review_id="r1", reviewer="first", size=1)
        await _screen(client, "first", {"pubmed:1": "include", "openalex:W2": "include"})
        second = await _call(client, "screening_batch", review_id="r1", reviewer="second")
        await _screen(client, "second", {"pubmed:1": "include", "openalex:W2": "exclude"})
        status = await _call(client, "screening_status", review_id="r1")
        resolver = await _call(client, "screening_batch", review_id="r1", reviewer="resolver")
        await _screen(client, "resolver", {"openalex:W2": "exclude"})
        settled = await _call(client, "screening_status", review_id="r1")
        audit = await _call(client, "screening_audit", review_id="r1", size=5)
        await _screen(client, "human", {"pubmed:1": "include", "openalex:W2": "include"})
        audited = await _call(client, "screening_status", review_id="r1")
        exported = await _call(
            client,
            "export_records",
            review_id="r1",
            path=str(tmp_path / "included.ris"),
            which="included_title_abstract",
        )
    assert batch["remaining"] == 2
    assert [r["record_id"] for r in batch["records"]] == ["pubmed:1"]
    assert batch["records"][0]["title"] == TITLE
    assert batch["records"][0]["doi"] == "10.1/a"
    # Blinded: the second pass sees the records, never the first pass's decisions.
    assert [r["record_id"] for r in second["records"]] == ["pubmed:1", "openalex:W2"]
    assert all("decisions" not in r for r in second["records"])
    assert status["agreement"] == {
        "compared": 2,
        "agreed": 1,
        "percent": 50.0,
        "kappa": 0.0,
        "disagreements": ["openalex:W2"],
    }
    assert (status["unresolved"], status["included"], status["undecided"]) == (1, 1, 1)
    assert resolver["records"][0]["record_id"] == "openalex:W2"
    assert resolver["records"][0]["decisions"] == {
        "first": {"decision": "include", "reason": "first on openalex:W2"},
        "second": {"decision": "exclude", "reason": "second on openalex:W2"},
    }
    assert (settled["unresolved"], settled["included"], settled["excluded"]) == (0, 1, 1)
    assert sorted(r["record_id"] for r in audit["records"]) == ["openalex:W2", "pubmed:1"]
    assert all("decisions" not in r for r in audit["records"])
    assert audited["human"]["compared"] == 2
    assert audited["human"]["agreed"] == 1
    assert exported["records"] == 1
    assert "TI  - " + TITLE in (tmp_path / "included.ris").read_text()


async def _human(client: Client, key: str, verdict: str, **extra: object) -> dict[str, Any]:
    entry = {"record_id": key, "decision": verdict, "reason": f"human on {key}"}
    return await _call(
        client, "record_screening", review_id="r1", reviewer="human", decisions=[entry], **extra
    )


@pytest.mark.anyio
async def test_audit_rounds_are_drawn_decided_and_measured_apart() -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
        round_1 = await _call(client, "screening_audit", review_id="r1", size=1)
        [first] = [r["record_id"] for r in round_1["records"]]
        await _human(client, first, "include")
        round_2 = await _call(client, "screening_audit", review_id="r1", size=1)
        [second] = [r["record_id"] for r in round_2["records"]]
        batch_2 = await _call(client, "screening_batch", review_id="r1", reviewer="human")
        await _human(client, second, "exclude")
        again = await _call(client, "screening_audit", review_id="r1", size=1, round=1)
        batch_1 = await _call(client, "screening_batch", review_id="r1", reviewer="human", round=1)
        await _human(client, first, "include", round=1)
        status = await _call(client, "screening_status", review_id="r1")
        too_few = await _error(client, "screening_audit", review_id="r1", size=1)
        not_human = await _error(
            client,
            "record_screening",
            review_id="r1",
            reviewer="first",
            decisions=[{"record_id": first, "decision": "include", "reason": "r"}],
            round=1,
        )
        batch_not_human = await _error(
            client, "screening_batch", review_id="r1", reviewer="first", round=1
        )
        wrong_round = await _error(
            client, "screening_batch", review_id="r1", reviewer="human", round=3
        )
    assert (round_1["round"], round_1["sample_size"]) == (1, 1)
    assert (round_2["round"], round_2["sample_size"]) == (2, 1)
    assert {first, second} == {"pubmed:1", "openalex:W2"}
    assert [r["record_id"] for r in batch_2["records"]] == [second]
    assert all("decisions" not in r for r in batch_2["records"])
    assert again == round_1
    assert (batch_1["remaining"], batch_1["records"]) == (0, [])
    assert status["human"] == {
        "compared": 1,
        "agreed": 1,
        "percent": 100.0,
        "kappa": None,
        "disagreements": [],
    }
    assert status["human_rounds"] == [
        {
            "round": 1,
            "sample_size": 1,
            "compared": 1,
            "agreed": 1,
            "percent": 100.0,
            "kappa": None,
            "disagreements": [],
        },
        {
            "round": 2,
            "sample_size": 1,
            "compared": 1,
            "agreed": 0,
            "percent": 0.0,
            "kappa": 0.0,
            "disagreements": [second],
        },
    ]
    assert too_few == (
        "Error executing tool screening_audit: Audit round 3 needs 1 records, but only 0 with "
        "a final verdict are in no earlier round"
    )
    only_human = 'round is only for reviewer="human"'
    assert not_human == f"Error executing tool record_screening: {only_human}"
    assert batch_not_human == f"Error executing tool screening_batch: {only_human}"
    assert wrong_round == (
        "Error executing tool screening_batch: No audit round 3: rounds 1 to 2 were drawn"
    )


@pytest.mark.anyio
async def test_screening_errors_are_tool_errors() -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        unknown = await _error(
            client,
            "record_screening",
            review_id="r1",
            reviewer="first",
            decisions=[{"record_id": "x:1", "decision": "include", "reason": "r"}],
        )
        no_audit = await _error(client, "screening_batch", review_id="r1", reviewer="human")
        early_audit = await _error(client, "screening_audit", review_id="r1")
    assert (
        unknown == "Error executing tool record_screening: Unknown record 'x:1' for title_abstract"
    )
    assert no_audit == "Error executing tool screening_batch: No audit sample yet: draw one first"
    assert early_audit == (
        "Error executing tool screening_audit: No record has a final verdict yet: finish both "
        "passes first"
    )


@pytest.mark.anyio
async def test_full_text_stage_and_full_text_export(tmp_path: Path) -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "exclude"})
        full = await _call(
            client, "screening_batch", review_id="r1", reviewer="first", stage="full_text"
        )
        for reviewer in ("first", "second"):
            await _call(
                client,
                "record_screening",
                review_id="r1",
                reviewer=reviewer,
                stage="full_text",
                decisions=[{"record_id": "pubmed:1", "decision": "include", "reason": "fits"}],
            )
        exported = await _call(
            client,
            "export_records",
            review_id="r1",
            path=str(tmp_path / "final.csv"),
            which="included_full_text",
        )
    assert [r["record_id"] for r in full["records"]] == ["pubmed:1"]
    assert exported["records"] == 1


@pytest.mark.anyio
async def test_screening_batch_and_status_give_every_field() -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        batch = await _call(client, "screening_batch", review_id="r1", reviewer="first", size=1)
        status = await _screen(client, "first", {"pubmed:1": "include"})
    assert batch == {
        "stage": "title_abstract",
        "reviewer": "first",
        "remaining": 2,
        "records": [
            {
                "record_id": "pubmed:1",
                "title": TITLE,
                "abstract": None,
                "year": None,
                "journal": None,
                "keywords": [],
                "doi": "10.1/a",
                "sources": ["pubmed", "openalex"],
            }
        ],
    }
    assert status == {
        "stage": "title_abstract",
        "records": 2,
        "decided": {"first": 1, "second": 0, "resolver": 0},
        "agreement": {
            "compared": 0,
            "agreed": 0,
            "percent": None,
            "kappa": None,
            "disagreements": [],
        },
        "unresolved": 0,
        "included": 0,
        "excluded": 0,
        "undecided": 2,
        "human": None,
        "human_rounds": [],
        "works": {
            "rule": VERSION_RULE,
            "count": 2,
            "included": 0,
            "excluded": 0,
            "undecided": 2,
            "linked": [],
        },
        "inconsistent_works": [],
        "citation_rounds": [],
        "citation_convergence": [],
        "stopping": {
            "last_below": 1,
            "max_rounds": None,
            "due": None,
            "verdict": "No citation round yet",
        },
        "protocol": {"version": 1, "stale_searches": [], "stale_imports": []},
        "output_folder": None,
        "merged_away": [],
        "full_texts": {"sought": 0, "retrieved": 0, "not_retrieved": 0, "pending": 0},
        "job_errors": {},
        "runs": {},
        "criteria": [],
        "amendments": [],
    }


@pytest.mark.anyio
async def test_record_screening_returns_the_status_of_its_stage() -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "exclude"})
        status = await _call(
            client,
            "record_screening",
            review_id="r1",
            reviewer="first",
            stage="full_text",
            decisions=[{"record_id": "pubmed:1", "decision": "include", "reason": "fits"}],
        )
        audit = await _call(
            client, "screening_audit", review_id="r1", stage="title_abstract", size=1
        )
    assert (status["stage"], status["records"], status["decided"]["first"]) == ("full_text", 1, 1)
    assert (audit["stage"], audit["sample_size"], len(audit["records"])) == ("title_abstract", 1, 1)


@pytest.mark.anyio
async def test_screening_decisions_and_audit_are_saved(tmp_path: Path) -> None:
    async with Client(_saving_server(tmp_path)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "exclude"})
        await _call(client, "screening_audit", review_id="r1", size=1)
    saved = ReviewFiles(tmp_path).load("r1")
    assert saved is not None
    assert saved.screening["title_abstract"]["second"]["openalex:W2"].reason == (
        "second on openalex:W2"
    )
    assert len(saved.audit["title_abstract"]) == 1


def _hundred_and_twenty(_: Protocol) -> SourceResult:
    titles = [f"Distinct screening study number {i:03d} with a long title" for i in range(120)]
    records = tuple(Record("db", str(i), t, doi=f"10.7/{i}") for i, t in enumerate(titles))
    return SourceResult("db", "Q", 120, records)


def _screening_tools() -> mcp_server.Tools:
    tools = mcp_server.Tools.build(
        ToolContext(
            ReviewStore(new_id=lambda: "r1"),
            Sources({"db": _hundred_and_twenty}, _chaser, _suggest),
            submit=_run_now,
        )
    )
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    tools.search.search_sources("r1")
    return tools


def test_direct_screening_defaults_and_batch_cap() -> None:
    tools = _screening_tools()
    assert len(tools.screening.screening_batch("r1", "first")["records"]) == 20
    assert len(tools.screening.screening_batch("r1", "first", size=500)["records"]) == 100
    assert len(tools.screening.screening_batch("r1", "first", size=0)["records"]) == 1
    for reviewer in ("first", "second"):
        decisions: list[ScreeningInput] = [
            {"record_id": f"db:{i}", "decision": "exclude", "reason": "off topic"}
            for i in range(120)
        ]
        assert (
            tools.screening.record_screening("r1", reviewer, decisions)["stage"] == "title_abstract"
        )
    assert tools.screening.screening_status("r1")["excluded"] == 120
    assert tools.screening.screening_audit("r1")["sample_size"] == 50


# ---------------------------------------------------------- automated screening passes


@dataclass(frozen=True)
class _Answer:
    structured: object
    model: str | None
    api_equivalent_usd: float | None


class _Judge:
    """Includes pubmed:1, excludes the rest; records prompts and the model it was built for."""

    def __init__(self, model: str | None, prompts: list[str]) -> None:
        self.model = model
        self.prompts = prompts

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> _Answer:
        self.prompts.append(prompt)
        ids = schema["properties"]["decisions"]["items"]["properties"]["record_id"]["enum"]
        rows = [
            {
                "record_id": i,
                "decision": "include" if i == "pubmed:1" else "exclude",
                "reason": "Fits: HIIT" if i == "pubmed:1" else "Wrong population: other",
            }
            for i in ids
        ]
        if "quote" in schema["properties"]["decisions"]["items"]["properties"]:
            for row in rows:
                row["quote"] = "interval training lowered HbA1c"
        return _Answer({"decisions": rows}, self.model or "default-model", 0.25)


def _judging_server(
    prompts: list[str], models: list[str | None], submit: Callable[..., None] = _run_now
) -> MCPServer:
    def judge_for(model: str | None) -> _Judge:
        models.append(model)
        return _Judge(model, prompts)

    store = ReviewStore(new_id=lambda: "r1")
    searchers = {"pubmed": _pubmed, "openalex": _openalex}
    sources = Sources(searchers, _chaser, _suggest, judge=judge_for)
    return create_server(store, sources, now=lambda: NOON, submit=submit)


CRITERIA = "Include: trials of HIIT in adults with type 2 diabetes."


@pytest.mark.anyio
async def test_automated_passes_screen_every_record_with_a_trace() -> None:
    prompts: list[str] = []
    models: list[str | None] = []
    async with Client(_judging_server(prompts, models)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        started = await _call(
            client,
            "run_screening_pass",
            review_id="r1",
            reviewer="first",
            criteria=CRITERIA,
            model="claude-opus-5-5",
        )
        await _call(
            client, "run_screening_pass", review_id="r1", reviewer="second", criteria=CRITERIA
        )
        status = await _call(client, "screening_status", review_id="r1")
    assert started == {"stage": "title_abstract", "reviewer": "first", "started": True}
    # Without a model, the second pass uses another model than the first: a second view.
    assert models == ["claude-opus-5-5", "sonnet"]
    assert len(prompts) == 2
    assert "Fits: HIIT" not in prompts[1]  # the second pass never sees the first's reasons
    assert CRITERIA in prompts[0]
    assert (status["included"], status["excluded"], status["agreement"]["kappa"]) == (1, 1, 1.0)
    assert status["runs"] == {
        "first": {
            "status": "done",
            "model": "claude-opus-5-5",
            "prompt_version": "screening-v1",
            "batches": 1,
            "decided": 2,
            "omitted": 0,
            "requoted": 0,
            "api_equivalent_usd": 0.25,
            "error": None,
            "criteria_version": 1,
        },
        "second": {
            "status": "done",
            "model": "sonnet",
            "prompt_version": "screening-v1",
            "batches": 1,
            "decided": 2,
            "omitted": 0,
            "requoted": 0,
            "api_equivalent_usd": 0.25,
            "error": None,
            "criteria_version": 1,
        },
    }


@pytest.mark.anyio
async def test_automated_pass_refusals_are_tool_errors() -> None:
    deferred = Deferred(finish_after=1000)
    async with Client(_judging_server([], [], submit=deferred.submit)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1", wait_seconds=0)
        deferred.jobs.pop(0)()  # finish the searches
        deferred.jobs.pop(0)()
        await _call(
            client, "run_screening_pass", review_id="r1", reviewer="first", criteria=CRITERIA
        )
        running = await _error(
            client, "run_screening_pass", review_id="r1", reviewer="first", criteria=CRITERIA
        )
        changed = await _error(
            client, "run_screening_pass", review_id="r1", reviewer="second", criteria="Other"
        )
    assert running == (
        "Error executing tool run_screening_pass: The first pass is already running at "
        "title_abstract; follow it with screening_status"
    )
    assert changed.startswith(
        "Error executing tool run_screening_pass: These criteria differ from those already used"
    )


@pytest.mark.anyio
async def test_automated_pass_needs_a_configured_judge() -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        refused = await _error(
            client, "run_screening_pass", review_id="r1", reviewer="first", criteria=CRITERIA
        )
    assert refused == (
        "Error executing tool run_screening_pass: No model is configured for automated "
        "screening on this server"
    )


def _twenty_one(protocol: Protocol) -> SourceResult:
    result = _hundred_and_twenty(protocol)
    return SourceResult("db", "Q", 21, result.records[:21])


def test_direct_pass_batches_twenty_records() -> None:
    # 21 records: two title/abstract batches of at most 20.
    prompts: list[str] = []
    tools = mcp_server.Tools.build(
        ToolContext(
            ReviewStore(new_id=lambda: "r1"),
            Sources({"db": _twenty_one}, _chaser, _suggest, judge=lambda m: _Judge(m, prompts)),
            submit=_run_now,
        )
    )
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    tools.search.search_sources("r1")
    tools.screening.run_screening_pass("r1", "first", CRITERIA)
    assert len(prompts) == 2


@pytest.mark.anyio
async def test_both_passes_default_to_sonnet_and_the_resolver_to_opus() -> None:
    models: list[str | None] = []
    async with Client(_judging_server([], models)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second", "resolver"):
            await _call(
                client, "run_screening_pass", review_id="r1", reviewer=reviewer, criteria=CRITERIA
            )
    assert models == ["sonnet", "sonnet", "opus"]


# ------------------------------------------------------------------------ full texts


@dataclass(frozen=True)
class _Found:
    url: str
    sha256: str
    pages: int
    text: str
    kind: TextKind = TextKind.ARTICLE
    found_by: str | None = None


class _Finder:
    workers = 1

    def fetch(self, record: Record) -> _Found:
        if record.doi == "10.1/a":
            text = "In 40 adults, high-intensity interval training lowered HbA1c by 0.6%."
            return _Found("https://oa.test/a.pdf", "cd" * 32, 8, text)
        raise RuntimeError("no open-access PDF found")


def _full_text_server(finder: _Finder | None = None) -> MCPServer:
    store = ReviewStore(new_id=lambda: "r1")
    searchers = {"pubmed": _pubmed, "openalex": _openalex}
    sources = Sources(searchers, _chaser, _suggest, judge=lambda m: _Judge(m, []), finder=finder)
    return create_server(store, sources, now=lambda: NOON, submit=_run_now)


@pytest.mark.anyio
async def test_full_texts_are_retrieved_then_screened_with_a_checked_quote(
    tmp_path: Path,
) -> None:
    async with Client(_full_text_server(_Finder())) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
        retrieved = await _call(client, "retrieve_full_texts", review_id="r1")
        for reviewer in ("first", "second"):
            await _call(
                client,
                "run_screening_pass",
                review_id="r1",
                reviewer=reviewer,
                criteria=CRITERIA,
                stage="full_text",
            )
        status = await _call(client, "screening_status", review_id="r1", stage="full_text")
        exported = await _call(
            client,
            "export_records",
            review_id="r1",
            path=str(tmp_path / "included.ris"),
            which="included_full_text",
        )
    assert retrieved == {
        "running": False,
        "error": None,
        "retried": [],
        "full_texts": {"sought": 2, "retrieved": 1, "not_retrieved": 1, "pending": 0},
        "not_retrieved": {"openalex:W2": "no open-access PDF found"},
    }
    assert status["full_texts"] == retrieved["full_texts"]
    assert (status["records"], status["included"], status["undecided"]) == (2, 1, 1)
    assert status["runs"]["first"]["decided"] == 1  # openalex:W2 has no full text
    assert exported["records"] == 1


def _openalex_with_abstract(_: Protocol) -> SourceResult:
    abstract = "In this trial, interval training lowered HbA1c in 52 adults."
    records = (
        Record("openalex", "W1", TITLE, doi="10.1/a"),
        Record(
            "openalex",
            "W2",
            "Another study title long enough to compare",
            authors=("Okafor, C",),
            year=2024,
            doi="10.1/b",
            abstract=abstract,
        ),
    )
    return SourceResult("openalex", "OA Q", 2, records)


@pytest.mark.anyio
async def test_the_full_texts_not_retrieved_are_listed_to_be_obtained() -> None:
    store = ReviewStore(new_id=lambda: "r1")
    searchers = {"pubmed": _pubmed, "openalex": _openalex_with_abstract}
    sources = Sources(searchers, _chaser, _suggest, judge=lambda m: _Judge(m, []), finder=_Finder())
    server = create_server(store, sources, now=lambda: NOON, submit=_run_now)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
        before = await _call(client, "missing_full_texts", review_id="r1")
        await _call(client, "retrieve_full_texts", review_id="r1")
        missing = await _call(client, "missing_full_texts", review_id="r1")
    assert before["missing"] == 0  # not sought yet
    assert missing == {
        "missing": 1,
        "records": [
            {
                "record_id": "openalex:W2",
                "title": "Another study title long enough to compare",
                "first_author": "Okafor, C",
                "year": 2024,
                "journal": None,
                "doi": "10.1/b",
                "doi_url": "https://doi.org/10.1/b",
                "pmid": None,
                "reason": "no open-access PDF found",
                "has_abstract": True,
                "abstract_verdict": None,
            }
        ],
        "full_texts": {"sought": 2, "retrieved": 1, "not_retrieved": 1, "pending": 0},
    }


@pytest.mark.anyio
async def test_missing_texts_are_listed_then_judged_on_their_abstract_on_request() -> None:
    store = ReviewStore(new_id=lambda: "r1")
    searchers = {"pubmed": _pubmed, "openalex": _openalex_with_abstract}
    sources = Sources(searchers, _chaser, _suggest, judge=lambda m: _Judge(m, []), finder=_Finder())
    server = create_server(store, sources, now=lambda: NOON, submit=_run_now)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
        await _call(client, "retrieve_full_texts", review_id="r1")
        missing = await _call(client, "missing_full_texts", review_id="r1")
        for reviewer in ("first", "second"):
            await _call(
                client,
                "run_screening_pass",
                review_id="r1",
                reviewer=reviewer,
                criteria=CRITERIA,
                stage="full_text",
            )
        before = await _call(client, "screening_status", review_id="r1", stage="full_text")
        started = await _call(
            client, "run_abstract_pass", review_id="r1", reviewer="first", criteria=CRITERIA
        )
        await _call(
            client,
            "run_abstract_pass",
            review_id="r1",
            reviewer="second",
            criteria=CRITERIA,
            model="haiku",
        )
        after = await _call(client, "screening_status", review_id="r1", stage="full_text")
        again = await _call(client, "missing_full_texts", review_id="r1")
    assert missing == {
        "missing": 1,
        "records": [
            {
                "record_id": "openalex:W2",
                "title": "Another study title long enough to compare",
                "first_author": "Okafor, C",
                "year": 2024,
                "journal": None,
                "doi": "10.1/b",
                "doi_url": "https://doi.org/10.1/b",
                "pmid": None,
                "reason": "no open-access PDF found",
                "has_abstract": True,
                "abstract_verdict": None,
            }
        ],
        "full_texts": {"sought": 2, "retrieved": 1, "not_retrieved": 1, "pending": 0},
    }
    assert (before["included"], before["excluded"], before["undecided"]) == (1, 0, 1)
    assert started == {"stage": "full_text", "reviewer": "first", "started": True}
    assert (after["included"], after["excluded"], after["undecided"]) == (1, 1, 0)
    assert again["records"][0]["abstract_verdict"] == "exclude"
    assert (after["runs"]["first"]["model"], after["runs"]["second"]["model"]) == (
        "sonnet",
        "haiku",
    )


@pytest.mark.anyio
async def test_a_pdf_the_user_obtained_is_added_and_screened(tmp_path: Path) -> None:
    pdf = tmp_path / "w2.pdf"
    pdf.write_bytes(make_pdf([["Supervised interval training lowered HbA1c", "in 30 adults."]]))
    (tmp_path / "page.pdf").write_bytes(b"<html>Sign in</html>")
    async with Client(_full_text_server(_Finder())) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
        await _call(client, "retrieve_full_texts", review_id="r1")
        added = await _call(
            client, "add_full_text", review_id="r1", record_id="openalex:W2", path=str(pdf)
        )
        merged = await _call(
            client, "add_full_text", review_id="r1", record_id="openalex:W1", path=str(pdf)
        )
        missing = await _error(
            client,
            "add_full_text",
            review_id="r1",
            record_id="openalex:W2",
            path=str(tmp_path / "none.pdf"),
        )
        not_pdf = await _error(
            client,
            "add_full_text",
            review_id="r1",
            record_id="openalex:W2",
            path=str(tmp_path / "page.pdf"),
        )
        unknown = await _error(
            client, "add_full_text", review_id="r1", record_id="x:1", path=str(pdf)
        )
        await _call(
            client,
            "run_screening_pass",
            review_id="r1",
            reviewer="first",
            criteria=CRITERIA,
            stage="full_text",
        )
        status = await _call(client, "screening_status", review_id="r1", stage="full_text")
    assert added == {
        "record_id": "openalex:W2",
        "pages": 1,
        "chars": len("Supervised interval training lowered HbA1c\nin 30 adults."),
        "full_texts": {"sought": 2, "retrieved": 2, "not_retrieved": 0, "pending": 0},
    }
    assert merged["record_id"] == "pubmed:1"  # openalex:W1 is merged into pubmed:1
    assert missing == f"Error executing tool add_full_text: No file at {tmp_path / 'none.pdf'}"
    assert not_pdf == "Error executing tool add_full_text: page.pdf is not a PDF"
    assert unknown == (
        "Error executing tool add_full_text: 'x:1' is not included on title and abstract: "
        "only those need a full text"
    )
    assert status["runs"]["first"]["decided"] == 2  # both records now have a full text


@pytest.mark.anyio
async def test_an_added_full_text_is_saved_and_its_size_is_capped_at_40_mb(
    tmp_path: Path,
) -> None:
    pdf, big, exact = tmp_path / "w2.pdf", tmp_path / "big.pdf", tmp_path / "exact.pdf"
    pdf.write_bytes(make_pdf([["Supervised interval training lowered HbA1c"]]))
    with big.open("wb") as handle:
        handle.truncate(40 * 1024 * 1024 + 1)
    with exact.open("wb") as handle:
        handle.truncate(40 * 1024 * 1024)
    files = ReviewFiles(tmp_path / "reviews")
    store = ReviewStore(new_id=lambda: "r1", archive=files)
    sources = Sources({"pubmed": _pubmed, "openalex": _openalex}, _chaser, _suggest)
    async with Client(create_server(store, sources, now=lambda: NOON, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
        too_big = await _error(
            client, "add_full_text", review_id="r1", record_id="openalex:W2", path=str(big)
        )
        at_limit = await _error(
            client, "add_full_text", review_id="r1", record_id="openalex:W2", path=str(exact)
        )
        await _call(client, "add_full_text", review_id="r1", record_id="openalex:W2", path=str(pdf))
    assert too_big == "Error executing tool add_full_text: big.pdf is larger than 40 MB"
    assert at_limit == "Error executing tool add_full_text: exact.pdf is not a PDF"
    saved = files.load("r1")
    assert saved is not None
    assert saved.full_texts["openalex:W2"].url == "file:w2.pdf"
    assert files.load_text("r1", "openalex:W2") == "Supervised interval training lowered HbA1c"


@pytest.mark.anyio
async def test_full_text_refusals_are_tool_errors() -> None:
    async with Client(_full_text_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        no_finder = await _error(client, "retrieve_full_texts", review_id="r1")
    async with Client(_full_text_server(_Finder())) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        too_early = await _call(
            client,
            "run_screening_pass",
            review_id="r1",
            reviewer="first",
            criteria=CRITERIA,
            stage="full_text",
        )
        status = await _call(client, "screening_status", review_id="r1", stage="full_text")
    assert no_finder == (
        "Error executing tool retrieve_full_texts: No full-text finder is configured on this server"
    )
    assert too_early["started"] is True  # nothing to judge yet: the pass ends at once
    assert status["runs"]["first"]["decided"] == 0


@pytest.mark.anyio
async def test_full_text_retrieval_runs_in_background_and_is_not_started_twice() -> None:
    deferred = Deferred(finish_after=2)
    store = ReviewStore(new_id=lambda: "r1")
    sources = Sources({"pubmed": _pubmed}, _chaser, _suggest, finder=_Finder())
    server = create_server(store, sources, submit=deferred.submit, sleep=deferred.sleep)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1", wait_seconds=0)
        deferred.jobs.pop(0)()
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include"})
        started = await _call(client, "retrieve_full_texts", review_id="r1", wait_seconds=0)
        again = await _call(client, "retrieve_full_texts", review_id="r1", wait_seconds=0)
        jobs_queued = len(deferred.jobs)
        done = await _call(client, "retrieve_full_texts", review_id="r1", wait_seconds=10)
    assert (started["running"], again["running"], jobs_queued) == (True, True, 1)
    assert done["running"] is False
    assert done["full_texts"]["retrieved"] == 1


def test_direct_retrieval_waits_thirty_seconds_by_default() -> None:
    deferred = Deferred(finish_after=1000)
    tools = mcp_server.Tools.build(
        ToolContext(
            ReviewStore(new_id=lambda: "r1"),
            Sources({"pubmed": _pubmed}, _chaser, _suggest, finder=_Finder()),
            submit=deferred.submit,
            sleep=deferred.sleep,
        )
    )
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    tools.full_text.retrieve_full_texts("r1")
    assert len(deferred.slept) == 30


@pytest.mark.anyio
async def test_status_shows_the_requested_model_before_any_batch() -> None:
    deferred = Deferred(finish_after=1000)
    store = ReviewStore(new_id=lambda: "r1")
    sources = Sources({"pubmed": _pubmed}, _chaser, _suggest, judge=lambda m: _Judge(m, []))
    server = create_server(store, sources, submit=deferred.submit, sleep=deferred.sleep)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1", wait_seconds=0)
        deferred.jobs.pop(0)()
        await _call(
            client, "run_screening_pass", review_id="r1", reviewer="second", criteria=CRITERIA
        )
        status = await _call(client, "screening_status", review_id="r1")
    assert (status["runs"]["second"]["status"], status["runs"]["second"]["model"]) == (
        "running",
        "sonnet",
    )


# ------------------------------------------------------------------ data charting

FORM: list[FieldInput] = [
    {"name": "sample", "description": "Participants studied"},
    {
        "name": "outcome",
        "description": "Main outcome",
        "values": ["HbA1c", "HbA1c fell by 0.6%"],
        "multiple": True,
    },
]


class _ChartingJudge(_Judge):
    """Screens like _Judge; charts pubmed:1, and the verifier corrects its outcome."""

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> _Answer:
        if "decisions" in schema["properties"]:
            return super().judge(system_prompt, prompt, schema)
        self.prompts.append(prompt)
        sample = {"values": ["40 adults"], "quote": "In 40 adults, high-intensity interval"}
        if "correct" not in schema["properties"]["sample"]["properties"]:
            outcome = {"values": ["HbA1c"], "quote": "interval training lowered HbA1c"}
            return _Answer({"sample": sample, "outcome": outcome}, self.model, 0.5)
        ok: dict[str, object] = {"correct": True, "values": [], "quote": "", "note": ""}
        fixed = {
            "correct": False,
            "values": ["HbA1c fell by 0.6%"],
            "quote": "lowered HbA1c by 0.6%",
            "note": "Effect size left out",
        }
        return _Answer({"sample": ok, "outcome": fixed}, self.model, 1.0)


def _charting_server(models: list[str | None], submit: Callable[..., None] = _run_now) -> MCPServer:
    def judge_for(model: str | None) -> _ChartingJudge:
        models.append(model)
        return _ChartingJudge(model, [])

    store = ReviewStore(new_id=lambda: "r1")
    searchers = {"pubmed": _pubmed, "openalex": _openalex}
    sources = Sources(searchers, _chaser, _suggest, judge=judge_for, finder=_Finder())
    return create_server(store, sources, now=lambda: NOON, submit=submit)


async def _included_on_full_text(client: Client) -> None:
    await _call(client, "create_review", **PROTOCOL)
    await _call(client, "search_sources", review_id="r1")
    for reviewer in ("first", "second"):
        await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
    await _call(client, "retrieve_full_texts", review_id="r1")
    for reviewer in ("first", "second"):
        await _call(
            client,
            "run_screening_pass",
            review_id="r1",
            reviewer=reviewer,
            criteria=CRITERIA,
            stage="full_text",
        )


@pytest.mark.anyio
async def test_included_studies_are_charted_verified_and_exported(tmp_path: Path) -> None:
    models: list[str | None] = []
    csv_path = tmp_path / "charting.csv"
    async with Client(_charting_server(models)) as client:
        await _included_on_full_text(client)
        form = await _call(client, "set_extraction_form", review_id="r1", form=FORM)
        started = await _call(client, "run_extraction", review_id="r1", role="extractor")
        checked = await _call(client, "run_extraction", review_id="r1", role="verifier")
        status = await _call(client, "extraction_status", review_id="r1")
        exported = await _call(client, "export_extraction", review_id="r1", path=str(csv_path))
    assert models[-2:] == ["sonnet", "opus"]
    assert form == {"fields": ["sample", "outcome"], "discarded": 0}
    assert started == {"role": "extractor", "started": True}
    assert checked == {"role": "verifier", "started": True}
    assert status == {
        "fields": ["sample", "outcome"],
        "studies": 1,
        "without_text": [],
        "extracted": 1,
        "verified": 1,
        "corrected_fields": 1,
        "job_errors": {},
        "runs": {
            "extractor": {
                "status": "done",
                "model": "sonnet",
                "prompt_version": "extraction-v1",
                "batches": 1,
                "decided": 1,
                "omitted": 0,
                "requoted": 0,
                "api_equivalent_usd": 0.5,
                "error": None,
            },
            "verifier": {
                "status": "done",
                "model": "opus",
                "prompt_version": "extraction-v1",
                "batches": 1,
                "decided": 1,
                "omitted": 0,
                "requoted": 0,
                "api_equivalent_usd": 1.0,
                "error": None,
            },
        },
    }
    assert exported == {"path": str(csv_path), "studies": 1}
    assert csv_path.read_text(encoding="utf-8") == (
        "key,title,year,doi,sample,sample_quote,sample_check,sample_note,"
        "outcome,outcome_quote,outcome_check,outcome_note\n"
        f'pubmed:1,{TITLE},,10.1/a,40 adults,"In 40 adults, high-intensity interval",'
        "verified,,HbA1c fell by 0.6%,lowered HbA1c by 0.6%,corrected,Effect size left out\n"
    )


@pytest.mark.anyio
async def test_a_pilot_charts_only_the_first_studies_with_the_given_model() -> None:
    models: list[str | None] = []
    async with Client(_charting_server(models)) as client:
        await _included_on_full_text(client)
        await _call(client, "set_extraction_form", review_id="r1", form=FORM)
        await _call(
            client, "run_extraction", review_id="r1", role="extractor", limit=0, model="haiku"
        )
        status = await _call(client, "extraction_status", review_id="r1")
    assert models[-1] == "haiku"
    assert (status["extracted"], status["runs"]["extractor"]["model"]) == (0, "haiku")


@pytest.mark.anyio
async def test_charting_refusals_are_tool_errors(tmp_path: Path) -> None:
    models: list[str | None] = []
    async with Client(_charting_server(models)) as client:
        await _included_on_full_text(client)
        no_form = await _error(client, "run_extraction", review_id="r1", role="extractor")
        bad_form = await _error(
            client,
            "set_extraction_form",
            review_id="r1",
            form=[{"name": "Bad Name", "description": "d"}],
        )
        nothing = await _error(
            client, "export_extraction", review_id="r1", path=str(tmp_path / "x.csv")
        )
        await _call(client, "set_extraction_form", review_id="r1", form=FORM)
        await _call(client, "run_extraction", review_id="r1", role="extractor")
        changed = await _error(client, "set_extraction_form", review_id="r1", form=FORM[:1])
        replaced = await _call(
            client, "set_extraction_form", review_id="r1", form=FORM[:1], replace=True
        )
    assert no_form == (
        "Error executing tool run_extraction: Set the charting form first "
        "(set_extraction_form), before reading any study"
    )
    assert bad_form == (
        "Error executing tool set_extraction_form: Field name 'Bad Name': use a-z, 0-9 and _"
    )
    assert nothing == (
        "Error executing tool export_extraction: No study is charted yet: run run_extraction "
        'with role="extractor" first'
    )
    assert changed == (
        "Error executing tool set_extraction_form: This form differs from the one used to "
        "chart 1 studies: pass replace=true to discard their charting and start again with "
        "the new form"
    )
    assert replaced == {"fields": ["sample"], "discarded": 1}


@pytest.mark.anyio
async def test_charting_needs_a_judge_and_is_not_started_twice() -> None:
    store = ReviewStore(new_id=lambda: "r1")
    server = create_server(store, Sources({"pubmed": _pubmed}, _chaser, _suggest))
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        no_judge = await _error(client, "run_extraction", review_id="r1", role="extractor")
    deferred = Deferred(finish_after=1000)
    async with Client(_charting_server([], submit=deferred.submit)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "set_extraction_form", review_id="r1", form=FORM)
        await _call(client, "run_extraction", review_id="r1", role="extractor")
        twice = await _error(client, "run_extraction", review_id="r1", role="extractor")
        locked = await _error(client, "set_extraction_form", review_id="r1", form=FORM[:1])
        other_role = await _call(client, "run_extraction", review_id="r1", role="verifier")
    assert no_judge == (
        "Error executing tool run_extraction: No model is configured for automated charting "
        "on this server"
    )
    assert twice == (
        "Error executing tool run_extraction: The extractor is already running; follow it "
        "with extraction_status"
    )
    assert locked == (
        "Error executing tool set_extraction_form: Charting is running; wait for it to "
        "finish (extraction_status)"
    )
    assert other_role["started"] is True


def test_direct_charting_defaults(tmp_path: Path) -> None:
    tools = mcp_server.Tools.build(
        ToolContext(
            ReviewStore(new_id=lambda: "r1"),
            Sources({"pubmed": _pubmed}, _chaser, _suggest, judge=lambda m: _ChartingJudge(m, [])),
            submit=_run_now,
        )
    )
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    tools.extraction.set_extraction_form("r1", FORM)
    assert tools.extraction.set_extraction_form("r1", FORM[:1]) == {
        "fields": ["sample"],
        "discarded": 0,
    }
    tools.extraction.run_extraction("r1", "extractor")
    assert tools.extraction.extraction_status("r1")["runs"]["extractor"]["model"] == "sonnet"
    tools.extraction.run_extraction("r1", "verifier")
    assert tools.extraction.extraction_status("r1")["runs"]["verifier"]["model"] == "opus"
    with pytest.raises(ToolError, match="No study is charted yet"):
        tools.extraction.export_extraction("r1", str(tmp_path / "c.csv"))


def test_direct_form_is_kept_whole_and_saved_and_defaults_protect_work(tmp_path: Path) -> None:
    def tools_on(folder: Path) -> mcp_server.Tools:
        return mcp_server.Tools.build(
            ToolContext(
                ReviewStore(new_id=lambda: "r1", archive=ReviewFiles(folder)),
                Sources(
                    {"pubmed": _pubmed, "openalex": _openalex},
                    _chaser,
                    _suggest,
                    judge=lambda m: _ChartingJudge(m, []),
                    finder=_Finder(),
                ),
                submit=_run_now,
            )
        )

    tools = tools_on(tmp_path / "reviews")
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    tools.search.search_sources("r1")
    for reviewer in ("first", "second"):
        tools.screening.record_screening(
            "r1", reviewer, [{"record_id": "pubmed:1", "decision": "include", "reason": "Fits: x"}]
        )
    tools.full_text.retrieve_full_texts("r1")
    for reviewer in ("first", "second"):
        tools.screening.run_screening_pass("r1", reviewer, CRITERIA, stage="full_text")
    tools.extraction.set_extraction_form("r1", FORM)
    restarted = tools_on(tmp_path / "reviews")  # the form was saved with the review
    review = restarted.extraction.context.store.get("r1")
    assert review is not None
    assert review.extraction_form == (
        FormField("sample", "Participants studied"),
        FormField("outcome", "Main outcome", ("HbA1c", "HbA1c fell by 0.6%"), multiple=True),
    )
    restarted.extraction.run_extraction("r1", "extractor")
    with pytest.raises(ToolError, match="This form differs"):  # replace defaults to false
        restarted.extraction.set_extraction_form("r1", FORM[:1])
    path = tmp_path / "charting.csv"
    path.write_text("earlier table", encoding="utf-8")
    with pytest.raises(ToolError, match="already exists"):  # overwrite defaults to false
        restarted.extraction.export_extraction("r1", str(path))
    assert restarted.extraction.export_extraction("r1", str(path), overwrite=True)["studies"] == 1


# ------------------------------------------------------- screening done elsewhere


@pytest.mark.anyio
async def test_screening_done_in_another_tool_is_imported_and_the_work_goes_on(
    tmp_path: Path,
) -> None:
    exported = tmp_path / "all.ris"
    kept = tmp_path / "included.ris"
    async with Client(_full_text_server(_Finder())) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        await _call(client, "export_records", review_id="r1", path=str(exported))
        first_entry = exported.read_text(encoding="utf-8").split("ER  -")[0] + "ER  -\n"
        kept.write_text(first_entry, encoding="utf-8")  # Rayyan kept only the first record
        imported = await _call(
            client, "import_included", review_id="r1", path=str(kept), screened_in="Rayyan"
        )
        refused = await _error(
            client,
            "record_screening",
            review_id="r1",
            reviewer="first",
            decisions=[{"record_id": "openalex:W2", "decision": "include", "reason": "x"}],
        )
        retrieved = await _call(client, "retrieve_full_texts", review_id="r1")
        status = await _call(client, "screening_status", review_id="r1")
        report = await _call(client, "prisma_report", review_id="r1")
    assert imported == {
        "stage": "title_abstract",
        "screened_in": "Rayyan",
        "included": 1,
        "excluded": 1,
    }
    assert refused == (
        "Error executing tool record_screening: title_abstract screening was done outside "
        "litpilot (Rayyan): its decisions cannot be added to here"
    )
    assert retrieved["full_texts"]["sought"] == 1
    assert (status["included"], status["excluded"], status["undecided"]) == (1, 1, 0)
    assert (
        "Title and abstract screening was done outside litpilot (Rayyan, file "
        "included.ris imported 2026-12-01)"
    ) in report["markdown"]


@pytest.mark.anyio
async def test_importing_unknown_records_or_an_unreadable_file_is_a_tool_error(
    tmp_path: Path,
) -> None:
    unknown = tmp_path / "unknown.ris"
    unknown.write_text("TY  - JOUR\nTI  - A study the search never found\nER  -\n", "utf-8")
    junk = tmp_path / "junk.txt"
    junk.write_text("not an export", encoding="utf-8")
    async with Client(_full_text_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        not_in_review = await _error(
            client, "import_included", review_id="r1", path=str(unknown), screened_in="Rayyan"
        )
        unreadable = await _error(
            client, "import_included", review_id="r1", path=str(junk), screened_in="Rayyan"
        )
    assert not_in_review == (
        "Error executing tool import_included: 1 records of the file are not in the review: "
        "'A study the search never found'. Import them with import_export and deduplicate "
        "first, or remove them from the file"
    )
    assert unreadable.startswith("Error executing tool import_included: Unrecognised export")


def test_direct_import_defaults_to_title_abstract_and_is_saved(tmp_path: Path) -> None:
    def tools_on(folder: Path) -> mcp_server.Tools:
        return mcp_server.Tools.build(
            ToolContext(
                ReviewStore(new_id=lambda: "r1", archive=ReviewFiles(folder)),
                Sources({"pubmed": _pubmed, "openalex": _openalex}, _chaser, _suggest),
                submit=_run_now,
            )
        )

    tools = tools_on(tmp_path / "reviews")
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    tools.search.search_sources("r1")
    kept = tmp_path / "included.ris"
    kept.write_text(f"TY  - JOUR\nTI  - {TITLE}\nDO  - 10.1/a\nER  -\n", encoding="utf-8")
    assert tools.screening.import_included("r1", str(kept), "Zotero")["stage"] == "title_abstract"
    review = tools_on(tmp_path / "reviews").screening.context.store.get("r1")
    assert review is not None
    assert review.outside_screening["title_abstract"].included == ("pubmed:1",)


# ------------------------------------------------- citation chasing from the review


def _seed_recording_server(seen: list[Seeds]) -> MCPServer:
    def chaser(seeds: Seeds) -> ChaseResult:
        seen.append(seeds)
        return _chaser(seeds)

    searchers = {"pubmed": _pubmed, "openalex": _openalex}
    store = ReviewStore(new_id=lambda: "r1")
    return create_server(store, Sources(searchers, chaser, _suggest), submit=_run_now)


@pytest.mark.anyio
async def test_chase_seeds_from_the_records_included_at_a_stage() -> None:
    seen: list[Seeds] = []
    async with Client(_seed_recording_server(seen)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
        chased = await _call(client, "chase_citations", review_id="r1", from_stage="title_abstract")
        # a record can be left out by any of its source keys (openalex:W1 is pubmed:1's)
        await _call(
            client,
            "chase_citations",
            review_id="r1",
            from_stage="title_abstract",
            exclude=["openalex:W1"],
        )
    assert seen == [Seeds(dois=("10.1/a", "10.1/b")), Seeds(dois=("10.1/b",))]
    assert chased["seeds_given"] == 2


@pytest.mark.anyio
async def test_chase_from_a_stage_refuses_unknown_exclusions_and_an_empty_stage() -> None:
    async with Client(_seed_recording_server([])) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        nothing = await _error(client, "chase_citations", review_id="r1", from_stage="full_text")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "exclude"})
        not_included = await _error(
            client,
            "chase_citations",
            review_id="r1",
            from_stage="title_abstract",
            exclude=["openalex:W2", "zz:9"],
        )
        no_stage = await _error(
            client, "chase_citations", review_id="r1", identifiers=["10.1/a"], exclude=["x:1"]
        )
    prefix = "Error executing tool chase_citations: "
    assert nothing == f"{prefix}Give at least one DOI or PMID of an included study"
    assert not_included == (
        f"{prefix}Not included at title_abstract, so cannot be excluded: openalex:W2, zz:9"
    )
    assert no_stage == f"{prefix}exclude is only for from_stage"


@pytest.mark.anyio
async def test_chase_reads_back_our_own_csv_and_ris_exports(tmp_path: Path) -> None:
    seen: list[Seeds] = []
    async with Client(_seed_recording_server(seen)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "exclude"})
        for name in ("inc.csv", "inc.ris"):
            path = str(tmp_path / name)
            await _call(
                client,
                "export_records",
                review_id="r1",
                path=path,
                which="included_title_abstract",
            )
            await _call(client, "chase_citations", review_id="r1", included_path=path)
    assert seen == [Seeds(dois=("10.1/a",)), Seeds(dois=("10.1/a",))]


# --------------------------------------------------------- versions of one work

WORK = "RewardDS: privacy-preserving fine-tuning with synthetic data"


def _versions(_: Protocol) -> SourceResult:
    records = (
        Record("openalex", "W1", WORK, authors=("Ma, Wei",), doi="10.48448/talk"),
        Record("openalex", "W2", WORK, authors=("Wei Ma",), doi="10.18653/paper"),
    )
    return SourceResult("openalex", "OA Q", 2, records)


@pytest.mark.anyio
async def test_status_lists_inconsistent_works_and_the_resolver_settles_them() -> None:
    store = ReviewStore(new_id=lambda: "r1")
    server = create_server(store, Sources({"openalex": _versions}, _chaser, _suggest))
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"openalex:W1": "exclude", "openalex:W2": "include"})
        before = await _call(client, "screening_status", review_id="r1")
        batch = await _call(client, "screening_batch", review_id="r1", reviewer="resolver")
        after = await _screen(client, "resolver", {"openalex:W1": "include"})
    assert before["inconsistent_works"] == [["openalex:W1", "openalex:W2"]]
    assert (before["included"], before["undecided"]) == (0, 2)
    assert [r["record_id"] for r in batch["records"]] == ["openalex:W1", "openalex:W2"]
    assert after["inconsistent_works"] == []
    assert after["works"] == {
        "rule": VERSION_RULE,
        "count": 1,
        "included": 1,
        "excluded": 0,
        "undecided": 0,
        "linked": [["openalex:W1", "openalex:W2"]],
    }
    assert after["included"] == 2


class _FlakyFinder(_Finder):
    """Fails every record the first time (a transient HTTP 502), then works as _Finder."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def fetch(self, record: Record) -> _Found:
        self.asked.append(record.key)
        if self.asked.count(record.key) == 1:
            raise RuntimeError("HTTP 502")
        return super().fetch(record)


@pytest.mark.anyio
async def test_retry_seeks_again_only_the_failed_retrievals() -> None:
    finder = _FlakyFinder()
    async with Client(_full_text_server(finder)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
        first = await _call(client, "retrieve_full_texts", review_id="r1")
        again = await _call(client, "retrieve_full_texts", review_id="r1")
        retried = await _call(client, "retrieve_full_texts", review_id="r1", retry=True)
    assert first["not_retrieved"] == {"pubmed:1": "HTTP 502", "openalex:W2": "HTTP 502"}
    assert again["full_texts"] == first["full_texts"]  # by default, never sought twice
    assert retried["retried"] == ["pubmed:1", "openalex:W2"]
    assert retried["not_retrieved"] == {"openalex:W2": "no open-access PDF found"}
    assert retried["full_texts"]["retrieved"] == 1
    assert finder.asked == ["pubmed:1", "openalex:W2", "pubmed:1", "openalex:W2"]


@pytest.mark.anyio
async def test_status_lists_data_left_under_merged_away_keys() -> None:
    store = ReviewStore(new_id=lambda: "r1")
    sources = Sources({"openalex": _openalex}, _chaser, _suggest, finder=_Finder())
    async with Client(create_server(store, sources, now=lambda: NOON, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        await _screen(client, "first", {"openalex:W1": "include"})
        review = store.get("r1")
        assert review is not None
        # A later source holds the same study first: openalex:W1 is now merged away.
        pubmed = SourceResult("pubmed", "Q", 1, (Record("pubmed", "1", TITLE, doi="10.1/a"),))
        review.searches = {"pubmed": SourceSearch(SearchStatus.DONE, pubmed), **review.searches}
        review.full_texts["openalex:W1"] = FullTextInfo(False, NOON, reason="HTTP 502")
        await _screen(client, "first", {"pubmed:1": "exclude"})
        status = await _call(client, "screening_status", review_id="r1")
        retrieval = await _call(client, "retrieve_full_texts", review_id="r1")
    assert status["merged_away"] == [
        {
            "key": "openalex:W1",
            "record_id": "pubmed:1",
            "data": "title_abstract first decision: include",
            "dated": NOON.isoformat(),
            "used": "exclude",
        },
        {
            "key": "openalex:W1",
            "record_id": "pubmed:1",
            "data": "full text (not retrieved)",
            "dated": NOON.isoformat(),
            "used": None,
        },
    ]
    assert retrieval["not_retrieved"] == {}  # the merged-away key's failure is not counted


@pytest.mark.anyio
async def test_folder_of_pdfs_is_attached_by_doi(tmp_path: Path) -> None:
    folder = tmp_path / "paperpile"
    folder.mkdir()
    text = "In 40 adults, high-intensity interval training lowered HbA1c by 0.6%."
    (folder / "hiit.pdf").write_bytes(make_pdf([["doi: 10.1073/PNAS.2011796118", text]]))
    (folder / "nodoi.PDF").write_bytes(make_pdf([["No identifier here."]]))
    (folder / "broken.pdf").write_bytes(b"not a pdf")
    (folder / "notes.txt").write_text("skipped: not a PDF file name")

    def search(_: Protocol) -> SourceResult:
        records = (
            Record("openalex", "W1", TITLE, doi="10.1016/j.cortex.2020.01.001"),
            Record("openalex", "W2", "Mind wandering and EEG", doi="10.1073/pnas.2011796118"),
        )
        return SourceResult("openalex", "Q", 2, records)

    store = ReviewStore(new_id=lambda: "r1")
    server = create_server(store, Sources({"openalex": search}, _chaser, _suggest), submit=_run_now)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"openalex:W1": "include", "openalex:W2": "include"})
        result = await _call(client, "add_full_text_folder", review_id="r1", folder=str(folder))
        missing = await _error(
            client, "add_full_text_folder", review_id="r1", folder=str(tmp_path / "none")
        )
    assert result == {
        "matched": {"hiit.pdf": "openalex:W2"},
        "unmatched": {"nodoi.PDF": "no DOI found in the PDF"},
        "ambiguous": {},
        "refused": {},
        "unreadable": {"broken.pdf": "broken.pdf is not a PDF"},
        "full_texts": {"sought": 2, "retrieved": 1, "not_retrieved": 0, "pending": 1},
    }
    assert missing == f"Error executing tool add_full_text_folder: No folder at {tmp_path / 'none'}"


NO_KEY_NOTE = (
    "No OPENALEX_API_KEY is set: OpenAlex returns at most 100 results without a free API "
    "key, so a larger OpenAlex search or citation search stops with an error. Get a key "
    "at openalex.org and set OPENALEX_API_KEY before searching."
)


@pytest.mark.anyio
async def test_create_review_warns_when_no_openalex_key_is_set() -> None:
    keyless = Sources({"pubmed": _pubmed}, _chaser, _suggest, openalex_keyed=False)
    async with Client(create_server(ReviewStore(new_id=lambda: "r1"), keyless)) as client:
        created = await _call(client, "create_review", **PROTOCOL)
        chase = next(t for t in (await client.list_tools()).tools if t.name == "chase_citations")
    async with Client(_server()) as client:
        keyed = await _call(client, "create_review", **PROTOCOL)
    assert created["notes"] == [NO_KEY_NOTE]
    assert keyed["notes"] == []
    assert "Without an OpenAlex API key" in (chase.description or "")


@pytest.mark.anyio
async def test_create_review_lists_terms_a_source_searches_differently_as_warnings() -> None:
    adults = {"element": "Population", "label": "adults", "free_text": ["adult*", "grown-up*"]}
    protocol = {**PROTOCOL, "concepts": [*PROTOCOL["concepts"], adults]}
    async with Client(_server()) as client:
        plain = await _call(client, "create_review", **PROTOCOL)
        warned = await _call(client, "create_review", **protocol)
    assert plain["warnings"] == []
    assert warned["warnings"] == [
        "OpenAlex: Truncated term 'grown-up*' searched without truncation as 'grown-up': "
        "OpenAlex splits it at the punctuation and refuses '*' after fewer than 3 characters "
        "('up*'); add the other word forms you need",
        "ClinicalTrials.gov: adults: 2 of 2 free-text terms rely on truncation, which "
        "ClinicalTrials.gov lacks; they are searched as generated word forms (see notes), so "
        "check that these cover the words you need",
    ]


def _eeg_search(_: Protocol) -> SourceResult:
    records = (
        Record("openalex", "W1", TITLE, doi="10.1016/j.cortex.2020.01.001"),
        Record("openalex", "W2", "Mind wandering and EEG", doi="10.1073/pnas.2011796118"),
    )
    return SourceResult("openalex", "Q", 2, records)


@pytest.mark.anyio
async def test_folder_and_retry_results_are_saved_and_oversized_files_skipped(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "pdfs"
    folder.mkdir()
    with (folder / "a_huge.pdf").open("wb") as huge:
        huge.truncate(MAX_PDF_BYTES + 1)
    with (folder / "c_edge.pdf").open("wb") as edge:  # exactly 40 MB: read, then refused
        edge.truncate(MAX_PDF_BYTES)
    (folder / "b.pdf").write_bytes(make_pdf([["doi: 10.1073/pnas.2011796118", "EEG text."]]))
    saved = tmp_path / "reviews"
    finder = _FlakyFinder()
    sources = Sources({"openalex": _eeg_search}, _chaser, _suggest, finder=finder)
    store = ReviewStore(new_id=lambda: "r1", archive=ReviewFiles(saved))
    async with Client(create_server(store, sources, now=lambda: NOON, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"openalex:W1": "include", "openalex:W2": "include"})
        await _call(client, "retrieve_full_texts", review_id="r1")
        added = await _call(client, "add_full_text_folder", review_id="r1", folder=str(folder))
    on_disk = ReviewFiles(saved).load("r1")
    assert on_disk is not None
    assert on_disk.full_texts["openalex:W2"].url == "file:b.pdf"
    assert added["unreadable"] == {
        "a_huge.pdf": "a_huge.pdf is larger than 40 MB",
        "c_edge.pdf": "c_edge.pdf is not a PDF",
    }
    assert added["matched"] == {"b.pdf": "openalex:W2"}
    never_run: list[Callable[[], None]] = []  # the retrieval itself is not run here
    restarted = create_server(
        ReviewStore(archive=ReviewFiles(saved)), sources, submit=never_run.append
    )
    async with Client(restarted) as client:
        retried = await _call(
            client, "retrieve_full_texts", review_id="r1", retry=True, wait_seconds=0
        )
    reloaded = ReviewFiles(saved).load("r1")
    assert reloaded is not None
    assert retried["retried"] == ["openalex:W1"]
    assert sorted(reloaded.full_texts) == ["openalex:W2"]  # the failure was forgotten, saved


# ------------------------------------------------------------------ author search


def _author_search(protocol: Protocol, authors: Sequence[str]) -> SourceResult:
    if list(authors) == ["nobody"]:
        raise SourceError("'nobody' is not an ORCID or an OpenAlex author id (A123...)")
    records = (
        Record("authors", "W1", TITLE, doi="10.1/a"),  # also found by the topic search
        Record("authors", "W7", "A consortium paper outside the topic search", doi="10.7/z"),
    )
    notes = tuple(f"{a} = A1 (Jane Smallwood, 2 works)" for a in authors)
    return SourceResult("authors", "filter=author.id:A1", 2, records, notes)


@pytest.mark.anyio
async def test_author_search_adds_a_source_whose_records_are_deduplicated(
    tmp_path: Path,
) -> None:
    sources = Sources({"pubmed": _pubmed}, _chaser, _suggest, author_searcher=_author_search)
    store = ReviewStore(new_id=lambda: "r1")
    async with Client(create_server(store, sources, now=lambda: NOON, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        found = await _call(
            client, "search_authors", review_id="r1", authors=["0000-0002-1825-0097"]
        )
        refused = await _error(client, "search_authors", review_id="r1", authors=["nobody"])
        report = await _call(client, "prisma_report", review_id="r1")
    assert found == {
        "hits": 2,
        "retrieved": 2,
        "authors": ["0000-0002-1825-0097 = A1 (Jane Smallwood, 2 works)"],
        "identified": {"pubmed": 1, "authors": 2},
        "duplicates_removed": 1,
        "notices_linked": 0,
        "to_screen": 2,
    }
    assert refused == (
        "Error executing tool search_authors: 'nobody' is not an ORCID or an OpenAlex "
        "author id (A123...)"
    )
    assert "OpenAlex (author search)" in report["markdown"]
    assert "filter=author.id:A1" in report["markdown"]


@pytest.mark.anyio
async def test_author_search_needs_a_configured_searcher() -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        message = await _error(client, "search_authors", review_id="r1", authors=["A1"])
    assert message == (
        "Error executing tool search_authors: No author search is configured on this server"
    )


@pytest.mark.anyio
async def test_author_search_is_saved_with_its_date_and_the_reviews_protocol(
    tmp_path: Path,
) -> None:
    asked: list[str] = []

    def searcher(protocol: Protocol, authors: Sequence[str]) -> SourceResult:
        asked.append(protocol.title)
        return _author_search(protocol, authors)

    sources = Sources({"pubmed": _pubmed}, _chaser, _suggest, author_searcher=searcher)
    store = ReviewStore(new_id=lambda: "r1", archive=ReviewFiles(tmp_path))
    async with Client(create_server(store, sources, now=lambda: NOON, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_authors", review_id="r1", authors=["A1"])
    saved = ReviewFiles(tmp_path).load("r1")
    assert saved is not None
    assert saved.searches["authors"].finished_at == NOON
    assert asked == ["HIIT in T2D"]


# ----------------------------------------------------- iterative citation rounds


@pytest.mark.anyio
async def test_citation_rounds_add_up_and_the_next_round_seeds_only_new_includes(
    tmp_path: Path,
) -> None:
    seen: list[Seeds] = []
    found = {
        1: ChaseResult(
            (Record("seed", "W1", TITLE, doi="10.1/a"),),
            (),
            (),
            (Record("forward", "W9", "A citing study title long enough to compare", doi="10.9/9"),),
        ),
        2: ChaseResult(
            (),
            (),
            (Record("backward", "W8", "A study found by the second round only", doi="10.8/8"),),
            (),
        ),
    }

    def chaser(seeds: Seeds) -> ChaseResult:
        seen.append(seeds)
        return found[min(len(seen), 2)]

    store = ReviewStore(new_id=lambda: "r1")
    sources = Sources({"pubmed": _pubmed, "openalex": _openalex}, chaser, _suggest)
    async with Client(create_server(store, sources, now=lambda: NOON, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "exclude"})
        first = await _call(client, "chase_citations", review_id="r1", from_stage="title_abstract")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"forward:W9": "include"})
        second = await _call(
            client, "chase_next_round", review_id="r1", from_stage="title_abstract"
        )
        await _screen(client, "first", {"backward:W8": "exclude"})
        refused = await _error(client, "drop_last_citation_round", review_id="r1")
        status = await _call(client, "screening_status", review_id="r1")
        exported = tmp_path / "citations.csv"
        await _call(client, "export_records", review_id="r1", path=str(exported), which="citations")
    assert seen == [Seeds(dois=("10.1/a",)), Seeds(dois=("10.9/9",))]
    assert (first["round"], first["new_records"]) == (1, 1)
    assert (second["round"], second["new_records"], second["total_new_records"]) == (2, 1, 2)
    assert second["seeds_already_chased"] == ["pubmed:1"]
    assert [r["round"] for r in second["rounds"]] == [1, 2]
    assert refused == (
        "Error executing tool drop_last_citation_round: Round 2 cannot be replaced: 1 of "
        "its 1 records already have screening decisions"
    )
    assert [r["cited_by_included"] for r in status["citation_rounds"]] == [0, 1]
    assert [
        (r["round"], r["new_records"], r["title_abstract"]) for r in status["citation_rounds"]
    ] == [
        (1, 1, {"included": 1, "excluded": 0, "undecided": 0}),
        (2, 1, {"included": 0, "excluded": 0, "undecided": 1}),
    ]
    rows = list(csv.reader(exported.open(encoding="utf-8")))
    assert [(row[1], row[-1]) for row in rows] == [
        ("record_id", "round"),
        ("forward:W9", "1"),
        ("backward:W8", "2"),
    ]


@pytest.mark.anyio
async def test_status_reports_each_round_s_convergence_and_the_stopping_rule_s_verdict() -> None:
    found = ChaseResult(
        (Record("seed", "W1", TITLE, doi="10.1/a"),),
        (),
        (),
        (Record("forward", "W9", "A citing study title long enough to compare", doi="10.9/9"),),
    )
    store = ReviewStore(new_id=lambda: "r1")
    sources = Sources({"pubmed": _pubmed, "openalex": _openalex}, lambda _: found, _suggest)
    async with Client(create_server(store, sources, now=lambda: NOON, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "exclude"})
        chased = await _call(client, "chase_citations", review_id="r1", from_stage="title_abstract")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"forward:W9": "include"})
        waiting = await _call(client, "screening_status", review_id="r1")
        entries = [{"record_id": "forward:W9", "decision": "include", "reason": "Fits: yes"}]
        for reviewer in ("first", "second"):
            await _call(
                client,
                "record_screening",
                review_id="r1",
                reviewer=reviewer,
                decisions=entries,
                stage="full_text",
            )
        settled = await _call(client, "screening_status", review_id="r1")
        ruled = await _call(client, "set_stopping_rule", review_id="r1", last_below=5, max_rounds=3)
        refused = await _error(client, "set_stopping_rule", review_id="r1", last_below=0)
    assert chased["stopping"] == {
        "last_below": 1,
        "max_rounds": None,
        "due": None,
        "verdict": "Round 1 is not fully screened: 1 of its records still to judge",
    }
    assert waiting["citation_convergence"] == [
        {
            "round": 1,
            "reached": 1,
            "already_known": 0,
            "included": 0,
            "included_already_known": 0,
            "new_included": 0,
            "saturation": None,
            "to_judge": 1,
            "without_full_text": 0,
        }
    ]
    assert settled["citation_convergence"][0]["included"] == 1
    assert settled["stopping"]["verdict"] == "Round 2 is due: round 1 added 1 new included study"
    assert ruled == {
        "last_below": 5,
        "max_rounds": 3,
        "due": False,
        "verdict": "Stop: round 1 added 1 new included study, fewer than 5, so it was the last "
        "round",
    }
    assert refused == "Error executing tool set_stopping_rule: last_below must be 1 or more"


@pytest.mark.anyio
async def test_a_round_nobody_screened_yet_is_dropped_then_rerun() -> None:
    seen: list[Seeds] = []

    def chaser(seeds: Seeds) -> ChaseResult:
        seen.append(seeds)
        return _chaser(seeds)

    store = ReviewStore(new_id=lambda: "r1")
    sources = Sources({"pubmed": _pubmed}, chaser, _suggest)
    async with Client(create_server(store, sources, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        none_yet = await _error(client, "drop_last_citation_round", review_id="r1")
        await _call(client, "chase_citations", review_id="r1", identifiers=["10.1/a"])
        dropped = await _call(client, "drop_last_citation_round", review_id="r1")
        rerun = await _call(client, "chase_citations", review_id="r1", identifiers=["10.1/b"])
    assert none_yet == (
        "Error executing tool drop_last_citation_round: No citation round to replace: call "
        "chase_citations first"
    )
    assert dropped == {"dropped_round": 1, "rounds_left": 0}
    assert (rerun["round"], len(rerun["rounds"])) == (1, 1)
    assert seen == [Seeds(dois=("10.1/a",)), Seeds(dois=("10.1/b",))]


@pytest.mark.anyio
async def test_a_failed_round_is_reported_with_zero_counts_and_its_error() -> None:
    def failing(_: Seeds) -> ChaseResult:
        raise SourceError("openalex: HTTP 500: down")

    store = ReviewStore(new_id=lambda: "r1")
    sources = Sources({"pubmed": _pubmed}, failing, _suggest)
    async with Client(create_server(store, sources, now=lambda: NOON, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        message = await _error(client, "chase_citations", review_id="r1", identifiers=["10.1/a"])
        status = await _call(client, "screening_status", review_id="r1")
    assert message == "Error executing tool chase_citations: openalex: HTTP 500: down"
    assert status["citation_rounds"] == [
        {
            "round": 1,
            "status": "failed",
            "searched_on": "2026-12-01",
            "seeds_given": 1,
            "seeds_found": 0,
            "cited_by_included": 0,
            "citing_included": 0,
            "new_records": 0,
            "title_abstract": {"included": 0, "excluded": 0, "undecided": 0},
            "full_text": {"included": 0, "excluded": 0, "undecided": 0},
            "error": "openalex: HTTP 500: down",
        }
    ]


@pytest.mark.anyio
async def test_next_round_honours_exclude_and_a_dropped_round_is_saved(tmp_path: Path) -> None:
    seen: list[Seeds] = []

    def chaser(seeds: Seeds) -> ChaseResult:
        seen.append(seeds)
        return _chaser(seeds)

    store = ReviewStore(new_id=lambda: "r1", archive=ReviewFiles(tmp_path))
    sources = Sources({"pubmed": _pubmed, "openalex": _openalex}, chaser, _suggest)
    async with Client(create_server(store, sources, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
        await _call(
            client,
            "chase_next_round",
            review_id="r1",
            from_stage="title_abstract",
            exclude=["openalex:W2"],
        )
        unknown = await _error(
            client, "chase_next_round", review_id="r1", from_stage="title_abstract", exclude=["x:1"]
        )
        await _call(client, "drop_last_citation_round", review_id="r1")
    assert seen == [Seeds(dois=("10.1/a",))]
    assert unknown == (
        "Error executing tool chase_next_round: Not included at title_abstract, so cannot "
        "be excluded: x:1"
    )
    saved = ReviewFiles(tmp_path).load("r1")
    assert saved is not None
    assert saved.chases == []


def test_next_round_seeds_from_full_text_by_default() -> None:
    tools = mcp_server.Tools.build(
        ToolContext(
            ReviewStore(new_id=lambda: "r1"), Sources({"pubmed": _pubmed}, _chaser, _suggest)
        )
    )
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    with pytest.raises(ToolError, match=r"^Give at least one DOI or PMID"):
        tools.citations.chase_next_round("r1")  # nothing included on full text yet


# ------------------------------------------------------------------ output folder


def _output_server(tmp_path: Path) -> MCPServer:
    store = ReviewStore(new_id=lambda: "r1", archive=ReviewFiles(tmp_path / "reviews"))
    sources = Sources({"pubmed": _pubmed, "openalex": _openalex}, _chaser, _suggest)
    return create_server(store, sources, now=lambda: NOON, submit=_run_now)


@pytest.mark.anyio
async def test_output_folder_is_written_at_once_and_after_each_step(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    server = _output_server(tmp_path)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        set_ = await _call(client, "set_output_folder", review_id="r1", folder=str(out))
        before = (out / "included_title_abstract.csv").read_text(encoding="utf-8")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "exclude"})
        status = await _call(client, "screening_status", review_id="r1")
    assert set_["written"] == [
        "STATUS.md",
        "search.csv",
        "citations.csv",
        "included_title_abstract.csv",
        "included_full_text.csv",
        "missing_full_texts.csv",
        "prisma.md",
        "prisma_flow.svg",
        "MANIFEST.json",
    ]
    assert sorted(p.name for p in out.iterdir()) == sorted(set_["written"])
    assert before.count("\n") == 1  # header only before any decision
    after = list(csv.reader((out / "included_title_abstract.csv").open(encoding="utf-8")))
    assert [row[1] for row in after] == ["record_id", "pubmed:1"]
    status_md = (out / "STATUS.md").read_text(encoding="utf-8")
    assert "after record_screening" in status_md
    assert "| Included | 1 | 0 |" in status_md
    assert status["output_folder"] == {
        "path": str(out),
        "refreshed_at": NOON.isoformat(),
        "step": "record_screening",
        "error": None,
    }


@pytest.mark.anyio
async def test_a_refresh_error_is_reported_and_the_step_still_succeeds(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    server = _output_server(tmp_path)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        await _call(client, "set_output_folder", review_id="r1", folder=str(out))
        for name in sorted(out.iterdir()):
            name.unlink()
        out.rmdir()  # the folder is gone
        decided = await _screen(client, "first", {"pubmed:1": "include"})
        status = await _call(client, "screening_status", review_id="r1")
    assert decided["decided"]["first"] == 1
    assert status["output_folder"]["error"].startswith("[Errno 2] No such file or directory")
    assert status["output_folder"]["step"] == "record_screening"
    saved = ReviewFiles(tmp_path / "reviews").load("r1")
    assert saved is not None
    assert saved.screening["title_abstract"]["first"]["pubmed:1"].verdict == Verdict.INCLUDE


@pytest.mark.anyio
async def test_turning_the_folder_off_stops_refreshes_and_refresh_needs_a_folder(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    server = _output_server(tmp_path)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "set_output_folder", review_id="r1", folder=str(out))
        off = await _call(client, "set_output_folder", review_id="r1", folder=None)
        (out / "STATUS.md").unlink()
        await _call(client, "search_sources", review_id="r1")
        await _screen(client, "first", {"pubmed:1": "include"})
        no_folder = await _error(client, "refresh_output_folder", review_id="r1")
    assert off == {"output_folder": None, "written": []}
    assert not (out / "STATUS.md").exists()
    assert no_folder == (
        "Error executing tool refresh_output_folder: This review has no output folder: "
        "call set_output_folder first"
    )


@pytest.mark.anyio
async def test_refresh_on_demand_rewrites_the_files(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    server = _output_server(tmp_path)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "set_output_folder", review_id="r1", folder=str(out))
        (out / "search.csv").write_text("edited by hand", encoding="utf-8")
        refreshed = await _call(client, "refresh_output_folder", review_id="r1")
    assert refreshed["output_folder"]["step"] == "refresh_output_folder"
    assert (out / "search.csv").read_text(encoding="utf-8").startswith("id,record_id,")


@pytest.mark.anyio
async def test_unusable_output_folders_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    inside = tmp_path / "data" / "litpilot" / "exports"
    inside.mkdir(parents=True)
    a_file = tmp_path / "a.txt"
    a_file.write_text("x", encoding="utf-8")
    read_only = tmp_path / "ro"
    read_only.mkdir()
    read_only.chmod(0o500)
    server = _output_server(tmp_path)
    try:
        async with Client(server) as client:
            await _call(client, "create_review", **PROTOCOL)
            errors = [
                await _error(client, "set_output_folder", review_id="r1", folder=str(path))
                for path in (tmp_path / "no" / "parent", a_file, read_only, inside)
            ]
            relative = await _error(client, "set_output_folder", review_id="r1", folder="out")
    finally:
        read_only.chmod(0o700)
    prefix = "Error executing tool set_output_folder: "
    assert errors == [
        f"{prefix}No folder at {tmp_path / 'no' / 'parent'}",
        f"{prefix}No folder at {a_file}",
        f"{prefix}{read_only} is not writable",
        f"{prefix}{inside} is inside litpilot's own data folder: choose another folder",
    ]
    assert "absolute" in relative


@pytest.mark.anyio
async def test_output_folder_is_created_when_its_parent_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    new = tmp_path / "new"
    inside = tmp_path / "data" / "litpilot" / "exports"
    inside.parent.mkdir(parents=True)
    server = _output_server(tmp_path)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "set_output_folder", review_id="r1", folder=str(new))
        refused = await _error(client, "set_output_folder", review_id="r1", folder=str(inside))
    assert (new / "STATUS.md").is_file()
    assert "inside litpilot's own data folder" in refused
    assert not inside.exists()


@pytest.mark.anyio
async def test_output_folder_in_a_read_only_parent_reports_why_it_was_not_created(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "ro"
    parent.mkdir()
    parent.chmod(0o500)
    server = _output_server(tmp_path)
    try:
        async with Client(server) as client:
            await _call(client, "create_review", **PROTOCOL)
            error = await _error(
                client, "set_output_folder", review_id="r1", folder=str(parent / "out")
            )
    finally:
        parent.chmod(0o700)
    assert error.startswith(f"Error executing tool set_output_folder: Cannot create {parent}/out: ")
    assert "Permission denied" in error


@pytest.mark.anyio
async def test_background_steps_refresh_the_folder_when_they_end(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    store = ReviewStore(new_id=lambda: "r1", archive=ReviewFiles(tmp_path / "reviews"))
    sources = Sources(
        {"pubmed": _pubmed, "openalex": _openalex},
        _chaser,
        _suggest,
        judge=lambda m: _Judge(m, []),
    )
    steps: list[str] = []
    async with Client(create_server(store, sources, now=lambda: NOON, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "set_output_folder", review_id="r1", folder=str(out))
        await _call(client, "search_sources", review_id="r1")
        steps.append(
            (await _call(client, "screening_status", review_id="r1"))["output_folder"]["step"]
        )
        await _call(
            client, "run_screening_pass", review_id="r1", reviewer="first", criteria=CRITERIA
        )
        steps.append(
            (await _call(client, "screening_status", review_id="r1"))["output_folder"]["step"]
        )
    assert steps == ["search_sources", "run_screening_pass"]
    assert "| Records | 2 | 0 |" in (out / "STATUS.md").read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_folder_steps_name_themselves_and_list_what_they_wrote(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    store = ReviewStore(new_id=lambda: "r1", archive=ReviewFiles(tmp_path / "reviews"))
    sources = Sources({"pubmed": _pubmed}, _chaser, _suggest, finder=_Finder())
    async with Client(create_server(store, sources, now=lambda: NOON, submit=_run_now)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        set_ = await _call(client, "set_output_folder", review_id="r1", folder=str(out))
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include"})
        await _call(client, "retrieve_full_texts", review_id="r1")
        retrieved = await _call(client, "screening_status", review_id="r1")
        await _call(client, "set_extraction_form", review_id="r1", form=FORM)
        charted = await _call(client, "refresh_output_folder", review_id="r1")
        status_md = (out / "STATUS.md").read_text(encoding="utf-8")
        (out / "STATUS.md").unlink()
        out.chmod(0o500)
        try:
            failed = await _call(client, "refresh_output_folder", review_id="r1")
        finally:
            out.chmod(0o700)
    assert set_["output_folder"]["step"] == "set_output_folder"
    assert retrieved["output_folder"]["step"] == "retrieve_full_texts"
    assert charted["written"][-1] == "extraction.csv"
    assert (out / "extraction.csv").exists()
    assert failed["written"] == []
    assert failed["output_folder"]["error"].startswith("[Errno 13] Permission denied")
    assert f"- litpilot {__version__}\n" in status_md


@pytest.mark.anyio
async def test_an_extraction_run_refreshes_the_charting_table(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    async with Client(_charting_server([])) as client:
        await _included_on_full_text(client)
        await _call(client, "set_extraction_form", review_id="r1", form=FORM)
        await _call(client, "set_output_folder", review_id="r1", folder=str(out))
        await _call(client, "run_extraction", review_id="r1", role="extractor")
        status = await _call(client, "screening_status", review_id="r1")
    assert status["output_folder"]["step"] == "run_extraction"
    rows = list(csv.reader((out / "extraction.csv").open(encoding="utf-8")))
    assert [row[0] for row in rows] == ["key", "pubmed:1"]


@pytest.mark.anyio
async def test_create_review_shows_how_europe_pmc_searches_a_truncated_phrase() -> None:
    wandering = {
        **PROTOCOL,
        "concepts": [{"element": "Population", "label": "mw", "free_text": ["mind wander*"]}],
    }
    async with Client(_server()) as client:
        created = await _call(client, "create_review", **wandering)
    assert created["open_source_queries"]["europepmc"] == {
        "query": "TITLE_ABS:((mind AND wander*))",
        "notes": [
            "Truncated phrase 'mind wander*': Europe PMC finds nothing with '*' inside a "
            "phrase, so all its words are searched, then each record is kept only if its "
            "title or abstract has the words in this order (any ending where '*' is)"
        ],
    }


def test_every_step_that_changes_the_review_names_itself_in_the_output_folder(
    tmp_path: Path,
) -> None:
    out, pdfs = tmp_path / "out", tmp_path / "pdfs"
    out.mkdir()
    pdfs.mkdir()
    store = ReviewStore(new_id=lambda: "r1")
    sources = Sources(
        {"pubmed": _pubmed},
        _chaser,
        _suggest,
        author_searcher=_author_search,
        finder=_Finder(),
    )
    tools = mcp_server.Tools.build(ToolContext(store, sources, now=lambda: NOON, submit=_run_now))

    def step() -> str | None:
        review = store.get("r1")
        assert review is not None
        assert review.output_folder is not None
        return review.output_folder.step

    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    tools.output.set_output_folder("r1", str(out))
    tools.search.search_sources("r1")
    steps: list[str | None] = []
    export = tmp_path / "embase.ris"
    export.write_text("TY  - JOUR\nTI  - An imported study title, long enough\nER  - \n")
    tools.search.import_export("r1", str(export), "embase")
    steps.append(step())
    tools.search.search_authors("r1", ["0000-0002-1825-0097"])
    steps.append(step())
    tools.citations.chase_citations("r1", identifiers=["10.1/a"])
    steps.append(step())
    tools.citations.drop_last_citation_round("r1")
    steps.append(step())
    for reviewer in ("first", "second"):
        batch = tools.screening.screening_batch("r1", reviewer, size=100)["records"]
        decisions: list[ScreeningInput] = [
            {"record_id": r["record_id"], "decision": "include", "reason": "Fits"} for r in batch
        ]
        tools.screening.record_screening("r1", reviewer, decisions)
    tools.citations.chase_next_round("r1", from_stage="title_abstract")
    steps.append(step())
    tools.screening.screening_audit("r1", size=1)
    steps.append(step())
    tools.extraction.set_extraction_form("r1", FORM)
    steps.append(step())
    tools.full_text.add_full_text_folder("r1", str(pdfs))
    steps.append(step())
    (pdfs / "a.pdf").write_bytes(make_pdf([["Supervised interval training lowered HbA1c"]]))
    tools.full_text.add_full_text("r1", "pubmed:1", str(pdfs / "a.pdf"))
    steps.append(step())
    included = tmp_path / "included.ris"
    included.write_text(f"TY  - JOUR\nTI  - {TITLE}\nDO  - 10.1/a\nER  - \n")
    tools.screening.import_included("r1", str(included), "Rayyan", stage="full_text")
    steps.append(step())
    assert steps == [
        "import_export",
        "search_authors",
        "chase_citations",
        "drop_last_citation_round",
        "chase_next_round",
        "screening_audit",
        "set_extraction_form",
        "add_full_text_folder",
        "add_full_text",
        "import_included",
    ]


def test_direct_retrieval_does_not_retry_by_default() -> None:
    finder = _FlakyFinder()
    store = ReviewStore(new_id=lambda: "r1")
    sources = Sources({"pubmed": _pubmed}, _chaser, _suggest, finder=finder)
    tools = mcp_server.Tools.build(ToolContext(store, sources, now=lambda: NOON, submit=_run_now))
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    tools.search.search_sources("r1")
    for reviewer in ("first", "second"):
        decision: ScreeningInput = {
            "record_id": "pubmed:1",
            "decision": "include",
            "reason": "Fits",
        }
        tools.screening.record_screening("r1", reviewer, [decision])
    tools.full_text.retrieve_full_texts("r1")
    again = tools.full_text.retrieve_full_texts("r1")
    assert (again["retried"], finder.asked) == ([], ["pubmed:1"])


@pytest.mark.anyio
async def test_search_status_lists_the_warnings_of_each_source() -> None:
    def warned(_: Protocol) -> SourceResult:
        return SourceResult("pubmed", "q", 1, (), (), ("PubMed ignored x",))

    sources = Sources({"pubmed": warned, "openalex": _openalex}, _chaser, _suggest)
    server = create_server(ReviewStore(new_id=lambda: "r1"), sources, submit=_run_now)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        searched = await _call(client, "search_sources", review_id="r1")
    assert searched["warnings"] == {"pubmed": ["PubMed ignored x"]}


def test_reviews_folder_can_be_set_for_a_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", "/data/home")
    monkeypatch.setenv("LITPILOT_REVIEWS_DIR", "/work/project/.litpilot")
    assert mcp_server.reviews_folder() == Path("/work/project/.litpilot")
    monkeypatch.setenv("LITPILOT_REVIEWS_DIR", "~/project/.litpilot")
    assert mcp_server.reviews_folder() == Path.home() / "project" / ".litpilot"
    monkeypatch.setenv("LITPILOT_REVIEWS_DIR", "")  # empty: the default
    assert mcp_server.reviews_folder() == Path("/data/home/litpilot/reviews")


def test_a_relative_reviews_folder_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITPILOT_REVIEWS_DIR", ".litpilot")
    with pytest.raises(
        ValueError, match=r"^LITPILOT_REVIEWS_DIR must be an absolute path, not '\.litpilot'$"
    ):
        mcp_server.reviews_folder()


@pytest.mark.anyio
async def test_the_output_folder_may_sit_next_to_a_project_reviews_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    (project / ".litpilot" / "exports").mkdir(parents=True)
    (project / "screening").mkdir()
    monkeypatch.setenv("LITPILOT_REVIEWS_DIR", str(project / ".litpilot"))
    async with Client(_output_server(tmp_path)) as client:
        await _call(client, "create_review", **PROTOCOL)
        inside = await _error(
            client,
            "set_output_folder",
            review_id="r1",
            folder=str(project / ".litpilot" / "exports"),
        )
        beside = await _call(
            client, "set_output_folder", review_id="r1", folder=str(project / "screening")
        )
    assert inside.endswith("is inside litpilot's own data folder: choose another folder")
    assert beside["output_folder"]["path"] == str(project / "screening")


@pytest.mark.anyio
async def test_the_output_folder_holds_the_included_full_texts(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    async with Client(_full_text_server(_Finder())) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        await _call(client, "set_output_folder", review_id="r1", folder=str(out))
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "exclude"})
        await _call(client, "retrieve_full_texts", review_id="r1")
        included = ""
        for verdict in ("include", "exclude"):  # included first, excluded later
            for reviewer in ("first", "second"):
                decision = {"record_id": "pubmed:1", "decision": verdict, "reason": "x: y"}
                await _call(
                    client,
                    "record_screening",
                    review_id="r1",
                    reviewer=reviewer,
                    decisions=[decision],
                    stage="full_text",
                )
            if verdict == "include":
                included = (out / "fulltext" / "pubmed_1.txt").read_text(encoding="utf-8")
    assert included.startswith("In 40 adults, high-intensity interval training")
    manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    assert (manifest["format_version"], manifest["full_texts"]) == (1, {})
    assert list((out / "fulltext").iterdir()) == []  # excluded since: removed


class _ArchiveFailingAfter:
    """Saves normally until `saves` saves, then every save raises (a full disk)."""

    def __init__(self, saves: int) -> None:
        self.left = saves
        self.reviews: dict[str, Review] = {}
        self.texts: dict[tuple[str, str], str] = {}

    def save(self, review: Review) -> None:
        if self.left == 0:
            raise OSError("disk full")
        self.left -= 1
        self.reviews[review.id] = review

    def load(self, review_id: str) -> Review | None:
        return self.reviews.get(review_id)

    def summaries(self) -> list[ReviewSummary]:
        return []

    def save_text(self, review_id: str, key: str, text: str) -> None:
        self.texts[(review_id, key)] = text

    def load_text(self, review_id: str, key: str) -> str | None:
        return self.texts.get((review_id, key))


@pytest.mark.anyio
async def test_a_job_that_fails_is_shown_by_status_and_a_relaunch_resumes() -> None:
    archive = _ArchiveFailingAfter(saves=0)
    store = ReviewStore(new_id=lambda: "r1", archive=archive)
    searchers = {"pubmed": _pubmed, "openalex": _openalex}
    sources = Sources(searchers, _chaser, _suggest, finder=_Finder())
    server = create_server(store, sources, now=lambda: NOON, submit=_run_now)
    async with Client(server) as client:
        archive.left = 1000
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
        archive.left = 0  # the disk fills up: saving after the first record fails
        failed = await _call(client, "retrieve_full_texts", review_id="r1")
        status = await _call(client, "screening_status", review_id="r1", stage="full_text")
        archive.left = 1000  # space freed: a relaunch seeks the record left
        resumed = await _call(client, "retrieve_full_texts", review_id="r1")
        after = await _call(client, "screening_status", review_id="r1", stage="full_text")
    assert (failed["running"], failed["error"]) == (False, "OSError: disk full")
    assert failed["full_texts"]["pending"] == 1
    assert status["job_errors"] == {
        "retrieve_full_texts": {"at": NOON.isoformat(), "error": "OSError: disk full"}
    }
    assert (resumed["error"], resumed["full_texts"]["pending"]) == (None, 0)
    assert after["job_errors"] == {}


@pytest.mark.anyio
async def test_a_screening_pass_whose_review_cannot_be_saved_is_shown(tmp_path: Path) -> None:
    archive = _ArchiveFailingAfter(saves=1000)
    store = ReviewStore(new_id=lambda: "r1", archive=archive)
    sources = Sources({"pubmed": _pubmed}, _chaser, _suggest, judge=lambda m: _Judge(m, []))
    server = create_server(store, sources, now=lambda: NOON, submit=_run_now)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        archive.left = 1  # the pass starts, then the disk fills up
        await _call(
            client, "run_screening_pass", review_id="r1", reviewer="first", criteria=CRITERIA
        )
        status = await _call(client, "screening_status", review_id="r1")
        charting = await _call(client, "extraction_status", review_id="r1")
    assert status["job_errors"]["run_screening_pass"]["error"] == "OSError: disk full"
    assert charting["job_errors"] == status["job_errors"]


def test_a_guarded_job_error_is_saved_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    archive = _ArchiveFailingAfter(saves=1000)
    store = ReviewStore(new_id=lambda: "r1", archive=archive)
    context = ToolContext(store, Sources({}, _chaser, _suggest), now=lambda: NOON)
    review = store.create(Protocol.from_dict(PROTOCOL))

    def job() -> None:
        raise ValueError("bad text")

    with caplog.at_level(logging.ERROR):
        context.guarded(review, "retrieve_full_texts", job)
    assert archive.reviews["r1"].job_errors == {
        "retrieve_full_texts": JobError(NOON, "ValueError: bad text")
    }
    assert caplog.messages == ["retrieve_full_texts failed for review r1"]


def test_a_guarded_job_error_that_cannot_be_saved_stays_in_memory_and_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    archive = _ArchiveFailingAfter(saves=1000)
    store = ReviewStore(new_id=lambda: "r1", archive=archive)
    context = ToolContext(store, Sources({}, _chaser, _suggest), now=lambda: NOON)
    review = store.create(Protocol.from_dict(PROTOCOL))
    archive.left = 0

    def job() -> None:
        raise ValueError("bad text")

    with caplog.at_level(logging.ERROR):
        context.guarded(review, "run_extraction", job)
    assert review.job_errors["run_extraction"].error == "ValueError: bad text"
    assert caplog.messages == [
        "run_extraction failed for review r1",
        "the error of run_extraction could not be saved",
    ]


STRICTER = "Include: trials of HIIT in adults over 60 with type 2 diabetes."


class _StricterJudge(_Judge):
    """As _Judge, but under the stricter criteria it excludes every record."""

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> _Answer:
        answer = super().judge(system_prompt, prompt, schema)
        if "over 60" not in prompt:
            return answer
        structured = cast(dict[str, Any], answer.structured)
        for row in structured["decisions"]:
            row["decision"], row["reason"] = "exclude", "Wrong population: under 60"
        return answer


@pytest.mark.anyio
async def test_amended_criteria_re_screen_the_full_text_includes(tmp_path: Path) -> None:
    store = ReviewStore(new_id=lambda: "r1")
    searchers = {"pubmed": _pubmed, "openalex": _openalex}
    sources = Sources(
        searchers, _chaser, _suggest, judge=lambda m: _StricterJudge(m, []), finder=_Finder()
    )
    out = tmp_path / "out"
    out.mkdir()
    server = create_server(store, sources, now=lambda: NOON, submit=_run_now)

    async def full_text_pass(reviewer: str, criteria: str) -> None:
        await _call(
            client,
            "run_screening_pass",
            review_id="r1",
            reviewer=reviewer,
            criteria=criteria,
            stage="full_text",
        )

    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        for reviewer in ("first", "second"):
            await _screen(client, reviewer, {"pubmed:1": "include", "openalex:W2": "include"})
        await _call(client, "retrieve_full_texts", review_id="r1")
        for reviewer in ("first", "second"):
            await full_text_pass(reviewer, CRITERIA)
        await _call(client, "set_output_folder", review_id="r1", folder=str(out))
        amended = await _call(
            client,
            "amend_criteria",
            review_id="r1",
            stage="full_text",
            criteria=STRICTER,
            reason="Protocol amendment: older adults only",
        )
        step = (await _call(client, "screening_status", review_id="r1"))["output_folder"]["step"]
        refused = await _error(
            client,
            "run_screening_pass",
            review_id="r1",
            reviewer="first",
            criteria=CRITERIA,
            stage="full_text",
        )
        waiting = await _call(client, "screening_status", review_id="r1", stage="full_text")
        again = await _error(
            client,
            "amend_criteria",
            review_id="r1",
            stage="full_text",
            criteria=STRICTER,
            reason="Again",
        )
        for reviewer in ("first", "second"):
            await full_text_pass(reviewer, STRICTER)
        status = await _call(client, "screening_status", review_id="r1", stage="full_text")
        report = (await _call(client, "prisma_report", review_id="r1"))["markdown"]
    assert amended == {"stage": "full_text", "version": 2, "rescreen": 1}
    assert again == (
        "Error executing tool amend_criteria: These are already the criteria in force (version 2)"
    )
    assert step == "amend_criteria"
    assert "criteria version 2" in report
    assert refused.endswith("(to change them, amend them with amend_criteria)")
    assert (waiting["included"], waiting["undecided"]) == (0, 2)
    assert [(c["version"], c["reason"], c["rescreen"]) for c in status["criteria"]] == [
        (1, "", 0),
        (2, "Protocol amendment: older adults only", 1),
    ]
    [amendment] = status["amendments"]
    assert amendment["decided"] == {"first": 1, "second": 1, "resolver": 0}
    assert (amendment["excluded"], amendment["reasons"]) == (1, [["Wrong population", 1]])
    assert amendment["agreement"]["compared"] == 1
    assert (status["included"], status["excluded"]) == (0, 1)
    assert status["runs"]["first"]["criteria_version"] == 2
    status_md = (out / "STATUS.md").read_text(encoding="utf-8")
    assert (
        "| full text | 2 | 2026-12-01 | Protocol amendment: older adults only | 1 | 1 | 1 |\n"
        in status_md
    )
    assert "Excluded after the criteria amendment (version 2): 1" in report


FIXED = {
    **PROTOCOL,
    "concepts": [
        PROTOCOL["concepts"][0],
        {"element": "Intervention", "label": "HIIT", "free_text": ["HIIT", "interval training"]},
    ],
}


def _change(protocol: dict[str, Any], reason: str, review_id: str = "r1") -> dict[str, Any]:
    return {"review_id": review_id, "reason": reason, "protocol": protocol}


@pytest.mark.anyio
async def test_update_protocol_versions_the_protocol_and_marks_earlier_results_stale(
    tmp_path: Path,
) -> None:
    embase = str(FIXTURES / "embase_2records.ris")
    out = tmp_path / "out"
    out.mkdir()
    async with Client(_saving_server(tmp_path / "reviews")) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        await _call(client, "import_export", review_id="r1", path=embase, database="embase")
        await _screen(client, "first", {"pubmed:1": "include"})
        await _call(client, "set_output_folder", review_id="r1", folder=str(out))
        updated = await _call(
            client, "update_protocol", review_id="r1", reason="Add a HIIT synonym", protocol=FIXED
        )
        stale = await _call(client, "search_status", review_id="r1")
        await _call(client, "search_sources", review_id="r1", sources=["pubmed"])
        status = await _call(client, "screening_status", review_id="r1")
        report = (await _call(client, "prisma_report", review_id="r1"))["markdown"]
    assert (updated["review_id"], updated["protocol_version"]) == ("r1", 2)
    assert updated["search_strings"][0]["query"] == (
        '("Diabetes Mellitus, Type 2"[Mesh] OR "type 2 diabetes"[tiab] OR T2DM[tiab]) '
        'AND (HIIT[tiab] OR "interval training"[tiab])'
    )
    assert updated["open_source_queries"]["openalex"]["filter"] == (
        'title_abstract_keywords.search.exact:"type 2 diabetes"|T2DM,'
        'title_abstract_keywords.search.exact:HIIT|"interval training"'
    )
    assert updated["stale"] == {
        "searches": ["pubmed", "openalex", "europepmc"],
        "imports": ["embase_2records.ris"],
    }
    assert updated["notes"][-1] == (
        "Results of an earlier protocol version are kept, and screened, until replaced: "
        "run search_sources again for pubmed, openalex, europepmc, and run the new search "
        "strings in embase and import each new export with import_export(replaces=...) "
        "naming the file it replaces (embase_2records.ris)."
    )
    assert stale["stale"] == updated["stale"]
    assert status["protocol"] == {
        "version": 2,
        "stale_searches": ["openalex", "europepmc"],
        "stale_imports": ["embase_2records.ris"],
    }
    assert status["decided"]["first"] == 1  # the decision followed its record
    assert "version 2, adopted on 2026-12-01: Add a HIIT synonym." in report
    assert "#### Embase (embase.com), protocol version 1 (stale)" in report
    assert '"interval training"' not in report.split("#### Embase")[1].split("```")[1]
    status_md = (out / "STATUS.md").read_text(encoding="utf-8")
    assert "| 2 | 2026-12-01 | Add a HIIT synonym |\n" in status_md
    assert (
        "Stale, run under an earlier version (search or import them again): searches "
        "openalex, europepmc; imports embase_2records.ris.\n"
    ) in status_md
    saved = ReviewFiles(tmp_path / "reviews").load("r1")
    assert saved is not None
    assert (saved.protocol_version, saved.protocol_amendments[0].reason) == (
        2,
        "Add a HIIT synonym",
    )


@pytest.mark.anyio
async def test_update_protocol_returns_the_warnings_of_the_new_protocol() -> None:
    adults = {"element": "Population", "label": "adults", "free_text": ["grown-up*", "adult"]}
    fixed = {**PROTOCOL, "concepts": [*PROTOCOL["concepts"], adults]}
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        updated = await _call(
            client, "update_protocol", review_id="r1", reason="Add adults", protocol=fixed
        )
    assert updated["warnings"] == [
        "OpenAlex: Truncated term 'grown-up*' searched without truncation as 'grown-up': "
        "OpenAlex splits it at the punctuation and refuses '*' after fewer than 3 characters "
        "('up*'); add the other word forms you need",
    ]


@pytest.mark.anyio
async def test_update_protocol_errors() -> None:
    async with Client(_server()) as client:
        await _call(client, "create_review", **PROTOCOL)
        no_reason = await _error(client, "update_protocol", **_change(FIXED, " ", "r1"))
        same = await _error(client, "update_protocol", **_change(PROTOCOL, "x", "r1"))
        bad = {**FIXED, "concepts": [{"element": "Population", "label": "x", "free_text": ["a*"]}]}
        invalid = await _error(client, "update_protocol", **_change(bad, "x", "r1"))
        unknown = await _error(client, "update_protocol", **_change(FIXED, "x", "r9"))
        status = await _call(client, "screening_status", review_id="r1")
    assert no_reason == (
        "Error executing tool update_protocol: Give the reason for changing the protocol"
    )
    assert same == (
        "Error executing tool update_protocol: The protocol is unchanged: nothing to amend"
    )
    assert "truncated root 'a' is shorter than 4 characters" in invalid
    assert "Unknown review_id 'r9'" in unknown
    assert status["protocol"]["version"] == 1


@pytest.mark.anyio
async def test_update_protocol_is_refused_while_a_screening_pass_runs() -> None:
    held: list[Callable[[], None]] = []
    async with Client(_judging_server([], [], submit=held.append)) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        held.pop(0)()
        held.pop(0)()
        await _call(
            client, "run_screening_pass", review_id="r1", reviewer="first", criteria=CRITERIA
        )
        refused = await _error(client, "update_protocol", **_change(FIXED, "x", "r1"))
        held.pop(0)()  # the pass finishes
        accepted = await _call(client, "update_protocol", **_change(FIXED, "x", "r1"))
    assert refused == (
        "Error executing tool update_protocol: Wait for the running screening pass to "
        "finish before editing"
    )
    assert accepted["protocol_version"] == 2


@pytest.mark.anyio
async def test_update_protocol_takes_the_limits_and_lists_every_export_to_import_again(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    async with Client(_saving_server(tmp_path / "reviews")) as client:
        await _call(client, "create_review", **PROTOCOL)
        for name, database in (
            ("embase_2records.ris", "embase"),
            ("scopus_3records.csv", "scopus"),
        ):
            path = str(FIXTURES / name)
            await _call(client, "import_export", review_id="r1", path=path, database=database)
        await _call(client, "set_output_folder", review_id="r1", folder=str(out))
        limited = {**FIXED, "limits": {"year_from": 2015}}
        updated = await _call(client, "update_protocol", **_change(limited, "Trials since 2015"))
        status_md = (out / "STATUS.md").read_text(encoding="utf-8")
    assert updated["notes"][-1] == (
        "Results of an earlier protocol version are kept, and screened, until replaced: run "
        "the new search strings in embase, scopus and import each new export with "
        "import_export(replaces=...) naming the file it replaces (embase_2records.ris, "
        "scopus_3records.csv)."
    )
    assert "UTC, after update_protocol\n" in status_md
    saved = ReviewFiles(tmp_path / "reviews").load("r1")
    assert saved is not None
    assert (saved.protocol.limits.year_from, saved.protocol.limits.year_to) == (2015, None)


def _consortium(_: Protocol, authors: Sequence[str]) -> SourceResult:
    records = (Record("authors", "W5", "A consortium study title long enough to compare"),)
    return SourceResult("authors", "author:A1", 1, records, tuple(authors))


@pytest.mark.anyio
async def test_stale_results_name_the_tool_that_replaces_them() -> None:
    store = ReviewStore(new_id=lambda: "r1")
    sources = Sources({"pubmed": _pubmed}, _chaser, _suggest, author_searcher=_consortium)
    server = create_server(store, sources, now=lambda: NOON, submit=_run_now)
    embase = str(FIXTURES / "embase_2records.ris")
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        await _call(client, "search_authors", review_id="r1", authors=["A1"])
        await _call(client, "import_export", review_id="r1", path=embase, database="embase")
        terms = await _call(client, "update_protocol", **_change(FIXED, "More terms"))
        limited = {**FIXED, "limits": {"year_from": 2015}}
        limits = await _call(client, "update_protocol", **_change(limited, "Since 2015"))
        wrong = await _error(
            client,
            "import_export",
            review_id="r1",
            path=embase,
            database="scopus",
            replaces="embase_2records.ris",
        )
        replaced = await _call(
            client,
            "import_export",
            review_id="r1",
            path=embase,
            database="embase",
            replaces="embase_2records.ris",
        )
        status = await _call(client, "screening_status", review_id="r1")
    saved = store.get("r1")
    assert saved is not None
    assert saved.imports[-1].imported_at == NOON  # the server's clock
    assert terms["stale"] == {"searches": ["pubmed"], "imports": ["embase_2records.ris"]}
    assert limits["stale"]["searches"] == ["pubmed", "authors"]
    assert (
        "run search_sources again for pubmed, and run search_authors again (the limits "
        in (limits["notes"][-1])
    )
    assert wrong == (
        "Error executing tool import_export: embase_2records.ris is an export of embase, "
        "not scopus: it cannot be replaced"
    )
    assert (replaced["records"], replaced["identified"]["embase"]) == (2, 2)
    assert status["protocol"]["stale_imports"] == []


def test_two_starts_of_one_pass_at_once_give_one_run_and_one_refusal() -> None:
    # Two calls used to both see no running pass, then both start one.
    jobs: list[Callable[[], None]] = []
    outcomes: list[dict[str, Any] | str] = []
    tools: mcp_server.Tools

    def start() -> None:
        try:
            outcomes.append(tools.screening.run_screening_pass("r1", "first", CRITERIA))
        except ToolError as exc:
            outcomes.append(str(exc))

    def judge_for(model: str | None) -> _Judge:
        if not outcomes and len(jobs) == 0:  # the first call: the second one starts now
            jobs.append(lambda: None)  # only once
            other = threading.Thread(target=start)
            other.start()
            other.join(timeout=0.3)  # long enough for it to start a pass if nothing stops it
        return _Judge(model, [])

    tools = mcp_server.Tools.build(
        ToolContext(
            ReviewStore(new_id=lambda: "r1"),
            Sources({"pubmed": _pubmed}, _chaser, _suggest, judge=judge_for),
            submit=jobs.append,
        )
    )
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    tools.search.search_sources("r1", wait_seconds=0)
    jobs.pop()()  # the search finishes
    start()
    deadline = time.monotonic() + 5
    while len(outcomes) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sorted(outcomes, key=str) == [
        "The first pass is already running at title_abstract; follow it with screening_status",
        {"stage": "title_abstract", "reviewer": "first", "started": True},
    ]
    assert len(jobs) == 2  # the marker, and the one pass started


@pytest.mark.anyio
async def test_a_pass_whose_start_cannot_be_saved_can_be_started_again() -> None:
    # The run used to stay "running" with nothing running it: every new start was
    # refused as already running until the server restarted.
    archive = _ArchiveFailingAfter(saves=1000)
    store = ReviewStore(new_id=lambda: "r1", archive=archive)
    sources = Sources({"pubmed": _pubmed}, _chaser, _suggest, judge=lambda m: _Judge(m, []))
    server = create_server(store, sources, now=lambda: NOON, submit=_run_now)
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "search_sources", review_id="r1")
        archive.left = 0  # the disk is full when the pass starts
        refused = await _error(
            client, "run_screening_pass", review_id="r1", reviewer="first", criteria=CRITERIA
        )
        failed = await _call(client, "screening_status", review_id="r1")
        archive.left = 1000
        started = await _call(
            client, "run_screening_pass", review_id="r1", reviewer="first", criteria=CRITERIA
        )
        status = await _call(client, "screening_status", review_id="r1")
    assert refused == "Error executing tool run_screening_pass: disk full"
    assert (failed["runs"]["first"]["status"], failed["runs"]["first"]["error"]) == (
        "failed",
        "disk full",
    )
    assert started == {"stage": "title_abstract", "reviewer": "first", "started": True}
    assert (status["runs"]["first"]["status"], status["runs"]["first"]["decided"]) == ("done", 1)


@pytest.mark.anyio
async def test_charting_whose_start_cannot_be_saved_can_be_started_again() -> None:
    archive = _ArchiveFailingAfter(saves=1000)
    store = ReviewStore(new_id=lambda: "r1", archive=archive)
    sources = Sources({"pubmed": _pubmed}, _chaser, _suggest, judge=lambda m: _Judge(m, []))
    server = create_server(store, sources, now=lambda: NOON, submit=_run_now)
    form = [{"name": "design", "description": "Study design"}]
    async with Client(server) as client:
        await _call(client, "create_review", **PROTOCOL)
        await _call(client, "set_extraction_form", review_id="r1", form=form)
        archive.left = 0  # the disk is full when charting starts
        refused = await _error(client, "run_extraction", review_id="r1", role="extractor")
        failed = await _call(client, "extraction_status", review_id="r1")
        archive.left = 1000
        started = await _call(client, "run_extraction", review_id="r1", role="extractor")
        status = await _call(client, "extraction_status", review_id="r1")
    assert refused == "Error executing tool run_extraction: disk full"
    assert (failed["runs"]["extractor"]["status"], failed["runs"]["extractor"]["error"]) == (
        "failed",
        "disk full",
    )
    assert started == {"role": "extractor", "started": True}
    assert status["runs"]["extractor"]["status"] == "done"


def test_a_chase_asked_while_another_round_runs_is_refused() -> None:
    # The second call used to save, then report the running round as "Citation search
    # did not finish", its own seeds dropped without a word.
    second: list[str] = []
    tools: mcp_server.Tools

    def ask_again() -> None:
        try:
            tools.citations.chase_citations("r1", identifiers=["10.1/b"])
            second.append("started")
        except ToolError as exc:
            second.append(str(exc))

    def chaser(seeds: Seeds) -> ChaseResult:
        if not second:  # another call arrives while this round runs
            other = threading.Thread(target=ask_again)
            other.start()
            other.join(timeout=5)
        return _chaser(seeds)

    tools = mcp_server.Tools.build(
        ToolContext(ReviewStore(new_id=lambda: "r1"), Sources({}, chaser, _suggest))
    )
    tools.reviews.create_review(
        "t", "PICO", [{"element": "Population", "label": "p", "free_text": ["x"]}]
    )
    first = tools.citations.chase_citations("r1", identifiers=["10.1/a"])
    assert second == [
        "Citation round 1 is still running: wait for it to finish before starting another"
    ]
    assert first["round"] == 1
    review = tools.reviews.context.store.get("r1")
    assert review is not None
    assert [c.seeds.dois for c in review.chases] == [("10.1/a",)]
