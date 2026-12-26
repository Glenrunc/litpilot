"""FastAPI application: routes parse input, call services and render templates."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData

from litpilot import __version__
from litpilot.domain.api_queries import (
    build_arxiv,
    build_clinicaltrials,
    build_europepmc,
    build_openalex,
    build_semantic_scholar,
)
from litpilot.domain.chasing import parse_seeds, seeds_from_records
from litpilot.domain.dedup import MergedRecord
from litpilot.domain.export import to_csv, to_ris
from litpilot.domain.importers import ImportFormatError, parse_export
from litpilot.domain.mesh import MeshSuggestion, free_text_synonyms
from litpilot.domain.prisma import SearchReport, flow_svg, to_markdown
from litpilot.domain.protocol import Protocol, ProtocolError
from litpilot.domain.query import DATABASE_LABELS, build_all
from litpilot.domain.sources import SourceError
from litpilot.entrypoints.web.forms import (
    MAX_UPLOAD_BYTES,
    ProtocolFields,
    decode_upload,
    protocol_from_fields,
)
from litpilot.services.report import build_report
from litpilot.services.review import (
    ApiKeys,
    Clock,
    NoSeedsError,
    ProtocolChangeError,
    Review,
    ReviewBusyError,
    ReviewStore,
    Sources,
    Submit,
    import_export,
    start_chase,
    start_search,
    update_protocol,
    utc_now,
)

HERE = Path(__file__).parent
NEW_REVIEW_ACTION = "/reviews"
IMPORT_SOURCES = ("embase", "scopus", "wos", "cochrane", "pubmed", "psycinfo", "cinahl", "other")
SOURCE_LABELS = {
    "pubmed": "PubMed",
    "europepmc": "Europe PMC",
    "openalex": "OpenAlex",
    "clinicaltrials": "ClinicalTrials.gov",
    "semanticscholar": "Semantic Scholar",
    "arxiv": "arXiv",
}
SHOWN_RECORDS = 100

templates = Jinja2Templates(directory=HERE / "templates")
# Given to every template (and the templates they include) by _render.
TEMPLATE_CONSTANTS: dict[str, object] = {
    "DATABASE_LABELS": DATABASE_LABELS,
    "SOURCE_LABELS": SOURCE_LABELS,
    "IMPORT_SOURCES": IMPORT_SOURCES,
    "SHOWN_RECORDS": SHOWN_RECORDS,
}
router = APIRouter()


# Sources for the API keys a user gave (None: the server's own settings). Each user can
# bring their own free keys; they are used for one request and never stored.
SourcesFor = Callable[[ApiKeys], Sources]


@dataclass(frozen=True)
class Deps:
    store: ReviewStore
    sources: SourcesFor
    submit: Submit
    now: Clock


def create_app(
    store: ReviewStore, sources: SourcesFor, submit: Submit, now: Clock = utc_now
) -> FastAPI:
    app = FastAPI(title="litpilot", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.deps = Deps(store, sources, submit, now)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    app.include_router(router)
    return app


# ------------------------------------------------------------------------- helpers


def _deps(request: Request) -> Deps:
    return request.app.state.deps


def _review(request: Request, review_id: str) -> Review:
    review = _deps(request).store.get(review_id)
    if review is None:
        raise HTTPException(404, "Review not found (reviews are lost when the server restarts)")
    return review


def _text_fields(form: FormData) -> dict[str, str]:
    return {key: value for key, value in form.items() if isinstance(value, str)}


def _render(request: Request, name: str, status_code: int = 200, **context: object) -> HTMLResponse:
    return templates.TemplateResponse(
        request, name, {**TEMPLATE_CONSTANTS, **context}, status_code=status_code
    )


def _render_review(request: Request, review: Review, error: str | None = None) -> HTMLResponse:
    return _render(
        request,
        "review.html",
        status_code=422 if error else 200,
        review=review,
        strings=build_all(review.protocol),
        openalex=build_openalex(review.protocol),
        europepmc=build_europepmc(review.protocol),
        clinicaltrials=build_clinicaltrials(review.protocol),
        semanticscholar=build_semantic_scholar(review.protocol),
        arxiv=build_arxiv(review.protocol),
        dedup=review.deduplicate(),
        candidates=review.chase_candidates(),
        error=error,
    )


def _render_chase(request: Request, review: Review, error: str | None = None) -> HTMLResponse:
    return _render(
        request,
        "_chase_status.html",
        review=review,
        candidates=review.chase_candidates(),
        chase_error=error,
    )


def _render_status(request: Request, review: Review) -> HTMLResponse:
    return _render(
        request, "_search_status.html", review=review, dedup=review.deduplicate(), fragment=True
    )


def _render_form(
    request: Request, fields: ProtocolFields, action: str, error: str | None = None
) -> HTMLResponse:
    template = "home.html" if action == NEW_REVIEW_ACTION else "edit.html"
    status = 422 if error else 200
    return _render(request, template, status, fields=fields, action=action, error=error)


def _download(records: Sequence[MergedRecord], fmt: str, stem: str) -> Response:
    if fmt == "ris":
        body, media = to_ris(records), "application/x-research-info-systems"
    elif fmt == "csv":
        body, media = to_csv(records), "text/csv"
    else:
        raise HTTPException(404, "Unknown export format")
    disposition = f'attachment; filename="{stem}.{fmt}"'
    return Response(body, media_type=media, headers={"Content-Disposition": disposition})


def _report(request: Request, review_id: str) -> SearchReport:
    review = _review(request, review_id)
    return build_report(review, _deps(request).now().date(), __version__)


def _redirect(url: str) -> RedirectResponse:
    return RedirectResponse(url, status_code=303)


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


@dataclass(frozen=True)
class SuggestionView:
    suggestion: MeshSuggestion
    heading_present: bool
    synonyms: tuple[str, ...]


def _suggestion_views(
    suggestions: Sequence[MeshSuggestion], free_text: Sequence[str], mesh: Sequence[str]
) -> list[SuggestionView]:
    present = {heading.casefold() for heading in mesh}
    return [
        SuggestionView(s, s.heading.casefold() in present, free_text_synonyms(s, free_text))
        for s in suggestions
    ]


# -------------------------------------------------------------------------- routes


@router.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    return _render_form(request, ProtocolFields.blank_for(), NEW_REVIEW_ACTION)


@router.post("/protocol-form", response_class=HTMLResponse)
async def protocol_form(request: Request, add: int = 0, remove: int = -1) -> HTMLResponse:
    form = _text_fields(await request.form())
    fields = ProtocolFields.from_form(form)
    if add:
        fields = fields.with_concept_added()
    if remove >= 0:
        fields = fields.with_concept_removed(remove)
    action = form.get("_action", NEW_REVIEW_ACTION)
    return _render(request, "_protocol_form.html", fields=fields, action=action, error=None)


@router.post("/suggest", response_class=HTMLResponse)
async def suggest_terms(request: Request, concept: int) -> HTMLResponse:
    """MeSH headings and synonyms for one concept of the form, looked up from its label."""
    form = _text_fields(await request.form())
    free_text = _lines(form.get(f"c{concept}_free_text", ""))
    mesh = _lines(form.get(f"c{concept}_mesh", ""))
    text = form.get(f"c{concept}_label", "").strip() or next(iter(free_text), "")
    views: list[SuggestionView] = []
    error = None
    if text:
        try:
            suggester = _deps(request).sources(ApiKeys()).suggester
            suggestions = await run_in_threadpool(suggester, text)
            views = _suggestion_views(suggestions, free_text, mesh)
        except SourceError as exc:
            error = str(exc)
    return _render(
        request, "_suggestions.html", concept=concept, text=text, views=views, error=error
    )


@router.post("/reviews", response_model=None)
async def create_review(request: Request) -> Response:
    fields = ProtocolFields.from_form(_text_fields(await request.form()))
    try:
        protocol = protocol_from_fields(fields)
    except ProtocolError as exc:
        return _render_form(request, fields, NEW_REVIEW_ACTION, str(exc))
    review = _deps(request).store.create(protocol)
    return _redirect(f"/reviews/{review.id}")


@router.post("/reviews/load", response_model=None)
async def load_review(request: Request, file: Annotated[UploadFile, File()]) -> Response:
    try:
        protocol = Protocol.from_dict(json.loads(decode_upload(await file.read())))
    except (ProtocolError, ValueError) as exc:
        message = f"Could not load {file.filename}: {exc}"
        return _render_form(request, ProtocolFields.blank_for(), NEW_REVIEW_ACTION, message)
    review = _deps(request).store.create(protocol)
    return _redirect(f"/reviews/{review.id}")


@router.get("/reviews/{review_id}", response_class=HTMLResponse)
async def show_review(request: Request, review_id: str) -> HTMLResponse:
    return _render_review(request, _review(request, review_id))


@router.get("/reviews/{review_id}/edit", response_class=HTMLResponse)
async def edit_review(request: Request, review_id: str) -> HTMLResponse:
    fields = ProtocolFields.from_protocol(_review(request, review_id).protocol)
    return _render_form(request, fields, f"/reviews/{review_id}/protocol")


@router.post("/reviews/{review_id}/protocol", response_model=None)
async def save_protocol(request: Request, review_id: str) -> Response:
    review = _review(request, review_id)
    fields = ProtocolFields.from_form(_text_fields(await request.form()))
    try:
        update_protocol(review, protocol_from_fields(fields), fields.reason)
    except (ProtocolError, ProtocolChangeError, ReviewBusyError) as exc:
        return _render_form(request, fields, f"/reviews/{review_id}/protocol", str(exc))
    return _redirect(f"/reviews/{review_id}")


@router.get("/reviews/{review_id}/protocol.json")
async def download_protocol(request: Request, review_id: str) -> Response:
    protocol = _review(request, review_id).protocol
    return Response(
        json.dumps(protocol.to_dict(), indent=2, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="protocol.json"'},
    )


@router.post("/reviews/{review_id}/search", response_class=HTMLResponse)
async def run_search(
    request: Request,
    review_id: str,
    openalex_key: Annotated[str, Form()] = "",
    semantic_scholar_key: Annotated[str, Form()] = "",
) -> HTMLResponse:
    review = _review(request, review_id)
    deps = _deps(request)
    keys = ApiKeys(openalex_key.strip() or None, semantic_scholar_key.strip() or None)
    searchers = deps.sources(keys).searchers
    start_search(review, searchers, deps.submit, deps.now)
    return _render_status(request, review)


@router.get("/reviews/{review_id}/search/status", response_class=HTMLResponse)
async def search_status(request: Request, review_id: str) -> HTMLResponse:
    return _render_status(request, _review(request, review_id))


@router.post("/reviews/{review_id}/chase", response_class=HTMLResponse)
async def run_chase(
    request: Request,
    review_id: str,
    seeds_text: Annotated[str, Form()] = "",
    file: Annotated[UploadFile | None, File()] = None,
    openalex_key: Annotated[str, Form()] = "",
) -> HTMLResponse:
    review = _review(request, review_id)
    seeds = parse_seeds(seeds_text)
    try:
        if file is not None and file.filename:
            data = await file.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                return _render_chase(request, review, f"{file.filename} is larger than 50 MB")
            records = parse_export(decode_upload(data), "included")
            seeds = seeds + seeds_from_records(records)
        deps = _deps(request)
        chaser = deps.sources(ApiKeys(openalex=openalex_key.strip() or None)).chaser
        start_chase(review, seeds, chaser, deps.submit, deps.now)
    except (ImportFormatError, NoSeedsError) as exc:
        return _render_chase(request, review, str(exc))
    return _render_chase(request, review)


@router.get("/reviews/{review_id}/chase/status", response_class=HTMLResponse)
async def chase_status(request: Request, review_id: str) -> HTMLResponse:
    return _render_chase(request, _review(request, review_id))


@router.get("/reviews/{review_id}/citations.{fmt}")
async def export_citations(request: Request, review_id: str, fmt: str) -> Response:
    candidates = _review(request, review_id).chase_candidates()
    records = candidates.records if candidates else ()
    return _download(records, fmt, f"litpilot-{review_id}-citations")


@router.post("/reviews/{review_id}/imports", response_model=None)
async def upload_export(
    request: Request,
    review_id: str,
    file: Annotated[UploadFile, File()],
    source: Annotated[str, Form()],
) -> Response:
    review = _review(request, review_id)
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        return _render_review(request, review, f"{file.filename} is larger than 50 MB")
    try:
        now = _deps(request).now
        import_export(review, file.filename or "upload", source, decode_upload(data), now)
    except ImportFormatError as exc:
        return _render_review(request, review, f"Could not import {file.filename}: {exc}")
    return _redirect(f"/reviews/{review_id}#imports")


@router.get("/reviews/{review_id}/export.{fmt}")
async def export(request: Request, review_id: str, fmt: str) -> Response:
    records = _review(request, review_id).deduplicate().records
    return _download(records, fmt, f"litpilot-{review_id}")


@router.get("/reviews/{review_id}/report.md")
async def report_markdown(request: Request, review_id: str) -> Response:
    disposition = f'attachment; filename="litpilot-{review_id}-prisma-s.md"'
    return Response(
        to_markdown(_report(request, review_id)),
        media_type="text/markdown",
        headers={"Content-Disposition": disposition},
    )


@router.get("/reviews/{review_id}/prisma.svg")
async def prisma_diagram(request: Request, review_id: str) -> Response:
    return Response(
        flow_svg(_report(request, review_id)),
        media_type="image/svg+xml",
        headers={"Cache-Control": "no-store"},
    )
