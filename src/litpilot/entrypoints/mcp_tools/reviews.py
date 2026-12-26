"""MCP tools. Reviews: list them, suggest terms, create one from its question."""

from typing import Any, Literal, NotRequired, TypedDict

from mcp.server.mcpserver.exceptions import ToolError

from litpilot.domain.api_queries import (
    build_arxiv,
    build_clinicaltrials,
    build_europepmc,
    build_openalex,
    build_semantic_scholar,
)
from litpilot.domain.mesh import free_text_synonyms
from litpilot.domain.protocol import Protocol, ProtocolError
from litpilot.domain.query import DATABASE_LABELS, build_all
from litpilot.domain.sources import SourceError
from litpilot.entrypoints.mcp_tools.common import ToolContext

NO_OPENALEX_KEY = (
    "No OPENALEX_API_KEY is set: OpenAlex returns at most 100 results without a free API "
    "key, so a larger OpenAlex search or citation search stops with an error. Get a key "
    "at openalex.org and set OPENALEX_API_KEY before searching."
)


class ConceptInput(TypedDict):
    element: str  # an element of the framework, e.g. "Population" for PICO
    label: str
    free_text: list[str]  # synonyms; trailing * truncates (root of at least 4 letters)
    mesh: NotRequired[list[str]]
    emtree: NotRequired[list[str]]


class LimitsInput(TypedDict, total=False):
    year_from: int
    year_to: int
    languages: list[str]


class ReviewTools:
    """Each name in NAMES is one MCP tool."""

    NAMES = ("list_reviews", "suggest_terms", "create_review")

    def __init__(self, context: ToolContext) -> None:
        self.context = context

    def list_reviews(self) -> dict[str, Any]:
        """List saved reviews, most recently changed first, with their review_id."""
        return {
            "reviews": [
                {"review_id": s.id, "title": s.title, "saved_at": s.saved_at.isoformat()}
                for s in self.context.store.summaries()
            ]
        }

    def suggest_terms(
        self, text: str, existing_free_text: list[str] | None = None
    ) -> dict[str, Any]:
        """Suggest MeSH headings for a concept (e.g. "type 2 diabetes") and the official
        synonyms of each heading usable as free-text terms, minus those in
        existing_free_text. Suggestions only: confirm them with the user."""
        if not text.strip():
            raise ToolError("Give a concept or term to look up")
        try:
            suggestions = self.context.sources.suggester(text.strip())
        except SourceError as exc:
            raise ToolError(str(exc)) from exc
        existing = existing_free_text or []
        return {
            "text": text.strip(),
            "suggestions": [
                {
                    "heading": s.heading,
                    "ui": s.ui,
                    "scope_note": s.scope_note,
                    "free_text_synonyms": list(free_text_synonyms(s, existing)),
                }
                for s in suggestions
            ],
        }

    def create_review(
        self,
        title: str,
        framework: Literal["PICO", "PICOC", "PCC", "SPIDER"],
        concepts: list[ConceptInput],
        limits: LimitsInput | None = None,
    ) -> dict[str, Any]:
        """Create a review from its question and return the search string for each database.

        framework is PICO, PICOC (PICO plus Context, common outside health), PCC or
        SPIDER. Concepts are combined with AND and the terms of one concept with OR.
        Search strings, and the queries of the open sources searched directly, come with
        notes on what a database cannot express or how litpilot works around it; warnings
        list the terms an open source searches differently from how they are written (show
        them to the user and fix the protocol if needed). Run the strings
        in Embase, Scopus, Web of Science, Cochrane or IEEE Xplore yourself, then import the exports
        with import_export.
        """
        data = {"title": title, "framework": framework, "concepts": concepts, "limits": limits}
        try:
            protocol = Protocol.from_dict(data)
        except ProtocolError as exc:
            raise ToolError(str(exc)) from exc
        review = self.context.store.create(protocol)
        openalex = build_openalex(protocol)
        europepmc = build_europepmc(protocol)
        registry = build_clinicaltrials(protocol)
        semantic_scholar = build_semantic_scholar(protocol)
        arxiv = build_arxiv(protocol)
        return {
            "review_id": review.id,
            "notes": [] if self.context.sources.openalex_keyed else [NO_OPENALEX_KEY],
            "warnings": [
                *(f"OpenAlex: {w}" for w in openalex.warnings),
                *(f"ClinicalTrials.gov: {w}" for w in registry.warnings),
            ],
            "search_strings": [
                {"database": DATABASE_LABELS[s.database], "query": s.query, "notes": list(s.notes)}
                for s in build_all(protocol)
            ],
            "open_source_queries": {
                "openalex": {"filter": openalex.filter, "notes": list(openalex.notes)},
                "europepmc": {"query": europepmc.query, "notes": list(europepmc.notes)},
                "clinicaltrials": {
                    "term": registry.term,
                    "filter": registry.filter,
                    "notes": list(registry.notes),
                },
                "semanticscholar": {
                    "query": semantic_scholar.query,
                    "year": semantic_scholar.year,
                    "notes": list(semantic_scholar.notes),
                },
                "arxiv": {"search_query": arxiv.search_query, "notes": list(arxiv.notes)},
            },
        }
