"""MeSH heading suggestions from NCBI's MeSH database (E-utilities, db=mesh).

Two searches, checked live: an exact search ("text"[MH]) maps a heading or any of its
official entry terms to the descriptor ("type 2 diabetes" -> Diabetes Mellitus, Type 2),
and a relevance search catches looser wording. Single words rank poorly in the relevance
search ("melatonin" does not list Melatonin in its top 3), which is why the exact search
comes first.
"""

import json
from typing import Any

import httpx

from litpilot.adapters.http import Throttle, get
from litpilot.domain.json_values import string, strings
from litpilot.domain.mesh import MeshSuggestion, mesh_query_text
from litpilot.domain.record import clean

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "litpilot"


class MeshClient:
    def __init__(
        self,
        client: httpx.Client,
        throttle: Throttle,
        api_key: str | None = None,
        email: str | None = None,
    ) -> None:
        self.client = client
        self.throttle = throttle
        self.identity = {"tool": TOOL}
        if api_key:
            self.identity["api_key"] = api_key
        if email:
            self.identity["email"] = email

    def _get(self, endpoint: str, params: dict[str, str]) -> dict[str, Any]:
        params = {"db": "mesh", "retmode": "json", **params, **self.identity}
        response = get(self.client, f"{BASE}/{endpoint}", params, self.throttle, "mesh")
        return json.loads(response.text, strict=False)

    def esearch(self, term: str, retmax: int) -> list[str]:
        return self._get("esearch.fcgi", {"term": term, "retmax": str(retmax)})["esearchresult"][
            "idlist"
        ]

    def esummary(self, ids: list[str]) -> dict[str, Any]:
        return self._get("esummary.fcgi", {"id": ",".join(ids)})["result"]


def _suggestion(summary: dict[str, object]) -> MeshSuggestion:
    terms = [t for term in strings(summary.get("ds_meshterms")) if (t := clean(term))]
    return MeshSuggestion(
        heading=terms[0],
        ui=string(summary.get("ds_meshui")) or "",
        scope_note=clean(string(summary.get("ds_scopenote"))),
        entry_terms=tuple(terms[1:]),
    )


def suggest_mesh(text: str, mesh: MeshClient, limit: int = 5) -> list[MeshSuggestion]:
    """Up to `limit` MeSH descriptors for the text, the exact match first."""
    query = mesh_query_text(text)
    if query is None:
        return []
    ids = mesh.esearch(f'"{query}"[MH]', 1) + mesh.esearch(query, limit)
    unique = list(dict.fromkeys(ids))
    if not unique:
        return []
    summaries = mesh.esummary(unique)
    descriptors = [
        summaries[uid]
        for uid in unique
        if uid in summaries
        and summaries[uid].get("ds_recordtype") == "descriptor"
        and summaries[uid].get("ds_meshterms")
    ]
    return [_suggestion(s) for s in descriptors[:limit]]
