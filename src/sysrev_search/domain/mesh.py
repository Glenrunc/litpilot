"""MeSH suggestions: candidate headings for a concept and the free-text synonyms they give.

The official entry terms of a MeSH heading are vetted synonyms ("NIDDM", "Type 2
Diabetes"...). Inverted forms ("Diabetes Mellitus, Adult-Onset") are useless in a
title/abstract search and are dropped, as are terms the protocol would reject. Every
suggestion is only offered: the user decides what goes into the protocol.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from sysrev_search.domain.protocol import ProtocolError, validate_free_text

_QUERY_SYNTAX = re.compile(r'["\[\]()]')


@dataclass(frozen=True)
class MeshSuggestion:
    heading: str  # the descriptor name, used as a MeSH heading
    ui: str  # descriptor identifier, e.g. D003924
    scope_note: str | None
    entry_terms: tuple[str, ...]  # official synonyms, heading excluded


def mesh_query_text(text: str) -> str | None:
    """User text made safe to embed in a MeSH database query, or None if nothing is left."""
    cleaned = " ".join(_QUERY_SYNTAX.sub(" ", text).split())
    return cleaned or None


def free_text_synonyms(suggestion: MeshSuggestion, existing: Iterable[str] = ()) -> tuple[str, ...]:
    """Heading and entry terms usable as free-text terms, minus those already present."""
    seen = {term.casefold() for term in existing}
    usable: list[str] = []
    for term in (suggestion.heading, *suggestion.entry_terms):
        if "," in term:
            continue
        try:
            cleaned = validate_free_text(term)
        except ProtocolError:
            continue
        if cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            usable.append(cleaned)
    return tuple(usable)
