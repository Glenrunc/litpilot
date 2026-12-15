"""Translate a protocol into a search string for each bibliographic database.

The output is deterministic: the same protocol always gives the same strings, which is
what makes the search reproducible and reportable (PRISMA-S). When a database cannot
express part of the protocol, the part is left out and a note says so, so the user can
apply it by hand in that database's interface.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from litpilot.domain.protocol import Concept, Limits, Protocol


class Database(StrEnum):
    PUBMED = "pubmed"
    EMBASE = "embase"
    SCOPUS = "scopus"
    WOS = "wos"
    COCHRANE = "cochrane"
    IEEE = "ieee"


DATABASE_LABELS: dict[Database, str] = {
    Database.PUBMED: "PubMed",
    Database.EMBASE: "Embase (embase.com)",
    Database.SCOPUS: "Scopus",
    Database.WOS: "Web of Science Core Collection",
    Database.COCHRANE: "Cochrane Library",
    Database.IEEE: "IEEE Xplore",
}


@dataclass(frozen=True)
class SearchString:
    database: Database
    query: str
    notes: tuple[str, ...]


def _is_phrase(term: str) -> bool:
    return " " in term


def _quoted_if_phrase(term: str, quote: str) -> str:
    return f"{quote}{term}{quote}" if _is_phrase(term) else term


def _or(parts: list[str]) -> str:
    return " OR ".join(parts)


def _or_group(parts: list[str]) -> str:
    joined = _or(parts)
    return f"({joined})" if len(parts) > 1 else joined


# --------------------------------------------------------------------------- concepts


def _concept_pubmed(c: Concept) -> str:
    parts = [f'"{h}"[Mesh]' for h in c.mesh]
    parts += [f'"{t}"[tiab]' if _is_phrase(t) else f"{t}[tiab]" for t in c.free_text]
    return f"({_or(parts)})"


def _concept_embase(c: Concept) -> str:
    free = _or([_quoted_if_phrase(t, "'") for t in c.free_text])
    parts = [f"'{h}'/exp" for h in c.emtree] + [f"({free}):ti,ab,kw"]
    return f"({_or(parts)})"


def _concept_scopus(c: Concept) -> str:
    return f"TITLE-ABS-KEY({_or([_quoted_if_phrase(t, '"') for t in c.free_text])})"


def _concept_wos(c: Concept) -> str:
    return f"TS=({_or([_quoted_if_phrase(t, '"') for t in c.free_text])})"


def _cochrane_term(term: str) -> str:
    # Cochrane ignores truncation inside double quotes; NEXT keeps word order and '*'.
    if not _is_phrase(term):
        return term
    if "*" in term:
        return " NEXT ".join(term.split())
    return f'"{term}"'


def _concept_cochrane(c: Concept) -> str:
    free = _or([_cochrane_term(t) for t in c.free_text])
    parts = [f'[mh "{h}"]' for h in c.mesh] + [f"({free}):ti,ab,kw"]
    return f"({_or(parts)})"


_IEEE_FIELDS = ("Document Title", "Abstract", "Index Terms")
IEEE_MAX_WILDCARDS = 10


def _concept_ieee(c: Concept) -> str:
    # IEEE Xplore Command Search allows no OR inside one field, so each term is repeated
    # per field; '*' is allowed inside quoted phrases.
    parts = [
        f'"{field}":{_quoted_if_phrase(t, '"')}' for t in c.free_text for field in _IEEE_FIELDS
    ]
    return f"({_or(parts)})"


# ----------------------------------------------------------------------------- limits

_Limited = tuple[list[str], list[str]]  # (query parts, notes)


_ONE_SIDED_NOTE = "Open-ended year range: set the publication year limit in the interface"


def _has_years(limits: Limits) -> bool:
    return limits.year_from is not None or limits.year_to is not None


def _limits_pubmed(limits: Limits) -> _Limited:
    parts: list[str] = []
    if _has_years(limits):
        start = limits.year_from if limits.year_from is not None else 1800
        end = limits.year_to if limits.year_to is not None else 3000
        parts.append(f"{start}:{end}[dp]")
    if limits.languages:
        parts.append(_or_group([f"{lang}[la]" for lang in limits.languages]))
    return parts, []


def _limits_embase(limits: Limits) -> _Limited:
    parts: list[str] = []
    notes: list[str] = []
    if limits.year_from is not None and limits.year_to is not None:
        parts.append(f"[{limits.year_from}-{limits.year_to}]/py")
    elif _has_years(limits):
        notes.append(_ONE_SIDED_NOTE)
    if limits.languages:
        parts.append(_or_group([f"[{lang}]/lim" for lang in limits.languages]))
    return parts, notes


def _limits_scopus(limits: Limits) -> _Limited:
    parts: list[str] = []
    if limits.year_from is not None:
        parts.append(f"PUBYEAR > {limits.year_from - 1}")
    if limits.year_to is not None:
        parts.append(f"PUBYEAR < {limits.year_to + 1}")
    if limits.languages:
        parts.append(_or_group([f"LANGUAGE({lang})" for lang in limits.languages]))
    return parts, []


def _limits_wos(limits: Limits) -> _Limited:
    parts: list[str] = []
    notes: list[str] = []
    if limits.year_from is not None and limits.year_to is not None:
        parts.append(f"PY=({limits.year_from}-{limits.year_to})")
    elif _has_years(limits):
        notes.append(_ONE_SIDED_NOTE)
    if limits.languages:
        parts.append(f"LA=({_or([lang.capitalize() for lang in limits.languages])})")
    return parts, notes


def _limits_cochrane(limits: Limits) -> _Limited:
    if _has_years(limits) or limits.languages:
        return [], ["Year and language limits: apply them in the Cochrane Library interface"]
    return [], []


def _limits_ieee(limits: Limits) -> _Limited:
    if _has_years(limits) or limits.languages:
        return [], ["Year and language limits: apply them with the IEEE Xplore result filters"]
    return [], []


# --------------------------------------------------------------------------- dispatch


@dataclass(frozen=True)
class _Syntax:
    concept: Callable[[Concept], str]
    limits: Callable[[Limits], _Limited]
    uses_mesh: bool
    uses_emtree: bool
    max_wildcards: int | None = None


_SYNTAX: dict[Database, _Syntax] = {
    Database.PUBMED: _Syntax(_concept_pubmed, _limits_pubmed, uses_mesh=True, uses_emtree=False),
    Database.EMBASE: _Syntax(_concept_embase, _limits_embase, uses_mesh=False, uses_emtree=True),
    Database.SCOPUS: _Syntax(_concept_scopus, _limits_scopus, uses_mesh=False, uses_emtree=False),
    Database.WOS: _Syntax(_concept_wos, _limits_wos, uses_mesh=False, uses_emtree=False),
    Database.COCHRANE: _Syntax(
        _concept_cochrane, _limits_cochrane, uses_mesh=True, uses_emtree=False
    ),
    Database.IEEE: _Syntax(
        _concept_ieee,
        _limits_ieee,
        uses_mesh=False,
        uses_emtree=False,
        max_wildcards=IEEE_MAX_WILDCARDS,
    ),
}


def _dropped_heading_notes(concepts: tuple[Concept, ...], syntax: _Syntax, db: str) -> list[str]:
    notes: list[str] = []
    for c in concepts:
        dropped: list[str] = []
        if c.mesh and not syntax.uses_mesh:
            dropped.append("MeSH")
        if c.emtree and not syntax.uses_emtree:
            dropped.append("Emtree")
        if dropped:
            notes.append(f"{c.label}: {' and '.join(dropped)} headings not used in {db}")
    return notes


def build_search(protocol: Protocol, database: Database) -> SearchString:
    """Return the search string for one database, with notes on what it could not express."""
    syntax = _SYNTAX[database]
    limit_parts, limit_notes = syntax.limits(protocol.limits)
    query = " AND ".join([syntax.concept(c) for c in protocol.concepts] + limit_parts)
    notes = _dropped_heading_notes(protocol.concepts, syntax, DATABASE_LABELS[database])
    wildcards = query.count("*")
    if syntax.max_wildcards is not None and wildcards > syntax.max_wildcards:
        limit_notes.append(
            f"{DATABASE_LABELS[database]} accepts at most {syntax.max_wildcards} wildcards (*) "
            "per search and "
            f"this string has {wildcards}: split it into several searches or replace "
            "truncated terms by their word forms"
        )
    return SearchString(database=database, query=query, notes=tuple(notes + limit_notes))


def build_all(protocol: Protocol) -> tuple[SearchString, ...]:
    """Return the search strings for every supported database, in a fixed order."""
    return tuple(build_search(protocol, db) for db in Database)
