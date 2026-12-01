"""Translate a protocol into queries for the open sources searched directly.

PubMed uses the same string as `query.build_search(protocol, Database.PUBMED)`.
OpenAlex and Europe PMC need their own syntax, checked against the live APIs
(November 2026):

- neither accepts truncation inside a quoted phrase (OpenAlex returns HTTP 400,
  Europe PMC silently returns 0 hits), so "physical activit*" becomes
  (physical AND activit*): both words anywhere in title/abstract. This is broader
  than the phrase, which keeps recall and costs precision at screening;
- OpenAlex is searched with `search.title_and_abstract.exact` (no stemming,
  wildcards allowed), as the default stemmed search rejects wildcards;
- Europe PMC's MESH field returns a small fraction of PubMed's MeSH hits
  (3,552 versus 205,318 for "Diabetes Mellitus, Type 2"), so headings are not used.

ClinicalTrials.gov (API v2, checked December 2026) has no truncation: "diabet*" finds 82
studies against 35,699 for "diabetes", and a bare root such as "activit" finds 7. Truncated
terms are therefore left out (with a note) rather than sent as roots that match nothing.
MeSH headings are searched in the condition and intervention MeSH fields.
"""

from dataclasses import dataclass

from sysrev_search.domain.protocol import Concept, Limits, Protocol

# Language word (as stored in Limits) -> (ISO 639-1 for OpenAlex, MEDLINE code for Europe PMC)
LANGUAGE_CODES: dict[str, tuple[str, str]] = {
    "english": ("en", "eng"),
    "french": ("fr", "fre"),
    "german": ("de", "ger"),
    "spanish": ("es", "spa"),
    "italian": ("it", "ita"),
    "portuguese": ("pt", "por"),
    "dutch": ("nl", "dut"),
    "chinese": ("zh", "chi"),
    "japanese": ("ja", "jpn"),
    "russian": ("ru", "rus"),
}

_PHRASE_NOTE = (
    "Truncated phrase {term!r} searched as all its words anywhere in title/abstract "
    "(truncation inside phrases is not supported)"
)


@dataclass(frozen=True)
class OpenAlexQuery:
    search: str  # value of search.title_and_abstract.exact
    filter: str | None  # value of filter=, or None
    notes: tuple[str, ...]


@dataclass(frozen=True)
class ClinicalTrialsQuery:
    term: str  # value of query.term; empty when no concept has a searchable term
    filter: str | None  # value of filter.advanced, or None
    notes: tuple[str, ...]


@dataclass(frozen=True)
class EuropePmcQuery:
    query: str
    notes: tuple[str, ...]


def _term(term: str, notes: list[str]) -> str:
    if " " not in term:
        return term
    if "*" not in term:
        return f'"{term}"'
    notes.append(_PHRASE_NOTE.format(term=term))
    return "(" + " AND ".join(term.split()) + ")"


def _concept(concept: Concept, notes: list[str]) -> str:
    return "(" + " OR ".join(_term(t, notes) for t in concept.free_text) + ")"


def _heading_notes(concepts: tuple[Concept, ...], source: str) -> list[str]:
    return [
        f"{c.label}: MeSH/Emtree headings not used in {source} (free text only)"
        for c in concepts
        if c.mesh or c.emtree
    ]


def _language_codes(limits: Limits, index: int, notes: list[str]) -> list[str]:
    codes: list[str] = []
    for language in limits.languages:
        if language in LANGUAGE_CODES:
            codes.append(LANGUAGE_CODES[language][index])
        else:
            notes.append(f"Language {language!r} has no known code: limit not applied")
    return codes


def _openalex_years(limits: Limits) -> str | None:
    start, end = limits.year_from, limits.year_to
    if start is not None and end is not None:
        return f"publication_year:{start}-{end}"
    if start is not None:
        return f"publication_year:>{start - 1}"
    if end is not None:
        return f"publication_year:<{end + 1}"
    return None


def build_openalex(protocol: Protocol) -> OpenAlexQuery:
    notes = _heading_notes(protocol.concepts, "OpenAlex")
    search = " AND ".join(_concept(c, notes) for c in protocol.concepts)
    filters = []
    if (years := _openalex_years(protocol.limits)) is not None:
        filters.append(years)
    if codes := _language_codes(protocol.limits, 0, notes):
        filters.append("language:" + "|".join(codes))
    return OpenAlexQuery(
        search=search, filter=",".join(filters) or None, notes=tuple(dict.fromkeys(notes))
    )


def build_europepmc(protocol: Protocol) -> EuropePmcQuery:
    notes = _heading_notes(protocol.concepts, "Europe PMC")
    parts = [f"TITLE_ABS:{_concept(c, notes)}" for c in protocol.concepts]
    limits = protocol.limits
    if limits.year_from is not None or limits.year_to is not None:
        start = limits.year_from if limits.year_from is not None else "*"
        end = limits.year_to if limits.year_to is not None else "*"
        parts.append(f"PUB_YEAR:[{start} TO {end}]")
    if codes := _language_codes(limits, 1, notes):
        languages = " OR ".join(f'LANG:"{code}"' for code in codes)
        parts.append(f"({languages})" if len(codes) > 1 else languages)
    return EuropePmcQuery(query=" AND ".join(parts), notes=tuple(dict.fromkeys(notes)))


def _registry_concept(concept: Concept, notes: list[str]) -> str | None:
    parts = [
        f'AREA[{field}]"{heading}"'
        for heading in concept.mesh
        for field in ("ConditionMeshTerm", "InterventionMeshTerm")
    ]
    kept = [t for t in concept.free_text if "*" not in t]
    dropped = [t for t in concept.free_text if "*" in t]
    parts += [f'"{t}"' if " " in t else t for t in kept]
    if dropped:
        notes.append(
            f"{concept.label}: truncated terms left out (ClinicalTrials.gov has no "
            f"truncation): {', '.join(dropped)}; add full word forms if needed"
        )
    if not parts:
        notes.append(
            f"{concept.label}: no term usable without truncation, concept left out of the "
            "ClinicalTrials.gov query (broader search)"
        )
        return None
    return "(" + " OR ".join(parts) + ")"


def build_clinicaltrials(protocol: Protocol) -> ClinicalTrialsQuery:
    notes: list[str] = []
    concepts = [q for c in protocol.concepts if (q := _registry_concept(c, notes)) is not None]
    notes += [
        f"{c.label}: Emtree headings not used in ClinicalTrials.gov"
        for c in protocol.concepts
        if c.emtree
    ]
    limits = protocol.limits
    year_filter = None
    if limits.year_from is not None or limits.year_to is not None:
        start = f"{limits.year_from}-01-01" if limits.year_from is not None else "MIN"
        end = f"{limits.year_to}-12-31" if limits.year_to is not None else "MAX"
        year_filter = f"AREA[StudyFirstPostDate]RANGE[{start},{end}]"
        notes.append("Year limit applied to the date the study was first posted")
    if limits.languages:
        notes.append("Language limit not applied: registry records are in English")
    return ClinicalTrialsQuery(
        term=" AND ".join(concepts), filter=year_filter, notes=tuple(dict.fromkeys(notes))
    )
