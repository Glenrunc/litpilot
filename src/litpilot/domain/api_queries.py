"""Translate a protocol into queries for the open sources searched directly.

PubMed uses the same string as `query.build_search(protocol, Database.PUBMED)`.
OpenAlex (checked live, December 2026) is searched with one
`title_abstract_keywords.search.exact` filter per concept (title, abstract and keywords,
like Scopus TITLE-ABS-KEY), ANDed by commas, with '|' between terms. In this exact
(no-stem) filter '*' also truncates inside a quoted phrase: "code assistant*" finds 262
works, as many as "code assistant" OR "code assistants", where the earlier translation
(code AND assistant*) in the `search` parameter found 9,878. The `search` parameter refuses
'*' inside a phrase unless the phrase is the whole search. Terms with punctuation are
quoted: unquoted, "de-identification" is split on the hyphen (148,146 works against 3,356
quoted), and a comma would end the filter. On the recall benchmark (18 reviews) the
change cut OpenAlex hits by 9% and lost 3 of 446 included studies, all three still found
by Europe PMC; on a software-engineering review it cut OpenAlex hits from 2,519 to 357.
OpenAlex also splits a term on its punctuation and refuses (HTTP 400, losing the whole
source) a '*' with fewer than 3 characters before it in the last piece: "grown-up*",
"covid-19*" (checked live, December 2026). Such a term is sent without its '*', with a
warning; "anti-tnf*" and "EEG/ERP*" run as written.

Europe PMC (November 2026) silently returns 0 hits for truncation inside a quoted phrase,
and a quoted phrase does not find its plural ("inhaled corticosteroid": 5,074 hits;
"inhaled corticosteroids", 9,974 more). A truncated phrase is therefore searched as all its
words ("spontaneous thought*" as (spontaneous AND thought*)), which alone also matched "is
thought to" (a tester's mind-wandering run: 225 Europe PMC records, 8 on topic); each
record is then checked on its title and abstract for the words in order, with any ending
where '*' is (domain.phrases). On five recall-benchmark reviews (December 2026) this kept
Europe PMC's recall at that of the wide search on two, one study short on three (studies
that do not use the phrase), against up to 44 points lost by the quoted phrase alone, and
screened 10-38% fewer records than the wide search. Like OpenAlex, it splits an unquoted
term on its punctuation: TITLE_ABS:(off-task) found 9,206 hits against 578 for "off-task"
(a tester's figures, December 2026), so such terms are quoted. Its MESH field returns a
small fraction of PubMed's MeSH hits (3,552 versus 205,318 for "Diabetes Mellitus, Type
2"), so headings are not used.

ClinicalTrials.gov (API v2, checked December 2026) has no truncation: "diabet*" finds 82
studies against 35,699 for "diabetes", and a bare root such as "activit" finds 7. It stems
the words it is given ("hyperactive" and "hyperactivity" both find 3,442, "child" finds
"children"), so a truncated term is sent as its root and the root with a few endings
(CLINICALTRIALS_ENDINGS); a form that is not a word matches nothing, and every form is
one the truncation asks for. Leaving truncated terms out, as before, cut a real adult
ADHD review to 1 trial, against 33 with word forms typed by hand; the generated forms find
51: 32 of those 33 (the other only says "adulthood", an ending not generated) and 19 more,
from the truncations the protocol asked for. When most free-text terms of a concept are
truncated, a warning asks the user to check the forms. MeSH headings are searched in the
condition and intervention MeSH fields. A request URL over about 8,190 bytes is refused
(HTTP 414), so a query and year filter too long for one request are warned of.

arXiv (checked December 2026) matches word stems and applies '*' to the stemmed index
terms, which makes truncation unreliable: "hospital*" finds 92 records against 4,741 for
"hospital", "activit*" 622 against 155,955 for "activity". A truncated word is therefore
sent both with and without its '*', and '*' is dropped from phrases (arXiv ignores it
there or matches nothing). Notes ask the user to add full word forms.

Semantic Scholar's bulk search (checked December 2026) matches title and abstract, with
'+' (AND), '|' (OR), quoted phrases, trailing '*' and parentheses. It cannot truncate
inside a phrase ("physical therap*" finds 1 paper, also with proximity ~0 or ~1), but it
stems phrases: "code assistant" and "code assistants" both find 671 papers. A truncated
phrase is therefore sent as the phrase without '*', which keeps plurals and verb forms; the
former translation (code + assistant*), both words anywhere, found 4,553. A root that is
not a whole word ("physical therap*") then finds almost nothing, so a note asks for the
full word forms; the other sources still truncate. Unquoted hyphenated words are split, so
they are quoted.
"""

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import quote, quote_plus

from litpilot.domain.protocol import Concept, Limits, Protocol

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
    "Truncated phrase {term!r}: Europe PMC finds nothing with '*' inside a phrase, so all "
    "its words are searched, then each record is kept only if its title or abstract has "
    "the words in this order (any ending where '*' is)"
)


@dataclass(frozen=True)
class OpenAlexQuery:
    filter: str  # value of filter=: one exact title/abstract filter per concept, then limits
    notes: tuple[str, ...]
    warnings: tuple[str, ...] = ()  # terms searched differently from how they are written


@dataclass(frozen=True)
class ClinicalTrialsQuery:
    term: str  # value of query.term; empty when no concept has a searchable term
    filter: str | None  # value of filter.advanced, or None
    notes: tuple[str, ...]
    warnings: tuple[str, ...] = ()  # concepts searched mostly through generated word forms


@dataclass(frozen=True)
class ArxivQuery:
    search_query: str  # the whole query, as reported
    notes: tuple[str, ...]
    parts: tuple[str, ...] = ()  # the requests actually sent; their results are merged


@dataclass(frozen=True)
class SemanticScholarQuery:
    query: str
    year: str | None  # value of year=, e.g. "2010-2024", "2023-" or "-2020"
    notes: tuple[str, ...]


@dataclass(frozen=True)
class EuropePmcQuery:
    query: str
    notes: tuple[str, ...]
    # Terms of the concepts holding a truncated phrase: a record is kept only if, for
    # each group, its title or abstract has one of the terms as written (domain.phrases).
    checks: tuple[tuple[str, ...], ...] = ()


_PLAIN_TERM = re.compile(r"\w+\*?")


def _term(term: str, notes: list[str]) -> str:
    if _PLAIN_TERM.fullmatch(term):
        return term
    if "*" not in term:  # a phrase, or a word Europe PMC would split on its punctuation
        return f'"{term}"'
    notes.append(_PHRASE_NOTE.format(term=term))
    words = [w if "*" in w or _PLAIN_TERM.fullmatch(w) else f'"{w}"' for w in term.split()]
    return words[0] if len(words) == 1 else "(" + " AND ".join(words) + ")"


def _checked(term: str) -> bool:
    """A truncated term Europe PMC can only search wider than written: checked after."""
    return "*" in term and not _PLAIN_TERM.fullmatch(term)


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


_OPENALEX_MIN_ROOT = 3  # characters before '*' in the last piece of a word
_PUNCTUATION = re.compile(r"[^\w*]+")
_OPENALEX_WARNING = (
    "Truncated term {term!r} searched without truncation as {sent!r}: OpenAlex splits it "
    "at the punctuation and refuses '*' after fewer than 3 characters ({piece!r}); add the "
    "other word forms you need"
)


def _openalex_word(word: str) -> tuple[str, str | None]:
    """The word as OpenAlex can run it, and the piece it would refuse, if any."""
    piece = _PUNCTUATION.split(word)[-1]
    if piece.endswith("*") and len(piece) <= _OPENALEX_MIN_ROOT:
        return word.removesuffix("*"), piece
    return word, None


def _openalex_value(term: str, warnings: list[str]) -> str:
    if _PLAIN_TERM.fullmatch(term):
        return term
    words = [_openalex_word(w) for w in term.split()]
    sent = " ".join(w for w, _ in words)
    for _, piece in words:
        if piece is not None:
            warnings.append(_OPENALEX_WARNING.format(term=term, sent=sent, piece=piece))
    return f'"{sent}"'


def _openalex_concept(concept: Concept, warnings: list[str]) -> str:
    values = "|".join(_openalex_value(t, warnings) for t in concept.free_text)
    return f"title_abstract_keywords.search.exact:{values}"


def build_openalex(protocol: Protocol) -> OpenAlexQuery:
    notes = _heading_notes(protocol.concepts, "OpenAlex")
    warnings: list[str] = []
    filters = [_openalex_concept(c, warnings) for c in protocol.concepts]
    if (years := _openalex_years(protocol.limits)) is not None:
        filters.append(years)
    if codes := _language_codes(protocol.limits, 0, notes):
        filters.append("language:" + "|".join(codes))
    return OpenAlexQuery(
        filter=",".join(filters),
        notes=tuple(dict.fromkeys(notes)),
        warnings=tuple(dict.fromkeys(warnings)),
    )


MAX_AUTHORS = 100  # OpenAlex accepts up to 100 OR'd values in one filter
_AUTHOR_ID = re.compile(r"A\d+")


def build_openalex_authors(protocol: Protocol, author_ids: Sequence[str]) -> OpenAlexQuery:
    """Every work of the given OpenAlex authors ("A123"), within the protocol's year and
    language limits; the concepts are not used: the authors are the search."""
    if not 1 <= len(author_ids) <= MAX_AUTHORS or not all(
        _AUTHOR_ID.fullmatch(a) for a in author_ids
    ):
        raise ValueError(f"Give between 1 and {MAX_AUTHORS} OpenAlex author ids (A123...)")
    notes: list[str] = []
    filters = ["author.id:" + "|".join(author_ids)]
    if (years := _openalex_years(protocol.limits)) is not None:
        filters.append(years)
    if codes := _language_codes(protocol.limits, 0, notes):
        filters.append("language:" + "|".join(codes))
    return OpenAlexQuery(filter=",".join(filters), notes=tuple(dict.fromkeys(notes)))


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
    checks = tuple(c.free_text for c in protocol.concepts if any(map(_checked, c.free_text)))
    return EuropePmcQuery(" AND ".join(parts), tuple(dict.fromkeys(notes)), checks)


# Endings that complete a truncated root into a word ClinicalTrials.gov then stems;
# measured on a real review: these found as many trials as a list twice as long.
CLINICALTRIALS_ENDINGS = ("", "e", "s", "es", "y", "ic", "al", "ion")
# query.term and filter.advanced URL-encoded (spaces as '+', as httpx sends them): the
# registry refuses a request URL over about 8,190 bytes (HTTP 414), and the rest of the
# request (address, fields, page size, page token) takes about 260.
CLINICALTRIALS_MAX_QUERY_BYTES = 7800


def _registry_forms(term: str) -> list[str]:
    """The term with its last truncated word completed by each ending. Other truncated
    words lose their '*': every combination would be 8^n forms, too many to send."""
    head, star, tail = term.rpartition("*")
    if not star:
        return [term]
    stem = head.replace("*", "")
    return [stem + ending + tail for ending in CLINICALTRIALS_ENDINGS]


def _stripped_roots(term: str) -> list[str]:
    """The truncated words of a term searched as their bare root (all but the last)."""
    return [w[:-1] for w in term.split() if w.endswith("*")][:-1]


def _registry_concept(concept: Concept, notes: list[str], warnings: list[str]) -> str:
    parts = [
        f'AREA[{field}]"{heading}"'
        for heading in concept.mesh
        for field in ("ConditionMeshTerm", "InterventionMeshTerm")
    ]
    forms = [form for t in concept.free_text for form in _registry_forms(t)]
    parts += [f'"{f}"' if " " in f else f for f in dict.fromkeys(forms)]
    truncated = [t for t in concept.free_text if "*" in t]
    for term in truncated:
        if roots := _stripped_roots(term):
            warnings.append(
                f"{concept.label}: phrase {term!r} has several truncated words; "
                "ClinicalTrials.gov gets endings only on the last one, the others are "
                f"searched as their root ({', '.join(map(repr, roots))}): add the word "
                "forms you need"
            )
    if truncated:
        endings = ", ".join(f"-{e}" for e in CLINICALTRIALS_ENDINGS if e)
        notes.append(
            f"{concept.label}: ClinicalTrials.gov has no truncation, so each truncated term "
            f"is searched as its root and the root with the endings {endings} (the registry "
            f"then stems each word): {', '.join(truncated)}; add the word forms these miss"
        )
    if 2 * len(truncated) > len(concept.free_text):
        warnings.append(
            f"{concept.label}: {len(truncated)} of {len(concept.free_text)} free-text terms "
            "rely on truncation, which ClinicalTrials.gov lacks; they are searched as "
            "generated word forms (see notes), so check that these cover the words you need"
        )
    return "(" + " OR ".join(parts) + ")"


def build_clinicaltrials(protocol: Protocol) -> ClinicalTrialsQuery:
    notes: list[str] = []
    warnings: list[str] = []
    concepts = [_registry_concept(c, notes, warnings) for c in protocol.concepts]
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
    term = " AND ".join(concepts)
    size = len(quote_plus(term)) + len(quote_plus(year_filter or ""))
    if size > CLINICALTRIALS_MAX_QUERY_BYTES:
        warnings.append(
            f"The query and its year filter are {size} bytes once URL-encoded, over the "
            f"{CLINICALTRIALS_MAX_QUERY_BYTES} ClinicalTrials.gov accepts with the rest of the "
            "request (a longer one fails with HTTP 414): remove terms, or replace truncated "
            "terms by the word forms you need"
        )
    return ClinicalTrialsQuery(
        term=term,
        filter=year_filter,
        notes=tuple(dict.fromkeys(notes)),
        warnings=tuple(warnings),
    )


# ------------------------------------------------------------------------- arXiv

ARXIV_FIELDS = ("ti", "abs")
# arXiv refuses request lines over 4094 bytes; the rest of its request line takes ~120.
ARXIV_MAX_QUERY_BYTES = 3800
_ARXIV_FIRST_YEAR = 1991
_ARXIV_LAST_YEAR = 9999


def _arxiv_term(term: str, notes: list[str]) -> list[str]:
    """The arXiv forms of one free-text term, to search in each field."""
    if " " in term:
        phrase = term.replace("*", "")
        if phrase != term:
            notes.append(
                f"Truncated phrase {term!r} searched as the phrase {phrase!r}: arXiv ignores "
                "truncation inside phrases; add the full word forms you need"
            )
        return [f'"{phrase}"']
    if "-" in term and "*" not in term:
        return [f'"{term}"']
    if "*" in term:
        root = term.removesuffix("*")
        notes.append(
            f"Truncated term {term!r} searched as {term!r} and {root!r}: arXiv truncation is "
            "unreliable (its index is stemmed); add the full word forms you need"
        )
        return [term, root]
    return [term]


def _arxiv_concept(concept: Concept, notes: list[str]) -> list[str]:
    forms = [form for term in concept.free_text for form in _arxiv_term(term, notes)]
    return [f"{field}:{form}" for form in forms for field in ARXIV_FIELDS]


def _group(terms: list[str]) -> str:
    return "(" + " OR ".join(terms) + ")"


def _chunks(items: list[str], count: int) -> list[list[str]]:
    size = -(-len(items) // count)  # ceiling: count chunks at most, none empty
    return [items[i : i + size] for i in range(0, len(items), size)]


def _encoded(query: str) -> int:
    return len(quote(query, safe=""))  # at least as long as the URL encoding arXiv gets


def _arxiv_parts(concepts: list[list[str]], limits: list[str]) -> list[str]:
    """Requests each under ARXIV_MAX_QUERY_BYTES whose results together equal the whole
    query: a concept's OR list is cut into chunks and every combination of chunks is
    searched (AND distributes over OR). The longest list is cut further until all fit."""
    counts = [1] * len(concepts)
    while True:
        chunked = [_chunks(terms, n) for terms, n in zip(concepts, counts, strict=True)]
        parts = [
            " AND ".join([*(_group(c) for c in combination), *limits])
            for combination in itertools.product(*chunked)
        ]
        if all(_encoded(p) <= ARXIV_MAX_QUERY_BYTES for p in parts):
            return parts
        longest = max(range(len(concepts)), key=lambda i: max(len(_group(c)) for c in chunked[i]))
        if counts[longest] == len(concepts[longest]):
            raise ValueError("An arXiv search term is too long for one request")
        counts[longest] += 1


def build_arxiv(protocol: Protocol) -> ArxivQuery:
    notes = _heading_notes(protocol.concepts, "arXiv")
    concepts = [_arxiv_concept(c, notes) for c in protocol.concepts]
    fixed: list[str] = []
    limits = protocol.limits
    if limits.year_from is not None or limits.year_to is not None:
        start = limits.year_from if limits.year_from is not None else _ARXIV_FIRST_YEAR
        end = limits.year_to if limits.year_to is not None else _ARXIV_LAST_YEAR
        fixed.append(f"submittedDate:[{start}01010000 TO {end}12312359]")
        notes.append("Year limit applied to the date the first version was submitted to arXiv")
    if limits.languages:
        notes.append("Language limit not applied: arXiv has no language field")
    notes.append(
        "arXiv matches word stems ('transformer' also finds 'transforms'): results are "
        "broader than the search string"
    )
    parts = _arxiv_parts(concepts, fixed)
    if len(parts) > 1:
        notes.append(
            f"Query split into {len(parts)} requests to stay under the arXiv URL length "
            "limit; their results are merged"
        )
    whole = " AND ".join([*(_group(c) for c in concepts), *fixed])
    return ArxivQuery(whole, tuple(dict.fromkeys(notes)), tuple(parts))


# ------------------------------------------------------------- Semantic Scholar


_S2_PHRASE_NOTE = (
    "Semantic Scholar cannot truncate inside a phrase: {term!r} searched as the phrase "
    '"{phrase}" with its stemmed forms (plurals, verb forms); if {root!r} is not a whole '
    "word, add the full word forms you need"
)


def _semantic_scholar_term(term: str, notes: list[str]) -> str:
    if " " in term and "*" in term:
        phrase = term.rstrip("*")
        root = phrase.rsplit(" ", 1)[-1]
        notes.append(_S2_PHRASE_NOTE.format(term=term, phrase=phrase, root=root))
        return f'"{phrase}"'
    if " " in term or ("-" in term and "*" not in term):
        return f'"{term}"'
    return term


def build_semantic_scholar(protocol: Protocol) -> SemanticScholarQuery:
    notes = _heading_notes(protocol.concepts, "Semantic Scholar")
    concepts = [
        "(" + " | ".join(_semantic_scholar_term(t, notes) for t in c.free_text) + ")"
        for c in protocol.concepts
    ]
    limits = protocol.limits
    year = None
    if limits.year_from is not None or limits.year_to is not None:
        start = "" if limits.year_from is None else str(limits.year_from)
        end = "" if limits.year_to is None else str(limits.year_to)
        year = f"{start}-{end}"
    if limits.languages:
        notes.append("Language limit not applied: Semantic Scholar has no language filter")
    return SemanticScholarQuery(
        query=" + ".join(concepts), year=year, notes=tuple(dict.fromkeys(notes))
    )
