"""OpenAlex works search (https://help.openalex.org), and the lookup of one work by its
title, for a record that has no id to find its full text by.

A free API key is required to follow the cursor past the first page; without one,
searches with more than one page of results are refused rather than truncated.
"""

import re
from collections.abc import Callable, Iterator, Sequence
from typing import cast

import httpx

from litpilot.adapters.http import Throttle, get
from litpilot.domain.api_queries import OpenAlexQuery
from litpilot.domain.chasing import BACKWARD, FORWARD, SEED, ChaseResult, Seeds
from litpilot.domain.json_values import at, integer, items, objects, string, strings
from litpilot.domain.record import (
    Record,
    first_author_surname,
    fold,
    join_pages,
    normalise_doi,
    normalise_pmid,
)
from litpilot.domain.sources import SourceError, SourceResult, TooManyResultsError

URL = "https://api.openalex.org/works"
AUTHORS = "authors"  # source name of records found by an author search
PER_PAGE = 100
SELECT = (
    "id,doi,display_name,publication_year,authorships,primary_location,biblio,ids,"
    "abstract_inverted_index,keywords"
)


def abstract_from_index(index: dict[str, list[int]] | None) -> str | None:
    """Rebuild the abstract text from OpenAlex's inverted index {word: [positions]}."""
    if not index:
        return None
    positions = {pos: word for word, places in index.items() for pos in places}
    return " ".join(positions[pos] for pos in sorted(positions))


def _inverted_index(value: object) -> dict[str, list[int]] | None:
    """OpenAlex's abstract index, keeping only words whose positions are integers."""
    if not isinstance(value, dict):
        return None
    index = cast(dict[str, object], value)
    return {
        word: [n for p in items(places) if (n := integer(p)) is not None]
        for word, places in index.items()
    }


def _record(work: dict[str, object], source: str = "openalex") -> Record:
    pmid_url = string(at(work, "ids", "pmid")) or ""
    return Record(
        source=source,
        source_id=_work_id(work),
        title=string(work.get("display_name")) or "",
        authors=tuple(
            name
            for a in objects(work.get("authorships"))
            if (name := string(at(a, "author", "display_name")))
        ),
        year=integer(work.get("publication_year")),
        journal=string(at(work, "primary_location", "source", "display_name")),
        volume=string(at(work, "biblio", "volume")),
        issue=string(at(work, "biblio", "issue")),
        pages=join_pages(
            string(at(work, "biblio", "first_page")), string(at(work, "biblio", "last_page"))
        ),
        doi=normalise_doi(string(work.get("doi"))),
        pmid=normalise_pmid(pmid_url.rsplit("/", 1)[-1]),
        abstract=abstract_from_index(_inverted_index(work.get("abstract_inverted_index"))),
        keywords=tuple(
            k for kw in objects(work.get("keywords")) if (k := string(kw.get("display_name")))
        ),
    )


def _fetch(
    params: dict[str, str],
    client: httpx.Client,
    throttle: Throttle,
    api_key: str | None,
    max_records: int,
) -> tuple[int, list[dict[str, object]]]:
    """Follow the cursor through every page; return (reported total, works)."""
    params = {**params, "per_page": str(PER_PAGE), "cursor": "*"}
    if api_key:
        # In a header, never in the URL, so the key cannot end up in request logs. The
        # client must therefore be dedicated to OpenAlex (one is created per search).
        client.headers["Authorization"] = f"Bearer {api_key}"
    works: list[dict[str, object]] = []
    total = 0
    while True:
        data = get(client, URL, params, throttle, "openalex").json()
        if params["cursor"] == "*":
            total = data["meta"]["count"]
            if total > max_records:
                raise TooManyResultsError("openalex", total, max_records)
            if total > PER_PAGE and not api_key:
                raise SourceError(
                    f"openalex: {total} results need a free API key to page past the first "
                    f"{PER_PAGE}; set OPENALEX_API_KEY"
                )
        results = objects(at(data, "results"))
        works += results
        cursor = string(at(data, "meta", "next_cursor"))
        if not cursor or not results:
            break
        params["cursor"] = cursor
    return total, works


def search_openalex(
    query: OpenAlexQuery,
    client: httpx.Client,
    throttle: Throttle,
    api_key: str | None = None,
    max_records: int = 50_000,
) -> SourceResult:
    params = {"filter": query.filter, "select": SELECT}
    described = f"filter={query.filter}"
    total, works = _fetch(params, client, throttle, api_key, max_records)
    records = tuple(_record(work) for work in works)
    return SourceResult("openalex", described, total, records, query.notes, query.warnings)


# ---------------------------------------------------------------------- author search

AUTHORS_URL = "https://api.openalex.org/authors/{author}"
MAX_AUTHOR_WORKS = 50_000
_ORCID = re.compile(r"(?:https?://orcid\.org/)?(\d{4}-\d{4}-\d{4}-\d{3}[\dX])", re.IGNORECASE)
_AUTHOR = re.compile(r"(?:https?://openalex\.org/)?(A\d+)", re.IGNORECASE)


def _author_path(given: str) -> tuple[str, str]:
    """(label, path) of an ORCID or an OpenAlex author id, as given by the user."""
    text = given.strip()
    if orcid := _ORCID.fullmatch(text):
        return orcid.group(1).upper(), f"orcid:{orcid.group(1).upper()}"
    if author := _AUTHOR.fullmatch(text):
        return author.group(1).upper(), author.group(1).upper()
    raise SourceError(f"{given!r} is not an ORCID or an OpenAlex author id (A123...)")


def _resolve(given: str, client: httpx.Client, throttle: Throttle) -> tuple[str, str]:
    """(OpenAlex author id, note naming the author) for an ORCID or author id."""
    label, path = _author_path(given)
    try:
        author = get(client, AUTHORS_URL.format(author=path), {}, throttle, "openalex").json()
    except SourceError as exc:
        if "HTTP 404" not in str(exc):
            raise
        what = f"with ORCID {label}" if path.startswith("orcid:") else label
        raise SourceError(f"openalex: no author {what}") from exc
    author_id = author["id"].rsplit("/", 1)[-1]
    count = author.get("works_count")
    return author_id, f"{label} = {author_id} ({author.get('display_name')}, {count} works)"


def search_openalex_authors(
    authors: Sequence[str],
    build: Callable[[list[str]], OpenAlexQuery],
    client: httpx.Client,
    throttle: Throttle,
    api_key: str | None = None,
) -> SourceResult:
    """Every work of the given authors (ORCIDs or OpenAlex author ids): each is resolved
    to its OpenAlex author first, and an unknown one stops the search. build turns the
    author ids into the query (the protocol's limits). Records come as source "authors".
    """
    if api_key:  # a header, never the URL; the client is dedicated to OpenAlex
        client.headers["Authorization"] = f"Bearer {api_key}"
    resolved = [_resolve(given, client, throttle) for given in authors]
    query = build([author_id for author_id, _ in resolved])
    params = {"filter": query.filter, "select": SELECT}
    total, works = _fetch(params, client, throttle, api_key, MAX_AUTHOR_WORKS)
    records = tuple(_record(work, AUTHORS) for work in works)
    notes = (*(note for _, note in resolved), *query.notes)
    return SourceResult(AUTHORS, f"filter={query.filter}", total, records, notes)


# ------------------------------------------------------------------ citation searching

FILTER_BATCH = 100  # OpenAlex accepts up to 100 OR'd values in one filter
_FILTER_UNSAFE = re.compile(r"[,|]")  # would be read as filter / OR separators


def _work_id(work: dict[str, object]) -> str:
    return str(work["id"]).rsplit("/", 1)[-1]


def _batches(values: Sequence[str]) -> Iterator[Sequence[str]]:
    for start in range(0, len(values), FILTER_BATCH):
        yield values[start : start + FILTER_BATCH]


class _Chaser:
    def __init__(
        self, client: httpx.Client, throttle: Throttle, api_key: str | None, max_records: int
    ) -> None:
        self.client = client
        self.throttle = throttle
        self.api_key = api_key
        self.max_records = max_records

    def works(
        self, field: str, values: Sequence[str], select: str = SELECT
    ) -> list[dict[str, object]]:
        """Works matching any value, de-duplicated by OpenAlex ID, in first-seen order."""
        found: dict[str, dict[str, object]] = {}
        for batch in _batches(values):
            params = {"filter": f"{field}:{'|'.join(batch)}", "select": select}
            budget = self.max_records - len(found)
            try:
                _, works = _fetch(params, self.client, self.throttle, self.api_key, budget)
            except TooManyResultsError as exc:
                raise TooManyResultsError(
                    "openalex", len(found) + exc.total, self.max_records
                ) from exc
            for work in works:
                found.setdefault(_work_id(work), work)
        return list(found.values())


def chase_openalex(
    seeds: Seeds,
    client: httpx.Client,
    throttle: Throttle,
    api_key: str | None = None,
    max_records: int = 50_000,
) -> ChaseResult:
    """Find the seed studies in OpenAlex, then the works they cite and the works citing them."""
    chaser = _Chaser(client, throttle, api_key, max_records)
    unsafe = [doi for doi in seeds.dois if _FILTER_UNSAFE.search(doi)]
    safe = [doi for doi in seeds.dois if doi not in unsafe]
    select = SELECT + ",referenced_works"
    by_id = {_work_id(w): w for w in chaser.works("doi", safe, select)}
    for work in chaser.works("pmid", seeds.pmids, select):
        by_id.setdefault(_work_id(work), work)
    seed_records = [_record(w, SEED) for w in by_id.values()]

    found_dois = {r.doi for r in seed_records}
    found_pmids = {r.pmid for r in seed_records}
    unresolved = [
        *seeds.unrecognised,
        *unsafe,
        *(d for d in safe if d not in found_dois),
        *(p for p in seeds.pmids if p not in found_pmids),
    ]
    references = list(
        dict.fromkeys(
            ref.rsplit("/", 1)[-1]
            for work in by_id.values()
            for ref in strings(work.get("referenced_works"))
            if ref.rsplit("/", 1)[-1] not in by_id
        )
    )
    backward = [_record(w, BACKWARD) for w in chaser.works("openalex_id", references)]
    forward = [_record(w, FORWARD) for w in chaser.works("cites", list(by_id))]
    notes = [f"{doi}: contains ',' or '|', which OpenAlex filters cannot match" for doi in unsafe]
    return ChaseResult(
        seeds=tuple(seed_records),
        unresolved=tuple(unresolved),
        backward=tuple(backward),
        forward=tuple(forward),
        notes=tuple(notes),
    )


# ------------------------------------------------------------------ lookup by title

TITLE_SELECT = "id,doi,display_name,publication_year,authorships,ids"
TITLE_CANDIDATES = 25  # the most relevant works compared with the record
YEAR_TOLERANCE = 1  # an online-first and a print year often differ by one


class TitleMatchError(ValueError):
    """Raised when a title lookup finds no work, or more than one, to accept."""


def same_surname(one: str, other: str | None) -> bool:
    """Whether two folded surnames name the same person as sources write them: equal,
    equal without their spaces ("heydari nasab" from "Heydari-nasab", "heydarinasab"),
    or one the last words of the other, since a name written given name first loses its
    particles and first surnames ("berg" from "A. van der Berg", "van der berg" from
    "van der Berg, A."; "lopez" from "María García López", "garcia lopez" from "García
    López, M.")."""
    if other is None:
        return False
    if one.replace(" ", "") == other.replace(" ", ""):
        return True
    shorter, longer = sorted((one.split(), other.split()), key=len)
    return longer[len(longer) - len(shorter) :] == shorter


def _year_fits(record: Record, work: Record) -> bool:
    if record.year is None:
        return True
    return work.year is not None and abs(work.year - record.year) <= YEAR_TOLERANCE


def _described(work: Record) -> str:
    return f"{work.source_id} ({first_author_surname(work.authors)}, {work.year})"


def _title_to_look_up(record: Record) -> str:
    """The record's folded title, if it can be looked up: it needs a year or a first
    author to confirm a match."""
    title = fold(record.title)
    if not title:
        raise TitleMatchError("no title to look up")
    if first_author_surname(record.authors) is None and record.year is None:
        raise TitleMatchError("no year or first author to confirm a title match")
    return title


def match_title(record: Record, works: Sequence[Record]) -> Record:
    """The one work with the record's title (folded: case, accents and punctuation
    ignored), the same first author's surname (same_surname) and a year at most a year
    apart; the
    author or the year is not compared when the record lacks it, but it must have one
    of them. Never a guess: no such work, or several, raise TitleMatchError."""
    title = _title_to_look_up(record)
    surname = first_author_surname(record.authors)
    same_title = [w for w in works if fold(w.title) == title]
    if not same_title:
        raise TitleMatchError("no work with this title")
    accepted = [
        w
        for w in same_title
        if (surname is None or same_surname(surname, first_author_surname(w.authors)))
        and _year_fits(record, w)
    ]
    if len(accepted) > 1:
        found = ", ".join(_described(w) for w in accepted)
        raise TitleMatchError(f"ambiguous: {found} have this title, year and first author")
    if not accepted:
        found = ", ".join(_described(w) for w in same_title)
        raise TitleMatchError(f"this title but another first author or year: {found}")
    return accepted[0]


def find_by_title(
    record: Record, client: httpx.Client, throttle: Throttle, api_key: str | None = None
) -> Record:
    """The OpenAlex work of a record that has no id, by match_title among the works
    found for its folded title (and within a year of its year, if it has one); refused
    when more are found than are compared, as for a title as common as "Editorial"."""
    title = _title_to_look_up(record)  # before any request
    if api_key:  # a header, never the URL; the client is dedicated to OpenAlex
        client.headers["Authorization"] = f"Bearer {api_key}"
    filters = f"title.search:{title}"  # folded: no "," or "|" left to split the filter
    if record.year is not None:
        filters += (
            f",publication_year:{record.year - YEAR_TOLERANCE}-{record.year + YEAR_TOLERANCE}"
        )
    params = {
        "filter": filters,
        "select": TITLE_SELECT,
        "per_page": str(TITLE_CANDIDATES),
        "sort": "relevance_score:desc",
    }
    data = get(client, URL, params, throttle, "openalex").json()
    works = objects(at(data, "results"))
    found = integer(at(data, "meta", "count")) or len(works)
    if found > len(works):  # a work left out could be the one: never a guess
        raise TitleMatchError(
            f"{found} works found for this title, more than the {len(works)} compared"
        )
    return match_title(record, [_record(w) for w in works])
