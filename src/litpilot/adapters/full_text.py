"""Find and read the open-access full text (PDF) of a record, for full-text screening.

OpenAlex is asked, by DOI (or, without one, by the OpenAlex work id of a record found
through OpenAlex), for the work's open-access PDF links; an arXiv DOI also gives
the arXiv PDF. Each link is downloaded until one is really a PDF (publishers often answer
with an HTML page or a bot check, which is never read as the article); a repository's
landing page that names its PDF in <meta name="citation_pdf_url"> leads to that PDF, tried
once. Text is extracted
with pypdf; nothing is guessed when it fails. When no PDF can be read, a record with a DOI
or a PMID is looked up in Europe PMC, whose open-access subset gives the article as JATS
XML (title, abstract and body are kept). It comes second, after the PDF links, so a record
that has a PDF costs no extra request; most records of a non-biomedical review are not in
Europe PMC at all. A record with neither a DOI nor an OpenAlex id but a PMID, or a PMCID
(a Europe PMC record of its PMC collection, id "PMC:PMC123"), goes to Europe PMC at once;
a PMCID needs no search. A record found through Semantic Scholar with none of these is
looked up there by its paper id, for its DOI, PMID, PMCID, Microsoft Academic Graph id
(which OpenAlex resolves) and open-access PDF link. Any other record with no id, or a
Semantic Scholar one without ids there, is looked up in OpenAlex by its title, accepted
only when exactly one work has the same title, first author and year (within a year);
an ambiguous match is a failure, never a guess. A text found through an id looked up
this way says how (`found_by`), for the audit. Unpaywall is not used: it requires an email
address with every request. A ClinicalTrials.gov record has no article: its whole registry
record (API v2) is its text, marked as a registry text.

Separate HTTP clients are used on purpose: the OpenAlex key goes in a header of the
OpenAlex client only, and the Semantic Scholar key in one of the Semantic Scholar client,
so neither ever reaches a publisher's server. Every request waits for its own host's
throttle, shared by all the records sought at the same time.
"""

import hashlib
import io
import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from urllib.parse import urljoin
from xml.etree.ElementTree import Element

import httpx
from defusedxml.ElementTree import ParseError, fromstring
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from litpilot.adapters.clinicaltrials import STUDY_URL, registry_text
from litpilot.adapters.http import USER_AGENT, HostThrottles, get
from litpilot.adapters.openalex import URL as OPENALEX_WORKS
from litpilot.adapters.openalex import TitleMatchError, find_by_title
from litpilot.adapters.semanticscholar import PAPER_URL, paper_ids
from litpilot.domain.json_values import at, items, objects, string
from litpilot.domain.record import Record, first_author_surname, normalise_doi
from litpilot.domain.sources import SourceError
from litpilot.services.review import TextKind

WORKS = "https://api.openalex.org/works/{work}"  # "doi:<DOI>" or an OpenAlex id "W123"
# Sources whose source_id is an OpenAlex work id: searches and citation chasing.
OPENALEX_SOURCES = frozenset({"openalex", "authors", "backward", "forward", "seed"})
_WORK_ID = re.compile(r"W\d+")
_PMC_ID = re.compile(r"PMC:(PMC\d+)")  # a Europe PMC record id in the PMC collection
ARXIV_PDF = "https://arxiv.org/pdf/{arxiv_id}"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
EUROPE_PMC_SEARCH = EUROPE_PMC + "search"
EUROPE_PMC_XML = EUROPE_PMC + "{pmcid}/fullTextXML"
_JATS_BLOCKS = frozenset({"article-title", "title", "p"})
ARXIV_PREFIX = "10.48550/arxiv."
MAX_PDF_BYTES = 40 * 1024 * 1024


class FullTextError(RuntimeError):
    """Raised when no readable open-access PDF can be found; the message says why."""


@dataclass(frozen=True)
class FullText:
    url: str
    sha256: str  # of the file downloaded: the PDF, Europe PMC's XML or the registry's JSON
    pages: int  # 0 for Europe PMC's XML and registry records, which have no pages
    text: str
    kind: TextKind = TextKind.ARTICLE  # REGISTRY for a trial registry record
    found_by: str | None = None  # how an id the record lacked was found, for the audit


def encodable(text: str) -> str:
    """The text with every UTF-16 surrogate pair joined into its character and every lone
    surrogate replaced by U+FFFD. pypdf can return such halves (e.g. for mathematical
    letters), and a text holding one cannot be written as UTF-8. Screening and charting
    read the stored text, so quotes are checked against this same text."""
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def extract_text(data: bytes) -> tuple[str, int]:
    """(text, page count); pages are separated by a blank line."""
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [encodable(page.extract_text() or "").strip() for page in reader.pages]
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise FullTextError(f"unreadable PDF: {exc}") from exc
    text = "\n\n".join(p for p in pages if p)
    if not text:
        raise FullTextError("no extractable text (scanned PDF?)")
    return text, len(pages)


def jats_text(data: bytes) -> str:
    """Title, abstract and body of a JATS article (Europe PMC's full-text XML), one block
    per title or paragraph, separated by a blank line; references are left out."""
    try:
        root = fromstring(data)
    except (ParseError, ValueError) as exc:
        raise FullTextError(f"unreadable Europe PMC full text: {exc}") from exc
    blocks = [
        block
        for part in (root.find("front"), root.find("body"))
        if part is not None
        for block in _blocks(part)
    ]
    text = "\n\n".join(b for b in blocks if b)
    if not text:
        raise FullTextError("no text in the Europe PMC full text")
    return text


def _blocks(element: Element) -> Iterator[str]:
    """The text of each title or paragraph under element; one nested in another is part
    of the outer one's text."""
    if element.tag in _JATS_BLOCKS:
        yield " ".join("".join(element.itertext()).split())
        return
    for child in element:
        yield from _blocks(child)


class _CitationPdfUrl(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.url: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "meta" and values.get("name") == "citation_pdf_url" and self.url is None:
            self.url = values.get("content")


def citation_pdf_url(page: bytes, base: str) -> str | None:
    """The PDF link a landing page declares for indexers (Google Scholar's
    citation_pdf_url), made absolute against the page's URL; None if it has none."""
    parser = _CitationPdfUrl()
    parser.feed(page.decode("utf-8", errors="replace"))
    return urljoin(base, parser.url.strip()) if parser.url and parser.url.strip() else None


_DOI_IN_TEXT = re.compile(r"\b10\.\d{4,9}/[^\s\"<>]+")
_DOI_TRAILING = ".,;:)]}'"


def pdf_dois(data: bytes) -> frozenset[str]:
    """DOIs a PDF states about itself: in its metadata (any field) or on its first page,
    normalised; references further on are not read."""
    try:
        reader = PdfReader(io.BytesIO(data))
        metadata = reader.metadata
        texts = [str(value) for value in metadata.values()] if metadata else []
        if reader.pages:
            texts.append(reader.pages[0].extract_text() or "")
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise FullTextError(f"unreadable PDF: {exc}") from exc
    found = (
        normalise_doi(match.group().rstrip(_DOI_TRAILING))
        for text in texts
        for match in _DOI_IN_TEXT.finditer(text)
    )
    return frozenset(doi for doi in found if doi is not None)


def local_pdf(data: bytes, name: str) -> FullText:
    """A PDF the user obtained themselves (library access, the authors), read from its
    bytes; its link is "file:<name>"."""
    if not data.startswith(b"%PDF"):
        raise FullTextError(f"{name} is not a PDF")
    text, pages = extract_text(data)
    return FullText(f"file:{name}", hashlib.sha256(data).hexdigest(), pages, text)


def openalex_id(record: Record) -> str | None:
    """The OpenAlex work id of a record found through OpenAlex, else None."""
    if record.source in OPENALEX_SOURCES and _WORK_ID.fullmatch(record.source_id):
        return record.source_id
    return None


def europe_pmc_pmcid(record: Record) -> str | None:
    """The PMCID of a record found through Europe PMC in its PMC collection (its id is
    "PMC:PMC123"), else None."""
    if record.source == "europepmc" and (match := _PMC_ID.fullmatch(record.source_id)):
        return match.group(1)
    return None


def _pdf_links(work: object, doi: str | None, extra: Sequence[str] = ()) -> list[str]:
    """Open-access PDF links of an OpenAlex work (None: unknown to OpenAlex), then the
    extra links given (Semantic Scholar's)."""
    links: list[str] = []
    if work is not None:
        locations = [at(work, "best_oa_location"), *items(at(work, "locations"))]
        links += [
            url for loc in locations if at(loc, "is_oa") and (url := string(at(loc, "pdf_url")))
        ]
    if doi is not None and doi.startswith(ARXIV_PREFIX):
        links.append(ARXIV_PDF.format(arxiv_id=doi.removeprefix(ARXIV_PREFIX)))
    return list(dict.fromkeys([*links, *extra]))


@dataclass(frozen=True)
class FullTextFetcher:
    openalex: httpx.Client  # may carry the OpenAlex key
    web: httpx.Client  # for publishers and repositories: never carries a key
    throttles: HostThrottles  # one per host, shared by every record being sought
    api_key: str | None = None
    europepmc: httpx.Client | None = None  # None: the Europe PMC route is not tried
    # None: a Semantic Scholar record without ids is not looked up there
    semanticscholar: httpx.Client | None = None  # may carry the Semantic Scholar key
    semanticscholar_key: str | None = None

    def _work(self, work: str) -> object:
        if self.api_key:
            self.openalex.headers["Authorization"] = f"Bearer {self.api_key}"
        params = {"select": "best_oa_location,locations"}
        url = WORKS.format(work=work)
        try:
            return get(self.openalex, url, params, self.throttles.for_url(url), "full text").json()
        except SourceError as exc:
            if "HTTP 404" in str(exc):
                return None  # unknown to OpenAlex: an arXiv DOI may still give a PDF
            raise FullTextError(str(exc)) from exc

    def _get(self, url: str) -> tuple[bytes, str, str]:
        """(body, content type, final URL after redirects), at most MAX_PDF_BYTES."""
        self.throttles.for_url(url).wait()
        try:
            with self.web.stream(
                "GET", url, headers={"User-Agent": USER_AGENT}, follow_redirects=True
            ) as response:
                if response.status_code != 200:
                    raise FullTextError(f"HTTP {response.status_code}")
                data = bytearray()
                for chunk in response.iter_bytes():
                    data += chunk
                    if len(data) > MAX_PDF_BYTES:
                        raise FullTextError("larger than 40 MB")
                kind = response.headers.get("content-type", "unknown type").split(";")[0]
                final = str(response.url)
        except httpx.HTTPError as exc:
            raise FullTextError(f"network error: {exc}") from exc
        return bytes(data), kind, final

    def _download(self, url: str) -> tuple[str, bytes]:
        """(URL, PDF) from a link; a repository's HTML landing page that names its PDF
        in <meta name="citation_pdf_url"> leads to that PDF, tried once."""
        data, kind, final = self._get(url)
        if data.startswith(b"%PDF"):
            return url, data
        pdf_url = citation_pdf_url(data, final) if kind == "text/html" else None
        if pdf_url is None:
            raise FullTextError(f"not a PDF ({kind})")
        try:
            data, kind, _ = self._get(pdf_url)
            if not data.startswith(b"%PDF"):
                raise FullTextError(f"not a PDF ({kind})")
        except FullTextError as exc:
            raise FullTextError(
                f"not a PDF (text/html); its citation_pdf_url {pdf_url}: {exc}"
            ) from exc
        return pdf_url, data

    def fetch(self, record: Record) -> FullText:
        """An open-access PDF through OpenAlex (or arXiv) first; if none can be read,
        Europe PMC's full text (JATS XML) of a record with a DOI, a PMID or a PMCID; a
        record with neither a DOI nor an OpenAlex id goes to Europe PMC at once. A
        Semantic Scholar record with none of these is looked up there first, any other
        one (or a Semantic Scholar one without ids there) in OpenAlex by its title. A
        ClinicalTrials.gov record gets its registry record instead."""
        if record.source == "clinicaltrials":
            return self._registry(record)
        pmcid = europe_pmc_pmcid(record)
        work = f"doi:{record.doi}" if record.doi else openalex_id(record)
        if work is None and pmcid is None and record.pmid is None:
            if record.source == "semanticscholar" and self.semanticscholar is not None:
                return self._semantic_scholar(record, self.semanticscholar)
            return self._by_title(record)
        return self._by_ids(record, work, pmcid)

    def _by_ids(
        self, record: Record, work: str | None, pmcid: str | None, links: Sequence[str] = ()
    ) -> FullText:
        """The PDF of the OpenAlex work (or of the extra links), then Europe PMC's full
        text of the PMCID, DOI or PMID."""
        europepmc = self.europepmc if pmcid or record.doi or record.pmid else None
        pdf_failure = ""
        if work is not None or links:
            try:
                return self._open_access_pdf(work, record.doi, links)
            except FullTextError as exc:
                if europepmc is None:
                    raise
                pdf_failure = f"{exc}; "
        elif europepmc is None:
            raise FullTextError("no DOI or OpenAlex id: cannot look for a full text")
        try:
            return self._europe_pmc(record, europepmc, pmcid)
        except FullTextError as epmc:
            raise FullTextError(f"{pdf_failure}Europe PMC: {epmc}") from epmc

    def _semantic_scholar(self, record: Record, client: httpx.Client) -> FullText:
        """The full text through the ids Semantic Scholar gives for the record's paper."""
        try:
            throttle = self.throttles.for_url(PAPER_URL)
            ids = paper_ids(record.source_id, client, throttle, self.semanticscholar_key)
        except SourceError as exc:
            reason = str(exc).removeprefix("semanticscholar: ")
            return self._by_title(record, f"Semantic Scholar: {reason}; ")
        found_by = f"Semantic Scholar paper {record.source_id}: {ids.described()}"
        work = f"doi:{ids.doi}" if ids.doi else f"mag:{ids.mag}" if ids.mag else None
        links = [ids.pdf_url] if ids.pdf_url else []
        if work is None and links == [] and ids.pmcid is None and ids.pmid is None:
            return self._by_title(record, f"{found_by}; ")
        found = replace(record, doi=ids.doi, pmid=ids.pmid)
        return self._found_by(found_by, found, work, ids.pmcid, links)

    def _by_title(self, record: Record, tried: str = "") -> FullText:
        """The full text of the one OpenAlex work with the record's title, first author
        and year; tried says what was looked up before, for the failure."""
        try:
            throttle = self.throttles.for_url(OPENALEX_WORKS)
            work = find_by_title(record, self.openalex, throttle, self.api_key)
        except (SourceError, TitleMatchError) as exc:
            reason = str(exc).removeprefix("openalex: ")
            raise FullTextError(
                f"no DOI or OpenAlex id; {tried}OpenAlex title lookup: {reason}"
            ) from exc
        surname = first_author_surname(record.authors)
        checked = [
            "same title",
            *([f"year {work.year}"] if record.year is not None else []),
            *([f"first author {surname}"] if surname is not None else []),
        ]
        found_by = f"OpenAlex title lookup: {work.source_id} ({', '.join(checked)})"
        found = replace(record, doi=work.doi, pmid=work.pmid)
        return self._found_by(found_by, found, work.source_id, None)

    def _found_by(
        self,
        found_by: str,
        record: Record,
        work: str | None,
        pmcid: str | None,
        links: Sequence[str] = (),
    ) -> FullText:
        """The full text through ids that were looked up (record carries the DOI and
        PMID found), marked with how they were found; a failure says it too."""
        try:
            text = self._by_ids(record, work, pmcid, links)
        except FullTextError as exc:
            raise FullTextError(f"{found_by}; {exc}") from exc
        return replace(text, found_by=found_by)

    def _registry(self, record: Record) -> FullText:
        """The study's whole ClinicalTrials.gov record, as text (no key is ever sent)."""
        url = STUDY_URL.format(nct_id=record.source_id)
        try:
            throttle = self.throttles.for_url(url)
            data = get(self.web, url, {}, throttle, "ClinicalTrials.gov").content
            text = registry_text(json.loads(data))
        except (SourceError, ValueError) as exc:  # ValueError: not JSON
            raise FullTextError(str(exc)) from exc
        return FullText(url, hashlib.sha256(data).hexdigest(), 0, text, TextKind.REGISTRY)

    def _europe_pmc(
        self, record: Record, client: httpx.Client, pmcid: str | None = None
    ) -> FullText:
        """The full text of the PMCID, or, without one, of the PMCID Europe PMC gives for
        the record's DOI or PMID."""
        try:
            if pmcid is None:
                pmcid = self._europe_pmc_search(record, client)
            url = EUROPE_PMC_XML.format(pmcid=pmcid)
            data = get(client, url, {}, self.throttles.for_url(url), "Europe PMC").content
        except SourceError as exc:
            raise FullTextError(str(exc).removeprefix("Europe PMC: ")) from exc
        return FullText(url, hashlib.sha256(data).hexdigest(), 0, jats_text(data))

    def _europe_pmc_search(self, record: Record, client: httpx.Client) -> str:
        query = f'DOI:"{record.doi}"' if record.doi else f"EXT_ID:{record.pmid} AND SRC:MED"
        params = {"query": query, "format": "json", "resultType": "lite"}
        throttle = self.throttles.for_url(EUROPE_PMC_SEARCH)
        found = get(client, EUROPE_PMC_SEARCH, params, throttle, "Europe PMC").json()
        results = objects(at(found, "resultList", "result"))
        pmcid = next(
            (p for r in results if (p := string(r.get("pmcid"))) and r.get("inEPMC") == "Y"),
            None,
        )
        if pmcid is None:
            raise FullTextError("not in Europe PMC")
        return pmcid

    def _open_access_pdf(
        self, work: str | None, doi: str | None, extra: Sequence[str] = ()
    ) -> FullText:
        """The first readable PDF among the open-access links of an OpenAlex work
        ("doi:<DOI>", "mag:<id>" or a work id; None: no work), then the extra links."""
        found = self._work(work) if work is not None else None
        links = _pdf_links(found, doi, extra)
        if not links:
            raise FullTextError("no open-access PDF found")
        failures: list[str] = []
        for url in links:
            try:
                found, data = self._download(url)
                text, pages = extract_text(data)
            except FullTextError as exc:
                failures.append(f"{url}: {exc}")
                continue
            return FullText(found, hashlib.sha256(data).hexdigest(), pages, text)
        raise FullTextError("; ".join(failures))
