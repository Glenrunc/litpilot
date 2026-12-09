"""Find and read the open-access full text (PDF) of a record, for full-text screening.

OpenAlex is asked, by DOI (or, without one, by the OpenAlex work id of a record found
through OpenAlex), for the work's open-access PDF links; an arXiv DOI also gives
the arXiv PDF. Each link is downloaded until one is really a PDF (publishers often answer
with an HTML page or a bot check, which is never read as the article). Text is extracted
with pypdf; nothing is guessed when it fails. Unpaywall is not used: it requires an email
address with every request.

Two HTTP clients are used on purpose: the OpenAlex key goes in a header of the OpenAlex
client only, so it never reaches a publisher's server.
"""

import hashlib
import io
import re
from dataclasses import dataclass
from typing import Any

import httpx
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from litpilot.adapters.http import USER_AGENT, Throttle, get
from litpilot.domain.record import Record
from litpilot.domain.sources import SourceError

WORKS = "https://api.openalex.org/works/{work}"  # "doi:<DOI>" or an OpenAlex id "W123"
# Sources whose source_id is an OpenAlex work id: searches and citation chasing.
OPENALEX_SOURCES = frozenset({"openalex", "backward", "forward", "seed"})
_WORK_ID = re.compile(r"W\d+")
ARXIV_PDF = "https://arxiv.org/pdf/{arxiv_id}"
ARXIV_PREFIX = "10.48550/arxiv."
MAX_PDF_BYTES = 40 * 1024 * 1024


class FullTextError(RuntimeError):
    """Raised when no readable open-access PDF can be found; the message says why."""


@dataclass(frozen=True)
class FullText:
    url: str
    sha256: str  # of the PDF file
    pages: int
    text: str


def extract_text(data: bytes) -> tuple[str, int]:
    """(text, page count); pages are separated by a blank line."""
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise FullTextError(f"unreadable PDF: {exc}") from exc
    text = "\n\n".join(p for p in pages if p)
    if not text:
        raise FullTextError("no extractable text (scanned PDF?)")
    return text, len(pages)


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


def _pdf_links(work: dict[str, Any] | None, doi: str | None) -> list[str]:
    links: list[str] = []
    if work is not None:
        locations = [work.get("best_oa_location") or {}, *(work.get("locations") or [])]
        links += [loc["pdf_url"] for loc in locations if loc.get("is_oa") and loc.get("pdf_url")]
    if doi is not None and doi.startswith(ARXIV_PREFIX):
        links.append(ARXIV_PDF.format(arxiv_id=doi.removeprefix(ARXIV_PREFIX)))
    return list(dict.fromkeys(links))


@dataclass(frozen=True)
class FullTextFetcher:
    openalex: httpx.Client  # may carry the OpenAlex key
    web: httpx.Client  # for publishers and repositories: never carries a key
    throttle: Throttle
    api_key: str | None = None

    def _work(self, work: str) -> dict[str, Any] | None:
        if self.api_key:
            self.openalex.headers["Authorization"] = f"Bearer {self.api_key}"
        params = {"select": "best_oa_location,locations"}
        try:
            return get(
                self.openalex, WORKS.format(work=work), params, self.throttle, "full text"
            ).json()
        except SourceError as exc:
            if "HTTP 404" in str(exc):
                return None  # unknown to OpenAlex: an arXiv DOI may still give a PDF
            raise FullTextError(str(exc)) from exc

    def _download(self, url: str) -> bytes:
        self.throttle.wait()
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
        except httpx.HTTPError as exc:
            raise FullTextError(f"network error: {exc}") from exc
        if not data.startswith(b"%PDF"):
            raise FullTextError(f"not a PDF ({kind})")
        return bytes(data)

    def fetch(self, record: Record) -> FullText:
        if record.doi:
            work = f"doi:{record.doi}"
        elif (work_id := openalex_id(record)) is not None:
            work = work_id
        else:
            raise FullTextError("no DOI or OpenAlex id: cannot look for a full text")
        links = _pdf_links(self._work(work), record.doi)
        if not links:
            raise FullTextError("no open-access PDF found")
        failures: list[str] = []
        for url in links:
            try:
                data = self._download(url)
                text, pages = extract_text(data)
            except FullTextError as exc:
                failures.append(f"{url}: {exc}")
                continue
            return FullText(url, hashlib.sha256(data).hexdigest(), pages, text)
        raise FullTextError("; ".join(failures))
