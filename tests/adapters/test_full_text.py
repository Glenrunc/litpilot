import dataclasses
import hashlib
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from pdf_maker import make_pdf
from pypdf import PdfReader, PdfWriter
from pypdf.generic._font import HAS_FONTTOOLS

from litpilot.adapters import full_text
from litpilot.adapters.full_text import (
    MAX_PDF_BYTES,
    FullText,
    FullTextError,
    FullTextFetcher,
    citation_pdf_url,
    extract_text,
    jats_text,
    local_pdf,
    pdf_dois,
)
from litpilot.adapters.http import USER_AGENT, HostThrottles, Throttle
from litpilot.adapters.semanticscholar import PaperIds, paper_ids
from litpilot.domain.record import Record
from litpilot.services.review import TextKind

FIXTURES = Path(__file__).parent.parent / "fixtures" / "api"
NO_TITLE_LOOKUP = (
    "no DOI or OpenAlex id; OpenAlex title lookup: no year or first author to confirm a title match"
)
PDF = make_pdf([["Redacting customer data", "before prompting."], ["Second page."]])
WORK = {
    "best_oa_location": {"pdf_url": "https://journal.test/a.pdf", "is_oa": True},
    "locations": [
        {"pdf_url": "https://journal.test/a.pdf", "is_oa": True},
        {"pdf_url": "https://repo.test/b.pdf", "is_oa": True},
        {"pdf_url": "https://paywall.test/c.pdf", "is_oa": False},
        {"pdf_url": None, "is_oa": True},
    ],
}


def _record(doi: str | None = "10.1/a") -> Record:
    return Record("openalex", "W1", "A title", doi=doi)


Handler = Callable[[httpx.Request], httpx.Response]


def _fetcher(
    openalex: Handler, web: Handler, api_key: str | None = None
) -> tuple[FullTextFetcher, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrap(handler: Handler) -> Handler:
        def inner(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        return inner

    fetcher = FullTextFetcher(
        openalex=httpx.Client(transport=httpx.MockTransport(wrap(openalex))),
        web=httpx.Client(transport=httpx.MockTransport(wrap(web))),
        throttles=HostThrottles({}, 0, clock=(lambda: 0.0, lambda _: None)),
        api_key=api_key,
    )
    return fetcher, seen


def _pdf(_: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=PDF, headers={"content-type": "application/pdf"})


def test_open_access_pdf_is_found_through_openalex_and_read() -> None:
    fetcher, seen = _fetcher(lambda _: httpx.Response(200, json=WORK), _pdf)
    result = fetcher.fetch(_record())
    assert result == FullText(
        url="https://journal.test/a.pdf",
        sha256=hashlib.sha256(PDF).hexdigest(),
        pages=2,
        text="Redacting customer data\nbefore prompting.\n\nSecond page.",
    )
    assert str(seen[0].url) == (
        "https://api.openalex.org/works/doi:10.1/a?select=best_oa_location%2Clocations"
    )


def test_the_openalex_key_never_reaches_publishers() -> None:
    fetcher, seen = _fetcher(lambda _: httpx.Response(200, json=WORK), _pdf, api_key="secret")
    fetcher.fetch(_record())
    lookup, download = seen
    assert lookup.headers["Authorization"] == "Bearer secret"
    assert "Authorization" not in download.headers
    assert "secret" not in str(lookup.url)


def test_next_link_is_tried_when_one_is_not_a_pdf() -> None:
    def web(request: httpx.Request) -> httpx.Response:
        if request.url.host == "journal.test":
            return httpx.Response(200, text="<html>Just a moment...</html>")
        return _pdf(request)

    fetcher, seen = _fetcher(lambda _: httpx.Response(200, json=WORK), web)
    assert fetcher.fetch(_record()).url == "https://repo.test/b.pdf"
    assert [r.url.host for r in seen[1:]] == ["journal.test", "repo.test"]  # no paywall link


def test_arxiv_doi_uses_the_arxiv_pdf_even_unknown_to_openalex() -> None:
    fetcher, seen = _fetcher(lambda _: httpx.Response(404, json={"error": "not found"}), _pdf)
    result = fetcher.fetch(_record("10.48550/arxiv.2307.06464"))
    assert result.url == "https://arxiv.org/pdf/2307.06464"
    assert len(seen) == 2


def test_every_failure_is_reported_with_its_link() -> None:
    def web(request: httpx.Request) -> httpx.Response:
        if request.url.host == "journal.test":
            return httpx.Response(200, text="<html/>", headers={"content-type": "text/html"})
        return httpx.Response(403)

    fetcher, _ = _fetcher(lambda _: httpx.Response(200, json=WORK), web)
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(_record())
    assert str(exc_info.value) == (
        "https://journal.test/a.pdf: not a PDF (text/html); https://repo.test/b.pdf: HTTP 403"
    )


@pytest.mark.parametrize(
    ("work", "doi", "message"),
    [
        ({"best_oa_location": None, "locations": []}, "10.1/a", "no open-access PDF found"),
    ],
)
def test_nothing_to_download(work: dict[str, Any], doi: str | None, message: str) -> None:
    fetcher, _ = _fetcher(lambda _: httpx.Response(200, json=work), _pdf)
    with pytest.raises(FullTextError, match=f"^{message}$"):
        fetcher.fetch(_record(doi))


@pytest.mark.parametrize("source", ["openalex", "authors", "backward", "forward", "seed"])
def test_record_without_doi_is_looked_up_by_its_openalex_work_id(source: str) -> None:
    fetcher, seen = _fetcher(lambda _: httpx.Response(200, json=WORK), _pdf)
    result = fetcher.fetch(Record(source, "W7238597254", "A title"))
    assert result.url == "https://journal.test/a.pdf"
    assert str(seen[0].url) == (
        "https://api.openalex.org/works/W7238597254?select=best_oa_location%2Clocations"
    )


def test_work_id_unknown_to_openalex_has_no_pdf() -> None:
    fetcher, _ = _fetcher(lambda _: httpx.Response(404, json={"error": "not found"}), _pdf)
    with pytest.raises(FullTextError, match=r"^no open-access PDF found$"):
        fetcher.fetch(Record("openalex", "W1", "A title"))


@pytest.mark.parametrize(
    "record",
    [
        Record("semanticscholar", "0a5ca76", "A title"),
        Record("openalex", "#3", "A title"),  # an imported file's position, not a work id
        Record("arxiv", "W1", "A title"),  # only OpenAlex records carry work ids
    ],
)
def test_record_without_doi_or_openalex_id_cannot_be_looked_for(record: Record) -> None:
    # Without a year or an author, not even its title can be looked up.
    fetcher, seen = _fetcher(lambda _: httpx.Response(200, json=WORK), _pdf)
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(record)
    assert str(exc_info.value) == NO_TITLE_LOOKUP
    assert seen == []


def test_openalex_failure_other_than_not_found_is_reported() -> None:
    fetcher, _ = _fetcher(lambda _: httpx.Response(400, text="bad doi"), _pdf)
    with pytest.raises(FullTextError, match=r"^full text: HTTP 400: bad doi$"):
        fetcher.fetch(_record())


def test_oversized_pdf_is_refused() -> None:
    def web(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"%PDF" + b"0" * MAX_PDF_BYTES)

    fetcher, _ = _fetcher(lambda _: httpx.Response(200, json=WORK), web)
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(_record())
    assert "https://journal.test/a.pdf: larger than 40 MB" in str(exc_info.value)


def test_extract_text_refuses_pdfs_without_text_and_broken_files() -> None:
    with pytest.raises(FullTextError, match=r"^no extractable text \(scanned PDF\?\)$"):
        extract_text(make_pdf([[]]))
    with pytest.raises(FullTextError, match=r"^unreadable PDF"):
        extract_text(b"%PDF-1.4 broken")
    assert extract_text(PDF) == ("Redacting customer data\nbefore prompting.\n\nSecond page.", 2)


def test_max_pdf_size_is_40_mb() -> None:
    assert MAX_PDF_BYTES == 40 * 1024 * 1024


def test_best_location_alone_is_used() -> None:
    work = {"best_oa_location": {"pdf_url": "https://best.test/x.pdf", "is_oa": True}}
    fetcher, _ = _fetcher(lambda _: httpx.Response(200, json=work), _pdf)
    assert fetcher.fetch(_record()).url == "https://best.test/x.pdf"


def test_download_follows_redirects_sends_user_agent_and_joins_chunks() -> None:
    def web(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"  # before the redirect too: a 302 turns into GET
        if request.url.path == "/a.pdf":
            return httpx.Response(302, headers={"location": "https://journal.test/real.pdf"})
        assert request.headers["User-Agent"] == USER_AGENT
        return httpx.Response(200, content=iter([PDF[:100], PDF[100:]]))

    fetcher, seen = _fetcher(lambda _: httpx.Response(200, json=WORK), web)
    result = fetcher.fetch(_record())
    assert result.sha256 == hashlib.sha256(PDF).hexdigest()
    assert [r.url.path for r in seen[1:]] == ["/a.pdf", "/real.pdf"]


def test_a_pdf_of_exactly_40_mb_is_accepted_then_read() -> None:
    def web(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"%PDF" + b"0" * (MAX_PDF_BYTES - 4))

    fetcher, _ = _fetcher(lambda _: httpx.Response(200, json=WORK), web)
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(_record())
    assert "larger than 40 MB" not in str(exc_info.value)
    assert "https://journal.test/a.pdf: unreadable PDF" in str(exc_info.value)


@pytest.mark.parametrize(
    ("headers", "kind"),
    [({"content-type": "text/html; charset=utf-8"}, "text/html"), ({}, "unknown type")],
)
def test_content_type_named_in_the_failure(headers: dict[str, str], kind: str) -> None:
    work = {"best_oa_location": {"pdf_url": "https://x.test/a", "is_oa": True}}

    def web(_: httpx.Request) -> httpx.Response:
        response = httpx.Response(200, content=b"<html/>")
        response.headers.clear()
        response.headers.update(headers)
        return response

    fetcher, _ = _fetcher(lambda _: httpx.Response(200, json=work), web)
    with pytest.raises(FullTextError, match=rf"^https://x.test/a: not a PDF \({kind}\)$"):
        fetcher.fetch(_record())


def test_network_error_is_reported() -> None:
    work = {"best_oa_location": {"pdf_url": "https://x.test/a", "is_oa": True}}

    def web(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    fetcher, _ = _fetcher(lambda _: httpx.Response(200, json=work), web)
    with pytest.raises(FullTextError, match=r"^https://x.test/a: network error: refused$"):
        fetcher.fetch(_record())


def test_a_pdf_the_user_supplies_is_read_with_its_file_name_and_hash() -> None:
    found = local_pdf(PDF, "smith-2024.pdf")
    assert found == FullText(
        "file:smith-2024.pdf",
        hashlib.sha256(PDF).hexdigest(),
        2,
        "Redacting customer data\nbefore prompting.\n\nSecond page.",
    )


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"<html>Sign in</html>", "smith.pdf is not a PDF"),
        (b"", "smith.pdf is not a PDF"),
        (make_pdf([[]]), "no extractable text (scanned PDF?)"),
    ],
)
def test_a_supplied_file_that_is_not_a_readable_pdf_is_refused(data: bytes, message: str) -> None:
    with pytest.raises(FullTextError) as failed:
        local_pdf(data, "smith.pdf")
    assert str(failed.value) == message


# ------------------------------------------------------------ Europe PMC (JATS)

JATS = b"""<?xml version="1.0"?>
<article><front><article-meta>
<title-group><article-title>Mind wandering and EEG</article-title></title-group>
<abstract><p>We recorded EEG while <italic>participants</italic> read.</p></abstract>
</article-meta></front>
<body><sec><title>Methods</title><p>Thirty adults reported off-task
thoughts.</p></sec></body>
<back><ref-list><ref><mixed-citation>Smith 2001</mixed-citation></ref></ref-list></back>
</article>"""
JATS_TEXT = (
    "Mind wandering and EEG\n\nWe recorded EEG while participants read.\n\n"
    "Methods\n\nThirty adults reported off-task thoughts."
)
EPMC_HIT = {"resultList": {"result": [{"pmcid": "PMC7848609", "inEPMC": "Y"}]}}


def _with_epmc(
    epmc: Handler, openalex: Handler = lambda _: httpx.Response(404)
) -> tuple[FullTextFetcher, list[httpx.Request]]:
    fetcher, _ = _fetcher(openalex, _pdf)
    epmc_seen: list[httpx.Request] = []

    def inner(request: httpx.Request) -> httpx.Response:
        epmc_seen.append(request)
        return epmc(request)

    client = httpx.Client(transport=httpx.MockTransport(inner))
    return dataclasses.replace(fetcher, europepmc=client), epmc_seen


def _epmc(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/search"):
        return httpx.Response(200, json=EPMC_HIT)
    return httpx.Response(200, content=JATS, headers={"content-type": "application/xml"})


def test_jats_text_keeps_title_abstract_and_body_but_not_references() -> None:
    assert jats_text(JATS) == JATS_TEXT


def test_jats_without_text_or_broken_is_refused() -> None:
    with pytest.raises(FullTextError, match=r"^no text in the Europe PMC full text$"):
        jats_text(b"<article><back><ref-list/></back></article>")
    with pytest.raises(FullTextError, match=r"^unreadable Europe PMC full text"):
        jats_text(b"<article>")


def test_europe_pmc_full_text_is_used_when_openalex_has_no_pdf() -> None:
    fetcher, seen = _with_epmc(_epmc)
    result = fetcher.fetch(_record("10.1073/pnas.2011796118"))
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7848609/fullTextXML"
    assert result == FullText(url, hashlib.sha256(JATS).hexdigest(), 0, JATS_TEXT)
    search, download = seen
    assert search.url.params["query"] == 'DOI:"10.1073/pnas.2011796118"'
    assert (search.url.params["format"], search.url.params["resultType"]) == ("json", "lite")
    assert str(download.url) == url


def test_europe_pmc_is_searched_by_pmid_without_a_doi() -> None:
    fetcher, seen = _with_epmc(_epmc)
    fetcher.fetch(Record("pubmed", "33479180", "A title", pmid="33479180"))
    assert seen[0].url.params["query"] == "EXT_ID:33479180 AND SRC:MED"


def test_europe_pmc_is_not_asked_when_an_openalex_pdf_works() -> None:
    fetcher, seen = _with_epmc(_epmc, openalex=lambda _: httpx.Response(200, json=WORK))
    assert fetcher.fetch(_record()).url == "https://journal.test/a.pdf"
    assert seen == []


@pytest.mark.parametrize(
    ("hit", "reason"),
    [
        ({"resultList": {"result": []}}, "not in Europe PMC"),
        ({"resultList": {"result": [{"pmcid": "PMC1", "inEPMC": "N"}]}}, "not in Europe PMC"),
        ({"resultList": {"result": [{"inEPMC": "Y"}]}}, "not in Europe PMC"),
    ],
)
def test_both_routes_failing_are_both_reported(hit: dict[str, Any], reason: str) -> None:
    fetcher, _ = _with_epmc(lambda _: httpx.Response(200, json=hit))
    with pytest.raises(FullTextError, match=f"^no open-access PDF found; Europe PMC: {reason}$"):
        fetcher.fetch(_record())


def test_europe_pmc_full_text_missing_is_reported() -> None:
    def epmc(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            return httpx.Response(200, json=EPMC_HIT)
        return httpx.Response(404, text="not open access")

    fetcher, _ = _with_epmc(epmc)
    with pytest.raises(FullTextError, match=r"^no open-access PDF found; Europe PMC: HTTP 404"):
        fetcher.fetch(_record())


def test_record_with_neither_doi_nor_pmid_skips_europe_pmc() -> None:
    fetcher, seen = _with_epmc(_epmc)
    with pytest.raises(FullTextError, match=r"^no open-access PDF found$"):
        fetcher.fetch(Record("openalex", "W1", "A title"))
    assert seen == []


PMC_XML = (FIXTURES / "europepmc_fulltext_PMC11861986.xml").read_bytes()  # recorded
PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11861986/fullTextXML"


def _pmc_xml(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/search"):
        return httpx.Response(200, json=EPMC_HIT)
    return httpx.Response(200, content=PMC_XML, headers={"content-type": "application/xml"})


def test_a_europe_pmc_record_with_a_pmcid_alone_is_read_from_europe_pmc_at_once() -> None:
    # The real record that failed with "no DOI or OpenAlex id" although its PMCID was known.
    record = Record("europepmc", "PMC:PMC11861986", "Neurofeedback treatment for ADHD")
    fetcher, seen = _with_epmc(_pmc_xml, openalex=lambda _: httpx.Response(200, json=WORK))
    result = fetcher.fetch(record)
    assert result.url == PMC_URL
    assert result.sha256 == hashlib.sha256(PMC_XML).hexdigest()
    assert result.text.startswith(
        "Neurofeedback treatment for Attention Deficit Hyperactivity Disorder in adults\n\n"
    )
    assert [str(r.url) for r in seen] == [PMC_URL]  # no search, no OpenAlex request


def test_a_pmcid_spares_the_europe_pmc_search_when_openalex_has_no_pdf() -> None:
    record = Record("europepmc", "PMC:PMC11861986", "A title", doi="10.1192/x")
    fetcher, seen = _with_epmc(_pmc_xml)
    assert fetcher.fetch(record).url == PMC_URL
    assert [str(r.url) for r in seen] == [PMC_URL]


@pytest.mark.parametrize(
    "record",
    [
        Record("europepmc", "PPR:PPR84299", "A preprint"),  # a preprint: no PMCID
        Record("europepmc", "MED:12345", "A title"),  # a PubMed record of Europe PMC
        Record("europepmc", "PMC:PMC1x", "A title"),
        Record("pubmed", "PMC:PMC1", "A title"),  # only Europe PMC ids carry a PMCID
    ],
)
def test_only_a_europe_pmc_id_in_its_pmc_collection_gives_a_pmcid(record: Record) -> None:
    fetcher, seen = _with_epmc(_pmc_xml)
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(record)
    assert str(exc_info.value) == NO_TITLE_LOOKUP
    assert seen == []


def test_a_pmcid_without_the_europe_pmc_client_is_not_looked_for() -> None:
    # No title lookup either: an id is known, it just cannot be used here.
    fetcher, seen = _fetcher(lambda _: httpx.Response(200, json=WORK), _pdf)
    with pytest.raises(FullTextError, match=r"^no DOI or OpenAlex id: cannot look for a full"):
        fetcher.fetch(Record("europepmc", "PMC:PMC11861986", "A title"))
    assert seen == []


def test_a_pmid_alone_goes_to_europe_pmc_and_its_failure_is_reported_alone() -> None:
    fetcher, seen = _with_epmc(lambda _: httpx.Response(200, json={"resultList": {}}))
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(Record("pubmed", "33479180", "A title", pmid="33479180"))
    assert str(exc_info.value) == "Europe PMC: not in Europe PMC"
    assert len(seen) == 1


def test_a_failed_full_text_download_of_a_pmcid_is_reported() -> None:
    fetcher, _ = _with_epmc(lambda _: httpx.Response(404, text="no full text"))
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(Record("europepmc", "PMC:PMC11861986", "A title"))
    assert str(exc_info.value) == "Europe PMC: HTTP 404: no full text"


def test_jats_paragraph_nested_in_a_paragraph_is_not_repeated() -> None:
    nested = (
        b"<article><body><p>Items: <list><list-item><p>one</p></list-item></list></p>"
        b"</body></article>"
    )
    assert jats_text(nested) == "Items: one"


# ---------------------------------------------------- repository landing pages

LANDING = (
    '<html><head><meta name="citation_title" content="Kam 2011">'
    '<meta name="citation_pdf_url" content="/bitstream/2429/1/kam.pdf"></head></html>'
)
ONE_LINK = {"best_oa_location": {"pdf_url": "https://open.library.ubc.test/item/1", "is_oa": True}}


def _landing(pdf: Handler) -> Handler:
    def web(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/item/1":
            return httpx.Response(200, text=LANDING, headers={"content-type": "text/html"})
        return pdf(request)

    return web


def test_landing_page_pdf_named_in_citation_pdf_url_is_downloaded() -> None:
    fetcher, seen = _fetcher(lambda _: httpx.Response(200, json=ONE_LINK), _landing(_pdf))
    result = fetcher.fetch(_record())
    assert result.url == "https://open.library.ubc.test/bitstream/2429/1/kam.pdf"
    assert result.sha256 == hashlib.sha256(PDF).hexdigest()
    assert [str(r.url) for r in seen[1:]] == [
        "https://open.library.ubc.test/item/1",
        "https://open.library.ubc.test/bitstream/2429/1/kam.pdf",
    ]


def test_landing_page_pdf_url_is_tried_once_and_its_failure_reported() -> None:
    def html(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=LANDING, headers={"content-type": "text/html"})

    fetcher, seen = _fetcher(lambda _: httpx.Response(200, json=ONE_LINK), _landing(html))
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(_record())
    assert str(exc_info.value) == (
        "https://open.library.ubc.test/item/1: not a PDF (text/html); its citation_pdf_url "
        "https://open.library.ubc.test/bitstream/2429/1/kam.pdf: not a PDF (text/html)"
    )
    assert len(seen) == 3  # the lookup, the page, its PDF link once


def test_html_without_citation_pdf_url_is_still_not_a_pdf() -> None:
    def web(_: httpx.Request) -> httpx.Response:
        page = '<html><meta name="citation_title" content="x"></html>'
        return httpx.Response(200, text=page, headers={"content-type": "text/html"})

    fetcher, seen = _fetcher(lambda _: httpx.Response(200, json=ONE_LINK), web)
    with pytest.raises(FullTextError, match=r": not a PDF \(text/html\)$"):
        fetcher.fetch(_record())
    assert len(seen) == 2


def test_citation_pdf_url_of_a_non_html_answer_is_not_looked_for() -> None:
    def web(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=LANDING, headers={"content-type": "text/plain"})

    fetcher, seen = _fetcher(lambda _: httpx.Response(200, json=ONE_LINK), web)
    with pytest.raises(FullTextError, match=r": not a PDF \(text/plain\)$"):
        fetcher.fetch(_record())
    assert len(seen) == 2


def test_citation_pdf_url_failure_over_http_is_reported() -> None:
    def pdf(_: httpx.Request) -> httpx.Response:
        return httpx.Response(403)

    fetcher, _ = _fetcher(lambda _: httpx.Response(200, json=ONE_LINK), _landing(pdf))
    with pytest.raises(FullTextError, match=r"its citation_pdf_url \S+kam.pdf: HTTP 403$"):
        fetcher.fetch(_record())


# ---------------------------------------------------------- DOIs found in a PDF


def _with_metadata(data: bytes, metadata: dict[str, str]) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    writer.add_metadata(metadata)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_dois_are_read_from_the_metadata_and_the_first_page_only() -> None:
    pdf = make_pdf(
        [
            ["Published as https://doi.org/10.1073/PNAS.2011796118.", "See also 10.1234/x;"],
            ["Reference: 10.9999/not.read"],
        ]
    )
    tagged = _with_metadata(pdf, {"/doi": "10.1016/j.cortex.2020.01.001", "/Subject": "x"})
    assert pdf_dois(tagged) == frozenset(
        {"10.1073/pnas.2011796118", "10.1234/x", "10.1016/j.cortex.2020.01.001"}
    )


def test_pdf_without_any_doi_gives_none() -> None:
    assert pdf_dois(PDF) == frozenset()


def test_pypdf_can_read_cff_fonts_with_fonttools() -> None:
    # Without fontTools, pypdf warns on every CFF Type1 font and decodes it less well.
    assert HAS_FONTTOOLS is True


def test_pdf_dois_of_a_broken_pdf_is_an_error() -> None:
    with pytest.raises(FullTextError, match=r"^unreadable PDF"):
        pdf_dois(b"%PDF-1.4 broken")


def test_landing_page_not_in_utf8_is_still_read() -> None:
    page = LANDING.replace("Kam 2011", "Kam \xe9t\xe9 2011").encode("latin-1")
    assert citation_pdf_url(page, "https://repo.test/item/1") == (
        "https://repo.test/bitstream/2429/1/kam.pdf"
    )


def test_europe_pmc_search_failure_is_reported_once_named() -> None:
    fetcher, _ = _with_epmc(lambda _: httpx.Response(400, text="bad query"))
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(_record())
    assert str(exc_info.value) == "no open-access PDF found; Europe PMC: HTTP 400: bad query"


HIGH, LOW = chr(0xD835), chr(0xDC59)  # the UTF-16 halves of U+1D459, italic l


class _PageWithSurrogates:
    """What pypdf returned for arXiv 2607.27267: mathematical letters as UTF-16 surrogate
    pairs, some of them broken into lone halves."""

    def extract_text(self) -> str:
        return f"Let {HIGH} = ({HIGH}{LOW}, x) end"


class _ReaderWithSurrogates:
    def __init__(self, stream: object) -> None:
        self.pages = [_PageWithSurrogates()]


def test_extracted_text_is_made_encodable(monkeypatch: pytest.MonkeyPatch) -> None:
    # A text with lone surrogates cannot be written as UTF-8, which stopped a whole
    # retrieval run. Pairs become their character, lone halves the replacement character.
    monkeypatch.setattr(full_text, "PdfReader", _ReaderWithSurrogates)
    text, pages = extract_text(b"%PDF-1.4")
    assert (text, pages) == (f"Let {chr(0xFFFD)} = ({chr(0x1D459)}, x) end", 1)
    assert text.encode("utf-8")  # writable


def test_text_without_surrogates_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    assert extract_text(PDF)[0] == "Redacting customer data\nbefore prompting.\n\nSecond page."


# ------------------------------------------------------------- registry records

STUDY_JSON = (
    Path(__file__).parent.parent / "fixtures" / "api" / "clinicaltrials_study_NCT00886483.json"
).read_bytes()
TRIAL = Record("clinicaltrials", "NCT00886483", "Pilot Explorations of Neurofeedback Issues")


def _no_openalex(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"OpenAlex must not be asked for a registry record: {request.url}")


def test_a_registry_record_gets_its_whole_registry_record_as_its_text() -> None:
    def registry(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://clinicaltrials.gov/api/v2/studies/NCT00886483"
        return httpx.Response(200, content=STUDY_JSON)

    fetcher, seen = _fetcher(_no_openalex, registry, api_key="secret")
    found = fetcher.fetch(TRIAL)
    assert (found.url, found.sha256, found.pages, found.kind) == (
        "https://clinicaltrials.gov/api/v2/studies/NCT00886483",
        hashlib.sha256(STUDY_JSON).hexdigest(),
        0,
        TextKind.REGISTRY,
    )
    assert found.text.startswith("ClinicalTrials.gov registry record NCT00886483 ")
    assert "Enrolment: 39 (actual)" in found.text
    assert len(seen) == 1
    assert "authorization" not in seen[0].headers  # the OpenAlex key never leaves OpenAlex


def test_an_article_is_still_an_article() -> None:
    fetcher, _ = _fetcher(lambda _: httpx.Response(200, json=WORK), _pdf)
    assert fetcher.fetch(_record()).kind is TextKind.ARTICLE


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(404, text="not found"), r"^ClinicalTrials.gov: HTTP 404"),
        (httpx.Response(200, text="<html>maintenance</html>"), r"^Expecting value"),
    ],
)
def test_a_registry_record_that_cannot_be_read_fails_with_the_reason(
    response: httpx.Response, reason: str
) -> None:
    fetcher, _ = _fetcher(_no_openalex, lambda _: response)
    with pytest.raises(FullTextError, match=reason):
        fetcher.fetch(TRIAL)


def test_each_host_waits_for_its_own_throttle_shared_across_records() -> None:
    sleeps: list[float] = []

    def web(request: httpx.Request) -> httpx.Response:
        if request.url.host == "journal.test":
            return httpx.Response(200, text="<html>Just a moment...</html>")
        return _pdf(request)

    fetcher = FullTextFetcher(
        openalex=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=WORK))
        ),
        web=httpx.Client(transport=httpx.MockTransport(web)),
        throttles=HostThrottles({}, 1.0, clock=(lambda: 0.0, sleeps.append)),
    )
    fetcher.fetch(_record())  # api.openalex.org, journal.test, repo.test: one request each
    assert sleeps == []
    fetcher.fetch(_record())  # the next record waits on each host once
    assert sleeps == [1.0, 1.0, 1.0]


LISTED = {
    "api.openalex.org": 5.0,
    "clinicaltrials.gov": 7.0,
    "ebi.ac.uk": 11.0,
    "api.semanticscholar.org": 13.0,
}


def _listed(fetcher: FullTextFetcher) -> tuple[FullTextFetcher, list[float]]:
    """The fetcher with a distinct interval for each API host, on a clock that does not
    move: each sleep names the host it waited for."""
    sleeps: list[float] = []
    throttles = HostThrottles(LISTED, 1.0, clock=(lambda: 0.0, sleeps.append))
    return dataclasses.replace(fetcher, throttles=throttles), sleeps


def test_openalex_lookups_wait_for_the_openalex_throttle() -> None:
    fetcher, sleeps = _listed(_fetcher(lambda _: httpx.Response(200, json=WORK), _pdf)[0])
    fetcher.fetch(_record())
    fetcher.fetch(_record())
    assert sleeps == [5.0, 1.0]  # the second lookup, then the PDF on its own host


def test_registry_records_wait_for_the_registry_throttle() -> None:
    def registry(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=STUDY_JSON)

    fetcher, sleeps = _listed(_fetcher(_no_openalex, registry)[0])
    fetcher.fetch(TRIAL)
    fetcher.fetch(TRIAL)
    assert sleeps == [7.0]


def test_europe_pmc_search_and_full_text_wait_for_the_europe_pmc_throttle() -> None:
    fetcher, sleeps = _listed(_with_epmc(_epmc)[0])
    fetcher.fetch(_record("10.1073/pnas.2011796118"))
    assert sleeps == [11.0]  # the XML after the search, both on www.ebi.ac.uk


# ------------------------------------------------- Semantic Scholar paper id lookup

S2_DOI_PMC_PDF = FIXTURES / "semanticscholar_paper_doi_pmc_pdf.json"  # recorded
S2_MAG_ONLY = FIXTURES / "semanticscholar_paper_mag_only.json"  # recorded
S2_NO_IDS = FIXTURES / "semanticscholar_paper_no_ids.json"  # recorded
FRONTIERS_PDF = "https://www.frontiersin.org/articles/10.3389/fnagi.2017.00052/pdf"


def _with_s2(
    s2: Handler,
    openalex: Handler = lambda _: httpx.Response(404),
    web: Handler = _pdf,
    epmc: Handler | None = None,
) -> tuple[FullTextFetcher, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def client(handler: Handler) -> httpx.Client:
        def inner(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        return httpx.Client(transport=httpx.MockTransport(inner))

    fetcher = FullTextFetcher(
        openalex=client(openalex),
        web=client(web),
        throttles=HostThrottles({}, 0, clock=(lambda: 0.0, lambda _: None)),
        europepmc=client(epmc) if epmc is not None else None,
        semanticscholar=client(s2),
        semanticscholar_key="s2-secret",
    )
    return fetcher, seen


def _recorded(path: Path) -> Handler:
    return lambda _: httpx.Response(200, content=path.read_bytes())


def _s2_record(paper_id: str) -> Record:
    return Record("semanticscholar", paper_id, "A title")  # no year or author: no title lookup


def test_a_semantic_scholar_paper_id_gives_the_doi_then_the_pdf() -> None:
    paper = "1ff02effff503f13ef794a24a4ad5a2d17bc2246"
    fetcher, seen = _with_s2(_recorded(S2_DOI_PMC_PDF))
    result = fetcher.fetch(_s2_record(paper))
    assert result.url == FRONTIERS_PDF  # OpenAlex does not know it: Semantic Scholar's link
    assert result.found_by == (
        f"Semantic Scholar paper {paper}: DOI 10.3389/fnagi.2017.00052, PMID 28348527, "
        f"PMCID PMC5346575, MAG id 2739200020, open-access PDF {FRONTIERS_PDF}"
    )
    lookup, work, download = seen
    assert str(lookup.url) == (
        f"https://api.semanticscholar.org/graph/v1/paper/{paper}?fields=externalIds%2CopenAccessPdf"
    )
    assert lookup.headers["x-api-key"] == "s2-secret"
    assert str(work.url).startswith("https://api.openalex.org/works/doi:10.3389/fnagi.2017.00052?")
    assert str(download.url) == FRONTIERS_PDF
    assert "x-api-key" not in download.headers  # the key never reaches a publisher
    assert "x-api-key" not in work.headers
    assert "s2-secret" not in str(lookup.url)


def test_a_semantic_scholar_pmcid_goes_to_europe_pmc_without_a_search() -> None:
    paper = "1ff02effff503f13ef794a24a4ad5a2d17bc2246"
    fetcher, seen = _with_s2(
        _recorded(S2_DOI_PMC_PDF), web=lambda _: httpx.Response(403), epmc=_epmc
    )
    result = fetcher.fetch(_s2_record(paper))
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5346575/fullTextXML"
    assert result.url == url
    assert result.text == JATS_TEXT
    assert result.found_by is not None
    assert result.found_by.startswith(f"Semantic Scholar paper {paper}: DOI ")
    assert str(seen[-1].url) == url
    assert not any(r.url.path.endswith("/search") for r in seen)


def test_a_semantic_scholar_mag_id_is_resolved_by_openalex() -> None:
    paper = "9298041255b29f6fc9c2fb8550a055794cac8ad3"
    fetcher, seen = _with_s2(
        _recorded(S2_MAG_ONLY), openalex=lambda _: httpx.Response(200, json=WORK)
    )
    result = fetcher.fetch(_s2_record(paper))
    assert result.url == "https://journal.test/a.pdf"
    assert result.found_by == f"Semantic Scholar paper {paper}: MAG id 2949794886"
    assert str(seen[1].url) == (
        "https://api.openalex.org/works/mag:2949794886?select=best_oa_location%2Clocations"
    )


def test_a_semantic_scholar_paper_without_ids_fails_with_the_lookup_named() -> None:
    paper = "0edcb4534802844d9192aef69018332a23ecc8a3"
    fetcher, seen = _with_s2(_recorded(S2_NO_IDS))
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(_s2_record(paper))
    assert str(exc_info.value) == (
        f"no DOI or OpenAlex id; Semantic Scholar paper {paper}: no id; OpenAlex title "
        "lookup: no year or first author to confirm a title match"
    )
    assert len(seen) == 1


def test_a_failure_after_the_semantic_scholar_lookup_names_the_ids_found() -> None:
    paper = "9298041255b29f6fc9c2fb8550a055794cac8ad3"
    fetcher, _ = _with_s2(_recorded(S2_MAG_ONLY))
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(_s2_record(paper))
    assert str(exc_info.value) == (
        f"Semantic Scholar paper {paper}: MAG id 2949794886; no open-access PDF found"
    )


def test_a_semantic_scholar_error_is_reported() -> None:
    fetcher, _ = _with_s2(lambda _: httpx.Response(404, text="Paper not found"))
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(_s2_record("0" * 40))
    assert str(exc_info.value) == (
        "no DOI or OpenAlex id; Semantic Scholar: HTTP 404: Paper not found; OpenAlex title "
        "lookup: no year or first author to confirm a title match"
    )


@pytest.mark.parametrize("paper", ["#3", "0" * 39, "0" * 41, "../" + "0" * 37, "A" * 40])
def test_only_a_semantic_scholar_paper_id_is_looked_up(paper: str) -> None:
    fetcher, seen = _with_s2(_recorded(S2_NO_IDS))
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(_s2_record(paper))
    assert str(exc_info.value) == (
        f"no DOI or OpenAlex id; Semantic Scholar: {paper!r} is not a Semantic Scholar paper "
        "id; OpenAlex title lookup: no year or first author to confirm a title match"
    )
    assert seen == []


@pytest.mark.parametrize(
    ("paper", "ids"),
    [
        ({"externalIds": {"PubMedCentral": "PMC12"}}, {}),  # not digits alone: not used
        ({"externalIds": {"MAG": "W12"}}, {}),
        (
            {"externalIds": {"PubMed": "12", "PubMedCentral": "34"}},
            {"pmid": "12", "pmcid": "PMC34"},
        ),
        ({"openAccessPdf": {"url": " https://x.test/a.pdf "}}, {"pdf_url": "https://x.test/a.pdf"}),
        ({"externalIds": {"DOI": "10.1/A"}, "openAccessPdf": None}, {"doi": "10.1/a"}),
    ],
)
def test_semantic_scholar_ids_are_read_as_given_and_checked(
    paper: dict[str, Any], ids: dict[str, str]
) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=paper)))
    found = paper_ids("0" * 40, client, Throttle(0, sleep=lambda _: None))
    assert found == PaperIds(**ids)
    assert "x-api-key" not in client.headers  # no key given: none sent


def test_paper_ids_describe_themselves() -> None:
    assert PaperIds().described() == "no id"
    assert PaperIds(pmid="1", mag="2").described() == "PMID 1, MAG id 2"


# ----------------------------------------------------------- OpenAlex title lookup

TITLE_ONE_MATCH = FIXTURES / "openalex_title_one_match.json"  # recorded
TITLE_AMBIGUOUS = FIXTURES / "openalex_title_ambiguous.json"  # recorded
TITLE_OTHER_AUTHOR = FIXTURES / "openalex_title_other_first_author.json"  # recorded
NO_PDF: dict[str, Any] = {"best_oa_location": None, "locations": []}
ROBERTS = Record(
    "ris",
    "#3",  # an imported record: no id
    "Randomized control study of neurofeedback with college students with ADHD.",
    authors=("Roberts, A M",),
    year=2015,
)


def _title_lookup(found: Path | dict[str, Any], work: dict[str, Any] = WORK) -> Handler:
    """OpenAlex answering the title search with found, and any work with work."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/works":
            if isinstance(found, Path):
                return httpx.Response(200, content=found.read_bytes())
            return httpx.Response(200, json=found)
        return httpx.Response(200, json=work)

    return handler


def test_a_record_without_ids_is_found_by_its_title_year_and_first_author() -> None:
    fetcher, seen = _fetcher(_title_lookup(TITLE_ONE_MATCH), _pdf, api_key="secret")
    result = fetcher.fetch(ROBERTS)
    assert result.url == "https://journal.test/a.pdf"
    assert result.found_by == (
        "OpenAlex title lookup: W2625729250 (same title, year 2015, first author roberts)"
    )
    search, work, _ = seen
    assert dict(search.url.params) == {
        "filter": "title.search:randomized control study of neurofeedback with college "
        "students with adhd,publication_year:2014-2016",
        "select": "id,doi,display_name,publication_year,authorships,ids",
        "per_page": "25",
        "sort": "relevance_score:desc",
    }
    assert search.headers["Authorization"] == "Bearer secret"
    assert str(work.url) == (
        "https://api.openalex.org/works/W2625729250?select=best_oa_location%2Clocations"
    )


def test_an_ambiguous_title_match_is_a_failure_naming_the_candidates() -> None:
    record = Record(
        "ris",
        "#1",
        "Neurofeedback for children with ADHD: a comparison of SCP- and theta/beta protocols",
        authors=("Leins, U.",),
        year=2007,
    )
    fetcher, seen = _fetcher(_title_lookup(TITLE_AMBIGUOUS), _pdf)
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(record)
    assert str(exc_info.value) == (
        "no DOI or OpenAlex id; OpenAlex title lookup: ambiguous: W2052528567 (leins, 2007), "
        "W7240482614 (leins, 2006) have this title, year and first author"
    )
    assert len(seen) == 1  # no work is looked for


def test_a_title_match_with_another_first_author_is_refused() -> None:
    # Semantic Scholar names a later author first; OpenAlex has the same title by Mayer.
    record = Record(
        "ris",
        "#2",
        "Neurofeedback of slow cortical potentials for adults with "
        "attention-deficit/hyperactivity disorder",
        authors=("W. Rosenstiel",),
        year=2013,
    )
    fetcher, _ = _fetcher(_title_lookup(TITLE_OTHER_AUTHOR), _pdf)
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(record)
    assert str(exc_info.value) == (
        "no DOI or OpenAlex id; OpenAlex title lookup: this title but another first author "
        "or year: W783634620 (mayer, 2013)"
    )


def test_a_title_unknown_to_openalex_is_a_failure() -> None:
    fetcher, _ = _fetcher(_title_lookup({"meta": {"count": 0}, "results": []}), _pdf)
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(ROBERTS)
    assert str(exc_info.value) == (
        "no DOI or OpenAlex id; OpenAlex title lookup: no work with this title"
    )


def test_a_title_lookup_error_is_reported() -> None:
    fetcher, _ = _fetcher(lambda _: httpx.Response(400, text="bad filter"), _pdf)
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(ROBERTS)
    assert str(exc_info.value) == (
        "no DOI or OpenAlex id; OpenAlex title lookup: HTTP 400: bad filter"
    )


def test_a_failure_after_a_title_match_names_the_match() -> None:
    fetcher, _ = _fetcher(_title_lookup(TITLE_ONE_MATCH, NO_PDF), _pdf)
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(ROBERTS)
    assert str(exc_info.value) == (
        "OpenAlex title lookup: W2625729250 (same title, year 2015, first author roberts); "
        "no open-access PDF found"
    )


def test_the_doi_of_a_title_match_leads_to_europe_pmc() -> None:
    found = {
        "results": [
            {
                "id": "https://openalex.org/W9",
                "doi": "https://doi.org/10.1/x",
                "display_name": ROBERTS.title,
                "publication_year": 2016,
                "authorships": [{"author": {"display_name": "Alycia Roberts"}}],
                "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/123"},
            }
        ]
    }
    fetcher, epmc_seen = _with_epmc(_epmc, openalex=_title_lookup(found, NO_PDF))
    result = fetcher.fetch(ROBERTS)
    assert result.text == JATS_TEXT
    assert result.found_by == (
        "OpenAlex title lookup: W9 (same title, year 2016, first author roberts)"
    )
    assert epmc_seen[0].url.params["query"] == 'DOI:"10.1/x"'


def test_a_semantic_scholar_paper_without_ids_is_looked_up_by_its_title() -> None:
    fetcher, seen = _with_s2(
        lambda _: httpx.Response(200, json={"externalIds": {"CorpusId": 1}}),
        openalex=_title_lookup(TITLE_ONE_MATCH),
    )
    record = dataclasses.replace(ROBERTS, source="semanticscholar", source_id="8c" * 20)
    result = fetcher.fetch(record)
    assert result.found_by == (
        "OpenAlex title lookup: W2625729250 (same title, year 2015, first author roberts)"
    )
    assert [r.url.host for r in seen[:2]] == ["api.semanticscholar.org", "api.openalex.org"]


def test_a_semantic_scholar_error_still_leaves_the_title_lookup() -> None:
    fetcher, _ = _with_s2(
        lambda _: httpx.Response(404, text="Paper not found"),
        openalex=_title_lookup(TITLE_ONE_MATCH),
    )
    record = dataclasses.replace(ROBERTS, source="semanticscholar", source_id="8c" * 20)
    assert fetcher.fetch(record).url == "https://journal.test/a.pdf"


def test_a_title_lookup_without_a_year_does_not_filter_on_it() -> None:
    fetcher, seen = _fetcher(_title_lookup(TITLE_ONE_MATCH), _pdf)
    result = fetcher.fetch(dataclasses.replace(ROBERTS, year=None))
    assert (
        result.found_by == "OpenAlex title lookup: W2625729250 (same title, first author roberts)"
    )
    assert seen[0].url.params["filter"] == (
        "title.search:randomized control study of neurofeedback with college students with adhd"
    )
    assert "Authorization" not in seen[0].headers  # no key given: none sent


def test_a_title_lookup_without_authors_is_confirmed_by_the_year() -> None:
    fetcher, _ = _fetcher(_title_lookup(TITLE_ONE_MATCH), _pdf)
    result = fetcher.fetch(dataclasses.replace(ROBERTS, authors=()))
    assert result.found_by == "OpenAlex title lookup: W2625729250 (same title, year 2015)"


@pytest.mark.parametrize(
    ("external_ids", "query"),
    [
        ({"DOI": "10.1/S2"}, 'DOI:"10.1/s2"'),
        ({"PubMed": "28348527"}, "EXT_ID:28348527 AND SRC:MED"),
    ],
)
def test_a_doi_or_pmid_from_semantic_scholar_is_searched_in_europe_pmc(
    external_ids: dict[str, str], query: str
) -> None:
    fetcher, seen = _with_s2(
        lambda _: httpx.Response(200, json={"externalIds": external_ids}),
        openalex=lambda _: httpx.Response(200, json=NO_PDF),
        epmc=_epmc,
    )
    assert fetcher.fetch(_s2_record("1f" * 20)).text == JATS_TEXT
    [search] = [r for r in seen if r.url.path.endswith("/search")]
    assert search.url.params["query"] == query


def test_a_semantic_scholar_pdf_link_alone_asks_openalex_nothing() -> None:
    paper = {"externalIds": {}, "openAccessPdf": {"url": "https://repo.test/s2.pdf"}}
    fetcher, seen = _with_s2(lambda _: httpx.Response(200, json=paper))
    result = fetcher.fetch(_s2_record("1f" * 20))
    assert result.url == "https://repo.test/s2.pdf"
    assert [r.url.host for r in seen] == ["api.semanticscholar.org", "repo.test"]


def test_the_pmid_of_a_title_match_without_a_doi_leads_to_europe_pmc() -> None:
    found = {
        "results": [
            {
                "id": "https://openalex.org/W9",
                "doi": None,
                "display_name": ROBERTS.title,
                "publication_year": 2015,
                "authorships": [{"author": {"display_name": "Alycia Roberts"}}],
                "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/123"},
            }
        ]
    }
    fetcher, epmc_seen = _with_epmc(_epmc, openalex=_title_lookup(found, NO_PDF))
    assert fetcher.fetch(ROBERTS).text == JATS_TEXT
    assert epmc_seen[0].url.params["query"] == "EXT_ID:123 AND SRC:MED"


def _counted(count: int | None) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(TITLE_ONE_MATCH.read_bytes())  # one work, count 1
    found["meta"] = {"count": count} if count is not None else {}
    return found


def test_a_title_found_more_often_than_compared_is_refused() -> None:
    # "Editorial" or "Depression": a work beyond those compared could be the one.
    fetcher, seen = _fetcher(_title_lookup(_counted(2)), _pdf)
    with pytest.raises(FullTextError) as exc_info:
        fetcher.fetch(ROBERTS)
    assert str(exc_info.value) == (
        "no DOI or OpenAlex id; OpenAlex title lookup: 2 works found for this title, more "
        "than the 1 compared"
    )
    assert len(seen) == 1


@pytest.mark.parametrize("count", [1, None])  # None: no count given, the works are all
def test_a_title_found_as_often_as_compared_is_matched(count: int | None) -> None:
    fetcher, _ = _fetcher(_title_lookup(_counted(count)), _pdf)
    assert fetcher.fetch(ROBERTS).found_by == (
        "OpenAlex title lookup: W2625729250 (same title, year 2015, first author roberts)"
    )


def test_a_pmcid_full_text_waits_for_the_europe_pmc_throttle() -> None:
    fetcher, sleeps = _listed(_with_epmc(_epmc)[0])
    record = Record("europepmc", "PMC:PMC11861986", "A title")
    fetcher.fetch(record)  # the XML alone: no search
    fetcher.fetch(record)
    assert sleeps == [11.0]


def test_semantic_scholar_lookups_wait_for_the_semantic_scholar_throttle() -> None:
    fetcher, sleeps = _listed(_with_s2(_recorded(S2_DOI_PMC_PDF))[0])
    record = _s2_record("1ff02effff503f13ef794a24a4ad5a2d17bc2246")
    fetcher.fetch(record)  # api.semanticscholar.org, api.openalex.org, the publisher
    fetcher.fetch(record)
    assert sleeps == [13.0, 5.0, 1.0]


def test_title_lookups_wait_for_the_openalex_throttle() -> None:
    fetcher, sleeps = _listed(_fetcher(_title_lookup(TITLE_ONE_MATCH), _pdf)[0])
    fetcher.fetch(ROBERTS)
    assert sleeps == [5.0]  # the work, after the title search on the same host
