"""ClinicalTrials.gov study registry search (API v2, https://clinicaltrials.gov/data-api).

Registry records are trial registrations, not publications: PRISMA 2020 counts them as
records identified from registers, and PRISMA-S item 3 asks for the registers searched.
"""

from typing import Any

import httpx

from sysrev_search.adapters.http import Throttle, get
from sysrev_search.domain.api_queries import ClinicalTrialsQuery
from sysrev_search.domain.record import Record, clean, parse_year
from sysrev_search.domain.sources import SourceError, SourceResult, TooManyResultsError

URL = "https://clinicaltrials.gov/api/v2/studies"
PAGE_SIZE = 1000
FIELDS = "NCTId,BriefTitle,OfficialTitle,BriefSummary,Condition,Keyword,StudyFirstPostDate"
REGISTRY = "ClinicalTrials.gov"


def _record(study: dict[str, Any]) -> Record:
    protocol = study.get("protocolSection") or {}
    identification = protocol.get("identificationModule") or {}
    status = protocol.get("statusModule") or {}
    conditions = protocol.get("conditionsModule") or {}
    terms = [*(conditions.get("conditions") or []), *(conditions.get("keywords") or [])]
    title = clean(identification.get("officialTitle")) or clean(identification.get("briefTitle"))
    return Record(
        source="clinicaltrials",
        source_id=identification["nctId"],
        title=title or "",
        year=parse_year((status.get("studyFirstPostDateStruct") or {}).get("date")),
        journal=REGISTRY,
        abstract=clean((protocol.get("descriptionModule") or {}).get("briefSummary")),
        keywords=tuple(dict.fromkeys(t for term in terms if (t := clean(term)))),
    )


def search_clinicaltrials(
    query: ClinicalTrialsQuery,
    client: httpx.Client,
    throttle: Throttle,
    max_records: int = 50_000,
) -> SourceResult:
    if not query.term:
        raise SourceError(
            "clinicaltrials: no searchable term (every concept relies on truncation); "
            "add full word forms or MeSH headings"
        )
    params = {"query.term": query.term, "pageSize": str(PAGE_SIZE), "fields": FIELDS}
    params["countTotal"] = "true"
    if query.filter:
        params["filter.advanced"] = query.filter
    records: list[Record] = []
    total = 0
    first = True
    while True:
        data = get(client, URL, params, throttle, "clinicaltrials").json()
        if first:
            total = int(data["totalCount"])
            if total > max_records:
                raise TooManyResultsError("clinicaltrials", total, max_records)
            first = False
        studies = data.get("studies") or []
        records += [_record(study) for study in studies]
        token = data.get("nextPageToken")
        if not token or not studies:
            break
        params["pageToken"] = token
    described = query.term + (f" | filter={query.filter}" if query.filter else "")
    return SourceResult("clinicaltrials", described, total, tuple(records), query.notes)
