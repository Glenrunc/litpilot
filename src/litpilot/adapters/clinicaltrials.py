"""ClinicalTrials.gov study registry search (API v2, https://clinicaltrials.gov/data-api).

Registry records are trial registrations, not publications: PRISMA 2020 counts them as
records identified from registers, and PRISMA-S item 3 asks for the registers searched.
"""

import httpx

from litpilot.adapters.http import Throttle, get
from litpilot.domain.api_queries import ClinicalTrialsQuery
from litpilot.domain.json_values import at, objects, string, strings
from litpilot.domain.record import Record, clean, parse_year
from litpilot.domain.sources import SourceError, SourceResult, TooManyResultsError

URL = "https://clinicaltrials.gov/api/v2/studies"
PAGE_SIZE = 1000
FIELDS = "NCTId,BriefTitle,OfficialTitle,BriefSummary,Condition,Keyword,StudyFirstPostDate"
REGISTRY = "ClinicalTrials.gov"


def _record(study: dict[str, object]) -> Record:
    protocol = at(study, "protocolSection")
    identification = at(protocol, "identificationModule")
    conditions = at(protocol, "conditionsModule")
    terms = [*strings(at(conditions, "conditions")), *strings(at(conditions, "keywords"))]
    title = clean(string(at(identification, "officialTitle"))) or clean(
        string(at(identification, "briefTitle"))
    )
    nct_id = string(at(identification, "nctId"))
    if nct_id is None:
        raise SourceError("clinicaltrials: a study has no NCT number")
    return Record(
        source="clinicaltrials",
        source_id=nct_id,
        title=title or "",
        year=parse_year(string(at(protocol, "statusModule", "studyFirstPostDateStruct", "date"))),
        journal=REGISTRY,
        abstract=clean(string(at(protocol, "descriptionModule", "briefSummary"))),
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
        studies = objects(at(data, "studies"))
        records += [_record(study) for study in studies]
        token = string(at(data, "nextPageToken"))
        if not token or not studies:
            break
        params["pageToken"] = token
    described = query.term + (f" | filter={query.filter}" if query.filter else "")
    return SourceResult(
        "clinicaltrials", described, total, tuple(records), query.notes, query.warnings
    )
