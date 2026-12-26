"""ClinicalTrials.gov study registry search (API v2, https://clinicaltrials.gov/data-api).

Registry records are trial registrations, not publications: PRISMA 2020 counts them as
records identified from registers, and PRISMA-S item 3 asks for the registers searched.
For full-text screening, a study's whole registry record (registry_text) stands in for
its full text: design, arms, enrolment, outcomes and any posted results.
"""

import httpx

from litpilot.adapters.http import Throttle, get
from litpilot.domain.api_queries import ClinicalTrialsQuery
from litpilot.domain.json_values import at, integer, objects, string, strings
from litpilot.domain.record import Record, clean, parse_year
from litpilot.domain.sources import SourceError, SourceResult, TooManyResultsError

URL = "https://clinicaltrials.gov/api/v2/studies"
STUDY_URL = URL + "/{nct_id}"  # one study's whole record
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


# ------------------------------------------------------------------- registry text


def _words(value: object) -> str:
    """An API enum ("QUADRUPLE", "OUTCOMES_ASSESSOR") as words: "quadruple"."""
    return (string(value) or "").replace("_", " ").lower()


def _line(label: str, value: str | None) -> list[str]:
    text = clean(value)
    return [f"{label}: {text}"] if text else []


def _section(title: str, lines: list[str]) -> str:
    return "\n".join([title, *lines]) if lines else ""


def _design(protocol: object) -> str:
    design = at(protocol, "designModule")
    info = at(design, "designInfo")
    masking = at(info, "maskingInfo")
    who = ", ".join(_words(w) for w in strings(at(masking, "whoMasked")))
    enrolment = at(design, "enrollmentInfo")
    count = integer(at(enrolment, "count"))
    kind = _words(at(enrolment, "type"))
    return _section(
        "Design",
        [
            *_line("Study type", _words(at(design, "studyType"))),
            *_line("Phases", ", ".join(_words(p) for p in strings(at(design, "phases")))),
            *_line("Allocation", _words(at(info, "allocation"))),
            *_line("Intervention model", _words(at(info, "interventionModel"))),
            *_line("Primary purpose", _words(at(info, "primaryPurpose"))),
            *_line("Masking", _words(at(masking, "masking")) + (f" ({who})" if who else "")),
            *_line("Enrolment", f"{count} ({kind})" if count is not None else None),
            *_line("Status", _words(at(protocol, "statusModule", "overallStatus"))),
        ],
    )


def _arms(protocol: object) -> str:
    module = at(protocol, "armsInterventionsModule")
    lines: list[str] = []
    for arm in objects(at(module, "armGroups")):
        names = "; ".join(strings(arm.get("interventionNames")))
        head = f"- {string(arm.get('label')) or 'Arm'} ({_words(arm.get('type'))})"
        description = clean(string(arm.get("description")))
        lines.append(f"{head}: {description}" if description else head)
        lines += _line("  Interventions", names)
    for intervention in objects(at(module, "interventions")):
        name = string(intervention.get("name")) or "Intervention"
        description = clean(string(intervention.get("description")))
        kind = _words(intervention.get("type"))
        lines.append(
            f"- Intervention {name} ({kind})" + (f": {description}" if description else "")
        )
    return _section("Arms and interventions", lines)


def _outcomes(protocol: object) -> str:
    module = at(protocol, "outcomesModule")
    lines: list[str] = []
    for label, field in (("Primary", "primaryOutcomes"), ("Secondary", "secondaryOutcomes")):
        for outcome in objects(at(module, field)):
            parts = [
                string(outcome.get("measure")) or "",
                *(f"({d})" for d in [clean(string(outcome.get("description")))] if d),
                *(f"[time frame: {t}]" for t in [clean(string(outcome.get("timeFrame")))] if t),
            ]
            lines.append(f"- {label}: " + " ".join(p for p in parts if p))
    return _section("Outcomes", lines)


def _groups(value: object) -> dict[str, str]:
    return {
        gid: string(g.get("title")) or gid
        for g in objects(value)
        if (gid := string(g.get("id"))) is not None
    }


def _measurement(m: dict[str, object], groups: dict[str, str], dispersion: str) -> str:
    group = groups.get(string(m.get("groupId")) or "", "group")
    value = string(m.get("value")) or "not given"
    spread = string(m.get("spread"))
    low, high = string(m.get("lowerLimit")), string(m.get("upperLimit"))
    if spread:
        value += f" ({dispersion or 'spread'} {spread})"
    elif low or high:
        value += f" ({dispersion + ' ' if dispersion else ''}{low or '?'} to {high or '?'})"
    return f"{group} {value}"


def _participant_flow(results: object) -> list[str]:
    flow = at(results, "participantFlowModule")
    groups = _groups(at(flow, "groups"))
    lines: list[str] = []
    for period in objects(at(flow, "periods")):
        for milestone in objects(period.get("milestones")):
            counts = ", ".join(
                f"{groups.get(string(a.get('groupId')) or '', 'group')} "
                f"{string(a.get('numSubjects')) or '?'}"
                for a in objects(milestone.get("achievements"))
            )
            lines.append(f"- {string(milestone.get('type')) or 'Milestone'}: {counts}")
        for drop in objects(period.get("dropWithdraws")):
            counts = ", ".join(
                f"{groups.get(string(r.get('groupId')) or '', 'group')} "
                f"{string(r.get('numSubjects')) or '?'}"
                for r in objects(drop.get("reasons"))
            )
            lines.append(f"- Withdrawn, {string(drop.get('type')) or 'reason not given'}: {counts}")
    return lines


def _values(measure: dict[str, object], groups: dict[str, str]) -> list[str]:
    """One line per class and category of a measure: each group's value."""
    dispersion = _words(measure.get("dispersionType"))  # "standard deviation"
    lines: list[str] = []
    for row in objects(measure.get("classes")):
        for category in objects(row.get("categories")):
            label = " / ".join(
                t for t in (string(row.get("title")), string(category.get("title"))) if t
            )
            values = "; ".join(
                _measurement(m, groups, dispersion) for m in objects(category.get("measurements"))
            )
            lines.append(f"  {label + ': ' if label else ''}{values}")
    return lines


def _unit(measure: dict[str, object]) -> str:
    """The measure's parameter and unit as ' [mean, years]', or nothing."""
    param = _words(measure.get("paramType"))
    unit = string(measure.get("unitOfMeasure")) or ""
    shown = ", ".join(p for p in (param, unit) if p)
    return f" [{shown}]" if shown else ""


def _baseline(results: object) -> list[str]:
    module = at(results, "baselineCharacteristicsModule")
    groups = _groups(at(module, "groups"))
    lines: list[str] = []
    for measure in objects(at(module, "measures")):
        lines.append(f"- {string(measure.get('title')) or 'Measure'}{_unit(measure)}")
        lines += _values(measure, groups)
    return lines


def _outcome_results(results: object) -> list[str]:
    lines: list[str] = []
    for measure in objects(at(results, "outcomeMeasuresModule", "outcomeMeasures")):
        groups = _groups(measure.get("groups"))
        title = string(measure.get("title")) or "title not given"
        lines.append(f"- {_words(measure.get('type'))} outcome: {title}{_unit(measure)}")
        lines += _line("  Time frame", string(measure.get("timeFrame")))
        lines += _line("  Population", string(measure.get("populationDescription")))
        lines += _values(measure, groups)
        for analysis in objects(measure.get("analyses")):
            method = string(analysis.get("statisticalMethod"))
            p_value = string(analysis.get("pValue"))
            if method or p_value:
                p_text = f", p = {p_value}" if p_value else ""
                lines.append(f"  Analysis: {method or 'method not given'}{p_text}")
    return lines


def _results(study: object) -> str:
    results = at(study, "resultsSection")
    if results is None:
        return "Results: none posted on the registry."
    return "\n\n".join(
        part
        for part in (
            "Results posted on the registry",
            _section("Participant flow", _participant_flow(results)),
            _section("Baseline characteristics", _baseline(results)),
            _section("Outcome results", _outcome_results(results)),
        )
        if part
    )


def registry_text(study: object) -> str:
    """A study's ClinicalTrials.gov record (API v2, one study) as text for full-text
    screening and charting: titles, conditions, summary, design, arms, enrolment,
    eligibility, outcomes and the posted results, one section per block, separated by a
    blank line. It is a registry record, not an article."""
    protocol = at(study, "protocolSection")
    identification = at(protocol, "identificationModule")
    nct_id = string(at(identification, "nctId"))
    if nct_id is None:
        raise SourceError("clinicaltrials: the study has no NCT number")
    description = at(protocol, "descriptionModule")
    conditions = at(protocol, "conditionsModule")
    eligibility = at(protocol, "eligibilityModule")
    head = [
        f"ClinicalTrials.gov registry record {nct_id} (a trial registration, not an article)",
        *_line("Title", string(at(identification, "briefTitle"))),
        *_line("Official title", string(at(identification, "officialTitle"))),
        *_line("Conditions", "; ".join(strings(at(conditions, "conditions")))),
        *_line("Keywords", "; ".join(strings(at(conditions, "keywords")))),
    ]
    ages = " to ".join(
        a for a in (string(at(eligibility, k)) for k in ("minimumAge", "maximumAge")) if a
    )
    blocks = [
        "\n".join(head),
        _section("Brief summary", [s] if (s := string(at(description, "briefSummary"))) else []),
        _section(
            "Detailed description",
            [d] if (d := string(at(description, "detailedDescription"))) else [],
        ),
        _design(protocol),
        _arms(protocol),
        _section(
            "Eligibility",
            [
                *_line("Sex", _words(at(eligibility, "sex"))),
                *_line("Ages", ages),
                *[c for c in [string(at(eligibility, "eligibilityCriteria"))] if c],
            ],
        ),
        _outcomes(protocol),
        _results(study),
    ]
    return "\n\n".join(b.strip() for b in blocks if b.strip())
