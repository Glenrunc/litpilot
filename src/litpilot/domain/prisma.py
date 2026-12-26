"""PRISMA-S search report and the identification part of the PRISMA 2020 flow diagram.

PRISMA-S (Rethlefsen et al., J Med Libr Assoc 2021;109(2):174-200) has 16 items. The
tool fills those it knows (sources, strategies, limits, dates, totals, deduplication,
citation searching) and marks the others "[to complete]" rather than guessing.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from xml.sax.saxutils import escape

from litpilot.domain.dedup import NOTICE_RULE, VERSION_RULE
from litpilot.domain.protocol import Limits
from litpilot.domain.screening import Agreement

TO_COMPLETE = "[to complete]"
REGISTER = "register"


@dataclass(frozen=True)
class SourceEntry:
    name: str  # "PubMed"
    interface: str  # how it was searched
    strategy: str  # the search exactly as run (or as generated, see strategy_note)
    searched_on: date | None
    records: int  # records retrieved or imported
    hits: int | None = None  # hits reported by the source, when known
    strategy_note: str | None = None
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()  # parts of the strategy the source could not search
    kind: str = "database"  # or REGISTER for trial registries (PRISMA-S item 3)
    failed: bool = False  # the search was attempted but returned nothing usable
    protocol_version: int = 1  # the version of the review's protocol the strategy ran
    stale: bool = False  # run under an earlier version than the current one


@dataclass(frozen=True)
class ProtocolChange:
    """The search protocol changed after the review began (a protocol amendment)."""

    version: int  # 2 for the first change
    adopted_on: date
    reason: str


@dataclass(frozen=True)
class CitationRound:
    """One round of iterative citation searching and what screening made of it."""

    number: int
    seeds_given: int
    seeds_found: int
    backward: int
    forward: int
    new: int  # records not already in the review or an earlier round
    searched_on: date | None
    included_title_abstract: int
    included_full_text: int


@dataclass(frozen=True)
class RoundSaturation:
    """How many of the included studies a citation round reached were already known."""

    number: int
    included_known: int
    included: int
    to_judge: int = 0  # new records still to screen: no saturation until there are none


@dataclass(frozen=True)
class CitationEntry:
    """Citation searching, all rounds together (the flow diagram's box)."""

    seeds_given: int
    seeds_found: int
    backward: int
    forward: int
    new: int
    searched_on: date | None  # of the last round
    rounds: tuple[CitationRound, ...] = ()  # given when there were several rounds
    convergence: tuple[RoundSaturation, ...] = ()  # every round with a result
    stopping: str | None = None  # the stopping rule, then its verdict on the last round


@dataclass(frozen=True)
class PassMethod:
    """How one automated screening pass was run."""

    stage: str  # "title and abstract"
    reviewer: str  # first, second, resolver
    method: str
    model: str | None
    prompt_version: str
    criteria_sha256: str
    finished_on: date | None
    status: str  # done, failed, running
    criteria_version: int = 1
    on_abstract: int = 0  # full-text decisions made on the abstract only


@dataclass(frozen=True)
class CriteriaAmendment:
    """A stage's eligibility criteria amended after screening (a protocol deviation)."""

    stage: str  # "full text"
    version: int  # 2 for the first amendment
    adopted_on: date | None
    reason: str
    rescreen: int  # records included or not settled before, judged again
    excluded: int  # of them, excluded under the amended criteria
    reasons: tuple[tuple[str, int], ...]  # their exclusion reasons by category
    agreement: Agreement  # first versus second pass on the records judged again


@dataclass(frozen=True)
class ScreeningCounts:
    """Study selection, once screening has started (PRISMA 2020 flow diagram)."""

    screened: int  # records with a final title/abstract verdict
    excluded: int  # excluded on title and abstract
    awaiting: int  # records without a final title/abstract verdict yet
    assessed: int  # full-text reports with a final verdict on their full text
    excluded_full_text: tuple[tuple[str, int], ...]  # (reason, count), most frequent first
    included: int  # studies (works) included after full text
    agreement_title_abstract: Agreement
    agreement_full_text: Agreement
    audits: tuple[Agreement, ...]  # human audit rounds of title/abstract verdicts, begun
    passes: tuple[PassMethod, ...] = ()  # automated passes, if any
    sought: int | None = None  # full texts sought by litpilot (None: not through it)
    not_retrieved: int | None = None
    # Stages screened in another tool, whose included list was imported: (stage, how)
    outside: tuple[tuple[str, str], ...] = ()
    # Included studies reported in several records (VERSION_RULE), as their record keys
    versions: tuple[tuple[str, ...], ...] = ()
    amendments: tuple[CriteriaAmendment, ...] = ()  # criteria amended after screening
    # Reports not retrieved but given a final verdict on their abstract only, and how
    # many of them were included: never counted as assessed on full text.
    assessed_on_abstract: int = 0
    included_on_abstract: int = 0

    @property
    def included_reports(self) -> int:
        """Reports (records) of the included studies: every version counts."""
        return self.included + sum(len(work) - 1 for work in self.versions)

    @property
    def excluded_reports(self) -> int:
        """Reports excluded on their full text (those judged on the abstract apart)."""
        return self.assessed - (self.included_reports - self.included_on_abstract)


@dataclass(frozen=True)
class SearchReport:
    title: str
    framework: str
    limits: Limits
    sources: tuple[SourceEntry, ...]
    identified: Mapping[str, int]  # records per source name, before deduplication
    duplicates_removed: int
    to_screen: int
    citations: CitationEntry | None
    generated_on: date
    tool_version: str
    screening: ScreeningCounts | None = None
    notices_linked: int = 0  # correction notices and deposits counted with their article
    protocol_changes: tuple[ProtocolChange, ...] = ()  # the first first


# ------------------------------------------------------------------------- markdown


def _day(value: date | None) -> str:
    return value.isoformat() if value is not None else TO_COMPLETE


def _searched(source: SourceEntry) -> str:
    return "search failed" if source.failed else _day(source.searched_on)


def limits_text(limits: Limits) -> str:
    if limits.year_from is None and limits.year_to is None:
        years = "no publication date limit"
    else:
        start = limits.year_from if limits.year_from is not None else "earliest"
        end = limits.year_to if limits.year_to is not None else "latest"
        years = f"publication years {start} to {end}"
    languages = (
        "languages: " + ", ".join(limits.languages) if limits.languages else "no language limit"
    )
    return f"{years}; {languages}"


def _sources_table(report: SearchReport) -> list[str]:
    lines = [
        "| Database | Platform / interface | Date searched | Hits reported | Records |",
        "|---|---|---|---:|---:|",
    ]
    lines += [
        f"| {s.name} | {s.interface} | {_searched(s)} | "
        f"{'—' if s.hits is None else s.hits} | {s.records} |"
        for s in report.sources
        if s.kind != REGISTER
    ]
    return lines


def _registries_text(report: SearchReport) -> str:
    registers = [s for s in report.sources if s.kind == REGISTER]
    if not registers:
        return f"{TO_COMPLETE} (none searched with litpilot)."
    searched = "; ".join(
        f"{s.name} ({s.interface}), "
        f"{'search failed' if s.failed else 'searched on ' + _day(s.searched_on)}: "
        f"{s.records} records"
        for s in registers
    )
    return (
        f"{searched}. Strategies are listed under item 8. {TO_COMPLETE} for any other "
        "register (e.g. WHO ICTRP)."
    )


def _citation_text(citations: CitationEntry | None) -> str:
    if citations is None:
        return f"Not performed with litpilot. {TO_COMPLETE}"
    c = citations
    return (
        f"Backward and forward citation searching of {c.seeds_given} included studies "
        f"({c.seeds_found} found in OpenAlex), run on {_day(c.searched_on)} through the "
        f"OpenAlex API: {c.backward} cited records and {c.forward} citing records, of which "
        f"{c.new} were new after deduplication against all other records."
        + _rounds_text(c.rounds)
        + _convergence_text(c)
    )


def _saturation_text(r: RoundSaturation) -> str:
    if r.to_judge:
        return "not fully screened yet"
    if not r.included:
        return "none reached"
    return f"{r.included_known} of {r.included} ({r.included_known / r.included:.0%})"


def _convergence_text(c: CitationEntry) -> str:
    if c.stopping is None:  # set together with convergence, from the same rounds
        return ""
    parts = "; ".join(f"round {r.number}, {_saturation_text(r)}" for r in c.convergence)
    return (
        " Convergence (included studies a round reached that were already in the review): "
        f"{parts}. Stopping rule: {c.stopping}."
    )


def _rounds_text(rounds: tuple[CitationRound, ...]) -> str:
    if len(rounds) < 2:
        return ""
    parts = "; ".join(
        f"round {r.number} ({_day(r.searched_on)}), {r.seeds_given} seed studies "
        f"({r.seeds_found} found): {r.backward} cited and {r.forward} citing records, "
        f"{r.new} new, {r.included_title_abstract} included on title and abstract and "
        f"{r.included_full_text} on full text"
        for r in rounds
    )
    return f" Iterative, in {len(rounds)} rounds: {parts}."


def _protocol_changes_text(changes: tuple[ProtocolChange, ...]) -> str:
    parts = "; ".join(
        f"version {c.version}, adopted on {c.adopted_on.isoformat()}: {c.reason.rstrip('.')}"
        for c in changes
    )
    return (
        f"The search protocol was changed after searching began: {parts}. Each strategy "
        "names the protocol version it ran; the records of a stale strategy (an earlier "
        "version) stay in the review until it is run again."
    )


def _strategy_heading(s: SourceEntry, versioned: bool) -> str:
    if not versioned:
        return f"#### {s.name}"
    return f"#### {s.name}, protocol version {s.protocol_version}" + (" (stale)" if s.stale else "")


def _strategies(report: SearchReport) -> list[str]:
    versioned = bool(report.protocol_changes)
    lines = [_protocol_changes_text(report.protocol_changes), ""] if versioned else []
    for s in report.sources:
        lines += [_strategy_heading(s, versioned), "", "```text", s.strategy, "```", ""]
        if s.strategy_note:
            lines += [f"*{s.strategy_note}*", ""]
        lines += [f"- **Warning:** {warning}" for warning in s.warnings]
        lines += [f"- {note}" for note in s.notes]
        if s.notes or s.warnings:
            lines.append("")
    return lines


def _totals(report: SearchReport) -> list[str]:
    lines = ["| Source | Records |", "|---|---:|"]
    lines += [f"| {name} | {n} |" for name, n in report.identified.items()]
    lines.append(f"| **Total from databases** | **{sum(report.identified.values())}** |")
    if report.citations is not None:
        c = report.citations
        lines.append(f"| Citation searching | {c.backward + c.forward} |")
    return lines


def _dedup_text(report: SearchReport) -> str:
    return (
        f"Records were deduplicated automatically with litpilot {report.tool_version}: "
        "exact DOI, then exact PMID, then near-identical title (similarity of at least 95/100) "
        "with publication years at most one year apart and matching volume, first page and "
        "first-author surname when both records have them. Records with different DOIs or "
        "PMIDs were never merged, except a preprint or repository deposit (arXiv, Zenodo) "
        "with its published version (no volume or page check for the preprint; the "
        "published version is kept). "
        f"{report.duplicates_removed} duplicates were removed, "
        f"{_notices_text(report)}"
        f"leaving {report.to_screen} records to screen; the merge log is available from the "
        "tool."
    )


def _notices_text(report: SearchReport) -> str:
    if not report.notices_linked:
        return ""
    return (
        f"{report.notices_linked} correction notices or data deposits were counted with "
        f"their article rather than as records to screen ({NOTICE_RULE}), "
    )


def to_markdown(report: SearchReport) -> str:
    """The PRISMA-S report as Markdown, items in checklist order."""
    lines = [
        f"# Search report: {report.title}",
        "",
        f"Generated by litpilot {report.tool_version} on {report.generated_on.isoformat()}, "
        f"following the PRISMA-S checklist. Question framework: {report.framework}. "
        f"Items marked {TO_COMPLETE} need information the tool cannot know.",
        "",
        "## Information sources and methods",
        "",
        "**1. Database name.**",
        "",
        *_sources_table(report),
        "",
        "**2. Multi-database searching.** Each database above was searched separately. "
        f"{TO_COMPLETE} if a platform searched several databases at once (e.g. Ovid).",
        "",
        f"**3. Study registries.** {_registries_text(report)}",
        "",
        f"**4. Online resources and browsing.** {TO_COMPLETE}",
        "",
        f"**5. Citation searching.** {_citation_text(report.citations)}",
        "",
        f"**6. Contacts.** {TO_COMPLETE}",
        "",
        f"**7. Other methods.** {TO_COMPLETE}",
        "",
        "## Search strategies",
        "",
        "**8. Full search strategies.**",
        "",
        *_strategies(report),
        f"**9. Limits and restrictions.** {limits_text(report.limits).capitalize()}. "
        "Source-specific adaptations are listed under each strategy above. "
        f"{TO_COMPLETE}: justify any limit.",
        "",
        f"**10. Search filters.** No published search filter was applied by litpilot. "
        f"{TO_COMPLETE} if one was added.",
        "",
        f"**11. Prior work.** {TO_COMPLETE}",
        "",
        f"**12. Updates.** {TO_COMPLETE}",
        "",
        "**13. Dates of searches.** "
        + (
            "; ".join(f"{s.name}: {_day(s.searched_on)}" for s in report.sources if not s.failed)
            or TO_COMPLETE
        )
        + ".",
        "",
        "## Peer review",
        "",
        f"**14. Peer review.** {TO_COMPLETE} (e.g. PRESS peer review of the strategies).",
        "",
        "## Managing records",
        "",
        "**15. Total records.**",
        "",
        *_totals(report),
        "",
        f"**16. Deduplication.** {_dedup_text(report)}",
        "",
    ]
    if report.screening is not None:
        lines += [
            "## Study selection",
            "",
            f"**Screening.** {_selection_text(report.screening)}",
            "",
        ]
    return "\n".join(lines)


def _agreement_text(agreement: Agreement) -> str:
    share = f" ({agreement.percent:.0f}%)" if agreement.percent is not None else ""
    kappa = f"{agreement.kappa:.2f}" if agreement.kappa is not None else "not defined"
    return f"{agreement.agreed}/{agreement.compared}{share}, Cohen's kappa {kappa}"


_STAGES = ("title and abstract", "full text")
_OUTSIDE_AGREEMENT = "not known (screened outside litpilot)"


def _how_screened(s: ScreeningCounts) -> str:
    if not s.outside:
        return (
            "Records were screened in two independent passes, on title and abstract then on "
            "full text, and a third pass settled their disagreements. "
        )
    outside = dict(s.outside)
    text = "".join(
        f"{stage.capitalize()} screening was done outside litpilot ({outside[stage]}): "
        "only the included records were imported, so its exclusion reasons and agreement "
        "are not known. "
        for stage in _STAGES
        if stage in outside
    )
    here = [stage for stage in _STAGES if stage not in outside]
    if here:
        text += (
            f"{here[0].capitalize()} was screened in two independent passes, and a third "
            "pass settled their disagreements. "
        )
    return text


def _stage_agreement(s: ScreeningCounts, stage: str, agreement: Agreement) -> str:
    return _OUTSIDE_AGREEMENT if stage in dict(s.outside) else _agreement_text(agreement)


def _audit_text(a: Agreement) -> str:
    return (
        f"{a.agreed}/{a.compared} decisions agreed with the final verdicts"
        + (f" ({a.percent:.0f}%)" if a.percent is not None else "")
        + (f", Cohen's kappa {a.kappa:.2f}" if a.kappa is not None else "")
    )


def _selection_text(s: ScreeningCounts) -> str:
    reasons = "; ".join(f"{reason}: {n}" for reason, n in s.excluded_full_text)
    rounds = [_audit_text(a) for a in s.audits]
    if len(rounds) == 1:
        audit = f" Human audit of a random sample: {rounds[0]}."
    elif rounds:
        listed = "; ".join(f"round {n}, {text}" for n, text in enumerate(rounds, start=1))
        audit = f" Human audit of random samples in {len(rounds)} rounds: {listed}."
    else:
        audit = ""
    agreement_ta = _stage_agreement(s, _STAGES[0], s.agreement_title_abstract)
    return (
        f"{_how_screened(s)}Title and abstract: "
        f"{s.screened} records screened, {s.excluded} excluded, {s.awaiting} awaiting "
        f"screening; agreement between the passes {agreement_ta}. "
        "Full text: "
        + (
            f"{s.sought} reports sought, {s.not_retrieved} not retrieved, "
            if s.sought is not None
            else ""
        )
        + _on_abstract_text(s)
        + f"{s.assessed} reports assessed, {s.excluded_reports} excluded"
        + (f" ({reasons})" if reasons else "")
        + f"; agreement {_stage_agreement(s, _STAGES[1], s.agreement_full_text)}. "
        f"Studies included: {s.included}{_versions_text(s)}{_included_on_abstract(s)}.{audit}"
        f"{''.join(_amendment_text(a) for a in s.amendments)} "
        f"{_who_screened(s.passes, retrieval_known=s.sought is not None)}"
    )


def _on_abstract_text(s: ScreeningCounts) -> str:
    if not s.assessed_on_abstract:
        return ""
    excluded = s.assessed_on_abstract - s.included_on_abstract
    return (
        f"{s.assessed_on_abstract} reports assessed on the abstract only, full text not "
        f"obtained ({s.included_on_abstract} included, {excluded} excluded), "
    )


def _included_on_abstract(s: ScreeningCounts) -> str:
    if not s.included_on_abstract:
        return ""
    return f", {s.included_on_abstract} of them on the abstract only (full text not obtained)"


def _amendment_text(a: CriteriaAmendment) -> str:
    adopted = f" on {a.adopted_on.isoformat()}" if a.adopted_on else ""
    reasons = "; ".join(f"{reason}: {n}" for reason, n in a.reasons)
    return (
        f" Protocol amendment: the {a.stage} eligibility criteria were amended{adopted} "
        f"(version {a.version}; reason: {a.reason}), and the {a.rescreen} records included "
        f"or not settled before were judged again; agreement between the passes "
        f"{_agreement_text(a.agreement)}. Excluded after the criteria amendment (version "
        f"{a.version}): {a.excluded}" + (f" ({reasons})" if reasons else "") + "."
    )


def _versions_text(s: ScreeningCounts) -> str:
    if not s.versions:
        return ""
    works = "; ".join(" = ".join(work) for work in s.versions)
    return (
        f", reported in {s.included_reports} records: versions of one work count once "
        f"({VERSION_RULE}): {works}"
    )


def _pass_text(p: PassMethod) -> str:
    when = (
        f"finished {p.finished_on.isoformat()}"
        if p.status == "done" and p.finished_on is not None
        else f"not finished ({p.status})"
    )
    version = f", criteria version {p.criteria_version}" if p.criteria_version > 1 else ""
    abstract = (
        f", {p.on_abstract} decisions made on the abstract only (full text not obtained then)"
        if p.on_abstract
        else ""
    )
    return (
        f"{p.stage}, {p.reviewer} pass: {p.method}, model {p.model or 'not reported'}, "
        f"prompt {p.prompt_version}{version}{abstract}, {when}"
    )


def _who_screened(passes: tuple[PassMethod, ...], retrieval_known: bool) -> str:
    retrieval = "" if retrieval_known else ", and reports sought but not retrieved"
    if not passes:
        return (
            f"{TO_COMPLETE}: who screened (people, or model and prompt for each pass){retrieval}."
        )
    hashes = ", ".join(dict.fromkeys(p.criteria_sha256[:12] for p in passes))
    return (
        f"Automated passes: {'; '.join(_pass_text(p) for p in passes)}. Eligibility "
        f"criteria SHA-256 {hashes}. {TO_COMPLETE}: who ran any pass not listed here"
        f"{retrieval}."
    )


# --------------------------------------------------------------------- flow diagram

_BOX_WIDTH = 340
_LINE_HEIGHT = 20
_PADDING = 12
_GAP = 40


_INDENT = 16


def _box(x: int, y: int, lines: list[str]) -> tuple[str, int]:
    """A box of text lines; lines starting with spaces are drawn indented."""
    height = _PADDING * 2 + _LINE_HEIGHT * len(lines)
    texts = "".join(
        f'<text x="{x + _PADDING + (_INDENT if line.startswith(" ") else 0)}" '
        f'y="{y + _PADDING + _LINE_HEIGHT * (i + 1) - 5}">{escape(line.strip())}</text>'
        for i, line in enumerate(lines)
    )
    rect = (
        f'<rect x="{x}" y="{y}" width="{_BOX_WIDTH}" height="{height}" rx="6" '
        'fill="#ffffff" stroke="#1d2330"/>'
    )
    return rect + texts, height


def _column(x: int, boxes: list[list[str]]) -> tuple[str, int]:
    parts: list[str] = []
    y = 50
    centre = x + _BOX_WIDTH // 2
    for i, lines in enumerate(boxes):
        svg, height = _box(x, y, lines)
        parts.append(svg)
        y += height
        if i < len(boxes) - 1:
            parts.append(
                f'<line x1="{centre}" y1="{y}" x2="{centre}" y2="{y + _GAP}" '
                'stroke="#1d2330" marker-end="url(#arrow)"/>'
            )
            y += _GAP
    return "".join(parts), y


def _origin(report: SearchReport) -> str:
    has_register = any(s.kind == REGISTER for s in report.sources)
    return "databases and registers" if has_register else "databases"


def flow_svg(report: SearchReport) -> str:
    """Identification stage of the PRISMA 2020 flow diagram, as standalone SVG."""
    databases = [
        f"Records identified from {_origin(report)} (n = {sum(report.identified.values())})",
        *(f"    {name} (n = {n})" for name, n in report.identified.items()),
    ]
    identification = [
        databases,
        [
            f"Duplicate records removed (n = {report.duplicates_removed})",
            *(
                [f"Notices linked to their article (n = {report.notices_linked})"]
                if report.notices_linked
                else []
            ),
        ],
    ]
    if report.screening is None:  # screening counts take over once screening has started
        identification.append([f"Records screened (n = {report.to_screen})"])
    left, left_bottom = _column(20, identification)
    right, right_bottom = "", 0
    headings = [
        '<text x="20" y="30" font-weight="bold">Identification of studies via databases</text>'
    ]
    if report.citations is not None:
        c = report.citations
        right, right_bottom = _column(
            400,
            [
                [f"Records identified from citation searching (n = {c.backward + c.forward})"],
                [f"Already in the review or duplicates (n = {c.backward + c.forward - c.new})"],
                [f"New records screened (n = {c.new})"],
            ],
        )
        headings.append(
            '<text x="400" y="30" font-weight="bold">Identification via other methods</text>'
        )
    width = 760 if report.citations is not None or report.screening is not None else 380
    bottom = max(left_bottom, right_bottom)
    selection = ""
    if report.screening is not None:
        from_right = right_bottom if report.citations is not None else None
        selection, bottom = _selection(report.screening, left_bottom, bottom, from_right)
    height = bottom + 20
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="13">'
        '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="9" refY="5" '
        'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#1d2330"/></marker></defs>'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
        + "".join(headings)
        + left
        + right
        + selection
        + "</svg>"
    )


_MAX_REASONS = 6
_SIDE_X = 400


def _reason_lines(s: ScreeningCounts) -> list[str]:
    shown = [f"    {reason} (n = {n})" for reason, n in s.excluded_full_text[:_MAX_REASONS]]
    others = sum(n for _, n in s.excluded_full_text[_MAX_REASONS:])
    return shown + ([f"    Other reasons (n = {others})"] if others else [])


def _arrow(x1: int, y1: int, x2: int, y2: int) -> str:
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#1d2330" marker-end="url(#arrow)"/>'
    )


def _selection(
    s: ScreeningCounts, from_y: int, top: int, from_right: int | None
) -> tuple[str, int]:
    """Screening and inclusion rows: main boxes on the left, exclusions beside them. New
    records from citation searching (right column, ending at from_right) are screened
    too: an elbow arrow joins them to the first row."""
    awaiting = [f"    awaiting screening (n = {s.awaiting})"] if s.awaiting else []
    rows: list[tuple[str | None, list[str], list[str] | None]] = [
        (
            "Screening",
            [f"Records screened (n = {s.screened})", *awaiting],
            [f"Records excluded (n = {s.excluded})"],
        ),
        *(
            [
                (
                    None,
                    [f"Reports sought for retrieval (n = {s.sought})"],
                    [
                        f"Reports not retrieved (n = {s.not_retrieved})",
                        *(
                            [f"    assessed on abstract only (n = {s.assessed_on_abstract})"]
                            if s.assessed_on_abstract
                            else []
                        ),
                    ],
                )
            ]
            if s.sought is not None
            else []
        ),
        (
            None,
            [f"Reports assessed for eligibility (n = {s.assessed})"],
            [
                f"Reports excluded (n = {s.excluded_reports})",
                *_reason_lines(s),
                *(
                    f"  after the criteria amendment, v{a.version} (n = {a.excluded})"
                    for a in s.amendments
                    if a.stage == _STAGES[1]
                ),
            ],
        ),
        (
            "Included",
            [
                f"Studies included in review (n = {s.included})",
                *(
                    [f"Reports of included studies (n = {s.included_reports})"]
                    if s.versions
                    else []
                ),
                *(
                    [f"    on abstract only (n = {s.included_on_abstract})"]
                    if s.included_on_abstract
                    else []
                ),
            ],
            None,
        ),
    ]
    centre = 20 + _BOX_WIDTH // 2
    parts: list[str] = []
    y = top + 20
    previous_bottom = from_y
    for row, (heading, main, side) in enumerate(rows):
        if heading is not None:
            parts.append(f'<text x="20" y="{y + 10}" font-weight="bold">{escape(heading)}</text>')
            y += 30
        parts.append(_arrow(centre, previous_bottom, centre, y))
        if from_right is not None and row == 0:
            right_centre = _SIDE_X + _BOX_WIDTH // 2
            join = 20 + _BOX_WIDTH * 3 // 4
            parts.append(
                f'<path d="M{right_centre} {from_right} V{y - 12} H{join} V{y}" fill="none" '
                'stroke="#1d2330" marker-end="url(#arrow)"/>'
            )
        main_svg, main_height = _box(20, y, main)
        parts.append(main_svg)
        row_height = main_height
        if side is not None:
            side_svg, side_height = _box(_SIDE_X, y, side)
            parts.append(side_svg)
            mid = y + main_height // 2
            parts.append(_arrow(20 + _BOX_WIDTH, mid, _SIDE_X, mid))
            row_height = max(main_height, side_height)
        previous_bottom = y + main_height
        y += row_height + _GAP
    return "".join(parts), y - _GAP
