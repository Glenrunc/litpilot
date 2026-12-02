"""PRISMA-S search report and the identification part of the PRISMA 2020 flow diagram.

PRISMA-S (Rethlefsen et al., J Med Libr Assoc 2021;109(2):174-200) has 16 items. The
tool fills those it knows (sources, strategies, limits, dates, totals, deduplication,
citation searching) and marks the others "[to complete]" rather than guessing.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from xml.sax.saxutils import escape

from sysrev_search.domain.protocol import Limits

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
    kind: str = "database"  # or REGISTER for trial registries (PRISMA-S item 3)
    failed: bool = False  # the search was attempted but returned nothing usable


@dataclass(frozen=True)
class CitationEntry:
    seeds_given: int
    seeds_found: int
    backward: int
    forward: int
    new: int
    searched_on: date | None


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
        return f"{TO_COMPLETE} (none searched with sysrev-search)."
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
        return f"Not performed with sysrev-search. {TO_COMPLETE}"
    c = citations
    return (
        f"Backward and forward citation searching of {c.seeds_given} included studies "
        f"({c.seeds_found} found in OpenAlex), run on {_day(c.searched_on)} through the "
        f"OpenAlex API: {c.backward} cited records and {c.forward} citing records, of which "
        f"{c.new} were new after deduplication against all other records."
    )


def _strategies(report: SearchReport) -> list[str]:
    lines: list[str] = []
    for s in report.sources:
        lines += [f"#### {s.name}", "", "```text", s.strategy, "```", ""]
        if s.strategy_note:
            lines += [f"*{s.strategy_note}*", ""]
        lines += [f"- {note}" for note in s.notes]
        if s.notes:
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
        f"Records were deduplicated automatically with sysrev-search {report.tool_version}: "
        "exact DOI, then exact PMID, then near-identical title (similarity of at least 95/100) "
        "with publication years at most one year apart and matching volume, first page and "
        "first-author surname when both records have them. Records with different DOIs or "
        "PMIDs were never merged, except a preprint or repository deposit (arXiv, Zenodo) "
        "with its published version (no volume or page check for the preprint; the "
        "published version is kept). "
        f"{report.duplicates_removed} duplicates were removed, "
        f"leaving {report.to_screen} records to screen; the merge log is available from the "
        "tool."
    )


def to_markdown(report: SearchReport) -> str:
    """The PRISMA-S report as Markdown, items in checklist order."""
    lines = [
        f"# Search report: {report.title}",
        "",
        f"Generated by sysrev-search {report.tool_version} on {report.generated_on.isoformat()}, "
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
        f"**10. Search filters.** No published search filter was applied by sysrev-search. "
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
    return "\n".join(lines)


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
    left, left_bottom = _column(
        20,
        [
            databases,
            [f"Duplicate records removed (n = {report.duplicates_removed})"],
            [f"Records screened (n = {report.to_screen})"],
        ],
    )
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
    width = 760 if report.citations is not None else 380
    height = max(left_bottom, right_bottom) + 20
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="13">'
        '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="9" refY="5" '
        'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#1d2330"/></marker></defs>'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
        + "".join(headings)
        + left
        + right
        + "</svg>"
    )
