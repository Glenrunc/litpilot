"""The review's output files, kept up to date in a folder the user chose.

Exports are snapshots that go stale without saying so. A review with an output folder
gets its files rewritten, under fixed names, at the end of every step that changes it:
the same content as export_records, export_extraction and prisma_report, plus STATUS.md
with the review's figures. A refresh that fails is recorded on the review and never
fails the step that triggered it.
"""

import csv
import io
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol as Port

from litpilot.domain.export import missing_csv, to_csv
from litpilot.domain.extraction import charting_csv
from litpilot.domain.prisma import flow_svg, to_markdown
from litpilot.domain.record import text_file_name
from litpilot.services.citations import (
    RoundFlow,
    citation_records,
    citation_rounds,
    convergence,
    rule_text,
    stopping_verdict,
)
from litpilot.services.extraction import charting_rows
from litpilot.services.full_text import full_text_counts, missing_full_texts
from litpilot.services.report import build_report
from litpilot.services.review import Basis, Review, stale_sources
from litpilot.services.screening import (
    ScreeningStatus,
    Stage,
    TextStore,
    amendments,
    included,
    on_abstract,
    screening_status,
)

# Always written; extraction.csv too once the review has a charting form.
FILE_NAMES = (
    "STATUS.md",
    "search.csv",
    "citations.csv",
    "included_title_abstract.csv",
    "included_full_text.csv",
    "missing_full_texts.csv",
    "prisma.md",
    "prisma_flow.svg",
    "MANIFEST.json",
)
EXTRACTION_FILE = "extraction.csv"
MANIFEST = "MANIFEST.json"
FULL_TEXT_FOLDER = "fulltext"  # litpilot's: files it no longer lists are removed
# The layout of the folder: file names, CSV columns and MANIFEST.json's keys. Raised
# when a reader of the folder must change: a file or column removed or renamed, or a
# meaning changed. Adding a file, a column at the end or a manifest key keeps it.
OUTPUT_FORMAT_VERSION = 1


class FolderWriter(Port):
    """Writes named text files into a folder, each atomically (port)."""

    def write(self, folder: Path, files: Mapping[str, str]) -> None: ...
    def prune(self, folder: Path, subfolder: str, keep: set[str]) -> None: ...


def citation_export(review: Review) -> tuple[list[str], str]:
    """The citation records of every round as CSV, and each record's key."""
    records, rounds = citation_records(review)
    return [m.members[0] for m in records], to_csv(records, rounds)


def output_files(
    review: Review, now: datetime, version: str, step: str, texts: TextStore | None = None
) -> dict[str, str]:
    """Every output file's content; a file with nothing to list yet has its header only.
    The full texts of the studies included on full text go to fulltext/ (from texts),
    and MANIFEST.json describes the whole folder."""
    report = build_report(review, now.date(), version)
    files = {
        "STATUS.md": status_markdown(review, now, version, step),
        "search.csv": to_csv(review.deduplicate().records),
        "citations.csv": citation_export(review)[1],
        "included_title_abstract.csv": to_csv(included(review, Stage.TITLE_ABSTRACT)),
        "included_full_text.csv": included_full_text_csv(review),
        "missing_full_texts.csv": missing_csv(missing_full_texts(review)),
        "prisma.md": to_markdown(report),
        "prisma_flow.svg": flow_svg(report),
    }
    if review.extraction_form:
        files[EXTRACTION_FILE] = charting_csv(review.extraction_form, charting_rows(review))
    written, missing = _full_texts(review, texts)
    files |= {path: text for path, (_, text) in written.items()}
    manifest = {
        "format_version": OUTPUT_FORMAT_VERSION,
        "litpilot_version": version,
        "review_id": review.id,
        "refreshed_at": now.isoformat(),
        "step": step,
        "files": {
            name: {"columns": _columns(text)} if name.endswith(".csv") else {}
            for name, text in files.items()
            if not name.startswith(f"{FULL_TEXT_FOLDER}/")
        },
        "full_texts": {key: path for path, (key, _) in written.items()},
        "full_texts_missing": missing,
    }
    files[MANIFEST] = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    return files


def included_full_text_csv(review: Review) -> str:
    """The studies included on full text, with what each verdict rests on: the full
    text, or the abstract only (full text not obtained)."""
    records = included(review, Stage.FULL_TEXT)
    abstract = on_abstract(review)
    bases = [Basis.ABSTRACT if m.members[0] in abstract else Basis.FULL_TEXT for m in records]
    return to_csv(records, bases=bases)


def _columns(csv_text: str) -> list[str]:
    return next(csv.reader(io.StringIO(csv_text)), list[str]())


def _full_texts(
    review: Review, texts: TextStore | None
) -> tuple[dict[str, tuple[str, str]], list[str]]:
    """{fulltext/<file>: (record key, text)} for the studies included on full text whose
    text is stored, and the keys of those whose text is not."""
    written: dict[str, tuple[str, str]] = {}
    missing: list[str] = []
    for merged in included(review, Stage.FULL_TEXT):
        key = merged.members[0]
        text = texts.load_text(review.id, key) if texts is not None else None
        if text is None:
            missing.append(key)
        else:
            written[f"{FULL_TEXT_FOLDER}/{text_file_name(key)}"] = (key, text)
    return written, missing


@dataclass(frozen=True)
class Refresher:
    """Rewrites a review's output folder with the server's writer, clock and version."""

    writer: FolderWriter
    now: Callable[[], datetime]
    version: str
    texts: TextStore | None = None  # where the full texts are kept

    def refresh(self, review: Review, step: str) -> None:
        """Rewrite the review's output folder, if it has one, and remove the full texts
        it no longer lists. A failure (folder gone, permission, disk full) is recorded
        on the review instead of raised."""
        output = review.output_folder
        if output is None:
            return
        output.step = step
        moment = self.now()
        folder = Path(output.path)
        files = output_files(review, moment, self.version, step, self.texts)
        prefix = f"{FULL_TEXT_FOLDER}/"
        keep = {name.removeprefix(prefix) for name in files if name.startswith(prefix)}
        try:
            self.writer.write(folder, files)
            self.writer.prune(folder, FULL_TEXT_FOLDER, keep)
        except OSError as exc:  # folder gone, permission, disk full
            output.error = str(exc)
            return
        except Exception as exc:  # anything else: still never fails the step
            output.error = f"{type(exc).__name__}: {exc}"
            return
        output.refreshed_at, output.error = moment, None


# ------------------------------------------------------------------------ STATUS.md


def _kappa(status: ScreeningStatus) -> str:
    kappa = status.agreement.kappa
    return f"{kappa:.2f}" if kappa is not None else "not defined"


def _round_row(flow: RoundFlow) -> str:
    search, found = flow.search, flow.found
    result = search.result
    searched = search.finished_at.date().isoformat() if search.finished_at else "not finished"
    state = search.status.value + (f": {search.error}" if search.error else "")
    cells = [
        str(flow.number),
        searched,
        state,
        str(search.seeds.count),
        str(len(result.backward) if result else 0),
        str(len(result.forward) if result else 0),
        str(len(found.records) if found else 0),
        str(flow.title_abstract.included),
        str(flow.full_text.included),
    ]
    return "| " + " | ".join(cells) + " |"


def _convergence_lines(review: Review) -> list[str]:
    """Each round's convergence, then the stopping rule and its verdict."""
    rows = [
        f"| {c.number} | {c.reached} | {c.known} | {c.included} | {c.included_known} "
        f"| {'n/a' if c.saturation is None else f'{c.saturation:.0%}'} | {c.new_included} "
        f"| {c.to_judge} | {c.without_text} |"
        for c in convergence(review)
    ]
    verdict = stopping_verdict(review)
    return [
        "### Convergence",
        "",
        "Studies each round reached, and how many were already known; saturation is the "
        "share of the included studies reached that were already known.",
        "",
        "| Round | Studies reached | Already known | Included on full text "
        "| Of them already known | Saturation | New included | Still to judge "
        "| Full text not found |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        f"Stopping rule: {rule_text(review.stopping_rule)}.",
        f"Verdict: {verdict.text}.",
        "",
    ]


def _cell(text: str) -> str:
    """Text safe inside a Markdown table cell."""
    return text.replace("|", "\\|")


def _protocol_lines(review: Review) -> list[str]:
    """The protocol versions, once the protocol was changed, and what ran an earlier one."""
    if not review.protocol_amendments:
        return []
    rows = [
        f"| {number} | {a.adopted_at.date().isoformat()} | {_cell(a.reason)} |"
        for number, a in enumerate(review.protocol_amendments, start=2)
    ]
    stale = stale_sources(review)
    parts = [
        f"{what} {', '.join(names)}"
        for what, names in (("searches", stale.searches), ("imports", stale.imports))
        if names
    ]
    state = (
        f"Stale, run under an earlier version (search or import them again): {'; '.join(parts)}."
        if parts
        else "Nothing stale: every search and import ran the current version."
    )
    return [
        "## Protocol versions",
        "",
        "| Version | Adopted | Reason |",
        "|---:|---|---|",
        "| 1 | unknown | Original protocol |",
        *rows,
        "",
        state,
        "",
    ]


def _amendment_lines(review: Review) -> list[str]:
    """The criteria amendments of both stages, if any: when, why, and their effect."""
    rows = [
        f"| {stage.value.replace('_', ' ').replace('abstract', 'and abstract')} "
        f"| {a.version.number} "
        f"| {a.version.adopted_at.date().isoformat() if a.version.adopted_at else 'unknown'} "
        f"| {a.version.reason} | {a.rescreen} "
        f"| {min(a.decided['first'], a.decided['second'])} | {a.excluded} |"
        for stage in Stage
        for a in amendments(review, stage)
    ]
    if not rows:
        return []
    return [
        "## Criteria amendments",
        "",
        "| Stage | Version | Adopted | Reason | Judged again (included or not settled before) "
        "| Judged by both passes | Excluded after the amendment |",
        "|---|---:|---|---|---:|---:|---:|",
        *rows,
        "",
    ]


def _missing_lines(review: Review, missing: int) -> list[str]:
    """Where the missing full texts are listed, and the verdicts given on abstracts."""
    if not missing:
        return []
    lines = [
        f"{missing} full texts are missing: missing_full_texts.csv lists them (DOI link, "
        "PMID, why each failed). Obtain the PDFs (library, the authors) and add them with "
        "add_full_text or add_full_text_folder.",
        "",
    ]
    abstract = on_abstract(review)
    if abstract:
        kept = [m for m in included(review, Stage.FULL_TEXT) if m.members[0] in abstract]
        lines += [
            f"{len(abstract)} of them were judged on the abstract only ({len(kept)} "
            "included): these verdicts are not full-text verdicts, and are replaced once "
            "the full text is added.",
            "",
        ]
    return lines


def status_markdown(review: Review, now: datetime, version: str, step: str) -> str:
    """The review's figures for both stages, its full texts and its citation rounds."""
    ta = screening_status(review, Stage.TITLE_ABSTRACT)
    ft = screening_status(review, Stage.FULL_TEXT)
    rows = [
        ("Records", ta.records, ft.records),
        ("Included", ta.included, ft.included),
        ("Excluded", ta.excluded, ft.excluded),
        ("Undecided", ta.undecided, ft.undecided),
        ("Works included", ta.works.included, ft.works.included),
        ("Works excluded", ta.works.excluded, ft.works.excluded),
        ("Works undecided", ta.works.undecided, ft.works.undecided),
        ("Cohen's kappa (first vs second pass)", _kappa(ta), _kappa(ft)),
        ("Unresolved disagreements", ta.unresolved, ft.unresolved),
        (
            "Works with contradictory verdicts",
            len(ta.inconsistent_works),
            len(ft.inconsistent_works),
        ),
    ]
    texts = full_text_counts(review)
    flows = citation_rounds(review)
    lines = [
        "# Review status",
        "",
        f"- Review: {review.id}, {review.protocol.title}",
        f"- Refreshed: {now:%Y-%m-%d %H:%M} UTC, after {step}",
        f"- litpilot {version}",
        "",
        *_protocol_lines(review),
        "## Screening",
        "",
        "| | Title and abstract | Full text |",
        "|---|---:|---:|",
        *(f"| {label} | {a} | {b} |" for label, a, b in rows),
        "",
        *_amendment_lines(review),
        "## Full texts",
        "",
        f"Sought {texts.sought}, retrieved {texts.retrieved}, not retrieved "
        f"{texts.not_retrieved}, not sought yet {texts.pending}.",
        "",
        *_missing_lines(review, texts.not_retrieved),
        "## Citation rounds",
        "",
    ]
    if not flows:
        return "\n".join([*lines, "None yet.", ""])
    header = [
        "| Round | Searched on | Status | Seeds | Cited | Citing | New records "
        "| Included, title and abstract | Included, full text |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    rounds = [*header, *(_round_row(f) for f in flows), ""]
    return "\n".join([*lines, *rounds, *_convergence_lines(review)])
