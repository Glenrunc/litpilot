"""Reviews saved as JSON files, so they survive a restart of the MCP server.

Each review gets its own folder: `review.json` holds everything (protocol, searches with
their records, imports, citation search) and `protocol.json` the protocol alone, the
reproducible artefact, also used to list reviews without reading the large file. Files
are written to a temporary name and then renamed, so a crash never leaves half a file.

A review file is only written over when it is still the one this process last read or
wrote: another process (a second server using the same folder) may have saved it since,
and its changes would be lost. Such a save is refused, and the file left as it is.
"""

import hashlib
import json
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from litpilot.adapters.openalex import AUTHORS
from litpilot.domain.chasing import ChaseResult, Seeds
from litpilot.domain.extraction import FieldCheck, FieldValue, FormField
from litpilot.domain.protocol import Protocol, ProtocolError
from litpilot.domain.record import Record, normalise_doi, text_file_name
from litpilot.domain.screening import Verdict
from litpilot.domain.sources import SourceResult
from litpilot.services.review import (
    Basis,
    CitationSearch,
    CriteriaVersion,
    EarlierRun,
    FullTextInfo,
    ImportedFile,
    JobError,
    OutputFolder,
    OutsideScreening,
    ProtocolAmendment,
    Review,
    ReviewChangedError,
    ReviewSummary,
    ScreeningDecision,
    ScreeningRun,
    SearchStatus,
    SourceSearch,
    StoppingRule,
    TextKind,
)

REVIEW_FILE = "review.json"
PROTOCOL_FILE = "protocol.json"
INTERRUPTED = "interrupted: the server stopped before this search finished; search again"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
FULL_TEXT_FOLDER = "fulltext"


# The review.json format this code writes. Raise it when a change could make an older
# litpilot misread a file it writes; files from before versions existed are version 1.
# 2: criteria versions; 3: protocol versions (an older litpilot would take stale results
# for current ones and drop the earlier protocols when saving); 4: full-text decisions
# made on the abstract and registry texts (an older litpilot would count decisions on
# abstracts as full-text ones, and cannot read a full text's kind); 5: how a full text's
# missing id was found (an older litpilot cannot read a full text's found_by).
FORMAT_VERSION = 5


class ReviewFileError(ValueError):
    """Raised for an unsafe review id, a review file that cannot be read, or one that
    another process changed since this one read or wrote it."""


class ReviewFileChangedError(ReviewFileError, ReviewChangedError):
    """Raised when saving over a review file another process changed since this one read
    or wrote it."""


# What tells one version of a review file from another without reading it: a file is
# replaced, never rewritten in place, so each version is a new file (inode).
Fingerprint = tuple[int, int, int]  # inode, modification time (ns), size


def _fingerprint(stat: os.stat_result) -> Fingerprint:
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def _on_disk(path: Path) -> Fingerprint | None:
    try:
        return _fingerprint(path.stat())
    except FileNotFoundError:
        return None


def _time(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _parse_time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


def _merged(data: Mapping[str, Any], **changes: object) -> dict[str, Any]:
    """A saved object's fields with some of them converted back (times, tuples)."""
    merged: dict[str, Any] = {**data, **changes}
    return merged


def _record(data: dict[str, Any]) -> Record:
    # The DOI is normalised again: reviews saved before normalise_doi kept only the
    # first DOI can hold a DOI repeated by the source.
    return Record(
        **_merged(
            data,
            authors=tuple(data["authors"]),
            keywords=tuple(data["keywords"]),
            doi=normalise_doi(data["doi"]),
        )
    )


def _records(items: list[dict[str, Any]]) -> tuple[Record, ...]:
    return tuple(_record(r) for r in items)


def _result_to_dict(result: SourceResult | None) -> dict[str, Any] | None:
    return asdict(result) if result is not None else None


def _result(data: dict[str, Any] | None) -> SourceResult | None:
    if data is None:
        return None
    return SourceResult(
        data["source"],
        data["query"],
        data["total"],
        _records(data["records"]),
        tuple(data["notes"]),
        tuple(data.get("warnings", ())),  # absent before warnings existed
    )


def _chase_result(data: dict[str, Any] | None) -> ChaseResult | None:
    if data is None:
        return None
    return ChaseResult(
        seeds=_records(data["seeds"]),
        unresolved=tuple(data["unresolved"]),
        backward=_records(data["backward"]),
        forward=_records(data["forward"]),
        notes=tuple(data["notes"]),
    )


def _status(value: str) -> tuple[SearchStatus, str | None]:
    """Searches still pending or running when saved were cut off by a stopped server."""
    status = SearchStatus(value)
    if status in {SearchStatus.PENDING, SearchStatus.RUNNING}:
        return SearchStatus.FAILED, INTERRUPTED
    return status, None


def _run_to_dict(run: ScreeningRun) -> dict[str, Any]:
    return {
        **asdict(run),
        "started_at": _time(run.started_at),
        "finished_at": _time(run.finished_at),
        "status": run.status.value,
    }


def _value(data: dict[str, Any]) -> FieldValue:
    return FieldValue(tuple(data["values"]), data["quote"])


def _check(data: dict[str, Any]) -> FieldCheck:
    correction = data["correction"]
    return FieldCheck(data["correct"], _value(correction) if correction else None, data["note"])


def _chase_to_dict(chase: CitationSearch) -> dict[str, Any]:
    return {
        "seeds": asdict(chase.seeds),
        "status": chase.status.value,
        "result": asdict(chase.result) if chase.result is not None else None,
        "error": chase.error,
        "finished_at": _time(chase.finished_at),
    }


def _output_to_dict(output: OutputFolder | None) -> dict[str, Any] | None:
    if output is None:
        return None
    return {**asdict(output), "refreshed_at": _time(output.refreshed_at)}


def _output(data: dict[str, Any] | None) -> OutputFolder | None:
    if data is None:
        return None
    return OutputFolder(**_merged(data, refreshed_at=_parse_time(data["refreshed_at"])))


def _to_dict(review: Review) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "id": review.id,
        "protocol": review.protocol.to_dict(),
        "searches": {
            name: {
                "status": s.status.value,
                "result": _result_to_dict(s.result),
                "error": s.error,
                "finished_at": _time(s.finished_at),
                "protocol_version": s.protocol_version,
                "limits_only": s.limits_only,
            }
            for name, s in review.searches.items()
        },
        "protocol_amendments": [
            {
                "adopted_at": _time(a.adopted_at),
                "reason": a.reason,
                "replaced": a.replaced.to_dict(),
            }
            for a in review.protocol_amendments
        ],
        "imports": [{**asdict(f), "imported_at": _time(f.imported_at)} for f in review.imports],
        "imported_records": [asdict(r) for r in review.imported_records],
        "chases": [_chase_to_dict(chase) for chase in review.chases],
        "stopping_rule": asdict(review.stopping_rule),
        "screening": {
            stage: {
                reviewer: {key: _decision_to_dict(d) for key, d in decisions.items()}
                for reviewer, decisions in reviewers.items()
            }
            for stage, reviewers in review.screening.items()
        },
        "screening_history": {
            stage: {
                reviewer: {
                    key: [_decision_to_dict(d) for d in earlier] for key, earlier in by_key.items()
                }
                for reviewer, by_key in reviewers.items()
            }
            for stage, reviewers in review.screening_history.items()
        },
        "criteria_versions": {
            stage: [{**asdict(v), "adopted_at": _time(v.adopted_at)} for v in versions]
            for stage, versions in review.criteria_versions.items()
        },
        "earlier_runs": [
            {"stage": e.stage, "reviewer": e.reviewer, "run": _run_to_dict(e.run)}
            for e in review.earlier_runs
        ],
        "audit": review.audit,
        "screening_criteria": review.screening_criteria,
        "screening_runs": {
            stage: {reviewer: _run_to_dict(run) for reviewer, run in runs.items()}
            for stage, runs in review.screening_runs.items()
        },
        "full_texts": {
            key: {**asdict(info), "retrieved_at": _time(info.retrieved_at)}
            for key, info in review.full_texts.items()
        },
        "outside_screening": {
            stage: {**asdict(o), "imported_at": _time(o.imported_at)}
            for stage, o in review.outside_screening.items()
        },
        "extraction_form": [asdict(f) for f in review.extraction_form],
        "extractions": {
            key: {name: asdict(value) for name, value in fields.items()}
            for key, fields in review.extractions.items()
        },
        "verifications": {
            key: {name: asdict(check) for name, check in fields.items()}
            for key, fields in review.verifications.items()
        },
        "extraction_runs": {
            role: _run_to_dict(run) for role, run in review.extraction_runs.items()
        },
        "output_folder": _output_to_dict(review.output_folder),
        "job_errors": {
            step: {"at": e.at.isoformat(), "error": e.error}
            for step, e in review.job_errors.items()
        },
    }


def _run(data: dict[str, Any]) -> ScreeningRun:
    status, interrupted = _status(data["status"])
    return ScreeningRun(
        method=data["method"],
        prompt_version=data["prompt_version"],
        criteria_sha256=data["criteria_sha256"],
        started_at=datetime.fromisoformat(data["started_at"]),
        model=data["model"],
        finished_at=_parse_time(data["finished_at"]),
        status=status,
        error=interrupted or data["error"],
        batches=data["batches"],
        decided=data["decided"],
        omitted=data.get("omitted", 0),  # absent before omissions were counted
        requoted=data.get("requoted", 0),  # absent before quotes were asked again
        on_abstract=data.get("on_abstract", 0),  # absent before abstract-only decisions
        criteria_version=data.get("criteria_version", 1),  # absent in format 1
        # Saved before the field was renamed (cost_usd): same value under the old name.
        api_equivalent_usd=data.get("api_equivalent_usd", data.get("cost_usd", 0.0)),
    )


def _decision_to_dict(d: ScreeningDecision) -> dict[str, Any]:
    return {
        "verdict": d.verdict.value,
        "reason": d.reason,
        "decided_at": _time(d.decided_at),
        "criteria_version": d.criteria_version,
        "basis": d.basis.value,
    }


def _decision(d: dict[str, Any]) -> ScreeningDecision:
    return ScreeningDecision(
        Verdict(d["verdict"]),
        d["reason"],
        datetime.fromisoformat(d["decided_at"]),
        d.get("criteria_version", 1),  # absent in format 1
        Basis(d.get("basis", Basis.FULL_TEXT)),  # absent before abstract-only decisions
    )


def _history(data: dict[str, Any]) -> dict[str, dict[str, dict[str, list[ScreeningDecision]]]]:
    return {
        stage: {
            reviewer: {key: [_decision(d) for d in earlier] for key, earlier in by_key.items()}
            for reviewer, by_key in reviewers.items()
        }
        for stage, reviewers in data.items()
    }


def _criteria_versions(
    data: dict[str, Any], runs: dict[str, dict[str, ScreeningRun]]
) -> dict[str, list[CriteriaVersion]]:
    """The saved versions; in format 1, each stage's criteria become its version 1,
    adopted when the stage's first pass started."""
    if "criteria_versions" in data:
        return {
            stage: [
                CriteriaVersion(
                    v["number"],
                    v["text"],
                    v["sha256"],
                    _parse_time(v["adopted_at"]),
                    v["reason"],
                    tuple(v["rescreen"]),
                )
                for v in versions
            ]
            for stage, versions in data["criteria_versions"].items()
        }
    return {
        stage: [
            CriteriaVersion(
                1,
                text,
                hashlib.sha256(text.encode()).hexdigest(),
                min((r.started_at for r in runs.get(stage, {}).values()), default=None),
            )
        ]
        for stage, text in data.get("screening_criteria", {}).items()
    }


def _screening(data: dict[str, Any]) -> dict[str, dict[str, dict[str, ScreeningDecision]]]:
    return {
        stage: {
            reviewer: {key: _decision(d) for key, d in decisions.items()}
            for reviewer, decisions in reviewers.items()
        }
        for stage, reviewers in data.items()
    }


def _search(name: str, data: dict[str, Any]) -> SourceSearch:
    status, interrupted = _status(data["status"])
    return SourceSearch(
        status=status,
        result=_result(data["result"]),
        error=interrupted or data["error"],
        finished_at=_parse_time(data["finished_at"]),
        protocol_version=data.get("protocol_version", 1),  # absent before format 3
        # absent before format 3, when only the author search used the limits alone
        limits_only=data.get("limits_only", name == AUTHORS),
    )


def _chases(data: dict[str, Any]) -> list[CitationSearch]:
    """Citation rounds; a file saved before rounds existed holds one search, round 1."""
    if "chases" in data:
        return [_chase(chase) for chase in data["chases"]]
    return [_chase(data["chase"])] if data.get("chase") is not None else []


def _chase(data: dict[str, Any]) -> CitationSearch:
    status, interrupted = _status(data["status"])
    seeds = data["seeds"]
    return CitationSearch(
        seeds=Seeds(tuple(seeds["dois"]), tuple(seeds["pmids"]), tuple(seeds["unrecognised"])),
        status=status,
        result=_chase_result(data["result"]),
        error=interrupted or data["error"],
        finished_at=_parse_time(data["finished_at"]),
    )


def _rounds(saved: list[Any]) -> list[list[str]]:
    """Audit rounds of a stage; a file saved before rounds existed holds one flat sample."""
    if saved and isinstance(saved[0], str):
        return [saved]
    return saved


def _from_dict(data: dict[str, Any]) -> Review:
    runs = {
        stage: {reviewer: _run(run) for reviewer, run in by_reviewer.items()}
        for stage, by_reviewer in data.get("screening_runs", {}).items()
    }
    return Review(
        id=data["id"],
        protocol=Protocol.from_dict(data["protocol"]),
        searches={name: _search(name, s) for name, s in data["searches"].items()},
        imports=[
            ImportedFile(
                f["filename"],
                f["source"],
                f["format"],
                f["count"],
                datetime.fromisoformat(f["imported_at"]),
                f.get("protocol_version", 1),  # absent before format 3
            )
            for f in data["imports"]
        ],
        protocol_amendments=[  # absent before format 3
            ProtocolAmendment(
                datetime.fromisoformat(a["adopted_at"]),
                a["reason"],
                Protocol.from_dict(a["replaced"]),
            )
            for a in data.get("protocol_amendments", [])
        ],
        imported_records=list(_records(data["imported_records"])),
        chases=_chases(data),
        stopping_rule=StoppingRule(**data.get("stopping_rule", {})),  # absent before rules
        screening=_screening(data.get("screening", {})),  # absent before screening existed
        audit={stage: _rounds(keys) for stage, keys in data.get("audit", {}).items()},
        screening_criteria=data.get("screening_criteria", {}),
        criteria_versions=_criteria_versions(data, runs),
        screening_history=_history(data.get("screening_history", {})),  # absent in format 1
        screening_runs=runs,
        earlier_runs=[  # absent in format 1
            EarlierRun(e["stage"], e["reviewer"], _run(e["run"]))
            for e in data.get("earlier_runs", [])
        ],
        full_texts={
            key: FullTextInfo(
                **_merged(
                    info,
                    retrieved_at=datetime.fromisoformat(info["retrieved_at"]),
                    # absent before registry records got a text
                    kind=TextKind(info.get("kind", TextKind.ARTICLE)),
                )
            )
            for key, info in data.get("full_texts", {}).items()
        },
        outside_screening={  # absent before screening could be imported
            stage: OutsideScreening(
                o["tool"],
                o["filename"],
                tuple(o["included"]),
                datetime.fromisoformat(o["imported_at"]),
            )
            for stage, o in data.get("outside_screening", {}).items()
        },
        # absent before data charting existed
        extraction_form=tuple(
            FormField(f["name"], f["description"], tuple(f["values"]), f["multiple"])
            for f in data.get("extraction_form", [])
        ),
        extractions={
            key: {name: _value(value) for name, value in fields.items()}
            for key, fields in data.get("extractions", {}).items()
        },
        verifications={
            key: {name: _check(check) for name, check in fields.items()}
            for key, fields in data.get("verifications", {}).items()
        },
        extraction_runs={role: _run(run) for role, run in data.get("extraction_runs", {}).items()},
        job_errors={  # absent before job errors were kept
            step: JobError(datetime.fromisoformat(e["at"]), e["error"])
            for step, e in data.get("job_errors", {}).items()
        },
        output_folder=_output(data.get("output_folder")),  # absent before output folders
    )


class ReviewFiles:
    """Save, load and list reviews under one folder."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._lock = threading.Lock()  # searches of one review finish in parallel threads
        # review id -> its file as this process last read or wrote it
        self._seen: dict[str, Fingerprint] = {}

    def _folder(self, review_id: str) -> Path:
        if not _SAFE_ID.match(review_id):
            raise ReviewFileError(f"Invalid review_id {review_id!r}")
        return self.directory / review_id

    def _write(self, path: Path, data: object) -> Fingerprint:
        return self._write_text(path, json.dumps(data, ensure_ascii=False))

    def _write_text(self, path: Path, text: str) -> Fingerprint:
        """Write the file; returns its fingerprint, taken before it replaces the old one,
        so it is the file this process wrote."""
        temporary = path.with_suffix(".tmp")
        try:
            temporary.write_text(text, encoding="utf-8")
            written = _fingerprint(temporary.stat())
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)  # a failed write leaves nothing behind
            raise
        return written

    def save(self, review: Review) -> None:
        """Write the review; refused when its file changed since this process last read
        or wrote it (ReviewFileError), leaving the file untouched."""
        folder = self._folder(review.id)
        path = folder / REVIEW_FILE
        with self._lock:
            if _on_disk(path) != self._seen.get(review.id):
                raise ReviewFileChangedError(
                    f"{path} was changed by another process since this server last read or "
                    "wrote it (another litpilot server using the same reviews folder?): this "
                    "change was not saved, so as not to overwrite it. The review is loaded "
                    "again as saved at the next call, once no background job of it runs; "
                    "use each reviews folder from one server at a time."
                )
            folder.mkdir(parents=True, exist_ok=True)
            self._write(folder / PROTOCOL_FILE, review.protocol.to_dict())
            self._seen[review.id] = self._write(path, _to_dict(review))

    def load(self, review_id: str) -> Review | None:
        path = self._folder(review_id) / REVIEW_FILE
        if not path.is_file():
            return None
        with path.open("rb") as file:  # the fingerprint of the very file read
            read = _fingerprint(os.fstat(file.fileno()))
            content = file.read()
        try:
            data = json.loads(content.decode("utf-8"))
            version = data.get("format_version", 1)
            if not isinstance(version, int):
                raise TypeError("format_version is not a number")
        except (ValueError, AttributeError, TypeError) as exc:
            raise ReviewFileError(f"{path} is not a readable review") from exc
        if version > FORMAT_VERSION:
            raise ReviewFileError(
                f"{path} was saved by a newer litpilot (review format {version}; this one "
                f"reads up to {FORMAT_VERSION}): update litpilot to open it"
            )
        try:
            review = _from_dict(data)
        except (ValueError, KeyError, TypeError, ProtocolError) as exc:
            raise ReviewFileError(f"{path} is not a readable review") from exc
        with self._lock:
            self._seen[review_id] = read
        return review

    def _text_path(self, review_id: str, key: str) -> Path:
        return self._folder(review_id) / FULL_TEXT_FOLDER / text_file_name(key)

    def save_text(self, review_id: str, key: str, text: str) -> None:
        """Store a record's extracted full text next to the review."""
        path = self._text_path(review_id, key)
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._write_text(path, text)

    def load_text(self, review_id: str, key: str) -> str | None:
        path = self._text_path(review_id, key)
        return path.read_text(encoding="utf-8") if path.is_file() else None

    def summaries(self) -> list[ReviewSummary]:
        """Saved reviews, most recently saved first."""
        if not self.directory.is_dir():
            return []
        saved = [
            folder
            for folder in self.directory.iterdir()
            if (folder / REVIEW_FILE).is_file() and (folder / PROTOCOL_FILE).is_file()
        ]
        summaries = [
            ReviewSummary(
                folder.name,
                json.loads((folder / PROTOCOL_FILE).read_text(encoding="utf-8"))["title"],
                datetime.fromtimestamp((folder / REVIEW_FILE).stat().st_mtime, UTC),
            )
            for folder in saved
        ]
        return sorted(summaries, key=lambda s: s.saved_at, reverse=True)
