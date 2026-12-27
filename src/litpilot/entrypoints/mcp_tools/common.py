"""What every MCP tool group shares: the server's dependencies and the file helpers."""

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from litpilot import __version__
from litpilot.adapters.output_folder import AtomicFolderWriter
from litpilot.adapters.review_files import ReviewFileError
from litpilot.entrypoints.web.forms import MAX_UPLOAD_BYTES, decode_upload
from litpilot.services.output_folder import Refresher
from litpilot.services.review import (
    Clock,
    JobError,
    Review,
    ReviewStore,
    Sources,
    Submit,
    utc_now,
)

_log = logging.getLogger(__name__)

POLL_SECONDS = 1.0
MAX_WAIT_SECONDS = 120


def run_now(job: Callable[[], None]) -> None:
    job()


def in_background(job: Callable[[], None]) -> None:
    threading.Thread(target=job, daemon=True).start()


@dataclass(frozen=True)
class ToolContext:
    """The server's dependencies, shared by every tool group."""

    store: ReviewStore
    sources: Sources
    now: Clock = utc_now
    submit: Submit = in_background
    sleep: Callable[[float], None] = time.sleep
    writer: AtomicFolderWriter = field(default_factory=AtomicFolderWriter)

    def review(self, review_id: str) -> Review:
        try:
            review = self.store.get(review_id)
        except ReviewFileError as exc:
            raise ToolError(str(exc)) from exc
        if review is None:
            raise ToolError(
                f"Unknown review_id {review_id!r}: call list_reviews to find saved reviews"
            )
        return review

    def step_done(self, review: Review, step: str) -> None:
        """Save the review at the end of a step, then refresh its output folder, if it
        has one: a failed refresh is recorded on the review, never raised."""
        with review.lock:
            self.store.save(review)
            if review.output_folder is not None:
                Refresher(self.writer, self.now, __version__, self.store).refresh(review, step)
                self.store.save(review)

    def guarded(self, review: Review, step: str, job: Callable[[], None]) -> None:
        """Run a step's job; an exception it raises is recorded on the review (shown by
        the status tools until the step runs again) instead of being lost in a thread."""
        with review.lock:
            review.job_errors.pop(step, None)
        try:
            job()
        except Exception as exc:  # a background job has no caller to raise to
            with review.lock:
                review.job_errors[step] = JobError(self.now(), f"{type(exc).__name__}: {exc}")
                _log.exception("%s failed for review %s", step, review.id)
                try:
                    self.store.save(review)
                except Exception:  # the error stays in memory, where the status tools read it
                    _log.exception("the error of %s could not be saved", step)

    def background(self, review: Review, step: str, job: Callable[[], None]) -> None:
        """Run a step's job in the background (submit), guarded."""
        self.submit(lambda: self.guarded(review, step, job))

    def wait_while(self, busy: Callable[[], bool], wait_seconds: int) -> None:
        """Poll until busy() is false or wait_seconds (at most MAX_WAIT_SECONDS) passed."""
        waited = 0.0
        while busy() and waited < min(wait_seconds, MAX_WAIT_SECONDS):
            self.sleep(POLL_SECONDS)
            waited += POLL_SECONDS


def _project_folder() -> Path | None:
    """$LITPILOT_REVIEWS_DIR, the folder a project keeps its reviews in, if set."""
    given = os.environ.get("LITPILOT_REVIEWS_DIR")
    if not given:
        return None
    folder = Path(given).expanduser()
    if not folder.is_absolute():
        raise ValueError(f"LITPILOT_REVIEWS_DIR must be an absolute path, not {given!r}")
    return folder


def data_folder() -> Path:
    """litpilot's own folder, where no output folder may be: the project's reviews
    folder when LITPILOT_REVIEWS_DIR is set, else $XDG_DATA_HOME (default
    ~/.local/share)/litpilot."""
    if (project := _project_folder()) is not None:
        return project
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(data_home) / "litpilot"


def reviews_folder() -> Path:
    """Where reviews are saved: $LITPILOT_REVIEWS_DIR if set (e.g. a git-ignored folder
    of the project), else $XDG_DATA_HOME (default ~/.local/share)/litpilot/reviews."""
    project = _project_folder()
    return project if project is not None else data_folder() / "reviews"


def absolute_path(path: str) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        raise ToolError(f"Use an absolute path, not {path!r}")
    return resolved


def write_file(path: str, text: str, overwrite: bool) -> str:
    target = absolute_path(path)
    if target.exists() and not overwrite:
        raise ToolError(f"{target} already exists; pass overwrite=true to replace it")
    if not target.parent.is_dir():
        raise ToolError(f"Folder {target.parent} does not exist")
    target.write_text(text, encoding="utf-8")
    return str(target)


def read_export(path: str) -> str:
    source = absolute_path(path)
    if not source.is_file():
        raise ToolError(f"No file at {source}")
    data = source.read_bytes()
    if len(data) > MAX_UPLOAD_BYTES:
        raise ToolError(f"{source.name} is larger than 50 MB")
    return decode_upload(data)


def check_round(reviewer: str, audit_round: int | None) -> None:
    if audit_round is not None and reviewer != "human":
        raise ToolError('round is only for reviewer="human"')
