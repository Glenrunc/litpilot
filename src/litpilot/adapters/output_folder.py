"""Write a review's output files atomically into the user's folder.

Each file is written to a temporary file in the same folder, then renamed over its
target: a reader (a spreadsheet holding the file open) or a crash never sees a
half-written file. Only the given names, litpilot's own temporary files and the files of
a subfolder litpilot owns (prune) are touched.
"""

import os
import uuid
from collections.abc import Mapping
from pathlib import Path

TEMPORARY_PREFIX = ".litpilot-"


class AtomicFolderWriter:
    def write(self, folder: Path, files: Mapping[str, str]) -> None:
        """Write every file; raise OSError (folder gone, permission, disk full) at the
        first file that cannot be written, leaving that file as it was."""
        for name, text in files.items():
            target = folder / name  # a name may hold one subfolder, e.g. fulltext/x.txt
            if target.parent != folder:
                target.parent.mkdir(exist_ok=True)
            # A fresh name opened with "x" gets the usual permissions (the umask's),
            # unlike mkstemp's private 0600, which the rename would keep.
            temporary = target.parent / f"{TEMPORARY_PREFIX}{uuid.uuid4().hex}-{target.name}"
            try:
                with temporary.open("x", encoding="utf-8", newline="") as out:
                    out.write(text)
                os.replace(temporary, target)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise

    def prune(self, folder: Path, subfolder: str, keep: set[str]) -> None:
        """Remove the files of folder/subfolder not named in keep: the subfolder is
        litpilot's (the full texts), so files it no longer lists are stale."""
        owned = folder / subfolder
        if not owned.is_dir():
            return
        for path in owned.iterdir():
            if path.is_file() and path.name not in keep:
                path.unlink()
