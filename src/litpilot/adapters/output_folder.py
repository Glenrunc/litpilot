"""Write a review's output files atomically into the user's folder.

Each file is written to a temporary file in the same folder, then renamed over its
target: a reader (a spreadsheet holding the file open) or a crash never sees a
half-written file. Only the given names and litpilot's own temporary files are touched.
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
            # A fresh name opened with "x" gets the usual permissions (the umask's),
            # unlike mkstemp's private 0600, which the rename would keep.
            temporary = folder / f"{TEMPORARY_PREFIX}{uuid.uuid4().hex}-{name}"
            try:
                with temporary.open("x", encoding="utf-8", newline="") as out:
                    out.write(text)
                os.replace(temporary, folder / name)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
