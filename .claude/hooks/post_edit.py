#!/usr/bin/env python3
"""PostToolUse hook: auto-fix and format the Python file Claude just edited.

Remaining lint errors are sent back to Claude (exit 2) so it fixes them right away.
Stdlib only: runs before the project venv is guaranteed to exist.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)


def main() -> int:
    data = json.load(sys.stdin)
    file_path = data.get("tool_input", {}).get("file_path", "")
    if not file_path.endswith((".py", ".pyi")) or not Path(file_path).is_file():
        return 0

    cwd = Path(data.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR", "."))
    ruff = ["uv", "run", "--quiet", "ruff"]

    run([*ruff, "check", "--fix", "--force-exclude", "--quiet", file_path], cwd)
    run([*ruff, "format", "--force-exclude", "--quiet", file_path], cwd)

    result = run([*ruff, "check", "--force-exclude", "--output-format=concise", file_path], cwd)
    if result.returncode != 0:
        print(
            f"ruff found issues it could not auto-fix in {file_path}. "
            f"Fix them (do not add noqa without a reason):\n{result.stdout}{result.stderr}",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
