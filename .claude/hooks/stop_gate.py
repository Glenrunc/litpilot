#!/usr/bin/env python3
"""Stop hook: quality gate before Claude declares a turn finished.

Runs ruff, pyright, import-linter, the test-quality checker and pytest when Python files changed.
On failure, blocks the stop once and asks Claude to fix the issues (or report a blocker). The
`stop_hook_active` guard prevents infinite loops: the second stop always passes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

MAX_OUTPUT = 3000

CHECKS: list[tuple[str, list[str]]] = [
    ("ruff check", ["uv", "run", "--quiet", "ruff", "check", "--output-format=concise", "."]),
    ("ruff format", ["uv", "run", "--quiet", "ruff", "format", "--check", "."]),
    ("pyright", ["uv", "run", "--quiet", "pyright"]),
    ("architecture", ["uv", "run", "--quiet", "lint-imports"]),
    ("test quality", ["uv", "run", "--quiet", "python", "tools/check_test_quality.py"]),
    ("pytest", ["uv", "run", "--quiet", "pytest", "-x", "-q"]),
]


def python_files_changed(cwd: Path) -> bool:
    """True if any .py file is modified/untracked, or if git is unavailable."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return True
    return any(line.rstrip().endswith((".py", ".pyi", ".toml")) for line in out.splitlines())


def main() -> int:
    data = json.load(sys.stdin)
    if data.get("stop_hook_active"):
        return 0

    cwd = Path(data.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR", "."))
    if not python_files_changed(cwd):
        return 0

    failures: list[str] = []
    for name, cmd in CHECKS:
        result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
        # pytest exit code 5 = no tests collected: not a failure for the gate
        if result.returncode != 0 and not (name == "pytest" and result.returncode == 5):
            output = (result.stdout + result.stderr).strip()[-MAX_OUTPUT:]
            failures.append(f"## {name} failed\n{output}")

    if failures:
        reason = (
            "Quality gate failed. Fix these issues before finishing, "
            "or explain clearly why you cannot:\n\n" + "\n\n".join(failures)
        )
        print(json.dumps({"decision": "block", "reason": reason}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
