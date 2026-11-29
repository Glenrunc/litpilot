#!/usr/bin/env python3
"""PreToolUse hook (Bash): redirect bare Python tooling to uv.

Corrective feedback, not a security boundary: it only inspects the first word
of each command segment.
"""

from __future__ import annotations

import json
import re
import sys

BARE_TOOLS = {"pip", "pip3", "python", "python3", "pytest", "ruff", "pyright", "mypy"}


def main() -> int:
    data = json.load(sys.stdin)
    command: str = data.get("tool_input", {}).get("command", "")

    for segment in re.split(r"&&|\|\||;|\|", command):
        words = segment.strip().split()
        if words and words[0] in BARE_TOOLS:
            tool = words[0]
            hint = (
                "use `uv add <pkg>` (or `uv add --dev <pkg>`) instead of pip"
                if tool.startswith("pip")
                else f"use `uv run {segment.strip()}`"
            )
            print(f"Blocked `{tool}`: this project is managed by uv, {hint}.", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
