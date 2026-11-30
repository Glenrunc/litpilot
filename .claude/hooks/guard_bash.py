#!/usr/bin/env python3
"""PreToolUse hook: block or confirm destructive shell commands.

Reads the hook payload on stdin, inspects `tool_input.command`, and prints a
PreToolUse decision:
  - "deny": never acceptable (wiping /, ~, the repo, .git; force-push to main).
  - "ask":  sometimes legitimate, so the user confirms (reset --hard, rm -rf dir...).
No output means no opinion: the normal permission flow applies.

Fails open on malformed input (exit 0, no output) so a hook bug never blocks work.
Pure stdlib; tested in tests/hooks/test_guard_bash.py.
"""

from __future__ import annotations

import json
import re
import shlex
import sys

PROTECTED_BRANCHES = {"main", "master"}

# Paths whose recursive deletion is never acceptable.
CATASTROPHIC_TARGETS = {
    "/",
    "/*",
    "~",
    "~/",
    "~/*",
    "$HOME",
    "${HOME}",
    "$HOME/",
    "$HOME/*",
    ".",
    "./",
    "./*",
    "*",
    "..",
    "../",
    ".git",
    ".git/",
    "./.git",
}

# (pattern, reason) checked against the whole command, case-insensitive.
DENY_PATTERNS = [
    (r"\bmkfs(\.\w+)?\b", "formatting a filesystem"),
    (r"\bdd\b[^|;&]*\bof=/dev/", "writing raw bytes to a device"),
    (r">\s*/dev/sd[a-z]", "overwriting a block device"),
    (r":\(\)\s*\{\s*:\|:&\s*\};:", "fork bomb"),
]

ASK_PATTERNS = [
    (r"\bgit\s+reset\s+[^;&|]*--hard\b", "git reset --hard discards uncommitted work"),
    (r"\bgit\s+clean\s+[^;&|]*-\w*f", "git clean -f deletes untracked files"),
    (r"\bgit\s+checkout\s+(--\s+)?\.(\s|$)", "git checkout . discards local changes"),
    (r"\bgit\s+restore\s+[^;&|]*\.(\s|$)", "git restore . discards local changes"),
    (r"\bgit\s+branch\s+[^;&|]*-D\b", "git branch -D deletes an unmerged branch"),
    (r"\bgit\s+stash\s+(drop|clear)\b", "dropping stashed work"),
    (
        r"\bgit\s+push\b[^;&|]*(--force\b|\s-f\b|--force-with-lease\b)",
        "force-push rewrites remote history",
    ),
    (r"\b(drop\s+(table|database|schema)|truncate\s+table)\b", "destructive SQL"),
    (r"\bchmod\s+-R\s+0?777\b", "recursive chmod 777"),
    (
        r"\b(curl|wget)\b[^|]*\|\s*(sudo\s+)?(ba|z)?sh\b",
        "piping a download into a shell",
    ),
    (r"(^|[\s;&|])sudo\s", "command run as root"),
]

WRAPPERS = {"sudo", "command", "nohup", "time", "env"}

SEGMENT_SPLIT = re.compile(r"&&|\|\||;|\||\n")


def _decision(kind: str, reason: str) -> dict:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": kind,
            "permissionDecisionReason": f"[guard_bash] {reason}",
        }
    }


def _is_env_assignment(token: str) -> bool:
    """`FOO=1` style prefix before the real command."""
    name, sep, _ = token.partition("=")
    return bool(sep) and name.isidentifier()


def _rm_decision(tokens: list[str]) -> tuple[str, str] | None:
    """Classify an `rm` invocation from its tokens."""
    flags = [t for t in tokens[1:] if t.startswith("-") and t != "--"]
    targets = [t for t in tokens[1:] if not t.startswith("-")]
    recursive = any(
        t == "--recursive" or (not t.startswith("--") and ("r" in t or "R" in t)) for t in flags
    )
    if not recursive:
        return None
    for target in targets:
        if target in CATASTROPHIC_TARGETS or target.rstrip("/") in CATASTROPHIC_TARGETS:
            return "deny", f"recursive delete of '{target}'"
    return "ask", f"recursive delete: rm {' '.join(tokens[1:])}"


def _force_push_to_protected(tokens: list[str]) -> bool:
    if tokens[:2] != ["git", "push"]:
        return False
    args = tokens[2:]
    forced = any(
        a in ("--force", "-f") or (a.startswith("-") and not a.startswith("--") and "f" in a)
        for a in args
    )
    forced = forced or any(a.startswith("+") for a in args)  # git push origin +main
    if not forced:
        return False
    refs = [a.lstrip("+").split(":")[-1] for a in args if not a.startswith("-")]
    return any(r in PROTECTED_BRANCHES for r in refs)


def _strip_prefixes(tokens: list[str]) -> list[str]:
    """Drop leading env assignments and wrappers: `FOO=1 sudo rm -rf x`."""
    while tokens and (_is_env_assignment(tokens[0]) or tokens[0] in WRAPPERS):
        tokens = tokens[1:]
    return tokens


def _tokenize(segment: str) -> list[str]:
    try:
        tokens = shlex.split(segment)
    except ValueError:
        tokens = segment.split()
    return _strip_prefixes(tokens)


def _classify_segment(tokens: list[str]) -> tuple[str, str] | None:
    if _force_push_to_protected(tokens):
        return "deny", "force-push to a protected branch (main/master)"
    if tokens and tokens[0] == "rm":
        return _rm_decision(tokens)
    return None


def _match_patterns(
    text: str, patterns: list[tuple[str, str]], decision: str
) -> tuple[str, str] | None:
    for pattern, reason in patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return decision, reason
    return None


def classify(command: str) -> tuple[str, str] | None:
    """Return (decision, reason) or None when the command looks safe."""
    denied = _match_patterns(command, DENY_PATTERNS, "deny")
    if denied:
        return denied
    asked: tuple[str, str] | None = None
    for segment in SEGMENT_SPLIT.split(command):
        result = _classify_segment(_tokenize(segment))
        if result and result[0] == "deny":
            return result
        asked = asked or result
    return asked or _match_patterns(command, ASK_PATTERNS, "ask")


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        command = payload.get("tool_input", {}).get("command", "")
    except (json.JSONDecodeError, AttributeError):
        return 0  # fail open
    if not isinstance(command, str) or not command.strip():
        return 0
    result = classify(command)
    if result:
        sys.stdout.write(json.dumps(_decision(*result)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
