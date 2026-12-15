"""Ask Claude for a judgement through the Claude Code CLI, in an isolated print session.

Each call is a fresh `claude -p` process: no settings files (so no user or project
instructions), no tools, no MCP servers, no saved session, run from an empty temporary
folder. The model therefore sees only the system prompt and the message, which is what
keeps two screening passes independent. It uses the user's Claude login.
"""

import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast


class JudgeError(RuntimeError):
    """Raised when the CLI is missing, fails, times out or gives no structured reply."""


@dataclass(frozen=True)
class JudgeReply:
    structured: object  # the JSON object that matched the schema
    model: str | None  # model that answered, as reported by the CLI
    api_equivalent_usd: float | None  # API-price estimate; not billed on a subscription


Run = Callable[..., subprocess.CompletedProcess[str]]

MAX_ERROR = 300  # characters of an error text kept in the message

# How the CLI words a stopped plan ("You've hit your session limit · resets 3pm",
# "Claude AI usage limit reached", "5-hour limit reached"); a context or rate limit is not one.
_USAGE_LIMIT = re.compile(
    r"hit your\b[^·∙\n]*\blimit|usage limit|\b(?:session|weekly|\d+-hour) limit reached",
    re.IGNORECASE,
)
_RESETS = re.compile(r"\bresets\s+([^·∙;\n]+)", re.IGNORECASE)


def _usage_limit(result: str) -> str | None:
    """'usage limit reached[, resets <when>]' if the text says the plan's limit stopped it."""
    if not _USAGE_LIMIT.search(result):
        return None
    reset = _RESETS.search(result)
    return "usage limit reached" + (f", resets {reset.group(1).strip()}" if reset else "")


def _error(context: str, result: str) -> JudgeError:
    """'claude: [usage limit reached...; ]<context>: <result>', the result cut to MAX_ERROR."""
    limit = _usage_limit(result)
    prefix = f"{limit}; " if limit else ""
    text = result[:MAX_ERROR]
    return JudgeError(
        f"claude: {prefix}{context}: {text}" if context else f"claude: {prefix}{text}"
    )


def _json_error(stdout: str) -> dict[str, object] | None:
    """The error object the CLI wrote on stdout, if it wrote one with a result text."""
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    error = cast(dict[str, object], data)
    return error if str(error.get("result") or "").strip() else None


def _failed(completed: subprocess.CompletedProcess[str]) -> JudgeError:
    """Why the CLI exited with a non-zero code: its JSON error on stdout, else stderr."""
    context = f"exit code {completed.returncode}"
    data = _json_error(completed.stdout)
    if data is not None:
        status = data.get("api_error_status")
        details = [
            *([str(data["terminal_reason"])] if data.get("terminal_reason") else []),
            *([f"HTTP {status}"] if status is not None else []),
        ]
        if details:
            context += f" ({', '.join(details)})"
        return _error(context, str(data["result"]).strip())
    return _error(context, completed.stderr.strip() or "no output on stdout or stderr")


@dataclass(frozen=True)
class ClaudeCli:
    model: str | None = None  # None: the CLI's default model
    timeout: float = 600.0
    run: Run = field(default=subprocess.run, repr=False)
    which: Callable[[str], str | None] = field(default=shutil.which, repr=False)

    def judge(self, system_prompt: str, prompt: str, schema: dict[str, Any]) -> JudgeReply:
        executable = self.which("claude")
        if executable is None:
            raise JudgeError("claude: command not found; install Claude Code and log in")
        args = [
            executable,
            "-p",
            "--setting-sources",
            "",
            "--tools",
            "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--output-format",
            "json",
            "--system-prompt",
            system_prompt,
            "--json-schema",
            json.dumps(schema),
            *(["--model", self.model] if self.model else []),
        ]
        with tempfile.TemporaryDirectory(prefix="litpilot-judge-") as folder:
            try:
                completed = self.run(
                    args,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    cwd=folder,
                    timeout=self.timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise JudgeError(f"claude: no answer within {self.timeout:g} s") from exc
        if completed.returncode != 0:
            raise _failed(completed)
        try:
            data = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise JudgeError("claude: output is not JSON") from exc
        if data.get("is_error"):
            raise _error("", str(data.get("result")))
        if "structured_output" not in data:
            raise JudgeError("claude: no structured output in the reply")
        models = list(data.get("modelUsage") or {})
        return JudgeReply(
            data["structured_output"], models[0] if models else None, data.get("total_cost_usd")
        )
