"""Ask Claude for a judgement through the Claude Code CLI, in an isolated print session.

Each call is a fresh `claude -p` process: no settings files (so no user or project
instructions), no tools, no MCP servers, no saved session, run from an empty temporary
folder. The model therefore sees only the system prompt and the message, which is what
keeps two screening passes independent. It uses the user's Claude login.
"""

import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


class JudgeError(RuntimeError):
    """Raised when the CLI is missing, fails, times out or gives no structured reply."""


@dataclass(frozen=True)
class JudgeReply:
    structured: object  # the JSON object that matched the schema
    model: str | None  # model that answered, as reported by the CLI
    api_equivalent_usd: float | None  # API-price estimate; not billed on a subscription


Run = Callable[..., subprocess.CompletedProcess[str]]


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
            raise JudgeError(
                f"claude: exit code {completed.returncode}: {completed.stderr.strip()[:300]}"
            )
        try:
            data = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise JudgeError("claude: output is not JSON") from exc
        if data.get("is_error"):
            raise JudgeError(f"claude: {str(data.get('result'))[:300]}")
        if "structured_output" not in data:
            raise JudgeError("claude: no structured output in the reply")
        models = list(data.get("modelUsage") or {})
        return JudgeReply(
            data["structured_output"], models[0] if models else None, data.get("total_cost_usd")
        )
