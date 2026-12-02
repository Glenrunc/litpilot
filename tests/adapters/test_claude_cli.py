import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from sysrev_search.adapters.claude_cli import ClaudeCli, JudgeError, JudgeReply

SCHEMA = {"type": "object", "properties": {"decisions": {"type": "array"}}}
CLAUDE = "/usr/local/bin/claude"


class FakeRun:
    """Stands in for subprocess.run: records each call and returns a canned result."""

    def __init__(
        self,
        stdout: str = "",
        returncode: int = 0,
        raises: Exception | None = None,
        stderr: str = "boom on stderr",
    ) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.raises = raises
        self.calls: list[dict[str, Any]] = []

    def __call__(self, args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        cwd_existed = Path(str(kwargs["cwd"])).is_dir()
        self.calls.append({"args": args, **kwargs, "cwd_existed": cwd_existed})
        if self.raises is not None:
            raise self.raises
        return subprocess.CompletedProcess(args, self.returncode, self.stdout, self.stderr)


def _ok(structured: object, model: str = "claude-opus-5-5", cost: float = 0.25) -> str:
    return json.dumps(
        {
            "is_error": False,
            "result": "{}",
            "structured_output": structured,
            "modelUsage": {model: {"inputTokens": 10}},
            "total_cost_usd": cost,
        }
    )


def _cli(run: FakeRun, model: str | None = None, which: str | None = CLAUDE) -> ClaudeCli:
    return ClaudeCli(
        model=model, timeout=90.0, run=run, which=lambda n: which if n == "claude" else None
    )


def test_runs_an_isolated_print_session_and_returns_the_structured_reply() -> None:
    run = FakeRun(_ok({"decisions": []}))
    reply = _cli(run, model="claude-opus-5-5").judge("SYSTEM", "PROMPT", SCHEMA)
    assert reply == JudgeReply({"decisions": []}, "claude-opus-5-5", 0.25)
    [call] = run.calls
    assert call["args"] == [
        CLAUDE,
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
        "SYSTEM",
        "--json-schema",
        json.dumps(SCHEMA),
        "--model",
        "claude-opus-5-5",
    ]
    assert (call["input"], call["timeout"], call["text"], call["check"]) == (
        "PROMPT",
        90.0,
        True,
        False,
    )
    assert call["capture_output"] is True
    # It runs in a fresh empty folder, removed afterwards: no project file can be read.
    assert call["cwd_existed"] is True
    assert not Path(call["cwd"]).exists()


def test_default_model_is_left_to_the_cli() -> None:
    run = FakeRun(_ok({}))
    _cli(run).judge("S", "P", SCHEMA)
    assert "--model" not in run.calls[0]["args"]


def test_reply_without_model_usage_or_cost() -> None:
    stdout = json.dumps({"is_error": False, "structured_output": {"x": 1}})
    assert _cli(FakeRun(stdout)).judge("S", "P", SCHEMA) == JudgeReply({"x": 1}, None, None)


@pytest.mark.parametrize(
    ("run", "which", "message"),
    [
        (FakeRun(), None, "claude: command not found; install Claude Code and log in"),
        (
            FakeRun(raises=subprocess.TimeoutExpired("claude", 90)),
            CLAUDE,
            "claude: no answer within 90 s",
        ),
        (FakeRun(returncode=1), CLAUDE, "claude: exit code 1: boom on stderr"),
        (FakeRun("not json"), CLAUDE, "claude: output is not JSON"),
        (
            FakeRun(json.dumps({"is_error": True, "result": "Not logged in"})),
            CLAUDE,
            "claude: Not logged in",
        ),
        (
            FakeRun(json.dumps({"is_error": False, "result": "plain text"})),
            CLAUDE,
            "claude: no structured output in the reply",
        ),
    ],
)
def test_failures_are_judge_errors(run: FakeRun, which: str | None, message: str) -> None:
    with pytest.raises(JudgeError) as exc_info:
        _cli(run, which=which).judge("S", "P", SCHEMA)
    assert str(exc_info.value) == message


def test_defaults() -> None:
    cli = ClaudeCli()
    assert (cli.model, cli.timeout) == (None, 600.0)


def test_long_error_texts_are_cut_at_300_characters() -> None:
    long = "x" * 400
    with pytest.raises(JudgeError) as failed:
        _cli(FakeRun(json.dumps({"is_error": True, "result": long}))).judge("S", "P", SCHEMA)
    assert str(failed.value) == "claude: " + "x" * 300
    with pytest.raises(JudgeError) as crashed:
        _cli(FakeRun(returncode=2, stderr=f"  {long}  ")).judge("S", "P", SCHEMA)
    assert str(crashed.value) == "claude: exit code 2: " + "x" * 300
