import os
from pathlib import Path

import pytest

from litpilot.__main__ import APP, main


class FakeRun:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def __call__(self, *args: object, **kwargs: object) -> None:
        self.calls.append((args, kwargs))


def test_main_loads_env_file_then_starts_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LITPILOT_TEST_VAR", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("LITPILOT_TEST_VAR=from-file\n", encoding="utf-8")
    run = FakeRun()
    main(env_file, run)
    assert run.calls == [((APP,), {"host": "127.0.0.1", "port": 8000})]
    assert APP == "litpilot.entrypoints.web.main:app"
    assert os.environ["LITPILOT_TEST_VAR"] == "from-file"
    monkeypatch.delenv("LITPILOT_TEST_VAR")


def test_existing_environment_wins_over_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITPILOT_TEST_VAR", "from-environment")
    env_file = tmp_path / ".env"
    env_file.write_text("LITPILOT_TEST_VAR=from-file\n", encoding="utf-8")
    main(env_file, FakeRun())
    assert os.environ["LITPILOT_TEST_VAR"] == "from-environment"


def test_missing_env_file_is_fine(tmp_path: Path) -> None:
    run = FakeRun()
    main(tmp_path / "absent.env", run)
    assert len(run.calls) == 1
