import os
from pathlib import Path

import pytest

from litpilot.adapters.output_folder import AtomicFolderWriter


def test_files_are_written_under_their_names(tmp_path: Path) -> None:
    AtomicFolderWriter().write(tmp_path, {"a.csv": "id\n1\n", "STATUS.md": "# Status\n"})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["STATUS.md", "a.csv"]
    assert (tmp_path / "a.csv").read_text(encoding="utf-8") == "id\n1\n"


def test_a_refresh_replaces_the_previous_content(tmp_path: Path) -> None:
    writer = AtomicFolderWriter()
    writer.write(tmp_path, {"a.csv": "old\n"})
    writer.write(tmp_path, {"a.csv": "new é\n"})
    assert (tmp_path / "a.csv").read_text(encoding="utf-8") == "new é\n"


def test_files_it_does_not_write_are_left_alone(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("mine", encoding="utf-8")
    AtomicFolderWriter().write(tmp_path, {"a.csv": "x\n"})
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_an_interrupted_write_leaves_the_previous_file_and_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = AtomicFolderWriter()
    writer.write(tmp_path, {"a.csv": "previous\n"})

    def crash(source: str | Path, target: str | Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(OSError, match="disk full"):
        writer.write(tmp_path, {"a.csv": "half\n"})
    assert (tmp_path / "a.csv").read_text(encoding="utf-8") == "previous\n"
    assert [p.name for p in tmp_path.iterdir()] == ["a.csv"]


def test_a_missing_folder_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        AtomicFolderWriter().write(tmp_path / "gone", {"a.csv": "x\n"})


def test_files_get_the_usual_permissions_not_private_temporary_ones(tmp_path: Path) -> None:
    previous = os.umask(0o022)
    try:
        AtomicFolderWriter().write(tmp_path, {"a.csv": "x\n"})
    finally:
        os.umask(previous)
    assert (tmp_path / "a.csv").stat().st_mode & 0o777 == 0o644


def test_a_read_only_folder_gives_a_permission_error_and_leaves_nothing(tmp_path: Path) -> None:
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            AtomicFolderWriter().write(tmp_path, {"a.csv": "x\n"})
    finally:
        tmp_path.chmod(0o700)
    assert list(tmp_path.iterdir()) == []
