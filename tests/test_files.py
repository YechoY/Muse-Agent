"""文件工具的沙箱边界：这一组是安全回归测试，改动文件工具后必须全绿"""

import shutil
import uuid
from pathlib import Path

import pytest

from muse.core.errors import InvalidArgumentError
from muse.tools.files import WORKSPACE, _resolve, read_file, write_file


@pytest.fixture
def tmp_path():
    """临时目录放在 tests/_tmp 下，避免某些环境下系统 Temp 不可读的问题"""
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    d = base / uuid.uuid4().hex
    d.mkdir()
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


@pytest.mark.parametrize("path", ["../.env", "../../.env", "a/../../.env"])
def test_reject_path_escape(path: str):
    """任何跳出 workspace 的相对路径都必须被拒"""
    with pytest.raises(InvalidArgumentError):
        _resolve(path)


def test_normal_path_inside_workspace():
    target = _resolve("notes/todo.md")
    assert target.is_relative_to(WORKSPACE.resolve())


def test_read_write_roundtrip(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """写入后能读回来，父目录自动创建"""
    monkeypatch.setattr("muse.tools.files.WORKSPACE", tmp_path)

    write_file("deep/notes/a.md", "你好")

    assert read_file("deep/notes/a.md") == "你好"


def test_read_missing_file_raises(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setattr("muse.tools.files.WORKSPACE", tmp_path)

    with pytest.raises(InvalidArgumentError):
        read_file("nope.md")


def test_read_directory_raises(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """传目录进去必须报"是个目录"，不能漏成底层 FileNotFoundError"""
    monkeypatch.setattr("muse.tools.files.WORKSPACE", tmp_path)
    (tmp_path / "notes").mkdir()

    with pytest.raises(InvalidArgumentError, match="目录"):
        read_file("notes")


def test_read_offset_beyond_length_raises(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setattr("muse.tools.files.WORKSPACE", tmp_path)
    (tmp_path / "a.txt").write_text("短", encoding="utf-8")

    with pytest.raises(InvalidArgumentError, match="offset"):
        read_file("a.txt", offset=99)
