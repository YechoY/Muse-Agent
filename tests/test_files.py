"""文件工具的沙箱边界：这一组是安全回归测试，改动文件工具后必须全绿"""

import shutil
import uuid
from pathlib import Path

import pytest

from muse.core.errors import InvalidArgumentError
from muse.tools.files import (
    WORKSPACE,
    _resolve,
    edit_file,
    glob_files,
    read_file,
    search_files,
    write_file,
)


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


def test_edit_file_requires_unique_exact_match(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setattr("muse.tools.files.WORKSPACE", tmp_path)
    write_file("note.txt", "alpha beta alpha\n")

    with pytest.raises(InvalidArgumentError, match="2 次"):
        edit_file("note.txt", "alpha", "gamma")
    with pytest.raises(InvalidArgumentError, match="找不到"):
        edit_file("note.txt", "not-there", "x")
    with pytest.raises(InvalidArgumentError, match="old 不能为空"):
        edit_file("note.txt", "", "x")

    assert "替换 2 处" in edit_file("note.txt", "alpha", "gamma", replace_all=True)
    assert read_file("note.txt") == "gamma beta gamma\n"
    assert "替换 1 处" in edit_file("note.txt", "beta", "delta")
    assert read_file("note.txt") == "gamma delta gamma\n"


def test_edit_file_rejects_missing_or_escaped_path(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setattr("muse.tools.files.WORKSPACE", tmp_path)
    with pytest.raises(InvalidArgumentError, match="不存在"):
        edit_file("missing.txt", "a", "b")
    with pytest.raises(InvalidArgumentError):
        edit_file("../outside.txt", "a", "b")


def test_glob_and_search_files_stay_inside_workspace_and_skip_noise(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    monkeypatch.setattr("muse.tools.files.WORKSPACE", tmp_path)
    write_file("src/answer.py", "def answer():\n    return 42\n")
    write_file("notes/readme.md", "找到答案 #42\n")
    write_file(".git/config.ini", "secret = 42\n")
    write_file("node_modules/pkg/index.js", "const answer = 42;\n")

    found = glob_files("**/*.*")
    assert "src/answer.py" in found
    assert "notes/readme.md" in found
    assert ".git/" not in found and "node_modules/" not in found

    hits = search_files(r"answer|答案", include="*.py")
    assert hits.splitlines()[0] == "src/answer.py:1: def answer():"
    assert "notes/readme.md" not in hits
    assert all(".git" not in line and "node_modules" not in line for line in search_files("42").splitlines())
    with pytest.raises(InvalidArgumentError, match="正则"):
        search_files("(")
