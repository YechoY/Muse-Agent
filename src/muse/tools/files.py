"""文件工具：所有读写都被限制在 workspace 目录内"""

import fnmatch
import re
from pathlib import Path
from muse.config import WORKSPACE_DIR
from muse.core.capabilities import Capability
from muse.core.context import MAX_TOOL_CHARS
from muse.core.errors import InvalidArgumentError
from muse.core.tool import tool

WORKSPACE = WORKSPACE_DIR
_MAX_READ_CHARS = MAX_TOOL_CHARS - 100
_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache"}

def set_workspace(path: Path) -> Path:
    """切换文件工具的根目录，返回解析后的绝对路径（评测时每条任务用独立目录）"""
    global WORKSPACE
    WORKSPACE = Path(path).resolve()
    return WORKSPACE

def _resolve(path: str) -> Path:
    """把相对路径解析到 workspace 内，越界直接拒绝"""
    target = (WORKSPACE / path).resolve()
    if not target.is_relative_to(WORKSPACE.resolve()):
        raise InvalidArgumentError(f"路径越界，只能访问 workspace 内的文件：{path}")
    return target


@tool(capabilities=(Capability.READ,))
def ls(path: str = ".") -> str:
    """列出 workspace 内某个目录下的文件和子目录，path 是相对路径，默认为根目录"""
    target = _resolve(path)
    if not target.is_dir():
        raise InvalidArgumentError(f"不是目录：{path}")
    entries = sorted(target.iterdir())
    if not entries:
        return "(空目录)"
    return "\n".join(e.name + ("/" if e.is_dir() else "") for e in entries)


@tool(capabilities=(Capability.READ,))
def read_file(path: str, offset: int = 0) -> str:
    """读取 workspace 内某个文本文件的内容，参数 path 是相对路径，如 notes/todo.md,内容太长时用 offset 接着读后面的部分"""
    target = _resolve(path)
    if target.is_dir():
        raise InvalidArgumentError(f"{path}是个目录，用 ls 看看里面有什么")
    if not target.is_file():
        raise InvalidArgumentError(f"文件不存在：{path}")
    text = target.read_text(encoding="utf-8", errors="replace")
    total = len(text)
    if offset >= total:
        raise InvalidArgumentError(f"offset={offset} 超过了文件长度 {total}")
    chunk = text[offset:offset+_MAX_READ_CHARS]
    end = offset+len(chunk)
    if end < total:
        chunk += f"\n...(本次读到第 {offset}-{end} 字符，共 {total} 字符。用 offset={end} 继续读)"
    return chunk


@tool(retry_safe=False, capabilities=(Capability.WRITE,))
def write_file(path: str, content: str) -> str:
    """在 workspace 内写文本文件，目录不存在会自动创建，同名文件会覆盖。path 是相对路径，content 是完整内容"""
    target = _resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"已写入 {path} ({len(content)}字符)"


@tool(retry_safe=False, capabilities=(Capability.WRITE,))
def edit_file(path: str, old: str, new: str, replace_all: bool = False) -> str:
    """在 workspace 内编辑文本文件：把 old 精确替换为 new；old 必须与原文逐字一致（含空白）。同一段出现多次时先用更长上下文或设 replace_all=True；新文件用 write_file"""
    if not old:
        raise InvalidArgumentError("old 不能为空；要追加或新建文件请用 write_file")
    target = _resolve(path)
    if not target.is_file():
        raise InvalidArgumentError(f"文件不存在：{path}")
    text = target.read_text(encoding="utf-8")
    count = text.count(old)
    if count == 0:
        raise InvalidArgumentError(f"在 {path} 中找不到 old 文本；请先 read_file 确认原文（含空白）")
    if count > 1 and not replace_all:
        raise InvalidArgumentError(
            f"old 在 {path} 中出现 {count} 次；请补足上下文使其唯一，或设置 replace_all=True"
        )
    target.write_text(text.replace(old, new) if replace_all else text.replace(old, new, 1), encoding="utf-8")
    n = count if replace_all else 1
    return f"已编辑 {path}（替换 {n} 处）"


@tool(capabilities=(Capability.READ,))
def glob_files(pattern: str, path: str = ".", max_results: int = 30) -> str:
    """按 glob 通配符查找 workspace 内文件，如 pattern='**/*.py'；path 是起始目录（默认根目录），返回匹配路径"""
    pattern = pattern.strip()
    if not pattern:
        raise InvalidArgumentError("pattern 不能为空")
    base = _resolve(path)
    if not base.is_dir():
        raise InvalidArgumentError(f"不是目录：{path}")
    limit = max(1, min(int(max_results), 100))
    root = WORKSPACE.resolve()
    matches: list[str] = []
    for item in sorted(base.glob(pattern)):
        try:
            resolved = item.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(root) or not resolved.is_file():
            continue
        rel = resolved.relative_to(root)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        matches.append(rel.as_posix())
    if not matches:
        return "(没有匹配文件)"
    shown = matches[:limit]
    suffix = f"\n...(仅显示前 {limit} 个，共 {len(matches)} 个)" if len(matches) > limit else ""
    return "\n".join(shown) + suffix


@tool(capabilities=(Capability.READ,))
def search_files(pattern: str, path: str = ".", include: str = "", max_results: int = 30) -> str:
    """在 workspace 的文本文件中按正则搜索行内容，返回 路径:行号: 文本；include 可限定文件名通配符（如 '*.py'），路径默认整个 workspace。适合找函数、常量或错误信息"""
    if not pattern:
        raise InvalidArgumentError("pattern 不能为空")
    try:
        rx = re.compile(pattern)
    except re.error as exc:
        raise InvalidArgumentError(f"不是合法正则表达式：{exc}")
    base = _resolve(path)
    if base.is_file():
        candidates = [base]
    elif base.is_dir():
        candidates = [p for p in sorted(base.rglob("*")) if p.is_file()]
    else:
        raise InvalidArgumentError(f"路径不存在：{path}")
    limit = max(1, min(int(max_results), 100))
    root = WORKSPACE.resolve()
    hits: list[str] = []
    total = 0
    for file_path in candidates:
        try:
            resolved = file_path.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(root):
            continue
        rel = resolved.relative_to(root)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        if include and not fnmatch.fnmatch(rel.name, include) and not fnmatch.fnmatch(rel.as_posix(), include):
            continue
        try:
            if resolved.stat().st_size > 1_000_000:
                continue
            data = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "\x00" in data[:1024]:
            continue
        for number, line in enumerate(data.splitlines(), 1):
            if rx.search(line):
                total += 1
                if len(hits) < limit:
                    hits.append(f"{rel.as_posix()}:{number}: {line[:300]}")
    if not hits:
        return "(没有匹配)"
    suffix = f"\n...(仅显示前 {limit} 条，共 {total} 条)" if total > limit else ""
    return "\n".join(hits) + suffix
