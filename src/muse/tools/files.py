"""文件工具：所有读写都被限制在 workspace 目录内"""

from pathlib import Path
from muse.config import WORKSPACE_DIR
from muse.core.context import MAX_TOOL_CHARS
from muse.core.errors import InvalidArgumentError
from muse.core.tool import tool

WORKSPACE = WORKSPACE_DIR
_MAX_READ_CHARS = MAX_TOOL_CHARS - 100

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


@tool
def ls(path: str = ".") -> str:
    """列出 workspace 内某个目录下的文件和子目录，path 是相对路径，默认为根目录"""
    target = _resolve(path)
    if not target.is_dir():
        raise InvalidArgumentError(f"不是目录：{path}")
    entries = sorted(target.iterdir())
    if not entries:
        return "(空目录)"
    return "\n".join(e.name + ("/" if e.is_dir() else "") for e in entries)


@tool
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


@tool(retry_safe=False)
def write_file(path: str, content: str) -> str:
    """在 workspace 内写文本文件，目录不存在会自动创建，同名文件会覆盖。path 是相对路径，content 是完整内容"""
    target = _resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"已写入 {path} ({len(content)}字符)"