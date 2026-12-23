"""会话持久层：对话历史 + 摘要一起存，重启后接着聊

摘要为什么和历史分开存：
1. 摘要不是"用户说过的话"，它是我们的产物。混进 messages 里，下一轮裁剪时
   会被当成普通对话再压一遍，摘要会越压越薄（summary drift）
2. 分开存之后，被裁掉的消息一旦压进 summary 就永不回头，天然不会重复压缩
3. 摘要占的是独立的位置，不会挤掉 MAX_TURNS 里的真实对话轮次
"""
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from muse.config import DATA_DIR, PROJECT_ROOT

SESSION_DIR = Path(os.getenv("MUSE_SESSION_DIR") or DATA_DIR / "sessions")
_SESSION_ID = re.compile(r"^[\w.\-]{1,64}$")


def normalize_session_id(session_id: str) -> str:
    """会话 id 只作为 DATA_DIR 下的一个文件名使用，拒绝路径分隔符和 `..`。"""
    value = str(session_id).strip()
    if value.lower().endswith(".json"):
        value = value[:-5]
    if (
        not value
        or len(value) > 64
        or value.startswith(".")
        or ".." in value
        or not _SESSION_ID.fullmatch(value)
    ):
        raise ValueError("会话 id 只能包含中文、字母、数字、点、下划线和连字符（1–64 字符）")
    return value


def _path(session_id: str) -> Path:
    return SESSION_DIR / f"{normalize_session_id(session_id)}.json"


def session_exists(session_id: str) -> bool:
    return _path(session_id).is_file()


def delete_session(session_id: str) -> None:
    """删除一个已保存的会话；不存在时抛 FileNotFoundError。"""
    path = _path(session_id)
    if not path.is_file():
        raise FileNotFoundError(f"会话不存在：{normalize_session_id(session_id)}")
    path.unlink()


def new_session_id(prefix: str = "chat") -> str:
    """生成一个按时间可读、不会覆盖旧文件的会话 id。"""
    safe = re.sub(r"[^\w.\-]+", "-", str(prefix).strip()).strip(".-") or "chat"
    base = f"{safe[:40]}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    candidate = base
    suffix = 2
    while _path(candidate).exists():
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def list_sessions() -> list[dict[str, Any]]:
    """按最近修改时间倒序列出会话。坏文件跳过，不拖垮 CLI 的 /sessions。"""
    if not SESSION_DIR.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    try:
        paths = sorted(
            SESSION_DIR.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return []
    for path in paths:
        try:
            session_id = normalize_session_id(path.stem)
            state = load_session(session_id)
            mtime = path.stat().st_mtime
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        messages = state.get("messages") or []
        preview = ""
        for message in reversed(messages):
            if message.get("role") == "user" and message.get("content"):
                preview = " ".join(str(message["content"]).split())[:60]
                break
        entries.append({
            "id": session_id,
            "messages": sum(1 for m in messages if m.get("role") != "system"),
            "summary_chars": len(state.get("summary") or ""),
            "updated_at": datetime.fromtimestamp(mtime).astimezone().isoformat(timespec="seconds"),
            "preview": preview,
        })
    return entries


def rename_session(old_id: str, new_id: str) -> str:
    """重命名会话文件；不覆盖已有会话。"""
    old_path, new_path = _path(old_id), _path(new_id)
    if not old_path.is_file():
        raise FileNotFoundError(f"会话不存在：{normalize_session_id(old_id)}")
    if new_path.exists():
        raise FileExistsError(f"会话已存在：{normalize_session_id(new_id)}")
    old_path.rename(new_path)
    return normalize_session_id(new_id)


def load_session(session_id: str = "default") -> dict[str, Any]:
    """读回上次会话：{"messages": [...], "summary": "..."}。没有就返回空的"""
    p = _path(session_id)
    if not p.is_file():
        return {"messages": [], "summary": ""}

    data = json.loads(p.read_text(encoding="utf-8"))

    # 兼容旧格式：以前文件里直接是消息列表，没有摘要这一个字段
    if isinstance(data, list):
        if not all(isinstance(message, dict) for message in data):
            raise ValueError(f"会话文件格式无效：{p.name} 的 messages 必须是消息对象列表")
        return {"messages": data, "summary": ""}

    if not isinstance(data, dict):
        raise ValueError(f"会话文件格式无效：{p.name} 的根节点必须是对象或消息列表")
    messages = data.get("messages")
    if messages is None:
        messages = []
    if not isinstance(messages, list) or not all(
        isinstance(message, dict) for message in messages
    ):
        raise ValueError(f"会话文件格式无效：{p.name} 的 messages 必须是消息对象列表")
    summary = data.get("summary")
    if summary is None:
        summary = ""
    if not isinstance(summary, str):
        raise ValueError(f"会话文件格式无效：{p.name} 的 summary 必须是字符串")
    return {"messages": messages, "summary": summary}


def save_session(
        messages: list[dict[str, Any]],
        summary: str = "",
        session_id: str = "default",
) -> None:
    """原子覆盖写入当前会话（临时文件 + replace，崩溃时不会留下半份 JSON）"""
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    path = _path(session_id)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(
        json.dumps({"messages": messages, "summary": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temp, path)
