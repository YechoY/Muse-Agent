"""会话持久层：对话历史 + 摘要一起存，重启后接着聊

摘要为什么和历史分开存：
1. 摘要不是"用户说过的话"，它是我们的产物。混进 messages 里，下一轮裁剪时
   会被当成普通对话再压一遍，摘要会越压越薄（summary drift）
2. 分开存之后，被裁掉的消息一旦压进 summary 就永不回头，天然不会重复压缩
3. 摘要占的是独立的位置，不会挤掉 MAX_TURNS 里的真实对话轮次
"""
import json
import os
from pathlib import Path
from typing import Any

from muse.config import DATA_DIR, PROJECT_ROOT

SESSION_DIR = Path(os.getenv("MUSE_SESSION_DIR") or DATA_DIR / "sessions")


def _path(session_id: str) -> Path:
    return SESSION_DIR / f"{session_id}.json"


def load_session(session_id: str = "default") -> dict[str, Any]:
    """读回上次会话：{"messages": [...], "summary": "..."}。没有就返回空的"""
    p = _path(session_id)
    if not p.is_file():
        return {"messages": [], "summary": ""}

    data = json.loads(p.read_text(encoding="utf-8"))

    # 兼容旧格式：以前文件里直接是消息列表，没有摘要这一个字段
    if isinstance(data, list):
        return {"messages": data, "summary": ""}

    return {
        "messages": data.get("messages") or [],
        "summary": data.get("summary") or "",
    }


def save_session(
        messages: list[dict[str, Any]],
        summary: str = "",
        session_id: str = "default",
) -> None:
    """覆盖写入当前会话"""
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    _path(session_id).write_text(
        json.dumps({"messages": messages, "summary": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )