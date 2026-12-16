"""上下文管理：控制发给模型的历史长度"""
from typing import Any

from muse.config import MAX_TURNS, MAX_TOOL_CHARS

def split_history(messages: list[dict[str, Any]], max_turns: int = MAX_TURNS) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """切成两段：要保留的、被裁掉的。system 永远在保留区，不会出现在被裁区"""
    system = [m for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]

    user_indexes = [i for i, m in enumerate(rest) if m["role"] == "user"]
    if len(user_indexes) <= max_turns:
        return system + [_truncate(m) for m in rest], []

    keep_from = user_indexes[-max_turns]
    return (
            system + [_truncate(m) for m in rest[keep_from:]],
        [_truncate(m) for m in rest[:keep_from]]
    )


def trim_messages(messages: list[dict[str, Any]], max_turns: int = MAX_TURNS) -> list[dict[str, Any]]:
    """"只取保留区，保持旧接口不变"""
    kept, _ = split_history(messages, max_turns)
    return kept


def truncate_message(message: dict[str, Any]) -> dict[str, Any]:
    """只截断工具结果，返回副本，不改动原对象。

    用户输入和模型回复是用户/模型的本意，不能被静默砍掉；MAX_TOOL_CHARS 限制的是
    单条工具输出，避免一条工具结果就吃掉整个上下文窗口。
    """
    if message.get("role") != "tool":
        return message
    content = message.get("content")
    if isinstance(content, str) and len(content) > MAX_TOOL_CHARS:
        return {**message, "content": content[:MAX_TOOL_CHARS] + "...(已截断)"}
    return message


# 兼容旧引用
_truncate = truncate_message
