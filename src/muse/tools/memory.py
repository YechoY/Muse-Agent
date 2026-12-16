"""记忆工具：让模型自己决定记住什么、纠正什么、忘记什么。

工具参数只用 str/int 这类简单类型（tool.py 的 schema 生成只支持基础类型）。
"""

from muse.core.tool import tool
from muse.memory.pipeline import (
    forget_memory,
    list_memories,
    update_memory,
    write_memory,
)
from muse.memory.recall import recall_memories


@tool
def remember(
    content: str,
    category: str = "fact",
    subject: str = "",
    importance: int = 3,
) -> str:
    """记住一条关于用户的长期事实。content 用一句完整的话（如「用户住在上海」）；category 可选 profile/preference/fact/event/task/procedure，默认 fact；subject 是主题键（如「所在城市」「当前目标」），同一 subject 的新值会取代旧值；importance 为 1~5 的重要度"""
    result = write_memory(
        content,
        category=category,
        subject=subject or None,
        importance=importance,
        source="tool:remember",
    )
    return result.message


@tool
def memory_recall(query: str = "", top_k: int = 8) -> str:
    """按需查找关于用户的长期记忆；query 是要查找的关键词或问题，top_k 为返回条数（1-20）"""
    if not 1 <= top_k <= 20:
        return "top_k 必须在 1 到 20 之间"
    # 模型主动查记忆时不把常驻 profile 再重复列出，但 profile 也允许命中
    items = recall_memories(query, top_k=top_k, touch=False)
    if not items:
        return "没有找到相关记忆。"
    return "\n".join(
        f"[{m.id}]（{m.category}，重要度 {m.importance}）{m.content}" for m in items
    )


@tool
def memory_list(category: str = "", include_inactive: bool = False) -> str:
    """列出用户的长期记忆；category 留空列出全部，传 profile/preference/fact/event/task/procedure 只看某一类；include_inactive=True 时包含已被取代或遗忘的记录"""
    items = list_memories(
        include_inactive=include_inactive,
        category=category.strip().lower() or None,
    )
    if not items:
        return "当前没有记忆。"
    rows = []
    for m in items:
        state = "" if m.status == "active" else f"［{m.status}］"
        subject = f"（主题：{m.subject}）" if m.subject else ""
        rows.append(f"[{m.id}]（{m.category}，重要度 {m.importance}）{state}{m.content}{subject}")
    return "\n".join(rows)


@tool
def memory_update(
    id: str,
    content: str = "",
    category: str = "",
    subject: str = "",
    importance: int = 0,
    confidence: float = -1.0,
) -> str:
    """修正一条已有记忆（按 id）。只传需要修改的字段；content 新正文、category 新类别、subject 新主题、importance 1~5、confidence 0~1；模型或用户纠正错误、补充信息时调用"""
    result = update_memory(
        id,
        content=content or None,
        category=category or None,
        subject=subject or None,
        importance=importance if importance else None,
        confidence=confidence if confidence >= 0 else None,
    )
    return result.message


@tool
def memory_forget(id: str) -> str:
    """忘掉一条长期记忆（按 id）；用户明确要求删除某条记忆，或信息已过时时调用"""
    return forget_memory(id)
