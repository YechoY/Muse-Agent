"""记忆工具：让模型自己决定记住什么、纠正什么、忘记什么。

工具参数只用 str/int/float/bool 这类简单类型（tool.py 的 schema 生成只支持基础类型）。
"""

import json

from muse.core.capabilities import Capability
from muse.core.tool import tool
from muse.memory.pipeline import (
    expire_due,
    forget_memory,
    list_memories,
    update_memory,
    write_memory,
)
from muse.memory.recall import recall_memories
from muse.memory.reflection import consolidate_memories, create_reflection
from muse.memory.store import get_store


@tool(capabilities=(Capability.MEMORY_WRITE,))
def remember(
    content: str,
    category: str = "fact",
    subject: str = "",
    importance: int = 3,
    confidence: float = 0.8,
    evidence: str = "",
    ttl_days: int = 0,
) -> str:
    """记住一条关于用户的长期事实。content 用一句完整的话（如「用户住在上海」）；category 可选 profile/preference/fact/event/task/procedure/reflection；subject 是单值主题键（如「所在城市」），同一 subject 的新值会取代旧值，不要给可并存的多条信息共用同一 subject；importance 1~5；confidence 0~1；evidence 填支撑这条记忆的用户原话/对话摘录；ttl_days>0 表示多少天后过期，0 为默认长期保存；不确定或推测的信息不要写成高置信事实"""
    if ttl_days < 0:
        return "ttl_days 必须 >= 0（0 表示不过期）"
    result = write_memory(
        content,
        category=category,
        subject=subject or None,
        importance=importance,
        confidence=confidence,
        evidence=evidence,
        ttl_days=ttl_days or None,
        source="tool:remember",
    )
    return result.message


@tool(capabilities=(Capability.READ,))
def memory_recall(query: str = "", top_k: int = 8) -> str:
    """按需查找关于用户的长期记忆；query 是要查找的关键词或问题，top_k 为返回条数（1-20）；查前先回忆，不要把没查到的内容说成记忆"""
    if not 1 <= top_k <= 20:
        return "top_k 必须在 1 到 20 之间"
    items = recall_memories(query, top_k=top_k, touch=False)
    if not items:
        return "没有找到相关记忆。"
    lines = []
    for m in items:
        subject = f"（主题：{m.subject}）" if m.subject else ""
        lines.append(f"[{m.id}]（{m.category}，重要度 {m.importance}，置信度 {m.confidence}）{m.content}{subject}")
    return "\n".join(lines)


@tool(capabilities=(Capability.READ,))
def memory_get(id: str) -> str:
    """查看一条记忆的完整记录（包括证据 evidence、来源、有效期、访问次数、状态与变更历史）；需要核对依据/来源时调用"""
    store = get_store()
    expire_due(store=store)
    item = store.get_scoped(id, "default") if hasattr(store, "get_scoped") else store.get(id)
    if item is None:
        return f"没有找到这条记忆：{id}"
    history = store.history(id)
    return json.dumps(
        {"memory": item.to_dict(), "history": history[-30:]},
        ensure_ascii=False,
        indent=2,
    )


@tool(capabilities=(Capability.READ,))
def memory_list(category: str = "", include_inactive: bool = False) -> str:
    """列出用户的长期记忆；category 留空列出全部，可按类别筛选（profile/preference/fact/event/task/procedure/reflection）；include_inactive=True 时包含已被取代、到期、遗忘或失效的记录"""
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
        expiry = f"｜到期：{m.expires_at[:10]}" if m.expires_at else ""
        rows.append(
            f"[{m.id}]（{m.category}，重要度 {m.importance}，置信度 {m.confidence}）"
            f"{state}{m.content}{subject}{expiry}"
        )
    return "\n".join(rows)


@tool(capabilities=(Capability.MEMORY_WRITE,))
def memory_update(
    id: str,
    content: str = "",
    category: str = "",
    subject: str = "",
    importance: int = 0,
    confidence: float = -1.0,
    evidence: str = "",
    ttl_days: int = 0,
) -> str:
    """修正一条已有记忆（按 id）。只传需要修改的字段；content 新正文、category 新类别、subject 新主题、importance 1~5、confidence 0~1、evidence 补依据、ttl_days>0 设置多少天后过期 / -1 取消过期 / 0 不修改；模型或用户纠正错误、补充信息时调用"""
    result = update_memory(
        id,
        content=content or None,
        category=category or None,
        subject=subject or None,
        importance=importance or None,
        confidence=confidence if confidence >= 0 else None,
        evidence=evidence if evidence else None,
        ttl_days=ttl_days or None,
    )
    return result.message


@tool(capabilities=(Capability.MEMORY_WRITE,))
def memory_forget(id: str) -> str:
    """忘掉一条长期记忆（按 id）；用户明确要求删除某条记忆，或信息已过时时调用；依赖它的反思/归纳会被自动标记失效"""
    return forget_memory(id)


@tool(capabilities=(Capability.MEMORY_WRITE,))
def memory_reflect(
    content: str,
    evidence_ids: str,
    importance: int = 4,
    confidence: float = 0.75,
    subject: str = "",
) -> str:
    """基于已有生效记忆写一条反思/归纳（category=reflection）；content 是归纳判断（如「用户偏好简洁、有出处的回答」）；evidence_ids 必须给出支撑它的记忆 id，多个用逗号分隔，不允许凭空反思；importance 1~5；confidence 0~1；之后任一依据被遗忘或过期，这条反思自动失效"""
    try:
        result = create_reflection(
            content,
            evidence_ids,
            importance=importance,
            confidence=confidence,
            subject=subject or None,
        )
    except ValueError as exc:
        return f"反思未写入：{exc}"
    return result.message


@tool(capabilities=(Capability.MEMORY_WRITE,))
def memory_consolidate() -> str:
    """整理记忆：结算已到期条目、清理证据已失效的孤儿反思，并返回当前记忆体检摘要（生效数量、证据覆盖率、即将过期、待复核）；用户让你反思/整理记忆、或不确定前期记忆是否仍有效时调用"""
    result = consolidate_memories()
    stats = result["stats"]
    expired = result["expired"]
    orphans = result["invalidated_orphans"]
    pieces = [
        f"整理完成：本次到期 {len(expired)} 条，清理孤儿反思 {len(orphans)} 条。",
        f"当前生效 {stats['active']} 条（证据覆盖 {stats['with_evidence']}/{stats['active']}，"
        f"{stats['evidence_coverage'] * 100:.0f}%）。",
    ]
    if stats["expiring_soon"]:
        pieces.append("7 天内将过期：" + "、".join(stats["expiring_soon"]))
    if stats["need_review"]:
        pieces.append("待复核（缺证据或置信度低）：" + "、".join(stats["need_review"][:10]))
    return " ".join(pieces)


@tool(capabilities=(Capability.WRITE,))
def memory_followup(
    memory_id: str,
    at: str,
    title: str = "",
    instructions: str = "",
    approval_policy: str = "default",
) -> str:
    """为一条尚未闭环的长期记忆安排一次主动跟进提醒（例如「下周问用户面试结果」）。memory_id 是已有生效记忆的 id；at 是未来的 ISO-8601 时间（如 2026-12-25T09:00:00+08:00）；title/instructions 可选；任务会在主动引擎下一次 tick 时到期，实际执行仍受审批策略约束。"""
    from muse.memory.followup import schedule_memory_followup
    from muse.proactive.runtime import build_engine

    engine = build_engine()
    try:
        try:
            result = schedule_memory_followup(
                engine,
                memory_id,
                at=at,
                title=title or None,
                instructions=instructions or None,
                approval_policy=approval_policy,
            )
        except ValueError as exc:
            return f"未安排跟进：{exc}"
        state = "已创建" if result["created"] else "已存在"
        return (
            f"{state}跟进任务 {result['task_id']}（goal={result['goal_id']}，"
            f"下次运行：{result['next_run_at']}，状态：{result['status']}）。"
            "用 muse-proactive tick 到点运行，用 muse-proactive inbox 查看通知。"
        )
    finally:
        engine.store.close()
