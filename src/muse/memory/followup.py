"""把一条尚未闭环的记忆交给主动引擎，生成一次性的跟进提醒。

这是「记忆层 → 主动任务层」的薄连接：记忆保留事实和证据，主动层只保存
何时检查、检查什么。两者仍可独立替换和单独测试。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from muse.memory.contracts.models import STATUS_ACTIVE, MemoryStore
from muse.memory.storage.store import get_store
from muse.proactive.engine import ProactiveEngine
from muse.proactive.models import Task, iso_time, parse_time


def _task_summary(task: Task) -> dict[str, Any]:
    status = getattr(task.status, "value", task.status)
    return {
        "task_id": task.id,
        "goal_id": task.goal_id,
        "title": task.title,
        "next_run_at": task.next_run_at,
        "status": status,
        "idempotency_key": task.idempotency_key,
    }


def schedule_memory_followup(
    engine: ProactiveEngine,
    memory_id: str,
    *,
    at: str,
    title: str | None = None,
    instructions: str | None = None,
    approval_policy: str = "default",
    scope: str = "default",
    memory_store: MemoryStore | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """为一条 active 记忆安排一次一次性任务。

    相同 ``memory_id + at`` 重复调用返回已有任务，不重复创建 Goal/Task。
    主动任务的实际执行仍受主动层的能力策略与审批约束。
    """
    memories = memory_store or get_store()
    item = memories.get(memory_id)
    if item is None or item.scope != scope:
        raise ValueError(f"找不到这条记忆：{memory_id}")
    if item.status != STATUS_ACTIVE:
        raise ValueError(f"记忆 {memory_id} 当前状态为 {item.status}，不能安排跟进")

    when = parse_time(at)
    if when is None:
        raise ValueError("at 必须是 ISO-8601 时间，例如 2026-12-25T09:00:00+08:00")
    now = datetime.now(timezone.utc)
    if when <= now:
        raise ValueError("跟进时间必须晚于当前时间")

    when_iso = iso_time(when)
    key = idempotency_key or f"memory-followup:{item.id}:{when_iso}"
    existing = engine.store.get_task_by_idempotency(key)
    if existing is not None:
        summary = _task_summary(existing)
        summary["created"] = False
        return summary

    short = (item.content or "").replace("\n", " ").strip()
    if len(short) > 42:
        short = short[:42] + "…"
    task_title = (title or "").strip() or f"跟进：{short or memory_id}"
    prompt = (instructions or "").strip() or (
        "这是一次基于长期记忆的主动跟进，不是用户刚刚发来的新请求。\n"
        f"记忆 id：{item.id}\n"
        f"记录内容：{item.content}\n"
        f"证据：{item.evidence or '（原始记录未附摘录）'}\n"
        f"用户主题：{item.subject or '无'}\n"
        "请先核对这条记忆是否仍然有效、相关事项是否已有最新进展，再给用户一条简短、"
        "具体、可执行的提醒或询问。不要假设事情已经完成；无法确认就明确说需要用户确认。"
    )
    goal = engine.create_goal(
        f"记忆跟进：{short or item.id}",
        f"来自记忆 {item.id}（scope={scope}）的一次性跟进。",
    )
    task = engine.create_task(
        goal.id,
        task_title,
        prompt,
        trigger={"type": "once", "at": when_iso},
        handler="agent",
        approval_policy=approval_policy,
        max_runs=1,
        idempotency_key=key,
    )
    memories.add_history(
        item.id,
        "followup_scheduled",
        after=task.id,
        reason=f"at={when_iso}",
    )
    summary = _task_summary(task)
    summary["created"] = True
    return summary
