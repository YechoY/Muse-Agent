"""记忆 → 主动任务层的薄连接（离线，独立临时库）。"""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from muse.memory.followup import schedule_memory_followup
from muse.memory.ingest.pipeline import forget_memory, write_memory
from muse.memory.storage.store import SqliteMemoryStore
from muse.proactive.engine import ProactiveEngine
from muse.proactive.store import ProactiveStore


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    d = base / ("followup_" + uuid.uuid4().hex)
    d.mkdir()
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


@pytest.fixture
def memory_store(tmp_path):
    s = SqliteMemoryStore(tmp_path / "memory.db")
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def proactive_store(tmp_path):
    s = ProactiveStore(tmp_path / "proactive.db")
    try:
        yield s
    finally:
        s.close()


def future(hours: int = 24) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).replace(microsecond=0).isoformat()


def test_memory_followup_creates_once_task_and_is_idempotent(memory_store, proactive_store):
    item = write_memory(
        "用户下周三有 Agent 面试，面完需要复盘",
        category="task",
        subject="面试跟进",
        importance=4,
        evidence="用户说：下周三面完记得问我复盘",
        store=memory_store,
    ).item
    engine = ProactiveEngine(proactive_store)
    at = future(48)
    first = schedule_memory_followup(engine, item.id, at=at, memory_store=memory_store)
    assert first["created"] is True
    task = proactive_store.get_task(first["task_id"])
    assert task is not None
    assert task.goal_id == first["goal_id"]
    assert task.handler == "agent"
    assert task.trigger == {"type": "once", "at": at}
    assert task.runs == 0
    assert task.status.value == "pending"
    assert item.content in task.instructions
    assert item.id in task.instructions
    assert proactive_store.get_goal(first["goal_id"]) is not None
    history = memory_store.history(item.id)
    assert any(row["action"] == "followup_scheduled" for row in history)

    again = schedule_memory_followup(engine, item.id, at=at, memory_store=memory_store)
    assert again["created"] is False
    assert again["task_id"] == first["task_id"]
    assert len(proactive_store.list_tasks()) == 1
    assert len(proactive_store.list_goals()) == 1
    assert sum(row["action"] == "followup_scheduled" for row in memory_store.history(item.id)) == 1


def test_followup_rejects_past_missing_and_inactive_memory(memory_store, proactive_store):
    item = write_memory("用户需要周末复盘", category="task", store=memory_store).item
    engine = ProactiveEngine(proactive_store)
    with pytest.raises(ValueError, match="晚于当前"):
        schedule_memory_followup(engine, item.id, at="2000-01-01T00:00:00+00:00", memory_store=memory_store)
    with pytest.raises(ValueError, match="找不到"):
        schedule_memory_followup(engine, "mem_missing", at=future(), memory_store=memory_store)

    forget_memory(item.id, store=memory_store)
    with pytest.raises(ValueError, match="状态"):
        schedule_memory_followup(engine, item.id, at=future(), memory_store=memory_store)
    assert proactive_store.list_tasks() == []


def test_memory_followup_tool_is_registered_with_write_capability():
    from muse.core.capabilities import Capability
    from muse.core.tool import get_specs, has_tool
    from muse.tools import memory as memory_tools

    assert has_tool("memory_followup")
    spec = next(s for s in get_specs() if s["function"]["name"] == "memory_followup")
    assert set(spec["function"]["parameters"]["required"]) == {"memory_id", "at"}
    assert getattr(memory_tools.memory_followup, "__muse_capabilities__") == frozenset({Capability.WRITE})
