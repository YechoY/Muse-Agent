"""记忆工具面：原文可检索、证据写入、纠正、反思、遗忘、隐私与 schema。"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

from muse.memory.ingest.episodes import EpisodeRecorder
from muse.memory.contracts.models import STATUS_ACTIVE, STATUS_EXPIRED, STATUS_INVALIDATED, STATUS_SUPERSEDED
from muse.memory.ingest.service import MemoryService
from muse.memory.storage.store import SqliteMemoryStore
from muse.tools import memory as memory_tools


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    directory = base / ("memory_tool_" + uuid.uuid4().hex)
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


@pytest.fixture
def store(tmp_path):
    s = SqliteMemoryStore(tmp_path / "memory" / "memory.db")
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def wired(store, monkeypatch):
    monkeypatch.setattr(memory_tools, "get_store", lambda: store)
    recorder = EpisodeRecorder(store)
    episode = recorder.ensure_open_episode(
        "s1", started_at="2026-12-22T20:00:00+00:00"
    )
    recorder.append_message(
        episode.id,
        "user",
        "我叫杨金，住在成都，平时喝美式咖啡，不加糖。",
        occurred_at="2026-12-22T20:01:00+00:00",
    )
    return store, recorder, episode


def test_raw_episode_is_searchable_before_extraction(wired):
    _store, _recorder, episode = wired

    text = memory_tools.memory_search("美式咖啡")

    assert "原始对话" in text
    assert episode.id in text
    assert "平时喝美式咖啡" in text
    assert "语义记忆" not in text

    assert "没有找到" in memory_tools.memory_search("美式咖啡", time_range="2026-12-23")
    assert episode.id in memory_tools.memory_search("美式咖啡", time_range="2026-12-22")
    assert "原始对话" in memory_tools.memory_search("美式咖啡", kind="episode")


def test_remember_correct_reflect_and_forget_with_real_evidence(wired):
    store, recorder, _episode = wired

    message = memory_tools.memory_remember(
        "用户喜欢无糖美式咖啡",
        kind="preference",
        subject_key="coffee",
        importance=4,
    )
    assert "已记住" in message
    service = MemoryService(store)
    old = next(m for m in service.list() if m.kind == "preference")
    detail = json.loads(memory_tools.memory_get(old.id))
    assert detail["memory"]["kind"] == "preference"
    assert detail["evidence"][0]["quote"] == "我叫杨金，住在成都，平时喝美式咖啡，不加糖。"
    assert detail["memory"]["source"] == "tool:memory_remember"
    assert old.id in memory_tools.memory_search("美式咖啡")

    recorder.append_message(
        recorder.get_open_episode("s1").id,
        "user",
        "更正一下，我现在喜欢喝拿铁，不喝美式了。",
        occurred_at="2026-12-22T20:05:00+00:00",
    )
    corrected = memory_tools.memory_correct(
        old.id,
        content="用户喜欢拿铁咖啡",
        evidence_quote="我现在喜欢喝拿铁",
    )
    assert "拿铁" in corrected
    old_after = store.get(old.id)
    assert old_after is not None and old_after.status == STATUS_SUPERSEDED
    new = next(
        m
        for m in service.list(include_inactive=True)
        if m.content == "用户喜欢拿铁咖啡" and m.status == STATUS_ACTIVE
    )
    assert new.id != old.id
    assert "拿铁咖啡" in memory_tools.memory_search("拿铁")
    assert "美式咖啡" not in memory_tools.memory_search("拿铁").split("语义记忆", 1)[1].split(
        "原始对话", 1
    )[0]

    reflected = memory_tools.memory_reflect(
        "用户偏好有奶香的咖啡", evidence_ids=new.id, confidence=0.8
    )
    assert "已记住" in reflected
    insight = next(m for m in service.list(kind="insight") if m.content == "用户偏好有奶香的咖啡")
    assert insight.meta.get("derived_from") == [new.id]

    forgotten = memory_tools.memory_forget(new.id)
    assert "已忘记" in forgotten
    assert store.get(new.id).status == STATUS_EXPIRED
    assert store.get(insight.id).status == STATUS_INVALIDATED

    appraisal = memory_tools.memory_reflect(
        "我认为先核对证据再下结论更稳妥", kind="appraisal", importance=3
    )
    assert "已记住" in appraisal
    assert any(m.kind == "appraisal" and m.meta.get("author") == "agent" for m in service.list())


def test_memory_search_returns_compact_card_and_get_returns_full_record(wired):
    store, _recorder, _episode = wired
    tail = "全文结尾才出现的核对标记"
    full = "用户喜欢手冲咖啡，" + ("每次都会记录水温和研磨度。" * 12) + tail
    assert "已记住" in memory_tools.memory_remember(
        full, kind="preference", importance=4
    )
    item = next(m for m in MemoryService(store).list() if m.content == full)

    search = memory_tools.memory_search("手冲咖啡")
    assert item.id in search
    assert "手冲咖啡" in search
    assert "memory_get" in search
    assert tail not in search

    detail = json.loads(memory_tools.memory_get(item.id))
    assert detail["memory"]["content"] == full
    assert detail["evidence"][0]["quote"] == "我叫杨金，住在成都，平时喝美式咖啡，不加糖。"


def test_search_and_get_do_not_leak_private_material(wired):
    store, recorder, episode = wired
    recorder.append_message(
        episode.id,
        "user",
        "私密内容：银行卡尾号是 8848。",
        occurred_at="2026-12-22T20:03:00+00:00",
        sensitivity="private",
    )
    assert "银行卡" not in memory_tools.memory_search("银行卡")
    episode_data = json.loads(memory_tools.memory_get(episode.id))
    assert episode_data["隐藏消息数"] == 1
    assert all(m["sensitivity"] == "normal" for m in episode_data["messages"])
    assert "银行卡" not in json.dumps(episode_data, ensure_ascii=False)

    # normal 的用户原话作证据，但记忆本身被标成 private，也不应进入默认召回。
    message = memory_tools.memory_remember(
        "用户有一张尾号 8848 的银行卡", kind="fact", sensitivity="private"
    )
    assert "已记住" in message
    private_item = next(m for m in MemoryService(store).list() if "银行卡" in m.content)
    assert "银行卡" not in memory_tools.memory_search("银行卡")
    assert "敏感级为 private" in memory_tools.memory_get(private_item.id)


def test_consolidate_and_tool_contracts(wired):
    store, recorder, episode = wired
    assert "已记住" in memory_tools.memory_remember("用户住在成都", kind="identity")
    recorder.seal_episode(episode.id)

    summary = memory_tools.memory_consolidate()
    assert "当前生效 1 条" in summary
    assert "待处理 1" in summary

    from muse.core.capabilities import Capability
    from muse.core.tool import get_specs, has_tool

    expected = {
        "memory_search", "memory_get", "memory_remember", "memory_correct",
        "memory_forget", "memory_reflect", "memory_consolidate", "memory_followup",
        "memory_relationship", "memory_self_model", "memory_procedure_propose",
    }
    assert all(has_tool(name) for name in expected)
    specs = {s["function"]["name"]: s["function"] for s in get_specs()}
    assert specs["memory_search"]["parameters"]["required"] == []
    assert specs["memory_get"]["parameters"]["required"] == ["id"]
    assert specs["memory_correct"]["parameters"]["required"] == ["id"]
    assert specs["memory_remember"]["parameters"]["required"] == ["content"]
    assert specs["memory_search"]["parameters"]["properties"].keys() == {
        "query", "kind", "time_range", "limit"
    }
    assert specs["memory_reflect"]["parameters"]["required"] == ["content"]
    assert "evidence_ids" in specs["memory_reflect"]["parameters"]["properties"]
    assert "entity_key" in specs["memory_remember"]["parameters"]["properties"]
    assert "entity_key" in specs["memory_correct"]["parameters"]["properties"]
    assert "entity_key" in specs["memory_reflect"]["parameters"]["properties"]
    assert specs["memory_relationship"]["parameters"]["required"] == ["entity_key"]

    capabilities = {
        name: getattr(getattr(memory_tools, name), "__muse_capabilities__")
        for name in expected
    }
    assert capabilities["memory_search"] == frozenset({Capability.READ})
    assert capabilities["memory_get"] == frozenset({Capability.READ})
    assert capabilities["memory_remember"] == frozenset({Capability.MEMORY_WRITE})
    assert capabilities["memory_correct"] == frozenset({Capability.MEMORY_WRITE})
    assert capabilities["memory_reflect"] == frozenset({Capability.MEMORY_WRITE})
    assert capabilities["memory_forget"] == frozenset({Capability.MEMORY_WRITE})
    assert capabilities["memory_consolidate"] == frozenset({Capability.MEMORY_WRITE})
    assert capabilities["memory_followup"] == frozenset({Capability.WRITE})
    assert capabilities["memory_relationship"] == frozenset({Capability.READ})
    assert capabilities["memory_self_model"] == frozenset({Capability.READ})
    assert capabilities["memory_procedure_propose"] == frozenset({Capability.MEMORY_WRITE})


def test_tool_argument_errors_are_messages_not_crashes(wired):
    _store, _recorder, _episode = wired
    assert "参数有误" in memory_tools.memory_search(query="x", time_range="2026-12-23..2026-12-22")
    assert "limit" in memory_tools.memory_search(query="x", limit=0)
    assert "kind" in memory_tools.memory_search(query="x", kind="not-a-kind")
    assert "没有找到" in memory_tools.memory_get("mem_missing")
