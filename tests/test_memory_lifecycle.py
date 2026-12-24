"""v3 记忆：证据、有效期、冲突更新、反思与遗忘传播（全部离线）。"""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from muse.memory.contracts.models import MemoryItem
from muse.memory.ingest.pipeline import (
    expire_due,
    forget_memory,
    list_memories,
    memory_history,
    update_memory,
    write_memory,
)
from muse.memory.recall import (
    build_memory_prompt,
    recall_memories,
    render_memories,
)
from muse.memory.evolution.reflection import (
    consolidate_memories,
    create_reflection,
    memory_stats,
)
from muse.memory.storage.store import SqliteMemoryStore


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    d = base / ("v3_" + uuid.uuid4().hex)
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
def store(tmp_path):
    s = SqliteMemoryStore(tmp_path / "memory" / "memory.db")
    try:
        yield s
    finally:
        s.close()


def later(iso: str, seconds: int = 1) -> str:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return (dt + timedelta(seconds=seconds)).isoformat()


def test_evidence_ttl_and_access_count_persist(tmp_path, store):
    r = write_memory(
        "用户喜欢喝黑咖啡",
        category="preference",
        importance=4,
        confidence=0.9,
        evidence="用户原话：我只喝黑咖啡",
        ttl_days=30,
        store=store,
    )
    item = store.get(r.item.id)
    assert item.evidence == "用户原话：我只喝黑咖啡"
    assert item.expires_at and item.expires_at.endswith("+00:00")
    assert item.access_count == 0

    # 重新打开文件仍是同样的字段（不是只在 dataclass 默认值里）
    again = SqliteMemoryStore(store.path)
    try:
        reloaded = again.get(r.item.id)
        assert reloaded.evidence == item.evidence
        assert reloaded.expires_at == item.expires_at
        assert reloaded.access_count == 0
    finally:
        again.close()

    recall_memories("黑咖啡", store=store)
    recall_memories("黑咖啡", store=store)
    assert store.get(r.item.id).access_count == 2
    assert store.get(r.item.id).last_used_at is not None


def test_ttl_expiry_hides_from_recall_and_records_history(store):
    r = write_memory("用户下周去北京出差", category="event", evidence="用户原话：下周去北京", ttl_days=1, store=store)
    assert r.item.expires_at
    expired = expire_due(store=store, now=later(r.item.expires_at))
    assert [x.id for x in expired] == [r.item.id]
    got = store.get(r.item.id)
    assert got.status == "expired"
    assert list_memories(store=store) == []
    assert recall_memories("去北京出差", store=store) == []
    assert build_memory_prompt("去北京", store=store) == ""
    actions = [h["action"] for h in memory_history(r.item.id, store=store)]
    assert actions == ["created", "expired"]


def test_conflict_keeps_old_value_evidence_and_replaces_active(store):
    old = write_memory(
        "用户住在上海", category="profile", subject="所在城市",
        evidence="2026-03 用户原话：我住上海", store=store,
    )
    new = write_memory(
        "用户住在杭州", category="profile", subject="所在城市",
        evidence="2026-12 用户原话：我搬到杭州了", store=store,
    )
    old_item = store.get(old.item.id)
    assert old_item.status == "superseded"
    assert old_item.superseded_by == new.item.id
    assert old_item.evidence == "2026-03 用户原话：我住上海"
    assert store.get(new.item.id).evidence == "2026-12 用户原话：我搬到杭州了"
    assert [m.content for m in recall_memories("我住哪", store=store)] == ["用户住在杭州"]
    hist = memory_history(old.item.id, store=store)
    assert [h["action"] for h in hist] == ["created", "superseded"]
    assert new.item.id in hist[-1]["reason"]


def test_update_evidence_ttl_and_new_subject_conflict(store):
    city = write_memory("用户住在上海", category="profile", subject="所在城市", store=store)
    coffee = write_memory("用户喜欢喝咖啡", category="preference", store=store)
    u = update_memory(
        coffee.item.id, subject="所在城市", evidence="用户原话：我住址只写一个城市",
        ttl_days=7, importance=4, store=store,
    )
    assert u.action == "updated"
    assert store.get(city.item.id).status == "superseded"
    assert store.get(city.item.id).superseded_by == coffee.item.id
    assert store.get(coffee.item.id).evidence == "用户原话：我住址只写一个城市"
    assert store.get(coffee.item.id).expires_at
    assert store.get(coffee.item.id).importance == 4

    cleared = update_memory(coffee.item.id, ttl_days=-1, store=store)
    assert cleared.action == "updated"
    assert store.get(coffee.item.id).expires_at is None
    with pytest.raises(ValueError):
        update_memory(coffee.item.id, ttl_days=0, store=store)


def test_reflection_requires_active_evidence_and_is_grounded(store):
    a = write_memory("用户偏向简洁但有依据的回答", category="preference", evidence="用户原话：别绕弯，给依据", store=store)
    b = write_memory("用户维护 Muse-Agent 项目", category="fact", evidence="用户原话：项目叫 Muse-Agent", store=store)

    with pytest.raises(ValueError, match="至少一个依据"):
        create_reflection("用户偏好确定性的回答", [], store=store)
    with pytest.raises(ValueError, match="不存在、已遗忘或已过期"):
        create_reflection("用户偏好确定性的回答", [a.item.id, "mem_missing"], store=store)

    ref = create_reflection(
        "用户偏好有出处、可核验的回答",
        [a.item.id, b.item.id],
        store=store,
    )
    assert ref.action == "added"
    assert ref.item.category == "reflection"
    assert ref.item.meta["derived_from"] == [a.item.id, b.item.id]
    assert a.item.content in ref.item.evidence and b.item.content in ref.item.evidence
    hits = recall_memories("用户偏好什么样的回答", top_k=5, store=store)
    assert ref.item.id in {m.id for m in hits}
    assert "reflection" in render_memories([ref.item])


def test_forget_propagates_to_reflections_recursively(store):
    source = write_memory("用户非常在意隐私边界", category="profile", evidence="用户原话：别乱记", store=store)
    r1 = create_reflection("用户需要可控的记忆删除能力", [source.item.id], store=store)
    r2 = create_reflection("用户重视隐私的需求可以转化为产品设计", [r1.item.id], store=store)
    msg = forget_memory(source.item.id, store=store)
    assert "已忘记" in msg and "连带失效 2 条" in msg
    assert store.get(source.item.id).status == "expired"
    assert store.get(r1.item.id).status == "invalidated"
    assert store.get(r2.item.id).status == "invalidated"
    assert store.get(r1.item.id).meta["invalidated_reason"]
    assert [h["action"] for h in memory_history(r1.item.id, store=store)] == ["created", "invalidated"]
    assert list_memories(store=store) == []
    assert recall_memories("隐私", store=store) == []


def test_ttl_expiry_propagates_to_reflection(store):
    source = write_memory("用户这周在准备面试", category="event", evidence="用户原话：这周有面试", ttl_days=1, store=store)
    ref = create_reflection("用户最近在准备面试", [source.item.id], store=store)
    expire_due(store=store, now=later(source.item.expires_at))
    assert store.get(source.item.id).status == "expired"
    assert store.get(ref.item.id).status == "invalidated"


def test_stats_and_consolidate_expire_and_clean_orphans(store):
    a = write_memory("有证据且将过期", evidence="用户原话", confidence=0.9, ttl_days=1, store=store)
    b = write_memory("低置信度缺少依据", confidence=0.3, store=store)
    stats = memory_stats(store=store)
    assert stats["active"] == 2
    assert stats["with_evidence"] == 1
    assert stats["evidence_coverage"] == 0.5
    assert a.item.id in stats["expiring_soon"]
    assert b.item.id in stats["need_review"]

    orphan = write_memory(
        "没有可用依据的旧反思", category="reflection", evidence="旧版本",
        meta={"derived_from": ["mem_missing"]}, store=store,
    )
    result = consolidate_memories(store=store, )
    assert orphan.item.id in result["invalidated_orphans"]
    assert store.get(orphan.item.id).status == "invalidated"
    # 用未来时间再结算一次到期
    expired = expire_due(store=store, now=later(a.item.expires_at))
    assert [x.id for x in expired] == [a.item.id]
    assert store.get(a.item.id).status == "expired"
    stats2 = memory_stats(store=store)
    assert stats2["active"] == 1 and stats2["active"] == 1


def test_consolidate_invalidates_reflection_when_any_evidence_is_unusable(store):
    live = write_memory("用户喜欢可核验的证据", evidence="用户原话", store=store)
    missing = "mem_already_deleted"
    partial = write_memory(
        "依据只剩一半的旧反思", category="reflection", evidence="旧证据",
        meta={"derived_from": [live.item.id, missing]}, store=store,
    )
    downstream = create_reflection(
        "依赖旧反思的下游归纳", [partial.item.id], store=store,
    )

    result = consolidate_memories(store=store)

    assert partial.item.id in result["invalidated_orphans"]
    assert downstream.item.id in result["invalidated_orphans"]
    assert store.get(live.item.id).status == "active"
    assert store.get(partial.item.id).status == "invalidated"
    assert store.get(downstream.item.id).status == "invalidated"
    assert store.get(partial.item.id).meta["invalidated_reason"] == "evidence_missing_or_inactive"
    assert [h["action"] for h in memory_history(partial.item.id, store=store)] == [
        "created", "invalidated",
    ]


def test_tool_contract_roundtrip(store, monkeypatch):
    import json

    from muse.memory.ingest.episodes import EpisodeRecorder
    from muse.memory.ingest.service import MemoryService
    from muse.tools import memory as tools_mem

    monkeypatch.setattr(tools_mem, "get_store", lambda: store)
    recorder = EpisodeRecorder(store)
    episode = recorder.ensure_open_episode(
        "s1", started_at="2026-12-22T20:00:00+00:00"
    )
    recorder.append_message(
        episode.id,
        "user",
        "早上必须先来一杯美式咖啡。",
        occurred_at="2026-12-22T20:01:00+00:00",
    )
    msg = tools_mem.memory_remember(
        "用户喜欢喝美式咖啡", kind="preference", subject_key="coffee", importance=4,
        confidence=0.9,
    )
    assert "已记住" in msg
    item = next(m for m in MemoryService(store).list() if m.kind == "preference")
    detail = json.loads(tools_mem.memory_get(item.id))
    assert detail["evidence"][0]["quote"] == "早上必须先来一杯美式咖啡。"
    assert detail["memory"]["access_count"] == 0
    assert item.id in tools_mem.memory_search("美式咖啡")

    refl = tools_mem.memory_reflect(
        "用户偏好有明确来源的咖啡相关记忆", evidence_ids=item.id
    )
    assert "已记住" in refl
    summary = tools_mem.memory_consolidate()
    assert "当前生效 2 条" in summary
    assert "未完成抽取任务" in summary
