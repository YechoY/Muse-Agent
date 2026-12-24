"""记忆系统单测：契约 / SQLite 存储 / 写入管线 / 召回 / 工具 / 向量融合，全部不联网。

每个测试用独立临时 SQLite 文件，不碰真实 data/memory。
"""

import shutil
import uuid
from pathlib import Path

import pytest

from muse.memory.contracts.models import MemoryItem, new_id
from muse.memory.ingest.pipeline import (
    forget_memory,
    list_memories,
    memory_history,
    update_memory,
    write_memory,
)
from muse.memory.recall import (
    build_memory_prompt,
    recall_memories,
    recall_profile,
    render_memories,
)
from muse.memory.storage.store import SqliteMemoryStore


@pytest.fixture
def tmp_path():
    """临时目录放在 tests/_tmp 下，避免某些环境下系统 Temp 不可读的问题"""
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    d = base / uuid.uuid4().hex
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


# ---------------- 契约 ----------------

def test_ids_are_unique():
    assert len({new_id() for _ in range(200)}) == 200


def test_defaults_and_contract_fields():
    item = MemoryItem(id="mem_x", content="用户住在上海")
    assert item.scope == "default" and item.category == "fact"
    assert item.status == "active" and item.importance == 3 and item.confidence == 0.8
    assert item.created_at == item.updated_at and item.superseded_by is None
    assert item.to_dict()["content"] == "用户住在上海"


def test_from_dict_ignores_unknown_and_parses_meta():
    item = MemoryItem.from_dict({"id": "m1", "content": "x", "meta": '{"emotion": "calm"}', "legacy": 1})
    assert item.id == "m1" and item.meta == {"emotion": "calm"}


# ---------------- 写入管线 ----------------

def test_add_new_memory(store):
    r = write_memory("用户住在上海", category="profile", subject="所在城市", importance=5, store=store)
    assert r.action == "added" and r.item.status == "active"
    items = store.list(include_inactive=True, scope="default")
    assert len(items) == 1 and items[0].content == "用户住在上海"
    assert items[0].importance == 5 and items[0].subject == "所在城市"


def test_duplicate_write_is_unchanged(store):
    r1 = write_memory("用户喜欢喝美式咖啡", store=store)
    r2 = write_memory("用户喜欢喝美式咖啡", store=store)
    assert r1.action == "added" and r2.action == "unchanged"
    assert len(store.list(include_inactive=True)) == 1


def test_same_subject_new_value_supersedes_old(store):
    r1 = write_memory("用户住在上海", category="profile", subject="所在城市", store=store)
    r2 = write_memory("用户住在杭州", category="profile", subject="所在城市", store=store)
    assert r2.action == "added" and r2.item.id != r1.item.id
    old = store.get(r1.item.id)
    assert old.status == "superseded" and old.superseded_by == r2.item.id
    assert [m.content for m in list_memories(category="profile", store=store)] == ["用户住在杭州"]
    active = store.list(include_inactive=True)
    assert len(active) == 2


def test_supersede_keeps_history(store):
    r1 = write_memory("用户住在上海", category="profile", subject="所在城市", store=store)
    r2 = write_memory("用户住在杭州", category="profile", subject="所在城市", store=store)
    actions = [h["action"] for h in memory_history(r1.item.id, store=store)]
    assert actions == ["created", "superseded"]
    old_hist = memory_history(r1.item.id, store=store)[-1]
    assert old_hist["before"] == "用户住在上海"
    assert r2.item.id in (old_hist["reason"] or "")


def test_different_subject_same_text_deduped(store):
    write_memory("用户住在上海", category="profile", subject="所在城市", store=store)
    r = write_memory("用户住在上海", subject="城市", store=store)
    assert r.action == "unchanged"
    assert len(store.list(include_inactive=True)) == 1


def test_empty_content_rejected(store):
    with pytest.raises(ValueError):
        write_memory("   ", store=store)


@pytest.mark.parametrize("kwargs", [
    {"category": "unknown"},
    {"importance": 0},
    {"importance": 6},
    {"confidence": 1.1},
    {"scope": ""},
])
def test_validation_rejects_bad_input(store, kwargs):
    with pytest.raises(ValueError):
        write_memory("一条事实", store=store, **kwargs)


def test_normalization_trims_and_collapses_whitespace(store):
    r = write_memory("  用户  住在\n上海 ", subject="  所在  城市 ", store=store)
    assert r.item.content == "用户 住在 上海" and r.item.subject == "所在 城市"


def test_scope_isolation(store):
    write_memory("用户住在上海", scope="alice", store=store)
    write_memory("用户住在北京", scope="bob", store=store)
    assert [m.content for m in list_memories(scope="alice", store=store)] == ["用户住在上海"]
    assert [m.content for m in list_memories(scope="bob", store=store)] == ["用户住在北京"]
    assert [m.content for m in recall_memories("住在哪", scope="alice", store=store)] == ["用户住在上海"]


def test_update_fields_and_history(store):
    r = write_memory("用户住在上海", category="profile", subject="所在城市", importance=5, store=store)
    u = update_memory(r.item.id, content="用户目前住在上海浦东", importance=4, store=store)
    assert u.action == "updated"
    item = store.get(r.item.id)
    assert item.content == "用户目前住在上海浦东" and item.importance == 4
    fields = {h["field"]: (h["before"], h["after"]) for h in memory_history(r.item.id, store=store) if h["action"] == "updated"}
    assert fields["content"] == ("用户住在上海", "用户目前住在上海浦东")
    assert fields["importance"] == ("5", "4")


def test_update_missing_returns_notice(store):
    r = update_memory("mem_missing", importance=2, store=store)
    assert r.action == "unchanged" and "没有找到" in r.message


def test_update_expired_rejected(store):
    r = write_memory("用户住在上海", store=store)
    forget_memory(r.item.id, store=store)
    assert update_memory(r.item.id, importance=2, store=store).action == "unchanged"


def test_forget_marks_expired_and_hides(store):
    r = write_memory("用户住在上海", store=store)
    msg = forget_memory(r.item.id, store=store)
    assert "已忘记" in msg
    assert list_memories(store=store) == []
    all_items = store.list(include_inactive=True)
    assert len(all_items) == 1 and all_items[0].status == "expired"
    assert [h["action"] for h in memory_history(r.item.id, store=store)] == ["created", "expired"]


def test_forget_missing_returns_notice(store):
    assert "没有找到" in forget_memory("mem_missing", store=store)


def test_forget_then_remember_is_new_active(store):
    r1 = write_memory("用户住在上海", store=store)
    forget_memory(r1.item.id, store=store)
    r2 = write_memory("用户住在上海", store=store)
    assert r2.action == "added"
    active = store.list(store=store) if False else store.list()
    assert len(active) == 1 and active[0].id == r2.item.id


# ---------------- 召回 ----------------

def test_recall_by_query_finds_relevant_memory(store):
    for c in [
        "用户喜欢喝美式咖啡", "用户在找 agent 开发实习", "用户养了一只叫团子的猫",
        "用户擅长的编程语言是 Python", "用户最近在读三国演义", "用户不吃香菜",
    ]:
        write_memory(c, store=store)
    assert recall_memories("我喜欢喝什么咖啡", store=store)[0].content == "用户喜欢喝美式咖啡"
    assert recall_memories("我的猫叫什么", store=store)[0].content == "用户养了一只叫团子的猫"


def test_recall_never_returns_inactive(store):
    r1 = write_memory("用户住在上海", subject="所在城市", store=store)
    r2 = write_memory("用户住在杭州", subject="所在城市", store=store)
    results = recall_memories("我住在哪个城市", top_k=10, store=store)
    assert [m.content for m in results] == ["用户住在杭州"]
    assert r1.item.id not in {m.id for m in results}
    assert store.get(r1.item.id).status == "superseded"
    assert r2.item.id in {m.id for m in results}


def test_recall_falls_back_to_priority_without_hits(store):
    write_memory("低重要度事实", importance=1, store=store)
    write_memory("高重要度事实", importance=5, store=store)
    results = recall_memories("完全无关的查询zzz", top_k=2, store=store)
    assert [m.content for m in results] == ["高重要度事实", "低重要度事实"]


def test_recall_touches_last_used(store):
    r = write_memory("用户喜欢喝美式咖啡", store=store)
    assert store.get(r.item.id).last_used_at is None
    recall_memories("咖啡", store=store)
    assert store.get(r.item.id).last_used_at is not None


def test_profile_contains_important_profile_and_preference_only(store):
    write_memory("用户住在上海", category="profile", importance=5, store=store)
    write_memory("用户喜欢简洁回答", category="preference", importance=4, store=store)
    write_memory("用户喜欢吃甜食", category="preference", importance=2, store=store)
    write_memory("用户是学生", category="fact", importance=5, store=store)
    profile = recall_profile(store=store)
    assert {m.content for m in profile} == {"用户住在上海", "用户喜欢简洁回答"}


def test_profile_top_n_limit(store):
    for i in range(8):
        write_memory(f"用户画像条目 {i}", category="profile", importance=5, store=store)
    assert len(recall_profile(top_n=3, store=store)) == 3


def test_build_memory_prompt_empty(store):
    assert build_memory_prompt("任何", store=store) == ""


def test_build_memory_prompt_injects_profile_and_relevant(store):
    write_memory("用户住在上海", category="profile", importance=5, store=store)
    write_memory("用户喜欢喝美式咖啡", store=store)
    write_memory("用户养了只叫团子的猫", store=store)
    prompt = build_memory_prompt("我平时喝什么咖啡", store=store)
    assert "长期记忆" in prompt
    assert "用户住在上海" in prompt and "用户喜欢喝美式咖啡" in prompt
    assert "团子" not in prompt


def test_build_memory_prompt_omits_expired(store):
    r = write_memory("用户住在上海", store=store)
    forget_memory(r.item.id, store=store)
    assert build_memory_prompt("我住在哪", store=store) == ""


def test_render_marks_category_and_subject():
    text = render_memories([MemoryItem(id="mem_a", content="用户喜欢篮球", category="preference", subject="爱好", importance=4)])
    assert "preference" in text and "主题：爱好" in text and "用户喜欢篮球" in text


def test_recall_vector_fusion_and_cosine(store):
    # 向量检索：用一个确定性假 embedder 给咖啡条目高分、给其他条目低分
    a = write_memory("用户喜欢喝美式咖啡", store=store)
    b = write_memory("用户养了一只叫团子的猫", store=store)
    vectors = {"用户喜欢喝美式咖啡": [1.0, 0.0, 0.0], "用户养了一只叫团子的猫": [0.0, 1.0, 0.0]}
    for item in (a.item, b.item):
        store.put_embedding(item.id, "fake", vectors[item.content])

    class FakeEmbedder:
        model = "fake"

        def __call__(self, texts):
            return [[0.9, 0.1, 0.0] for _ in texts]

    results = recall_memories("我想喝点热的", top_k=2, store=store, embedder=FakeEmbedder())
    assert results[0].id == a.item.id
    assert {m.id for m in results} == {a.item.id, b.item.id}


def test_recall_embedder_failure_falls_back_to_fts(store):
    write_memory("用户喜欢喝美式咖啡", store=store)

    class BrokenEmbedder:
        model = "broken"

        def __call__(self, texts):
            raise RuntimeError("network down")

    results = recall_memories("咖啡", store=store, embedder=BrokenEmbedder())
    assert [m.content for m in results] == ["用户喜欢喝美式咖啡"]


def test_update_content_invalidates_embedding(store):
    r = write_memory("用户喜欢喝美式咖啡", store=store)
    store.put_embedding(r.item.id, "fake", [1.0, 0.0])
    update_memory(r.item.id, content="用户改喝茶", store=store)
    assert store.get_embedding(r.item.id, "fake") is None


def test_transaction_rolls_back_all(store):
    try:
        with store.transaction():
            write_memory("用户住在上海", store=store)
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert store.list(include_inactive=True) == []


# ---------------- 工具 ----------------

def test_tool_remember_search_correct_forget(store, monkeypatch):
    """工具只通过 v4 证据链操作：记住、检索、纠正、忘记。"""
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
        "我住在上海，所在城市是上海。",
        occurred_at="2026-12-22T20:01:00+00:00",
    )

    msg = tools_mem.memory_remember(
        "用户住在上海", kind="identity", subject_key="city", importance=5
    )
    assert "已记住" in msg and "mem_" in msg
    item = next(m for m in MemoryService(store).list() if m.kind == "identity")
    detail = json.loads(tools_mem.memory_get(item.id))
    assert detail["memory"]["access_count"] == 0
    assert detail["evidence"][0]["quote"] == "我住在上海，所在城市是上海。"
    assert item.id in tools_mem.memory_search("上海")

    recorder.append_message(
        episode.id,
        "user",
        "更正一下，我搬去杭州了。",
        occurred_at="2026-12-22T20:02:00+00:00",
    )
    corrected = tools_mem.memory_correct(
        item.id, content="用户住在杭州", evidence_quote="我搬去杭州了"
    )
    assert "杭州" in corrected
    new = next(
        m for m in MemoryService(store).list() if m.content == "用户住在杭州"
    )
    assert new.id in tools_mem.memory_search("杭州")
    assert "已忘记" in tools_mem.memory_forget(new.id)
    assert "杭州" not in tools_mem.memory_search("杭州").split("原始对话", 1)[0]


def test_tool_schema_generation_has_new_fields():
    from muse.tools import memory as tools_mem

    for name in [
        "memory_search", "memory_get", "memory_remember", "memory_correct",
        "memory_forget", "memory_reflect", "memory_consolidate", "memory_followup",
    ]:
        assert callable(getattr(tools_mem, name))
    from muse.core.tool import get_specs

    specs = {s["function"]["name"]: s["function"] for s in get_specs()}
    assert set(specs["memory_remember"]["parameters"]["properties"]) == {
        "content", "kind", "subject_key", "importance", "confidence",
        "evidence_quote", "ttl_days", "expires_at", "sensitivity", "entity_key",
    }
    assert specs["memory_remember"]["parameters"]["required"] == ["content"]
    assert specs["memory_correct"]["parameters"]["required"] == ["id"]


def test_core_legacy_facade_save_and_load(store, monkeypatch):
    monkeypatch.setattr("muse.memory.ingest.pipeline.get_store", lambda: store)
    monkeypatch.setattr("muse.memory.recall.recall.get_store", lambda: store)
    legacy = __import__("muse.core.memory", fromlist=["load_facts"])
    assert legacy.load_facts() == []
    msg = legacy.save_fact("用户目标")
    assert "已记住" in msg
    facts = legacy.load_facts()
    assert len(facts) == 1 and facts[0]["content"] == "用户目标"
    assert "用户目标" in legacy.build_memory_prompt("")
