"""v4 召回不变量：稳定画像、选择性相关、冲突展示、预算与隐私。"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

from muse.memory.contracts.kinds import MEMORY_KINDS
from muse.memory.contracts.models import (
    STATUS_ACTIVE,
    STATUS_DISPUTED,
    STATUS_EXPIRED,
    MemoryItem,
    new_id,
)
from muse.memory.ingest.pipeline import build_keywords
from muse.memory.recall.recall_assembly import assemble_memory_context
from muse.memory.storage.store import SqliteMemoryStore
from muse.memory.storage.vectors import index_memories


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    d = base / ("recall4_" + uuid.uuid4().hex)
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


def _add(
    store: SqliteMemoryStore,
    content: str,
    *,
    kind: str = "fact",
    subject: str = "",
    subject_key: str = "",
    importance: int = 3,
    status: str = STATUS_ACTIVE,
    sensitivity: str = "normal",
    updated_at: str = "2026-12-22T12:00:00+00:00",
    expires_at: str | None = None,
) -> MemoryItem:
    item = MemoryItem(
        id=new_id(),
        content=content,
        category=MEMORY_KINDS[kind].category,
        kind=kind,
        subject=subject,
        subject_key=subject_key,
        importance=importance,
        confidence=0.9,
        status=status,
        sensitivity=sensitivity,
        expires_at=expires_at,
        created_at=updated_at,
        updated_at=updated_at,
    )
    item.keywords = build_keywords(item)
    store.add(item)
    return item


def test_pinned_is_stable_query_independent_and_relevant_is_selective(store):
    identity = _add(
        store, "用户叫林澈", kind="identity", importance=5, updated_at="2026-12-22T17:00:00+00:00"
    )
    manner = _add(
        store,
        "用户习惯用中文交流",
        kind="preference",
        importance=4,
        updated_at="2026-12-22T18:00:00+00:00",
    )
    coffee = _add(store, "用户平时喝黑咖啡", kind="preference", importance=4)
    cat = _add(store, "用户养了一只叫团子的猫")
    city = _add(store, "用户住在杭州")

    coffee_ctx = assemble_memory_context(
        "我平时喝什么咖啡", top_k=2, pinned_limit=2, store=store
    )
    city_ctx = assemble_memory_context(
        "我住在哪个城市", top_k=2, pinned_limit=2, store=store
    )
    assert [c.id for c in coffee_ctx.pinned] == [identity.id, manner.id]
    assert [c.id for c in city_ctx.pinned] == [identity.id, manner.id]
    assert coffee.content in coffee_ctx.text
    assert coffee.id not in [c.id for c in coffee_ctx.pinned]
    assert cat.content not in coffee_ctx.text
    assert city.content in city_ctx.text
    assert coffee.id not in [c.id for c in city_ctx.relevant]

    only_coffee = assemble_memory_context(
        "我平时喝什么咖啡", top_k=1, pinned_limit=0, store=store
    )
    assert [c.id for c in only_coffee.relevant] == [coffee.id]
    assert coffee.id not in only_coffee.dropped_ids

    touched = assemble_memory_context(
        "我平时喝什么咖啡", top_k=1, pinned_limit=0, store=store, touch=True
    )
    assert touched.relevant
    assert store.get(coffee.id).access_count == 1


def test_context_budget_trims_and_reports_dropped(store):
    for i in range(3):
        _add(
            store,
            f"用户喜欢喝美式咖啡，第{i}项：" + ("很具体的咖啡口味记录" * 14),
        )
    ctx = assemble_memory_context(
        "咖啡", top_k=5, pinned_limit=0, max_chars=400, store=store
    )
    assert len(ctx.text) <= 400
    assert ctx.relevant
    assert ctx.dropped > 0
    assert len(ctx.dropped_ids) == ctx.dropped
    assert ctx.dropped_ids


def test_disputed_items_are_explicit_and_not_silently_resolved(store):
    chengdu = _add(store, "用户住在成都", status=STATUS_DISPUTED, importance=4)
    beijing = _add(store, "用户住在北京", status=STATUS_DISPUTED, importance=4)
    unrelated = _add(store, "用户喜欢喝手冲咖啡")

    ctx = assemble_memory_context(
        "我住在哪里", top_k=5, pinned_limit=0, store=store
    )
    disputed_ids = {c.id for c in ctx.disputed}
    assert {chengdu.id, beijing.id} <= disputed_ids
    assert unrelated.id not in disputed_ids
    assert "disputed" in ctx.text
    assert chengdu.content in ctx.text and beijing.content in ctx.text
    assert not ({chengdu.id, beijing.id} & {c.id for c in ctx.relevant})


def test_sensitive_items_are_hidden_by_default_but_can_be_explicitly_allowed(store):
    normal = _add(store, "用户住在杭州")
    private = _add(store, "用户住在温州", sensitivity="private")
    local_only = _add(store, "用户住在宁波", sensitivity="local_only")

    ctx = assemble_memory_context(
        "我住在哪里", top_k=5, pinned_limit=0, store=store
    )
    assert normal.content in ctx.text
    assert private.content not in ctx.text
    assert local_only.content not in ctx.text

    opted = assemble_memory_context(
        "我住在哪里",
        top_k=5,
        pinned_limit=0,
        allowed_sensitivities=("normal", "private"),
        store=store,
    )
    assert normal.content in opted.text
    assert private.content in opted.text
    assert local_only.content not in opted.text


def test_vector_index_never_sends_sensitive_items_to_embedder(store):
    normal = _add(store, "用户公开偏好：早起")
    private = _add(store, "用户私密偏好：晚睡", sensitivity="private")
    local_only = _add(store, "用户本地偏好：安静", sensitivity="local_only")

    class FakeEmbedder:
        model = "test-embed"

        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def __call__(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(list(texts))
            return [[1.0, 0.0] for _ in texts]

    embedder = FakeEmbedder()
    assert index_memories(store, embedder=embedder, scope="default") == 1
    assert embedder.calls == [[normal.content]]
    assert not private.content in str(embedder.calls)
    assert not local_only.content in str(embedder.calls)


def test_expired_items_disappear_with_ttl(store):
    item = _add(
        store,
        "用户下周去北京出差",
        expires_at="2026-12-24T00:00:00+00:00",
    )
    before = assemble_memory_context(
        "去北京出差", top_k=5, pinned_limit=0, now="2026-12-23T00:00:00+00:00", store=store
    )
    assert item.content in before.text
    after = assemble_memory_context(
        "去北京出差", top_k=5, pinned_limit=0, now="2026-12-25T00:00:00+00:00", store=store
    )
    assert item.content not in after.text
    assert store.get(item.id).status == STATUS_EXPIRED


def test_kind_quotas_keep_minority_types_in_recall(store):
    facts = [
        _add(store, f"用户喝咖啡时偏好无糖方案，事实 {i}", importance=5)
        for i in range(6)
    ]
    insights = [
        _add(store, f"咖啡记录反映用户偏好稳定的晨间节奏，洞见 {i}", kind="insight")
        for i in range(2)
    ]

    ctx = assemble_memory_context(
        "咖啡", top_k=6, pinned_limit=0, store=store, allowed_sensitivities=("normal",)
    )
    kinds = [c.kind for c in ctx.relevant]
    assert len(ctx.relevant) == 6
    assert kinds.count("fact") == 4
    assert kinds.count("insight") == 2
    assert {c.id for c in ctx.relevant} & {i.id for i in insights}
    assert ctx.quota_dropped == 2
    assert set(ctx.quota_dropped_ids) <= {f.id for f in facts}
    assert ctx.quota_dropped == len(ctx.quota_dropped_ids)

    unrestricted = assemble_memory_context(
        "咖啡",
        top_k=6,
        pinned_limit=0,
        store=store,
        use_quotas=False,
        allowed_sensitivities=("normal",),
    )
    assert [c.kind for c in unrestricted.relevant] == ["fact"] * 6
    assert unrestricted.quota_dropped == 0


def test_subject_quota_leaves_room_for_other_topic(store, monkeypatch):
    import muse.config as muse_config

    monkeypatch.setattr(muse_config.CONFIG.memory.recall.quota, "per_subject_cap", 1)
    coffee = [
        _add(store, f"用户常点咖啡饮品 {i}", subject_key="coffee", importance=5)
        for i in range(3)
    ]
    tea = _add(store, "用户常点茶饮品", subject_key="tea", importance=4)
    ctx = assemble_memory_context("饮品", top_k=2, pinned_limit=0, store=store)
    ids = [c.id for c in ctx.relevant]
    assert len(ids) == 2
    assert tea.id in ids
    assert len(set(ids) & {c.id for c in coffee}) == 1
    assert len({c.id for c in coffee} - set(ids)) == 2


def test_quota_can_be_disabled_by_configuration(store, monkeypatch):
    import muse.config as muse_config

    monkeypatch.setattr(muse_config.CONFIG.memory.recall.quota, "enabled", False)
    for i in range(5):
        _add(store, f"用户咖啡偏好 记录{i}", importance=5)
    ctx = assemble_memory_context("咖啡", top_k=5, pinned_limit=0, store=store)
    assert len(ctx.relevant) == 5
    assert ctx.quota_dropped == 0


def test_compact_card_truncates_only_the_prompt_view(store, monkeypatch):
    import muse.config as muse_config

    tail = "只说在全文结尾可见的标记"
    item = _add(store, "用户喜欢手冲咖啡，" + ("很详细的记录" * 20) + tail, importance=4)
    monkeypatch.setattr(muse_config.CONFIG.memory.recall.disclosure, "enabled", True)
    ctx = assemble_memory_context("手冲咖啡", top_k=3, pinned_limit=0, store=store)
    assert item.id in ctx.text
    assert "手冲咖啡" in ctx.text
    assert tail not in ctx.text
    assert "memory_get" in ctx.text
    assert store.get(item.id).content.endswith(tail)


def test_compact_card_disabled_keeps_full_content_in_context(store, monkeypatch):
    import muse.config as muse_config

    tail = "完整结尾"
    item = _add(store, "用户喜欢手冲咖啡，" + ("很详细的记录" * 20) + tail, importance=4)
    monkeypatch.setattr(muse_config.CONFIG.memory.recall.disclosure, "enabled", False)
    ctx = assemble_memory_context("手冲咖啡", top_k=3, pinned_limit=0, store=store)
    assert item.content in ctx.text
