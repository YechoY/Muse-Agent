"""记忆召回策略（v2 基础层 + v4 装配入口）。

1. 常驻 profile 块：category ∈ {profile, preference} 且 importance ≥ 4 的 top N
   （按 importance + 最近更新），每轮都注入 system prompt。
2. 按需检索：其余 active 记忆走 FTS5（BM25 排序，查询词项 OR）召回 candidate_k，
   取 top_k；FTS 无命中时退化为按 importance/updated_at 取 top_k。
3. 可选向量融合：配置 memory.use_vectors=true 时，用 RAG 同一套 embedding 客户端
   编码查询，与 FTS 用 RRF(k) 融合；embedding 失败自动降级为 FTS（不阻塞）。
4. 只召回 active、未过期且 scope 匹配的记忆；召回后批量更新 last_used_at
   并累加 access_count（冷热/整理分析用）。
"""

from __future__ import annotations

import math
import re
from typing import Callable, Iterable

from muse.memory.contracts.models import (
    PROFILE_CATEGORIES,
    STATUS_ACTIVE,
    MemoryItem,
    MemoryStore,
)
from muse.memory.ingest.pipeline import expire_due
from muse.memory.storage.store import get_store
from muse.memory.storage.tokenize import build_match_query, query_tokens

PROFILE_TOP_N = 5
PROFILE_MIN_IMPORTANCE = 4
DEFAULT_TOP_K = 8
CANDIDATE_K = 20
RRF_K = 60

Embedder = Callable[[list[str]], list[list[float]]]


def _config_value(name: str, default):
    try:
        import muse.config as cfg

        return getattr(cfg, name, default)
    except Exception:  # pragma: no cover - 配置异常时用默认值
        return default


def _sorted_by_priority(items: Iterable[MemoryItem]) -> list[MemoryItem]:
    return sorted(items, key=lambda m: (m.importance, m.updated_at or ""), reverse=True)


def recall_profile(
    *, scope: str = "default", store: MemoryStore | None = None, top_n: int | None = None
) -> list[MemoryItem]:
    """常驻画像：profile/preference 中重要度高的记忆"""
    store = store or get_store()
    expire_due(store=store, scope=scope)
    top_n = PROFILE_TOP_N if top_n is None else top_n
    if top_n <= 0:
        return []
    items = [
        m
        for m in store.list(scope=scope)
        if m.category in PROFILE_CATEGORIES and m.importance >= PROFILE_MIN_IMPORTANCE
    ]
    return _sorted_by_priority(items)[:top_n]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _rrf_fuse(rank_lists: list[list[str]], k: int = RRF_K) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rank_lists:
        for rank, mid in enumerate(ranking, start=1):
            scores[mid] = scores.get(mid, 0.0) + 1.0 / (k + rank)
    return [mid for mid, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def recall_memories(
    query: str = "",
    *,
    top_k: int = DEFAULT_TOP_K,
    scope: str = "default",
    store: MemoryStore | None = None,
    embedder: Embedder | None = None,
    touch: bool = True,
) -> list[MemoryItem]:
    """召回与 query 相关的 active 记忆（不含常驻 profile 块，避免重复注入）"""
    store = store or get_store()
    expire_due(store=store, scope=scope)
    query = (query or "").strip()
    active = store.list(scope=scope)
    if not active:
        return []
    active_by_id = {m.id: m for m in active}

    if not query:
        return _sorted_by_priority(active)[:top_k]

    # 1) FTS5 / BM25
    match = build_match_query(query)
    fts_hits: list[MemoryItem] = []
    if match:
        try:
            fts_hits = store.fts_search(match, scope=scope, limit=CANDIDATE_K)
        except Exception:
            fts_hits = []
    for item in fts_hits:
        active_by_id.setdefault(item.id, item)

    ranked_ids = [m.id for m in fts_hits]

    # 2) 可选向量融合
    if embedder is not None and query:
        try:
            qvec = embedder([query])[0]
            scored = []
            for mid, vec in store.active_embeddings(model=getattr(embedder, "model", "default"), scope=scope):
                if mid in active_by_id:
                    scored.append((_cosine(qvec, vec), mid))
            scored.sort(reverse=True)
            vec_ids = [mid for score, mid in scored if score > 0]
            if vec_ids:
                ranked_ids = _rrf_fuse([ranked_ids, vec_ids], k=RRF_K)
        except Exception:
            # 向量降级：继续用 FTS 结果
            pass

    if not ranked_ids:
        # 3) 无命中：退化为按重要度/更新时间
        ranked_ids = [m.id for m in _sorted_by_priority(active)]

    result = [active_by_id[i] for i in ranked_ids if i in active_by_id][:top_k]
    if touch and result:
        from muse.memory.contracts.models import now_iso

        try:
            store.touch([m.id for m in result], now_iso())
        except Exception:
            pass
    return result


def merge_recall(
    profile: list[MemoryItem], recalled: list[MemoryItem], *, top_k: int = DEFAULT_TOP_K
) -> list[MemoryItem]:
    """合并常驻 profile 与按需召回，按 id 去重，保持顺序。"""
    out: list[MemoryItem] = []
    seen: set[str] = set()
    for item in [*profile, *recalled]:
        if item.id in seen:
            continue
        seen.add(item.id)
        out.append(item)
        if len(out) >= top_k + len(profile):
            break
    return out


def render_memories(memories: list[MemoryItem]) -> str:
    if not memories:
        return ""
    lines = []
    for m in memories:
        subject = f"（主题：{m.subject}）" if m.subject else ""
        evidence = f"｜依据：{m.evidence[:120]}" if m.evidence else ""
        expiry = f"｜到期：{m.expires_at[:10]}" if m.expires_at else ""
        lines.append(
            f"- [{m.id}]（{m.category}，重要度 {m.importance}）"
            f"{m.content}{subject}{evidence}{expiry}"
        )
    return "【关于用户的长期记忆】\n" + "\n".join(lines)


def build_memory_prompt(
    query: str = "",
    *,
    top_k: int | None = None,
    scope: str = "default",
    store: MemoryStore | None = None,
    embedder: Embedder | None = None,
    max_chars: int | None = None,
    pinned_limit: int | None = None,
    allowed_sensitivities: Iterable[str] | None = None,
) -> str:
    """拼出注入 system prompt 的记忆段。

    实际装配已迁到 ``recall_assembly``（类型感知的稳定 pinned + 选择性相关召回 +
    冲突显式展示 + 字符预算）。本函数保留原签名，旧调用方和旧评测不需要改。
    下面的 ``recall_memories/recall_profile/recall_all`` 仍是 v3 排序实现，
    供显式 legacy 查询与向量评测使用。
    """
    from muse.memory.recall.recall_assembly import assemble_memory_context

    # 保留旧 facade 的依赖注入约定：测试/调用方 monkeypatch 的是本模块的 get_store。
    store = store or get_store()
    return assemble_memory_context(
        query,
        top_k=top_k,
        scope=scope,
        store=store,
        embedder=embedder,
        max_chars=max_chars,
        pinned_limit=pinned_limit,
        allowed_sensitivities=allowed_sensitivities,
    ).text


def recall_all(
    query: str = "",
    *,
    top_k: int = DEFAULT_TOP_K,
    scope: str = "default",
    store: MemoryStore | None = None,
    embedder: Embedder | None = None,
) -> list[MemoryItem]:
    """返回最终注入的完整列表（profile + 按需召回，去重）。"""
    store = store or get_store()
    profile = recall_profile(scope=scope, store=store)
    recalled = recall_memories(query, top_k=top_k, scope=scope, store=store, embedder=embedder)
    return merge_recall(profile, recalled, top_k=top_k)


__all__ = [
    "PROFILE_TOP_N",
    "PROFILE_MIN_IMPORTANCE",
    "DEFAULT_TOP_K",
    "CANDIDATE_K",
    "RRF_K",
    "recall_profile",
    "recall_memories",
    "recall_all",
    "merge_recall",
    "render_memories",
    "build_memory_prompt",
]
