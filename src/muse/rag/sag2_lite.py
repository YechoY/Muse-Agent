"""SAG2-inspired sparse expansion（探索性实验，不接入默认检索链）。

这是对 SAG2（arXiv:2610.22588）的简化复刻，不是官方实现：
- 仍用本地 BM25 建候选池；
- 用现有 cross-encoder rerank 分数近似 SAG2 的 decision model；
- 从高分种子里抽取扩展词，再做一轮词扩展与重排；
- 不实现 Jev、SQLite FTS5 超图、多轮打分和论文的完整超参数。

在自建三国开发集上的结果没有超过现有 hybrid+rerank，所以默认链路保持不变。
它适合作为可复现的负结果 / 后续探索入口，不应把论文指标说成本项目的指标。
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

from muse.config import RAG_CANDIDATE_K, RAG_MIN_SCORE, RAG_TOP_N
from muse.rag import bm25
from muse.rag.db import resolve_collection
from muse.rag.rerank import rerank

_STOPWORDS = set(
    "什么 怎么 怎样 为什么 哪里 哪个 谁 吗 呢 的 了 是 在 有 和 与 及 为 被 把 "
    "如何 多少 请问 以及 其中 一个 这个 他们 我们 你们 自己 可以 已经 没有 "
    "不是 就是 然后 但是 因为 所以 如果 就 也 都 还 时 而 到 从 对 将 后 前 "
    "里 上 下 中 人 说 道 来 去 得 地 着 过 给 让 使 于 这 那 之 其 或 但 又 "
    "便 却 只 曾 已 未 最 更 很 不".split()
)


def candidate_terms(
    question: str,
    seeds: list[tuple[float, str]],
    idf: dict[str, float],
    *,
    limit: int = 10,
) -> list[str]:
    """从种子片段里挑扩展词：长词、非问句词、非停用词、IDF 高于阈值。

    返回按「在所有种子里累加的 IDF」降序排列的前 limit 个词。
    纯函数、不联网；idf 来自 BM25Okapi.idf（可注入测试）。
    """
    if limit <= 0:
        return []
    q_tokens = {t.strip() for t in bm25.tokenize(question)}
    scores: dict[str, float] = defaultdict(float)
    for _score, text in seeds:
        seen: set[str] = set()
        for raw in bm25.tokenize(text):
            term = raw.strip()
            if (
                len(term) < 2
                or term in seen
                or term in _STOPWORDS
                or term in q_tokens
                or not any(ch.isalnum() for ch in term)
            ):
                continue
            rarity = float(idf.get(term, 0.0))
            if rarity <= 0.5:
                continue
            seen.add(term)
            scores[term] += rarity
    return sorted(scores, key=lambda term: (-scores[term], term))[:limit]


def sag2_lite_search(
    question: str,
    *,
    collection: str | None = None,
    top_k: int | None = None,
    top_n: int | None = None,
    min_score: float | None = None,
    seed_k: int = 3,
    max_terms: int = 10,
    expansion_budget: int = 20,
) -> dict[str, Any]:
    """BM25 → rerank 打分 → 种子扩展词 → 新候选 → 最终 rerank。

    返回结构与 retrieve() 的常用字段兼容（hits / answerable / reason /
    elapsed_ms / timings_ms）；另带 initial_hits（未扩展基线）和
    expanded_terms / candidate_counts，便于把扩展开销与命中拆开。
    """
    started = time.perf_counter()
    name = resolve_collection(collection)
    k = top_k or RAG_CANDIDATE_K
    n = top_n or RAG_TOP_N
    threshold = RAG_MIN_SCORE if min_score is None else float(min_score)
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    initial = bm25.search(question, top_k=k, collection=name)
    timings["initial_bm25"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    initial_ranked = rerank(question, initial, top_n=len(initial))
    timings["initial_rerank"] = round((time.perf_counter() - t0) * 1000, 2)
    initial_kept = [(s, text) for s, text in initial_ranked if s >= threshold][:n]

    t0 = time.perf_counter()
    seeds = initial_ranked[:seed_k]
    _model, _docs = bm25.build_index(name)
    terms = candidate_terms(question, seeds, _model.idf, limit=max_terms)
    timings["term_activation"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    visited = {text for _score, text in initial}
    extra: list[tuple[float, str]] = []
    if expansion_budget > 0 and terms:
        term_lists = {
            term: bm25.search(term, top_k=k, collection=name)
            for term in terms
        }
        # 按论文 Eq.4 的「rank-by-rank interleave」精神，每个扩展词都先拿
        # 它的第 1 名，再拿第 2 名……，避免一个词独占全部名额。
        for rank in range(k):
            for term in terms:
                hits_for_term = term_lists.get(term, [])
                if rank >= len(hits_for_term):
                    continue
                text = hits_for_term[rank][1]
                if text in visited:
                    continue
                visited.add(text)
                extra.append((0.0, text))
                if len(extra) >= expansion_budget:
                    break
            if len(extra) >= expansion_budget:
                break
    timings["expand"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    pool = list(initial_ranked) + extra
    final_ranked = rerank(question, pool, top_n=len(pool))
    timings["final_rerank"] = round((time.perf_counter() - t0) * 1000, 2)
    kept = [(s, text) for s, text in final_ranked if s >= threshold][:n]
    elapsed_ms = (time.perf_counter() - started) * 1000

    return {
        "query": question,
        "collection": name,
        "hits": [{"score": float(s), "text": text} for s, text in kept],
        "initial_hits": [{"score": float(s), "text": text} for s, text in initial_kept],
        "expanded_terms": terms,
        "candidate_counts": {
            "initial": len(initial),
            "expanded": len(extra),
            "pool": len(pool),
        },
        "answerable": bool(kept),
        "reason": "" if kept else "no_relevant_chunks",
        "min_score": threshold,
        "elapsed_ms": elapsed_ms,
        "timings_ms": timings,
        "note": "SAG2-inspired prototype; rerank score used as decision-model proxy; not official SAG2/Jev",
    }
