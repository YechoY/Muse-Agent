"""RAG 编排：BM25 + 稠密双路召回 → RRF(k=60) 融合 → rerank TopN。

只返回检索片段，不调用生成模型：生成由 Agent 主循环完成，
避免工具内部再嵌套一次 LLM 调用（延迟翻倍，且模型看不到中间过程）。

返回的每条 hit 都带通用元数据：source / section / chunk_index / char_start，
上层可以据此做引用展示与溯源。
"""

from __future__ import annotations

import time
from typing import Any

from muse.config import (
    RAG_CANDIDATE_K,
    RAG_EMBEDDING_PROVIDER,
    RAG_MIN_SCORE,
    RAG_RRF_K,
    RAG_TOP_N,
)
from muse.rag import bm25
from muse.rag.db import get_collection, list_collections, resolve_collection
from muse.rag.embedding import embed_texts as cloud_embed_texts
from muse.rag.fusion import rrf_fuse
from muse.rag.rerank import rerank


def _embed_query(question: str) -> list[float]:
    """按 provider 选择云端或 Ollama 做问题向量化"""
    if RAG_EMBEDDING_PROVIDER == "ollama":
        from muse.rag import ollama_embedding

        return ollama_embedding.embed_texts([question])[0]
    return cloud_embed_texts([question])[0]


def retrieve_dense(question: str, top_k: int, collection: str | None = None) -> list[tuple[float, str]]:
    """稠密召回；单独成函数便于测试替换和失败降级"""
    import numpy as np

    vec = _embed_query(question)
    result = get_collection(collection).query(
        query_embeddings=[np.array(vec, dtype=float).tolist()],
        n_results=top_k,
        include=["documents", "distances"],
    )
    docs = (result.get("documents") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    return [(float(distance), doc) for distance, doc in zip(distances, docs)]


def _meta_by_text(collection: str | None) -> dict[str, dict[str, Any]]:
    """取该知识库 文本 -> 通用元数据 的映射（用于给融合后的 hit 补回 source/section）"""
    try:
        data = get_collection(collection).get(include=["documents", "metadatas"])
    except Exception:
        return {}
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    out: dict[str, dict[str, Any]] = {}
    for doc, meta in zip(docs, metas):
        if doc is not None and doc not in out:
            out[doc] = {
                "source": (meta or {}).get("source", ""),
                "section": (meta or {}).get("section", ""),
                "chunk_index": (meta or {}).get("chunk_index", 0),
                "char_start": (meta or {}).get("char_start", 0),
            }
    return out


def retrieve(
    question: str,
    top_k: int | None = None,
    top_n: int | None = None,
    collection: str | None = None,
    min_score: float | None = None,
) -> dict[str, Any]:
    """完整检索链，返回：

    {
      "query": "...",
      "collection": "...",
      "hits": [{"score": float, "text": str, "source": str, "section": str,
                "chunk_index": int, "char_start": int}, ...],
      "channels": ["bm25", "dense"],   # 实际参与融合的通道
      "degraded": [],                  # 失败的通道及原因
      "answerable": bool,              # 是否有达到相关性阈值的片段；False 时调用方应拒答
      "reason": "",                    # answerable=False 时的原因码：no_relevant_chunks
      "min_score": float,              # 本次生效的阈值（0 表示不启用）
      "candidate_counts": {"bm25": int, "dense": int, "fused": int},  # 各阶段候选数量
      "reranked": [{"rank": int, "score": float, "text": str, ...}],  # 精排全量打分（过阈值之前）
      "kept": int,                     # 过阈值后实际返回的片段数
      "dropped_by_threshold": int,     # 因阈值被过滤掉的片段数
      "threshold_applied": bool,       # 本次是否真的用了阈值（精排失败降级时不启用）
      "elapsed_ms": float,
      "timings_ms": {"bm25": float, "dense": float, "fuse": float,
                     "rerank": float, "metadata": float, "setup": float},
    }

    单路召回的失败会被记录在 degraded 里，只要还有一路成功就继续；两路全失败才抛异常。
    collection 为空时用配置里的默认知识库。
    min_score 为空时用配置 rag.min_score；只在精排成功时生效——精排分数是 0~1 的
    相关度，可以直接比阈值；精排失败退回的 RRF 分数不可比，此时不做阈值判断。
    """
    started = time.perf_counter()
    name = resolve_collection(collection)
    k = top_k or RAG_CANDIDATE_K
    n = top_n or RAG_TOP_N
    threshold = RAG_MIN_SCORE if min_score is None else float(min_score)
    degraded: list[str] = []
    channels: list[list[tuple[float, str]]] = []
    names: list[str] = []
    timings: dict[str, float] = {"bm25": 0.0, "dense": 0.0, "fuse": 0.0, "rerank": 0.0, "metadata": 0.0, "setup": 0.0}

    stage = time.perf_counter()
    try:
        channels.append(bm25.search(question, top_k=k, collection=name))
        names.append("bm25")
    except Exception as exc:
        degraded.append(f"bm25: {type(exc).__name__}: {exc}")
    timings["bm25"] = round((time.perf_counter() - stage) * 1000, 2)

    stage = time.perf_counter()
    try:
        channels.append(retrieve_dense(question, top_k=k, collection=name))
        names.append("dense")
    except Exception as exc:
        degraded.append(f"dense: {type(exc).__name__}: {exc}")
    timings["dense"] = round((time.perf_counter() - stage) * 1000, 2)

    if not channels:
        raise RuntimeError("两路召回均失败：" + "；".join(degraded))

    stage = time.perf_counter()
    candidates = rrf_fuse(channels, k=RAG_RRF_K)
    timings["fuse"] = round((time.perf_counter() - stage) * 1000, 2)
    candidate_counts = {"bm25": len(channels[names.index("bm25")]) if "bm25" in names else 0,
                        "dense": len(channels[names.index("dense")]) if "dense" in names else 0,
                        "fused": len(candidates)}
    stage = time.perf_counter()
    reranked: list[tuple[float, str]] = []
    threshold_applied = False
    try:
        # 先拿全量打分用于诊断（每片为何被过滤），再截断到 n
        reranked = rerank(question, candidates, top_n=len(candidates))
        hits = reranked
        if threshold > 0:
            threshold_applied = True
            hits = [(score, text) for score, text in hits if score >= threshold]
        dropped = max(0, len(reranked) - len(hits[:n]))
        hits = hits[:n]
    except Exception as exc:
        degraded.append(f"rerank: {type(exc).__name__}: {exc}")
        # 精排失败就退回 RRF 顺序，至少保证有结果
        hits = candidates[:n]
        dropped = 0
    timings["rerank"] = round((time.perf_counter() - stage) * 1000, 2)

    stage = time.perf_counter()
    meta = _meta_by_text(name)
    timings["metadata"] = round((time.perf_counter() - stage) * 1000, 2)
    elapsed_ms = (time.perf_counter() - started) * 1000
    # setup：除上面五个阶段以外的开销（参数解析、集合名校验、组装返回值误差）
    timings["setup"] = round(max(0.0, elapsed_ms - sum(timings.values())), 2)
    return {
        "query": question,
        "collection": name,
        "hits": [
            {"score": float(score), "text": text, **meta.get(text, {})}
            for score, text in hits
        ],
        "channels": names,
        "degraded": degraded,
        "answerable": bool(hits),
        "reason": "" if hits else "no_relevant_chunks",
        "min_score": threshold,
        "candidate_counts": candidate_counts,
        "reranked": [
            {"rank": i, "score": float(score), "text": text, **meta.get(text, {})}
            for i, (score, text) in enumerate(reranked, start=1)
        ],
        "kept": len(hits),
        "dropped_by_threshold": dropped,
        "threshold_applied": threshold_applied,
        "elapsed_ms": elapsed_ms,
        "timings_ms": timings,
    }


def available_collections() -> list[dict[str, Any]]:
    """给 Agent / 调用方列出现有知识库"""
    return list_collections()
