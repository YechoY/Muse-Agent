"""RAG 检索消融：同一条问题、同一批候选，对比四种检索配置。

用法（项目根目录）：

    python -m muse.eval.rag_ablation
    python -m muse.eval.rag_ablation --dataset data/eval/rag_sanguo_holdout.json

四档只改变检索/精排配置，不改问题、不调用生成模型：
  bm25          只走稀疏召回，取前 top_n
  dense         只走向量召回，按余弦距离升序取前 top_n
  hybrid        BM25 + dense 各取 top_k，RRF 融合后取前 top_n
  hybrid_rerank hybrid 候选全量重排，丢弃低于阈值的片段，再取前 top_n

负样本拒答依赖「精排分数 < 阈值即丢弃」；前 3 档没有可比的 0~1 相关度阈值，
因此只比较正样本的 top-n 命中 / top-1 命中与延迟，负样本拒答记为 N/A（不伪造）。
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from muse.config import (
    PROJECT_ROOT,
    RAG_CANDIDATE_K,
    RAG_MIN_SCORE,
    RAG_RRF_K,
    RAG_TOP_N,
)
from muse.eval.rag import DEFAULT_DATASET, RagCase, keywords_match, load_dataset
from muse.rag import bm25
from muse.rag.fusion import rrf_fuse
from muse.rag.rerank import rerank
from muse.rag.retrieve import retrieve_dense

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
MODES_WITH_REFUSAL = {"hybrid_rerank"}


def _evaluate_hits(case: RagCase, hits: list[tuple[float, str]]) -> dict[str, Any]:
    if not case.answerable:
        return {"hit": None, "top1_ok": None}
    texts = [text for _, text in hits]
    return {
        "hit": any(keywords_match(case, text) for text in texts),
        "top1_ok": bool(texts) and keywords_match(case, texts[0]),
    }


def _search_for_ablation(
    question: str,
    collection: str,
    *,
    top_k: int,
    top_n: int,
    min_score: float,
) -> dict[str, tuple[list[tuple[float, str]], float, dict[str, float]]]:
    """返回 mode -> (hits, 该模式端到端耗时, 分阶段耗时)。

    每个问题只做一次 BM25、一次 dense embedding，四档共享这两路结果；
    这样延迟差反映的是多做的融合/精排，而不是重复请求 embedding。
    """
    t0 = time.perf_counter()
    bm = bm25.search(question, top_k=top_k, collection=collection)
    bm25_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    # Chroma 返回距离，越小越相关；显式排序，不假设不同版本都保证顺序。
    dense = sorted(retrieve_dense(question, top_k=top_k, collection=collection), key=lambda x: x[0])
    dense_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    fused = rrf_fuse([bm, dense], k=RAG_RRF_K)
    fuse_ms = (time.perf_counter() - t2) * 1000

    t3 = time.perf_counter()
    ranked = rerank(question, fused, top_n=len(fused))
    rerank_ms = (time.perf_counter() - t3) * 1000
    kept = [(score, text) for score, text in ranked if score >= min_score][:top_n]

    stages = {"bm25": bm25_ms, "dense": dense_ms, "fuse": fuse_ms, "rerank": rerank_ms}
    return {
        "bm25": (bm[:top_n], bm25_ms, {"bm25": bm25_ms}),
        "dense": (dense[:top_n], dense_ms, {"dense": dense_ms}),
        "hybrid": (
            fused[:top_n],
            bm25_ms + dense_ms + fuse_ms,
            {"bm25": bm25_ms, "dense": dense_ms, "fuse": fuse_ms},
        ),
        "hybrid_rerank": (
            kept,
            bm25_ms + dense_ms + fuse_ms + rerank_ms,
            stages,
        ),
    }


def ablation_eval(
    dataset: dict[str, Any],
    *,
    top_k: int | None = None,
    top_n: int | None = None,
    min_score: float | None = None,
) -> dict[str, Any]:
    """在同一数据集上跑四档检索配置并汇总正样本命中与延迟。"""
    cases: list[RagCase] = dataset["cases"]
    collection = dataset["collection"]
    k = top_k or RAG_CANDIDATE_K
    n = top_n or RAG_TOP_N
    threshold = RAG_MIN_SCORE if min_score is None else float(min_score)
    rows: dict[str, list[dict[str, Any]]] = {m: [] for m in MODES}

    for i, case in enumerate(cases, start=1):
        configs = _search_for_ablation(
            case.question, collection, top_k=k, top_n=n, min_score=threshold
        )
        for mode in MODES:
            hits, elapsed_ms, stage_ms = configs[mode]
            metrics = _evaluate_hits(case, hits)
            rows[mode].append({
                "id": case.id,
                "question": case.question,
                "answerable": case.answerable,
                **metrics,
                "n_hits": len(hits),
                "top_score": round(hits[0][0], 4) if hits else None,
                "elapsed_ms": round(elapsed_ms, 2),
                "timings_ms": {name: round(value, 2) for name, value in stage_ms.items()},
                "top_ids": [],
            })
        flags = " ".join(
            f"{m}={'✓' if rows[m][-1]['hit'] else '·'}" if case.answerable else f"{m}={rows[m][-1]['n_hits']}hits"
            for m in MODES
        )
        print(f"[消融] {i}/{len(cases)} {case.id:<4} {flags}")

    summary = _summarize(rows, dataset, k, n, threshold)
    return {"summary": summary, "rows": rows}


def _summarize(
    rows: dict[str, list[dict[str, Any]]],
    dataset: dict[str, Any],
    top_k: int,
    top_n: int,
    min_score: float,
) -> dict[str, Any]:
    modes: dict[str, Any] = {}
    for mode in MODES:
        mr = rows[mode]
        positives = [r for r in mr if r["answerable"]]
        negatives = [r for r in mr if not r["answerable"]]
        hits = sum(bool(r["hit"]) for r in positives)
        top1 = sum(bool(r["top1_ok"]) for r in positives)
        latencies = [r["elapsed_ms"] for r in mr]
        refused = sum(r["n_hits"] == 0 for r in negatives)
        entry: dict[str, Any] = {
            "positive_hits": hits,
            "positive_total": len(positives),
            "hit_rate": round(hits / len(positives), 4) if positives else 0.0,
            "top1_hits": top1,
            "top1_hit_rate": round(top1 / len(positives), 4) if positives else 0.0,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
            "negative_refused": refused if mode in MODES_WITH_REFUSAL else None,
            "negative_total": len(negatives),
            "refusal_rate": round(refused / len(negatives), 4)
            if mode in MODES_WITH_REFUSAL and negatives else None,
            "refusal_note": (
                "阈值 " + str(min_score) + " 只在精排分数上定义"
                if mode in MODES_WITH_REFUSAL
                else "N/A：无统一 0~1 相关度阈值，不能与精排阈值口径混算"
            ),
        }
        modes[mode] = entry
        if mode in MODES_WITH_REFUSAL:
            print(
                f"\n{mode}: 正样本 top-{top_n} 命中 {hits}/{len(positives)}，"
                f"top-1 命中 {top1}/{len(positives)}，负样本拒答 {refused}/{len(negatives)}，"
                f"平均 {entry['avg_latency_ms']:.0f}ms"
            )
        else:
            print(
                f"{mode}: 正样本 top-{top_n} 命中 {hits}/{len(positives)}，"
                f"top-1 命中 {top1}/{len(positives)}，平均 {entry['avg_latency_ms']:.0f}ms"
            )

    return {
        "kind": "rag_retrieval_ablation",
        "dataset": dataset["name"],
        "collection": dataset["collection"],
        "top_k": top_k,
        "top_n": top_n,
        "min_score": min_score,
        "modes": modes,
        "note": (
            "同一问题共享同一批 BM25/dense 候选；只比较正样本命中与耗时；"
            "拒答只在 hybrid_rerank（有 0~1 精排阈值）上评分；"
            "耗时为单机单次、串行、不包含元数据读取和 Agent 调用。"
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RAG 检索消融评测（不调生成模型）")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="评测集 JSON 路径")
    parser.add_argument("--top-k", type=int, default=None, help="每路候选数（默认 RAG_CANDIDATE_K）")
    parser.add_argument("--top-n", type=int, default=None, help="最终返回片段数（默认 RAG_TOP_N）")
    parser.add_argument("--min-score", type=float, default=None, help="精排阈值（只用于 hybrid_rerank）")
    parser.add_argument("--out", default="", help="报告输出路径（默认 reports/rag_ablation_时间.json）")
    args = parser.parse_args(argv)

    dataset = load_dataset(Path(args.dataset))
    result = ablation_eval(dataset, top_k=args.top_k, top_n=args.top_n, min_score=args.min_score)
    out = Path(args.out) if args.out else PROJECT_ROOT / "reports" / (
        f"rag_ablation_{datetime.now():%Y-%m-%d_%H%M}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"消融记录已存 {out}")


if __name__ == "__main__":
    main()
