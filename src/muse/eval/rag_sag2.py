"""SAG2-inspired 稀疏扩展的评测入口（探索性，不接入默认链）。

用法（项目根目录）：
    python -m muse.eval.rag_sag2 --dataset data/eval/rag_sanguo.json
    python -m muse.eval.rag_sag2 --dataset data/eval/rag_sanguo_holdout.json

把「同一初始 BM25+rerank 但不扩展」作为对照一并输出，避免把扩展的
增益与 rerank 自身的增益混在一起。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from muse.config import PROJECT_ROOT, RAG_CANDIDATE_K, RAG_MIN_SCORE, RAG_TOP_N
from muse.eval.rag import DEFAULT_DATASET, RagCase, keywords_match, load_dataset
from muse.rag.sag2_lite import sag2_lite_search


def _hits_metrics(case: RagCase, raw_hits: list[dict[str, Any]]) -> dict[str, Any]:
    if not case.answerable:
        return {"n_hits": len(raw_hits), "refused": len(raw_hits) == 0}
    texts = [h["text"] for h in raw_hits]
    return {
        "hit": any(keywords_match(case, text) for text in texts),
        "top1_ok": bool(texts) and keywords_match(case, texts[0]),
        "n_hits": len(texts),
    }


def sag2_eval(
    dataset: dict[str, Any],
    *,
    top_k: int | None = None,
    top_n: int | None = None,
    min_score: float | None = None,
    seed_k: int = 3,
    max_terms: int = 10,
    expansion_budget: int = 20,
) -> dict[str, Any]:
    cases: list[RagCase] = dataset["cases"]
    k = top_k or RAG_CANDIDATE_K
    n = top_n or RAG_TOP_N
    threshold = RAG_MIN_SCORE if min_score is None else float(min_score)
    rows: list[dict[str, Any]] = []
    for i, case in enumerate(cases, start=1):
        result = sag2_lite_search(
            case.question,
            collection=dataset["collection"],
            top_k=k,
            top_n=n,
            min_score=threshold,
            seed_k=seed_k,
            max_terms=max_terms,
            expansion_budget=expansion_budget,
        )
        base = _hits_metrics(case, result["initial_hits"])
        exp = _hits_metrics(case, result["hits"])
        rows.append({
            "id": case.id,
            "question": case.question,
            "answerable": case.answerable,
            "base": base,
            "expanded": exp,
            "top_score": round(result["hits"][0]["score"], 4) if result["hits"] else None,
            "expanded_terms": result["expanded_terms"],
            "candidate_counts": result["candidate_counts"],
            "elapsed_ms": round(result["elapsed_ms"], 2),
            "timings_ms": result["timings_ms"],
        })
        flags = (f"base={'ok' if base.get('hit') else '--'} "
                 f"exp={'ok' if exp.get('hit') else '--'}")
        if not case.answerable:
            flags = f"base={base['n_hits']}hits exp={exp['n_hits']}hits"
        print(f"[SAG2-lite] {i}/{len(cases)} {case.id:<4} {flags}")

    def _summary(part: str) -> dict[str, Any]:
        positives = [r for r in rows if r["answerable"]]
        negatives = [r for r in rows if not r["answerable"]]
        hit = sum(bool(r[part].get("hit")) for r in positives)
        top1 = sum(bool(r[part].get("top1_ok")) for r in positives)
        refused = sum(bool(r[part].get("refused")) for r in negatives)
        return {
            "positive_hits": hit,
            "positive_total": len(positives),
            "hit_rate": round(hit / len(positives), 4) if positives else 0.0,
            "top1_hits": top1,
            "top1_hit_rate": round(top1 / len(positives), 4) if positives else 0.0,
            "negative_refused": refused,
            "negative_total": len(negatives),
            "refusal_rate": round(refused / len(negatives), 4) if negatives else None,
        }

    latencies = [r["elapsed_ms"] for r in rows]
    return {
        "summary": {
            "kind": "rag_sag2_lite",
            "dataset": dataset["name"],
            "collection": dataset["collection"],
            "top_k": k,
            "top_n": n,
            "min_score": threshold,
            "seed_k": seed_k,
            "max_terms": max_terms,
            "expansion_budget": expansion_budget,
            "bm25_rerank_no_expansion": _summary("base"),
            "sag2_lite": _summary("expanded"),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
            "positive_ids_gained": [
                r["id"] for r in rows
                if r["answerable"] and r["expanded"].get("hit") and not r["base"].get("hit")
            ],
            "positive_ids_lost": [
                r["id"] for r in rows
                if r["answerable"] and r["base"].get("hit") and not r["expanded"].get("hit")
            ],
            "note": (
                "SAG2-inspired sparse expansion prototype, NOT official SAG2 and NOT Jev; "
                "reuses a cross-encoder rerank score as decision-model proxy; "
                "single expansion round, top_k=20 here rather than the paper's B=100."
            ),
        },
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SAG2-inspired 稀疏扩展评测（探索性）")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="评测集 JSON 路径")
    parser.add_argument("--top-k", type=int, default=None, help="BM25 候选数（默认 RAG_CANDIDATE_K）")
    parser.add_argument("--top-n", type=int, default=None, help="最终返回片段数（默认 RAG_TOP_N）")
    parser.add_argument("--min-score", type=float, default=None, help="精排阈值（默认 RAG_MIN_SCORE）")
    parser.add_argument("--seed-k", type=int, default=3)
    parser.add_argument("--max-terms", type=int, default=10)
    parser.add_argument("--expansion-budget", type=int, default=20)
    parser.add_argument("--out", default="", help="报告输出路径（默认 reports/rag_sag2_lite_时间.json）")
    args = parser.parse_args(argv)

    dataset = load_dataset(Path(args.dataset))
    result = sag2_eval(
        dataset,
        top_k=args.top_k,
        top_n=args.top_n,
        min_score=args.min_score,
        seed_k=args.seed_k,
        max_terms=args.max_terms,
        expansion_budget=args.expansion_budget,
    )
    out = Path(args.out) if args.out else PROJECT_ROOT / "reports" / (
        f"rag_sag2_lite_{datetime.now():%Y-%m-%d_%H%M}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAG2-lite 记录已存 {out}")


if __name__ == "__main__":
    main()
