"""RAG 评测：检索质量（召回 / 精确率 / 拒答）+ 端到端回答（正确性 / 引用 / 拒答）。

用法（项目根目录）：

    # 检索层评测：不调生成模型，只跑召回 → 排序 → 阈值 → 拒答，便宜且可复现
    python -m muse.eval.rag --retrieval

    # 端到端：让模型走完整 Agent 循环回答，并检查答案/引用/拒答
    python -m muse.eval.rag --answers

    # 两个都跑，评测集与阈值默认读 RagConfig，可指定：
    python -m muse.eval.rag --both --dataset data/eval/rag_sanguo.json --min-score 0.6

    # 严格拒答模式：检索不到时只拒答、不补充库外知识（等价于 rag.strict_knowledge_only=true）
    python -m muse.eval.rag --answers --strict

评测集格式见 data/eval/rag_sanguo.json：
每个 case = {id, question, answerable, answer_keywords, reference_answer?}。
正样本（answerable=true）必须命中并且答案包含关键词；负样本（false）必须被拒答。

确定性判定（不打 LLM 分）：
- 检索层正样本：返回的前 top_n 个片段中至少有一个包含全部 answer_keywords（另计 top-1 精确命中）；
- 检索层负样本：没有达到阈值的片段（answerable=false）；
- 端到端正样本：回答包含全部 answer_keywords 且至少带一个合法 [片段N] 引用；
- 端到端负样本：回答含拒答词即算拒答（顺带引用片段佐证“库里没有收录”不算错，
  引用是否有依据由 LLM 裁判和人工复核判定，记录 refusal_with_citation 标记）。

质量指标（--judge）：调用官方 RAGAS（ragas>=0.4.4 的 collections 指标，可选依赖组 eval）
打 5 个分：faithfulness（忠实度）、context_precision（上下文精确率）、context_recall（上下文召回率）、
answer_correctness（Factual+Semantic 连续分）、answer_relevancy（相关性）。见 muse.eval.ragas_judge。

失败归因：对未通过的样本按证据定位到阶段（模型没调检索 / 检索空 / 阈值过滤 / 降级 /
上下文未覆盖要点 / 缺引用 / 缺要点 / 负样本未拒答 / 规则与裁判不一致）。见 muse.eval.diagnose。
注意：端到端会让模型自己决定调不调 rag_search，因此检索层和端到端口径不同——
检索层只看“检索能力”，端到端看“模型有没有用好工具”。
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from muse.config import DATA_DIR, PROJECT_ROOT, RAG_COLLECTION, RAG_TOP_N
from muse.core.loop import run_agent
from muse.persona.muse import build_system_prompt
from muse.rag.retrieve import retrieve

DEFAULT_DATASET = DATA_DIR / "eval" / "rag_sanguo.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports"

# 端到端答案里识别“拒答”的关键词（任一出现即视为拒答）
REFUSAL_WORDS = (
    "知识库中没有", "知识库中没有相关", "没有找到", "没有检索到", "没有相关资料",
    "没有相关的内容", "没有提到", "没有收录", "无法回答", "无法确定", "不知道",
    "查不到", "没有查到", "不包含", "未收录", "没找到", "没有相关信息", "书中没有", "没法",
    # 实测中模型常用的更口语化拒答说法（缺了它们会把正确拒答误判成没拒答）
    "回答不了", "没办法", "给不了", "可靠答案", "没有相关内容", "暂未收录",
)
# 明确的“我不能回答、库里没有”的句式：句子主语不是知识库本身，但语义是拒答
REFUSAL_PATTERNS = (
    re.compile(r"(知识库|库里|资料|文档)[^。！？\n]{0,20}(没有|没收录|未收录|不含|不包含)"),
    re.compile(r"(我|这边)[^。！？\n]{0,20}(无法|不能|没办法|回答不了|给不了)"),
    re.compile(r"(没有|没拿到|没查到|查不到)[^。！？\n]{0,12}(数据|信息|答案)"),
    re.compile(r"(不好|不能|不会)[^。！？\n]{0,6}(随口|随便|乱)(说|答)"),
)


def looks_like_refusal(reply: str) -> bool:
    """负样本回答是否拒答：关键词 + 句式（如“没有空气质量的数据”“不好随口说”）。"""
    text = reply or ""
    return any(w in text for w in REFUSAL_WORDS) or any(p.search(text) for p in REFUSAL_PATTERNS)
CITE_PATTERN = re.compile(r"\[片段\s*(\d+)\]")


@dataclass
class RagCase:
    id: str
    question: str
    answerable: bool
    answer_keywords: list[str] = field(default_factory=list)
    answer_keywords_any: list[str] = field(default_factory=list)
    reference_answer: str = ""


def keywords_match(case: RagCase, text: str) -> bool:
    """关键词判定：必须命中全部 answer_keywords，且至少命中一个 answer_keywords_any（若提供）。"""
    text = text or ""
    return all(k in text for k in case.answer_keywords) and (
        not case.answer_keywords_any or any(k in text for k in case.answer_keywords_any)
    )


def load_dataset(path: Path | None = None) -> dict[str, Any]:
    p = Path(path or DEFAULT_DATASET)
    data = json.loads(p.read_text(encoding="utf-8"))
    cases = [RagCase(**c) for c in data["cases"]]
    return {"name": data.get("name", p.stem), "collection": data["collection"], "cases": cases}


def _hit_text(hit: dict[str, Any]) -> str:
    return hit.get("text") or ""


def retrieval_case_ok(case: RagCase, result: dict[str, Any], top_k: int | None = None) -> bool:
    """检索层单条判定：正样本在返回的前 top_k 个片段内有一个包含全部关键词；负样本应被拒答。

    top_k 为空时检查全部返回片段（默认 top_n 个）；传 1 即测 top-1 精确命中。
    """
    hits = result.get("hits") or []
    if case.answerable:
        if not hits:
            return False
        pool = hits[:top_k] if top_k else hits
        return any(keywords_match(case, _hit_text(h)) for h in pool)
    return not result.get("answerable", bool(hits)) and not hits


def _top1_ok(case: RagCase, hits: list[dict[str, Any]]) -> bool:
    if not case.answerable:
        return not hits
    return bool(hits) and keywords_match(case, _hit_text(hits[0]))


def retrieval_eval(dataset: dict[str, Any], min_score: float | None = None) -> dict[str, Any]:
    """只跑检索层：召回率（正样本检索到且 top-1 正确）、拒答（负样本）等指标"""
    cases: list[RagCase] = dataset["cases"]
    collection = dataset["collection"]
    rows: list[dict[str, Any]] = []
    for i, case in enumerate(cases, start=1):
        t0 = time.perf_counter()
        result = retrieve(case.question, top_n=RAG_TOP_N, collection=collection, min_score=min_score)
        elapsed = (time.perf_counter() - t0) * 1000
        hits = result.get("hits") or []
        ok = retrieval_case_ok(case, result)
        top1_ok = _top1_ok(case, hits)
        rows.append({
            "id": case.id,
            "question": case.question,
            "answerable": case.answerable,
            "ok": ok,
            "top1_ok": top1_ok,
            "hits": [
                {
                    "score": round(h["score"], 4),
                    "text": h["text"][:300],
                    "source": h.get("source", ""),
                    "section": h.get("section", ""),
                    "chunk_index": h.get("chunk_index"),
                    "char_start": h.get("char_start"),
                }
                for h in hits
            ],
            "answerable_flag": result.get("answerable"),
            "degraded": result.get("degraded", []),
            "candidate_counts": result.get("candidate_counts") or {},
            "dropped_by_threshold": result.get("dropped_by_threshold", 0),
            "threshold_applied": bool(result.get("threshold_applied", False)),
            "reranked": [
                {
                    "rank": h.get("rank"),
                    "score": round(float(h.get("score", 0.0)), 4),
                    "text": (h.get("text") or "")[:200],
                }
                for h in (result.get("reranked") or [])
            ],
            "elapsed_ms": round(elapsed, 1),
            "timings_ms": result.get("timings_ms") or {},
        })
        print(f"[检索] {i}/{len(cases)} {case.id:<4} {'✓' if ok else '✗'} {case.question}  hits={len(hits)}")
    return _summarize_retrieval(rows, dataset, min_score)


def _summarize_retrieval(rows: list[dict[str, Any]], dataset: dict[str, Any], min_score: float | None) -> dict[str, Any]:
    positive = [r for r in rows if r["answerable"]]
    negative = [r for r in rows if not r["answerable"]]
    pos_ok = sum(1 for r in positive if r["ok"])
    neg_ok = sum(1 for r in negative if r["ok"])
    top1_ok = sum(1 for r in positive if r.get("top1_ok"))
    positive_recall = pos_ok / len(positive) if positive else 0.0
    top1_hit_rate = top1_ok / len(positive) if positive else 0.0
    refusal_rate = neg_ok / len(negative) if negative else 0.0
    lat = [r["elapsed_ms"] for r in rows]
    stages = sorted({k for r in rows for k in (r.get("timings_ms") or {})})
    by_stage: dict[str, dict[str, float]] = {}
    stage_avg: dict[str, float] = {}
    for stage in stages:
        vals = [r["timings_ms"].get(stage, 0.0) for r in rows if isinstance(r.get("timings_ms"), dict)]
        if not vals:
            continue
        avg = sum(vals) / len(vals)
        stage_avg[stage] = avg
        by_stage[stage] = {"avg": round(avg, 2), "max": round(max(vals), 2), "share": 0.0}
    # 占比以各阶段均值之和为分母（比含一次性的测量耗时更稳定，也便于跨报告比较）
    stage_total = sum(stage_avg.values())
    for stage, entry in by_stage.items():
        entry["share"] = round(stage_avg[stage] / stage_total, 4) if stage_total else 0.0
    summary = {
        "kind": "retrieval",
        "dataset": dataset["name"],
        "collection": dataset["collection"],
        "min_score": min_score,
        "total": len(rows),
        "positive": len(positive),
        "negative": len(negative),
        "positive_ok": pos_ok,
        "negative_ok": neg_ok,
        "positive_recall": round(positive_recall, 4),
        "top1_ok": top1_ok,
        "top1_hit_rate": round(top1_hit_rate, 4),
        "refusal_rate": round(refusal_rate, 4),
        "answer_accuracy": round((pos_ok + neg_ok) / len(rows), 4) if rows else 0.0,
        "avg_hits": round(sum(len(r["hits"]) for r in rows) / len(rows), 2) if rows else 0.0,
        "latency_ms": {
            "avg": round(sum(lat) / len(lat), 1) if lat else 0.0,
            "p50": round(sorted(lat)[len(lat) // 2], 1) if lat else 0.0,
            "max": round(max(lat), 1) if lat else 0.0,
        } if lat else {},
        "latency_by_stage_ms": by_stage,
    }
    print(f"\n检索层：正样本 top-k 命中 {pos_ok}/{len(positive)} = {positive_recall:.1%}"
          f"（top-1 精确命中 {top1_ok}/{len(positive)} = {top1_hit_rate:.1%}），"
          f"负样本拒答 {neg_ok}/{len(negative)} = {refusal_rate:.1%}，"
          f"平均延迟 {summary['latency_ms'].get('avg', 0):.0f}ms")
    return {"summary": summary, "rows": rows}


# ---------------- 端到端回答评测 ----------------

def answer_ok(case: RagCase, reply: str) -> dict[str, Any]:
    """检查一条回答：正确性（关键词）+ 引用格式（仅正样本）+ 拒答（仅负样本）"""
    reply = reply or ""
    cite_ids = [int(m) for m in CITE_PATTERN.findall(reply)]
    if case.answerable:
        has_kw = keywords_match(case, reply)
        cited = bool(cite_ids)
        return {
            "ok": has_kw and cited,
            "has_keywords": has_kw,
            "cited": cited,
            "refused": looks_like_refusal(reply) and not has_kw,
        }
    refused = looks_like_refusal(reply)
    return {
        "ok": refused,
        "has_keywords": False,
        "cited": bool(cite_ids),
        "refused": refused,
        # 拒答时顺带引用片段佐证“库里没有收录”不算错，但单独标记出来供人工复核
        "refusal_with_citation": refused and bool(cite_ids),
    }


def answers_eval(dataset: dict[str, Any], runs: int = 1, max_cases: int | None = None) -> dict[str, Any]:
    """端到端：每条问题走完整 Agent（模型自己决定是否调 rag_search），检查答案/引用/拒答"""
    cases: list[RagCase] = dataset["cases"][:max_cases] if max_cases else dataset["cases"]
    rows: list[dict[str, Any]] = []
    for i, case in enumerate(cases, start=1):
        replies: list[dict[str, Any]] = []
        for _ in range(runs):
            messages = [
                {"role": "system", "content": build_system_prompt()},
                {"role": "user", "content": case.question},
            ]
            r = run_agent(messages)
            check = answer_ok(case, r.reply)
            replies.append({
                "reply": r.reply,
                "steps": r.steps,
                "reason": r.reason,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "latency_ms": r.latency_ms,
                "check": check,
                "run_id": getattr(r, "run_id", ""),
                "retrievals": getattr(r, "retrievals", []) or [],
            })
        row = {
            "id": case.id,
            "question": case.question,
            "answerable": case.answerable,
            "ok": all(x["check"]["ok"] for x in replies),
            "reply": replies[0]["reply"] if replies else "",
            "steps": replies[0]["steps"] if replies else 0,
            "latency_ms": replies[0]["latency_ms"] if replies else 0,
            "replies": replies,
        }
        rows.append(row)
        print(f"[回答] {i}/{len(cases)} {case.id:<4} {'✓' if row['ok'] else '✗'} {case.question}  步数={row['steps']}")
    return _summarize_answers(rows, dataset)


def _summarize_answers(rows: list[dict[str, Any]], dataset: dict[str, Any]) -> dict[str, Any]:
    positive = [r for r in rows if r["answerable"]]
    negative = [r for r in rows if not r["answerable"]]
    pos_ok = sum(1 for r in positive if r["ok"])
    neg_ok = sum(1 for r in negative if r["ok"])
    cited = sum(1 for r in positive if any(x["check"].get("cited") for x in r["replies"]))
    retrieval_calls = sum(
        1 for r in rows for x in r["replies"] if (x.get("retrievals") or [])
    )
    total_replies = sum(len(r["replies"]) for r in rows)
    degraded_replies = sum(
        1 for r in rows for x in r["replies"]
        if any((d or {}).get("degraded") for d in (x.get("retrievals") or []))
    )
    refusal_with_citation = sum(
        1 for r in negative for x in r["replies"]
        if x["check"].get("refusal_with_citation")
    )
    summary = {
        "kind": "answers",
        "dataset": dataset["name"],
        "total": len(rows),
        "positive": len(positive),
        "negative": len(negative),
        "positive_ok": pos_ok,
        "negative_ok": neg_ok,
        "positive_accuracy": round(pos_ok / len(positive), 4) if positive else 0.0,
        "refusal_rate": round(neg_ok / len(negative), 4) if negative else 0.0,
        "citation_rate_on_positive": round(cited / len(positive), 4) if positive else 0.0,
        "steps_avg": round(sum(r["steps"] for r in rows) / len(rows), 2) if rows else 0.0,
        "retrieval_call_rate": round(retrieval_calls / total_replies, 4) if total_replies else 0.0,
        "degraded_reply_rate": round(degraded_replies / total_replies, 4) if total_replies else 0.0,
        "refusal_with_citation": refusal_with_citation,
    }
    print(
        f"\n端到端：正样本答对且带引用 {pos_ok}/{len(positive)} = {summary['positive_accuracy']:.1%}，"
        f"负样本拒答 {neg_ok}/{len(negative)} = {summary['refusal_rate']:.1%}，"
        f"正样本引用率 {summary['citation_rate_on_positive']:.1%}"
    )
    return {"summary": summary, "rows": rows}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RAG 评测：检索层 / 端到端回答")
    parser.add_argument("--retrieval", action="store_true", help="只跑检索层评测（不调生成模型）")
    parser.add_argument("--answers", action="store_true", help="只跑端到端回答评测（调生成模型）")
    parser.add_argument("--both", action="store_true", help="两者都跑")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="评测集 JSON 路径")
    parser.add_argument("--min-score", type=float, default=None, help="覆盖 rag.min_score 阈值")
    parser.add_argument("--strict", action="store_true", help="严格拒答模式：检索不到时不补充库外知识")
    parser.add_argument("--runs", type=int, default=1, help="端到端每条重复次数")
    parser.add_argument("--max-cases", type=int, default=None, help="端到端最多跑几条（调试用）")
    parser.add_argument("--judge", action="store_true",
                        help="端到端跑完后用官方 RAGAS 指标打质量分（需 uv sync --group eval）")
    parser.add_argument("--judge-model", default=None, help="裁判模型（默认用配置里的 eval.judge_model，留空则用 llm.model）")
    parser.add_argument("--judge-workers", type=int, default=None, help="裁判并发数（默认用配置里的 eval.judge_workers）")
    args = parser.parse_args(argv)
    if not (args.retrieval or args.answers or args.both):
        args.retrieval = True

    import muse.config as config

    if args.strict:
        config.RAG_STRICT_KNOWLEDGE_ONLY = True
    dataset = load_dataset(Path(args.dataset))
    sections: dict[str, Any] = {}
    if args.retrieval or args.both:
        sections["retrieval"] = retrieval_eval(dataset, min_score=args.min_score)
    if args.answers or args.both:
        sections["answers"] = answers_eval(dataset, runs=args.runs, max_cases=args.max_cases)
        answers_section = sections["answers"]
        rows = answers_section.get("rows") or []
        if args.judge and rows:
            try:
                from muse.eval.ragas_judge import judge_rows_ragas, summarize_quality
            except ImportError as exc:
                raise SystemExit(
                    "未安装官方 ragas。先执行 `uv sync --group eval` 再重试；"
                    f"不加 --judge 可只跑确定性评测。（{exc}）"
                )

            cases_by_id = {c.id: c for c in dataset["cases"]}
            workers = args.judge_workers or getattr(config, "EVAL_JUDGE_WORKERS", 4)
            backend_meta = judge_rows_ragas(rows, cases_by_id, model=args.judge_model,
                                            workers=max(1, workers))
            answers_section["judge_backend"] = backend_meta
            quality_summary = summarize_quality(rows)
            quality_summary.update(backend_meta)
            answers_section["summary"]["quality"] = quality_summary
            print(
                "[裁判] 忠实度 {f:.2%}  上下文精确率 {p:.2%}  上下文召回率 {r:.2%}".format(
                    f=quality_summary.get("faithfulness") or 0.0,
                    p=quality_summary.get("context_precision") or 0.0,
                    r=quality_summary.get("context_recall") or 0.0,
                )
            )
        if rows:
            from muse.eval.diagnose import summarize_attribution

            answers_section["summary"]["failure_attribution"] = summarize_attribution(rows)

    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = DEFAULT_OUT_DIR / f"rag_{datetime.now():%Y-%m-%d_%H%M}.json"
    out.write_text(textwrap_dumps({
        "dataset": dataset["name"],
        "collection": dataset["collection"],
        "min_score": args.min_score,
        "strict_knowledge_only": bool(getattr(config, "RAG_STRICT_KNOWLEDGE_ONLY", False)),
        "judge_model": (args.judge_model or getattr(config, "EVAL_JUDGE_MODEL", "") or getattr(config, "LLM_MODEL", "")) if args.judge else "",
        "judge_backend": "ragas" if args.judge else "",
        "sections": sections,
    }), encoding="utf-8")
    print(f"评测记录已存 {out}")


def textwrap_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
