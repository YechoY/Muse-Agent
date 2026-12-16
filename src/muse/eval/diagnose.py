"""RAG 失败归因：把一条没通过的样本定位到最可能的出错阶段。

定位口径（按证据强弱给出单一主因，便于统计）：
1. 模型根本没调检索工具 → no_retrieval_call
2. 检索返回 0 条，且确有候选被阈值过滤 → threshold_filtered
3. 检索返回 0 条，且存在降级通道 → retrieval_degraded
4. 检索返回 0 条（没有候选或索引为空） → retrieval_empty
5. 检索到了片段，但那几片里有通道降级 → retrieval_degraded
6. 裁判的 context_recall==0（参考答案要点不在上下文里） → evidence_not_retrieved
   context_recall 在 (0,1) → evidence_partially_retrieved
7. 正样本：关键词在但没引用 → missing_citation
8. 正样本：关键词缺失 → answer_incomplete
9. 负样本：没拒答 → over_answer
10. 其它 → generation_incorrect

通过/不通过由确定性规则（answer_ok）判定。官方 RAGAS 的 answer_correctness 是连续分
（Factual+Semantic），只作质量指标，不参与二元裁决；裁判只用于 context_recall 归因和
“裁判失败”标记。judge_failed 只在该条裁判报错时出现（不会被静默当通过）。
"""

from __future__ import annotations

from collections import Counter
from typing import Any

ATTRIBUTION_LABELS = {
    "no_retrieval_call": "模型没有调用检索",
    "retrieval_empty": "检索无结果（索引无相关内容）",
    "threshold_filtered": "候选全部被相关性阈值筛掉",
    "retrieval_degraded": "检索通道降级",
    "evidence_not_retrieved": "上下文未覆盖参考答案要点（召回失败）",
    "evidence_partially_retrieved": "上下文只覆盖了部分参考答案要点",
    "missing_citation": "回答缺少 [片段N] 引用",
    "answer_incomplete": "回答缺少关键要点",
    "over_answer": "负样本未拒答（可能编造）",
    "generation_incorrect": "生成内容不正确",
    "judge_failed": "裁判调用或解析失败",
    "unknown": "未能归类",
}


def _result(code: str, detail: str = "") -> dict[str, str]:
    return {"code": code, "label": ATTRIBUTION_LABELS.get(code, code), "detail": detail}


def _last_retrieval(retrievals: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    if not retrievals:
        return None
    return retrievals[-1] or {}


def attribute_row(
    answerable: bool,
    check: dict[str, Any],
    retrievals: list[dict[str, Any]] | None,
    quality: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """返回失败归因；通过（或无从判断）时返回 None。

    answerable 是数据集里的金标；check 来自 answer_ok；quality 可选（官方 RAGAS 结果）。
    """
    rule_ok = bool(check.get("ok"))
    judge_failed = False
    if quality and quality.get("error"):
        judge_failed = True
    # 规则通过但裁判调用失败：优先标出来，不能当作通过（否则评测会静默丢样本）
    if judge_failed and rule_ok:
        return _result("judge_failed", str(quality.get("error", "")))
    # 通过条件只看确定性规则；裁判连续分不参与二元裁决
    if rule_ok:
        return None
    last = _last_retrieval(retrievals)
    if last is None:
        return _result("no_retrieval_call")

    degraded = last.get("degraded") or []
    hits = last.get("hits") or []
    dropped = int(last.get("dropped_by_threshold") or 0)
    if not hits:
        if degraded:
            return _result("retrieval_degraded", "; ".join(map(str, degraded)))
        if dropped > 0:
            return _result(
                "threshold_filtered",
                f"候选 {dropped} 个被 min_score={last.get('min_score')} 过滤",
            )
        return _result("retrieval_empty")
    if degraded:
        return _result("retrieval_degraded", "; ".join(map(str, degraded)))

    recall = quality.get("context_recall") if quality and not judge_failed else None
    if isinstance(recall, (int, float)):
        if recall <= 0:
            return _result("evidence_not_retrieved", f"context_recall={recall}")
        if recall < 1:
            return _result("evidence_partially_retrieved", f"context_recall={recall}")

    if answerable:
        if check.get("has_keywords") and not check.get("cited"):
            return _result("missing_citation")
        if not check.get("has_keywords"):
            return _result("answer_incomplete")
        return _result("generation_incorrect")
    if not check.get("refused"):
        return _result("over_answer")
    return _result("generation_incorrect")


def summarize_attribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """对每条 row 计算主因（没有则通过），返回计数汇总并写回 row['attribution']。

    回答本身是模型调用失败（reason == "error"，如配额耗尽/网络错误）的行不算“答错”，
    单列在 errors/error_ids 里，不进入归因计数——否则会把上游故障误统计成检索/生成失败。
    """
    counts: Counter[str] = Counter()
    failed: list[str] = []
    errors: list[str] = []
    for row in rows:
        first = (row.get("replies") or [{}])[0]
        if first and first.get("reason") == "error":
            row["attribution"] = None
            errors.append(row.get("id", ""))
            continue
        quality = row.get("quality") or (first.get("quality") if first else None)
        attribution = attribute_row(
            answerable=bool(row.get("answerable")),
            check=(first.get("check") or {}),
            retrievals=(first.get("retrievals") or []),
            quality=quality,
        )
        row["attribution"] = attribution
        if attribution is None:
            continue
        failed.append(row.get("id", ""))
        counts[attribution["code"]] += 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "total": len(rows),
        "failed": len(failed),
        "failed_ids": failed,
        "errors": len(errors),
        "error_ids": errors,
        "counts": [
            {
                "code": code,
                "label": ATTRIBUTION_LABELS.get(code, code),
                "count": count,
                "share_of_failures": round(count / len(failed), 4) if failed else 0.0,
            }
            for code, count in ordered
        ],
    }
