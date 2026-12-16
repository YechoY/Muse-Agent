"""官方 RAGAS 质量指标（可选依赖 `eval`，按需导入）。

为什么用官方库而不是自实现“RAGAS 风格”：
- “RAGAS 风格”不等于 RAGAS。想和社区/论文数字对照，必须用官方库和它自己的 prompt。
  本模块用 ragas>=0.4.4 的 collections 指标（async 接口）给回答打分，输出写到
  row["quality"] 结构里，方便 summarize_quality / 失败归因 / 报告沿用同一份 schema。

指标与适用口径（参考 RAGAS 官方定义，可适用性由我们按样本类型裁剪）：
- faithfulness：回答声明是否有检索上下文支持。上下文为空的样本（检索失败）不计算。
- context_precision（WithReference）：片段排序质量。只对 answerable 且带参考答案的样本计算。
- context_recall：参考答案要点是否被上下文覆盖。同上。
- answer_correctness：回答与参考答案是否一致（Factual + Semantic 加权）。
  负样本没有 reference_answer，这里用统一的“应拒答、不编造”参考行为文本作 reference。
- answer_relevancy：回答是否切题（生成问题再算语义相似度）。拒答样本天然不切题，只对
  answerable 样本计算，避免把“正确拒答”误伤成低相关性。
- context_entities_recall 等其他指标：当前评测集不要求，先不接。

注意：
- RAGAS 内部用 instructor 做结构化输出，要求模型 provider 支持 OpenAI 兼容 + JSON 解析；
  实测 qwen4-max 可跑通。
- max_tokens 必须给够（默认 1024 会把 AnswerCorrectness 截断），这里用 4096。
- 失败（超时/解析/截断）只记录在该条的 error 上，不拖垮整轮评测。
- 这是可选依赖组 `eval`（uv sync --group eval），默认不装。

用法（由 `muse.eval.rag --judge` 调用）：
    python -m muse.eval.rag --answers --strict --judge
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

import muse.config as _config
from muse.config import LLM_MODEL

NEGATIVE_REFERENCE = "知识库中没有该问题的答案，应当明确告知无法回答，不编造或推测答案。"


def default_judge_model() -> str:
    return getattr(_config, "EVAL_JUDGE_MODEL", "") or LLM_MODEL


def default_judge_timeout() -> float:
    return float(getattr(_config, "EVAL_JUDGE_TIMEOUT", 60.0) or 60.0)


def _ensure_tracking_off() -> None:
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")


def _contexts_of(retrievals: list[dict[str, Any]] | None) -> list[str]:
    """取最后一次检索返回的完整片段原文。"""
    if not retrievals:
        return []
    last = retrievals[-1] or {}
    contexts = last.get("contexts")
    if isinstance(contexts, list):
        return [str(c) for c in contexts if str(c).strip()]
    return [str(h.get("text", "")) for h in (last.get("hits") or []) if str(h.get("text", "")).strip()]


def _build_llm(model: str | None):
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    import muse.config as config

    model = model or default_judge_model()
    client = AsyncOpenAI(
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_BASE_URL,
        timeout=default_judge_timeout(),
    )
    # max_tokens 必须给够：默认 1024 会把 AnswerCorrectness 的结构化输出截断。
    return llm_factory(model, client=client, max_tokens=4096)


def _build_embeddings():
    from openai import AsyncOpenAI
    from ragas.embeddings import OpenAIEmbeddings

    import muse.config as config

    if not (config.RAG_EMBEDDING_BASE_URL and config.RAG_EMBEDDING_API_KEY):
        raise RuntimeError("缺少 RAG_EMBEDDING_BASE_URL / RAG_EMBEDDING_API_KEY，无法计算 answer_relevancy/answer_correctness")
    client = AsyncOpenAI(
        api_key=config.RAG_EMBEDDING_API_KEY,
        base_url=config.RAG_EMBEDDING_BASE_URL,
        timeout=config.RAG_HTTP_TIMEOUT,
    )
    return OpenAIEmbeddings(client=client, model=config.RAG_EMBEDDING_MODEL)


def _metrics(llm, embeddings):
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    return {
        "faithfulness": Faithfulness(llm=llm),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "answer_correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
    }


async def _score_with_retry(coro_factory, timeout: float):
    """外层再包一层超时 + 重试一次（RAGAS 内部有自己的重试，这里兜住卡死）。"""
    last_exc: Exception | None = None
    for _ in range(2):
        try:
            return await asyncio.wait_for(coro_factory(), timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - 记到 quality.error，不能让整轮评测崩
            last_exc = exc
    raise last_exc if last_exc is not None else RuntimeError("ragas metric failed")


async def _score_row(row: dict[str, Any], case: Any, metrics: dict[str, Any], timeout: float) -> dict[str, Any]:
    reply_raw = row.get("replies") or []
    first = reply_raw[0] if reply_raw else {"reply": row.get("reply", ""), "retrievals": []}
    response = first.get("reply", "") or ""
    question = row.get("question") or getattr(case, "question", "")
    contexts = _contexts_of(first.get("retrievals"))
    answerable = bool(getattr(case, "answerable", True))
    reference = (getattr(case, "reference_answer", "") or "").strip()
    reference = reference or ("" if answerable else NEGATIVE_REFERENCE)

    out: dict[str, Any] = {
        "backend": "ragas",
        "model": getattr(metrics.get("llm"), "model", "") or default_judge_model(),
        "contexts_count": len(contexts),
        "faithfulness": None,
        "context_precision": None,
        "context_recall": None,
        "answer_correctness": None,
        "answer_relevancy": None,
    }
    errors: dict[str, str] = {}

    async def run(name: str, factory):
        try:
            result = await _score_with_retry(factory, timeout)
            value = float(result.value)
            out[name] = round(max(0.0, min(1.0, value)), 4)
            out[f"{name}_reason"] = str(getattr(result, "reason", "") or "")
        except Exception as exc:  # noqa: BLE001
            errors[name] = f"{type(exc).__name__}: {str(exc)[:200]}"

    jobs = []
    if contexts:
        jobs.append(run("faithfulness", lambda: metrics["faithfulness"].ascore(
            user_input=question, response=response, retrieved_contexts=contexts)))
    if answerable and reference and contexts:
        jobs.append(run("context_precision", lambda: metrics["context_precision"].ascore(
            user_input=question, reference=reference, retrieved_contexts=contexts)))
        jobs.append(run("context_recall", lambda: metrics["context_recall"].ascore(
            user_input=question, retrieved_contexts=contexts, reference=reference)))
    if reference:
        jobs.append(run("answer_correctness", lambda: metrics["answer_correctness"].ascore(
            user_input=question, response=response, reference=reference)))
    if answerable:
        jobs.append(run("answer_relevancy", lambda: metrics["answer_relevancy"].ascore(
            user_input=question, response=response)))
    await asyncio.gather(*jobs)

    if errors:
        out["error"] = "; ".join(f"{k}: {v}" for k, v in errors.items())
    return out


async def _judge_all(rows: list[dict[str, Any]], cases_by_id: dict[str, Any],
                     model: str | None, workers: int) -> dict[str, Any]:
    llm = _build_llm(model)
    embeddings = _build_embeddings()
    metrics = _metrics(llm, embeddings)
    metrics["llm"] = llm  # type: ignore[assignment]
    timeout = default_judge_timeout()
    semaphore = asyncio.Semaphore(max(1, workers))

    results: list[dict[str, Any] | None] = [None] * len(rows)

    async def one(index: int, row: dict[str, Any]):
        reply_raw = row.get("replies") or []
        first = reply_raw[0] if reply_raw else {}
        if first.get("reason") == "error":
            return index, {"skipped": "answer_error", "backend": "ragas"}
        case = cases_by_id.get(row.get("id"))
        if case is None:
            return index, {"error": "缺少对应用例", "backend": "ragas"}
        async with semaphore:
            return index, await _score_row(row, case, metrics, timeout)

    tasks = [one(i, row) for i, row in enumerate(rows)]
    for index, quality in await asyncio.gather(*tasks):
        results[index] = quality
    for row, quality in zip(rows, results):
        row["quality"] = quality
    print(f"[裁判] 已评估 {sum(1 for r in rows if r.get('quality'))}/{len(rows)} 条（backend=ragas {ragas_version()}）")
    return {"backend": "ragas", "version": ragas_version()}


def ragas_version() -> str:
    try:
        import importlib.metadata as m

        return m.version("ragas")
    except Exception:  # noqa: BLE001
        return ""


def _metric_average(rows: list[dict[str, Any]], metric: str) -> tuple[float | None, int]:
    values = [
        row_value
        for r in rows
        for row_value in [(r.get("quality") or {}).get(metric)]
        if row_value is not None and isinstance(row_value, (int, float))
    ]
    if not values:
        return None, 0
    return round(sum(values) / len(values), 4), len(values)


def summarize_quality(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """对带 quality 字段的行计算各指标均值与有效样本数"""
    summary: dict[str, Any] = {
        "judged": 0,
        "failed": 0,
        "skipped_answer_errors": 0,
        "judge_model": "",
    }
    models = set()
    for r in rows:
        q = r.get("quality") or {}
        if not q:
            continue
        if q.get("skipped"):
            summary["skipped_answer_errors"] += 1
            continue
        if q.get("error"):
            summary["failed"] += 1
        else:
            summary["judged"] += 1
            if q.get("model"):
                models.add(q["model"])
    if models:
        summary["judge_model"] = ",".join(sorted(models))
    for metric in ("faithfulness", "context_precision", "context_recall",
                   "answer_correctness", "answer_relevancy"):
        avg, n = _metric_average(rows, metric)
        summary[metric] = avg
        summary[f"{metric}_n"] = n
    return summary


def judge_rows_ragas(rows: list[dict[str, Any]], cases_by_id: dict[str, Any],
                     model: str | None = None, workers: int = 4) -> dict[str, Any]:
    """给 rows 原地写 quality（官方 RAGAS 指标），返回后端元信息。"""
    _ensure_tracking_off()
    return asyncio.run(_judge_all(rows, cases_by_id, model=model, workers=workers))
