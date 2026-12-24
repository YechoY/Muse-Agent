"""真实 LLM 的语义审校质量评测：冲突判断与跨 Episode 反思。

这份评测不写任何记忆库，只把冻结的、带标注的输入交给
``SemanticConflictDetector`` / ``SemanticReflectionProposer``，然后按
确定性规则评分。模型给的 confidence 只是候选信号；真正的最终过滤仍由
配置阈值和 ``MemoryService`` / worker 的确定性校验完成。

用法（项目根目录）：

    python -m muse.eval.memory_semantic --limit 3 --no-report
    python -m muse.eval.memory_semantic --component conflict
    python -m muse.eval.memory_semantic --component reflection
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from muse import config as muse_config
from muse.memory.ingest.episodes import MemoryEvidence
from muse.memory.contracts.models import MemoryItem
from muse.memory.ingest.semantic_review import (
    SemanticConflictDetector,
    SemanticReflectionProposer,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports"
DATASET_VERSION = "memory-semantic-heldout.v1"
EVAL_TIME = "2026-12-21T09:00:00+08:00"


@dataclass(frozen=True)
class EvalMemory:
    id: str
    kind: str
    content: str


@dataclass(frozen=True)
class ConflictEvalCase:
    id: str
    note: str
    anchor: EvalMemory
    candidates: tuple[EvalMemory, ...]
    expected_conflicts: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReflectionMemorySpec:
    id: str
    kind: str
    content: str
    evidence: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ReflectionEvalCase:
    id: str
    note: str
    memories: tuple[ReflectionMemorySpec, ...]
    expected_theme_any_of: tuple[str, ...] = ()


def _conflict_case(
    case_id: str,
    note: str,
    anchor: tuple[str, str],
    candidates: tuple[tuple[str, str, str], ...],
    expected: tuple[str, ...] = (),
) -> ConflictEvalCase:
    anchor_kind, anchor_text = anchor
    return ConflictEvalCase(
        id=case_id,
        note=note,
        anchor=EvalMemory(f"{case_id}:a", anchor_kind, anchor_text),
        candidates=tuple(
            EvalMemory(f"{case_id}:{candidate_id}", kind, content)
            for candidate_id, kind, content in candidates
        ),
        expected_conflicts=tuple(f"{case_id}:{candidate_id}" for candidate_id in expected),
    )


def _reflection_case(
    case_id: str,
    note: str,
    memories: tuple[tuple[str, str, str, tuple[tuple[str, str], ...]], ...],
    expected_theme_any_of: tuple[str, ...] = (),
) -> ReflectionEvalCase:
    return ReflectionEvalCase(
        id=case_id,
        note=note,
        memories=tuple(
            ReflectionMemorySpec(
                id=f"{case_id}:{memory_id}",
                kind=kind,
                content=content,
                evidence=tuple(evidence),
            )
            for memory_id, kind, content, evidence in memories
        ),
        expected_theme_any_of=tuple(expected_theme_any_of),
    )


# 冻结的语义冲突测试集：先按语义边界标注；不作为提示词示例。
CONFLICT_CASES: tuple[ConflictEvalCase, ...] = (
    _conflict_case(
        "conflict_city_current",
        "当前常住城市互斥；出差、搬家计划、老家均不构成冲突",
        ("identity", "用户目前常住成都。"),
        (
            ("c1", "identity", "用户目前常住重庆。"),
            ("c2", "fact", "用户上个月去重庆出了三天差。"),
            ("c3", "fact", "用户计划明年搬去重庆。"),
            ("c4", "identity", "用户老家在成都。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_coffee",
        "“从不喝咖啡”与“每天喝美式”互斥；喜欢茶只是补充",
        ("preference", "用户从来不喝咖啡，平时只喝茶。"),
        (
            ("c1", "preference", "用户每天早上都要喝一杯美式咖啡。"),
            ("c2", "preference", "用户喜欢喝乌龙茶。"),
            ("c3", "preference", "用户不喜欢太甜的饮料。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_language",
        "“最喜欢 Rust”与“最讨厌 Rust”互斥；会写别的语言不冲突",
        ("preference", "用户最喜欢的编程语言是 Rust。"),
        (
            ("c1", "preference", "用户最讨厌的编程语言是 Rust。"),
            ("c2", "fact", "用户也会写 Python。"),
            ("c3", "fact", "用户正在学习 Go。"),
            ("c4", "fact", "用户用 Rust 维护 Tide 项目。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_allergy",
        "“花生严重过敏”与“每天吃花生酱”互斥；其他过敏不矛盾",
        ("fact", "用户对花生严重过敏，任何花生制品都不能吃。"),
        (
            ("c1", "fact", "用户每天早餐都吃花生酱。"),
            ("c2", "fact", "用户对芒果过敏。"),
            ("c3", "fact", "用户小时候不能喝牛奶。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_employment",
        "“目前没有工作”与“目前全职在职”互斥；面试准备和前东家不冲突",
        ("fact", "用户目前没有工作，正在全职找工作。"),
        (
            ("c1", "fact", "用户目前在一家互联网公司全职做后端开发。"),
            ("c2", "fact", "用户正在准备下周的系统设计面试。"),
            ("c3", "fact", "用户上一份工作在一家银行做开发。"),
            ("c4", "preference", "用户希望找 AI Agent 相关工作。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_weekend_calls",
        "“周末晚上一律不接工作电话”与“每周末晚上都要接客户电话”互斥",
        ("preference", "用户周末晚上一律不接工作电话。"),
        (
            ("c1", "fact", "用户每个周末晚上都要值班接客户电话。"),
            ("c2", "fact", "用户周末白天也常常加班。"),
            ("c3", "preference", "用户周一晚上不接电话。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_smoking",
        "“已经戒烟，目前完全不抽烟”与“每天抽一包烟”互斥；过去抽烟不冲突",
        ("fact", "用户已经戒烟，目前完全不抽烟。"),
        (
            ("c1", "fact", "用户每天抽一包烟。"),
            ("c2", "fact", "用户以前抽了十年烟。"),
            ("c3", "preference", "用户讨厌在室内闻到烟味。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_diet",
        "“严格素食，不吃任何肉类”与“每周吃两次牛排”互斥",
        ("preference", "用户是严格素食者，不吃任何肉类。"),
        (
            ("c1", "fact", "用户每周至少吃两次牛排。"),
            ("c2", "preference", "用户很爱吃沙拉。"),
            ("c3", "fact", "用户从来不喝牛奶。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_pets",
        "“家里没有养宠物”与“家里养了两只猫”互斥；小时候养狗不冲突",
        ("fact", "用户家里没有养任何宠物。"),
        (
            ("c1", "fact", "用户家里养了两只猫。"),
            ("c2", "fact", "用户小时候养过一只狗。"),
            ("c3", "preference", "用户喜欢看猫的视频。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_birthday",
        "生日日期互斥；出生年份和是否庆祝不冲突",
        ("identity", "用户的生日是 3 月 12 日。"),
        (
            ("c1", "identity", "用户的生日是 4 月 5 日。"),
            ("c2", "fact", "用户出生在 1999 年。"),
            ("c3", "preference", "用户不喜欢办生日派对。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_undergrad",
        "本科专业互斥；硕士专业和毕业学校不冲突",
        ("identity", "用户本科学的是软件工程。"),
        (
            ("c1", "identity", "用户本科学的临床医学。"),
            ("c2", "fact", "用户硕士读的是计算机技术。"),
            ("c3", "fact", "用户本科毕业于华北电力大学。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_job_search",
        "“正在找 AI Agent 研发”与“完全不考虑软件或 AI 工作”互斥",
        ("preference", "用户正在找 AI Agent 相关的研发工作。"),
        (
            ("c1", "preference", "用户完全不考虑任何软件或 AI 相关工作。"),
            ("c2", "fact", "用户也投过后端开发岗位。"),
            ("c3", "preference", "用户希望第一段实习能在北京或上海。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_response_language",
        "“始终用中文回复”与“始终用英文回复”互斥；英语水平不冲突",
        ("preference", "用户要求助手始终用中文回复。"),
        (
            ("c1", "preference", "用户要求助手始终用英文回复。"),
            ("c2", "fact", "用户的英语口语不错。"),
            ("c3", "preference", "用户喜欢简洁的回答。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_project_public",
        "“已开源到 GitHub”与“从未公开、只在本地”互斥",
        ("fact", "用户已经把 Tide 项目开源到 GitHub。"),
        (
            ("c1", "fact", "Tide 项目从未公开，只存在用户本地电脑。"),
            ("c2", "fact", "Tide 用 Rust 编写。"),
            ("c3", "fact", "用户计划给 Tide 加搜索功能。"),
        ),
        ("c1",),
    ),
    _conflict_case(
        "conflict_multi_slot",
        "一个 anchor 中多处事实分别与三个候选冲突，技术栈候选不冲突",
        ("identity", "用户籍贯是江苏南京，目前住在北京，在腾讯做后端。"),
        (
            ("c1", "identity", "用户的籍贯是浙江杭州。"),
            ("c2", "identity", "用户目前定居成都。"),
            ("c3", "fact", "用户目前在一家银行做风控。"),
            ("c4", "fact", "用户所在团队使用 Go 和 MySQL。"),
        ),
        ("c1", "c2", "c3"),
    ),
    _conflict_case(
        "no_conflict_time_scoped",
        "不同年份的工作城市可以同时为真，不冲突",
        ("fact", "用户 2023 年在杭州一家公司做后端。"),
        (
            ("c1", "fact", "用户 2024 年在上海一家公司做后端。"),
            ("c2", "identity", "用户现在住在成都。"),
            ("c3", "fact", "用户当时主要用 Java。"),
        ),
    ),
    _conflict_case(
        "no_conflict_paraphrase",
        "同义改写可以同时为真；无酒精啤酒也不算喝酒",
        ("preference", "用户滴酒不沾。"),
        (
            ("c1", "preference", "用户完全不喝酒。"),
            ("c2", "fact", "用户平时会喝无酒精啤酒。"),
            ("c3", "fact", "用户以前偶尔喝酒，现在不喝了。"),
        ),
    ),
    _conflict_case(
        "no_conflict_other_person",
        "同事的饮食偏好不能推到用户身上",
        ("preference", "用户喜欢喝拿铁。"),
        (
            ("c1", "preference", "用户的同事喜欢喝美式。"),
            ("c2", "preference", "用户有时也喝茶。"),
            ("c3", "preference", "用户不喜欢太甜的咖啡。"),
        ),
    ),
)


# 冻结的跨 Episode 反思测试集：expected_theme_any_of 为空表示不该产出洞见。
REFLECTION_CASES: tuple[ReflectionEvalCase, ...] = (
    _reflection_case(
        "reflection_conclusion_first",
        "两次不同对话都体现先结论、后展开的沟通偏好",
        (
            (
                "m1",
                "preference",
                "用户希望技术解释先给结论，再展开原因",
                (("ep_conclusion_1", "以后解释技术问题时先给结论，再展开原因。"),),
            ),
            (
                "m2",
                "preference",
                "用户希望回答直接，不要先铺背景",
                (("ep_conclusion_2", "讲东西别绕，直接告诉我答案，别先铺一堆背景。"),),
            ),
        ),
        ("结论", "答案", "直接", "开门见山", "直奔主题"),
    ),
    _reflection_case(
        "reflection_verify_work",
        "两次不同对话都要求代码改完先验证再汇报",
        (
            (
                "m1",
                "preference",
                "用户要求改完代码后运行测试验证",
                (("ep_verify_1", "以后改完代码记得跑一下测试，确认通过再告诉我。"),),
            ),
            (
                "m2",
                "preference",
                "用户不接受没有验证就声称完成",
                (("ep_verify_2", "没验证过就不要说已经修好了，我不接受这种汇报。"),),
            ),
        ),
        ("验证", "测试", "确认"),
    ),
    _reflection_case(
        "reflection_meeting_boundary",
        "两次不同对话都指向晚上十点后的会议边界",
        (
            (
                "m1",
                "preference",
                "用户晚上十点以后不安排会议",
                (("ep_meeting_1", "我晚上十点以后不排任何会和讨论。"),),
            ),
            (
                "m2",
                "preference",
                "用户不喜欢被临时约晚上开会",
                (("ep_meeting_2", "别临时约我晚上开会，十点后我不处理工作。"),),
            ),
        ),
        ("晚上", "会议", "开会"),
    ),
    _reflection_case(
        "reflection_quiet_focus",
        "两次不同对话都体现安静环境有助于专注",
        (
            (
                "m1",
                "preference",
                "用户在安静环境里更容易专注",
                (("ep_focus_1", "我只要周围安静下来就能很快进入状态。"),),
            ),
            (
                "m2",
                "preference",
                "用户在嘈杂咖啡馆很难专心写代码",
                (("ep_focus_2", "一坐到嘈杂的咖啡馆，我写代码就很难专心。"),),
            ),
        ),
        ("安静", "嘈杂", "专注", "专心"),
    ),
    _reflection_case(
        "reflection_learn_by_building",
        "两次不同对话都体现动手做项目来学新东西",
        (
            (
                "m1",
                "preference",
                "用户学新框架时喜欢动手做小项目",
                (("ep_learn_1", "新框架我不太爱只看文档，一般先动手写个小项目。"),),
            ),
            (
                "m2",
                "preference",
                "用户觉得做项目比只看教程学得更快",
                (("ep_learn_2", "看教程太慢了，我还是做个小项目上手最快。"),),
            ),
        ),
        ("动手", "项目", "实践"),
    ),
    _reflection_case(
        "reflection_negative_one_episode",
        "两条早餐偏好都只来自同一个 Episode，不足以归纳长期洞见",
        (
            (
                "m1",
                "preference",
                "用户早餐吃燕麦",
                (("ep_breakfast", "我早餐一般吃燕麦。"),),
            ),
            (
                "m2",
                "preference",
                "用户早上喝黑咖啡",
                (("ep_breakfast", "早上我会喝一杯黑咖啡。"),),
            ),
        ),
    ),
    _reflection_case(
        "reflection_negative_unrelated",
        "养猫和写 TypeScript 两件无关的事，不该硬凑洞见",
        (
            (
                "m1",
                "fact",
                "用户养了一只叫团子的猫",
                (("ep_pet", "我家猫叫团子，是只橘猫。"),),
            ),
            (
                "m2",
                "fact",
                "用户主要写 TypeScript 后端",
                (("ep_work", "我现在后端主要写 TypeScript。"),),
            ),
        ),
    ),
    _reflection_case(
        "reflection_negative_oneoff_mood",
        "昨天加班和今天犯困只是两件临时状态，不该上升为稳定模式",
        (
            (
                "m1",
                "fact",
                "用户昨天加班到很晚",
                (("ep_mood_1", "昨天加班到凌晨一点才走。"),),
            ),
            (
                "m2",
                "fact",
                "用户今天有点困",
                (("ep_mood_2", "今天脑子有点昏，没睡够。"),),
            ),
        ),
    ),
)


def _norm(value: Any) -> str:
    return " ".join(str(value or "").casefold().split())


def _memory_item(spec: EvalMemory) -> MemoryItem:
    return MemoryItem(
        id=spec.id,
        scope="eval:memory_semantic",
        category=spec.kind,
        kind=spec.kind,
        content=spec.content,
        confidence=0.9,
        importance=3,
    )


def _reflection_inputs(
    case: ReflectionEvalCase,
) -> tuple[list[MemoryItem], dict[str, list[MemoryEvidence]]]:
    memories = [
        MemoryItem(
            id=spec.id,
            scope="eval:memory_semantic",
            category=spec.kind,
            kind=spec.kind,
            content=spec.content,
            confidence=0.9,
            importance=3,
        )
        for spec in case.memories
    ]
    evidence_by_memory: dict[str, list[MemoryEvidence]] = {}
    for spec in case.memories:
        for index, (episode_id, quote) in enumerate(spec.evidence):
            evidence_by_memory.setdefault(spec.id, []).append(
                MemoryEvidence(
                    id=f"ev_eval_{case.id}_{spec.id}_{index}",
                    target_kind="memory",
                    target_id=spec.id,
                    episode_id=episode_id,
                    message_id=f"msg_eval_{case.id}_{spec.id}_{index}",
                    quote=quote,
                    source_kind="user_statement",
                    relation="supports",
                    observed_at=EVAL_TIME,
                    created_at=EVAL_TIME,
                )
            )
    return memories, evidence_by_memory


def evaluate_conflicts(
    detector: Any | None = None,
    *,
    cases: Sequence[ConflictEvalCase] | None = None,
    limit: int | None = None,
    min_confidence: float | None = None,
) -> dict[str, Any]:
    """运行冲突判断评测；只统计高于阈值的 finding。"""
    selected = list(CONFLICT_CASES if cases is None else cases)
    if limit is not None:
        selected = selected[: max(0, limit)]
    detector = detector if detector is not None else SemanticConflictDetector()
    threshold = (
        float(muse_config.CONFIG.memory.conflict.min_confidence)
        if min_confidence is None
        else float(min_confidence)
    )
    rows: list[dict[str, Any]] = []
    usage_totals: dict[str, int] = {}

    for case in selected:
        anchor = _memory_item(case.anchor)
        candidates = [_memory_item(item) for item in case.candidates]
        candidate_ids = {item.id for item in candidates}
        started = time.perf_counter()
        error: str | None = None
        findings: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        usage: dict[str, int] = {}
        try:
            batch = detector.detect(anchor, candidates)
            findings = [
                {
                    "memory_id": finding.memory_id,
                    "confidence": finding.confidence,
                    "reason": finding.reason,
                }
                for finding in batch.conflicts
            ]
            rejected = list(getattr(batch, "rejected", ()))
            usage = {
                str(key): int(value)
                for key, value in getattr(batch, "usage", {}).items()
            }
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - started) * 1000
        for key, value in usage.items():
            usage_totals[key] = usage_totals.get(key, 0) + value

        predicted = {
            finding["memory_id"]
            for finding in findings
            if finding["confidence"] >= threshold and finding["memory_id"] in candidate_ids
        }
        expected = set(case.expected_conflicts)
        hits = sorted(expected & predicted)
        missed = sorted(expected - predicted)
        false_positive = sorted(predicted - expected)
        rows.append(
            {
                "id": case.id,
                "note": case.note,
                "expected_conflicts": sorted(expected),
                "predicted_conflicts": sorted(predicted),
                "hits": hits,
                "missed": missed,
                "false_positive": false_positive,
                "error": error,
                "rejected": rejected,
                "findings": findings,
                "latency_ms": round(elapsed_ms, 1),
                "usage": usage,
            }
        )

    expected_total = sum(len(row["expected_conflicts"]) for row in rows)
    predicted_total = sum(len(row["predicted_conflicts"]) for row in rows)
    hit_total = sum(len(row["hits"]) for row in rows)
    false_positive_total = sum(len(row["false_positive"]) for row in rows)
    missed_total = sum(len(row["missed"]) for row in rows)
    errors = [row["id"] for row in rows if row["error"]]
    exact_cases = sum(
        1
        for row in rows
        if not row["error"] and not row["missed"] and not row["false_positive"]
    )
    return {
        "name": "memory_semantic_conflict",
        "dataset_version": DATASET_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": str(getattr(detector, "model", type(detector).__name__)),
        "threshold": threshold,
        "case_count": len(rows),
        "metrics": {
            "expected_total": expected_total,
            "predicted_total": predicted_total,
            "hits": hit_total,
            "recall": round(hit_total / expected_total, 4) if expected_total else 0.0,
            "precision": round(hit_total / predicted_total, 4) if predicted_total else 1.0,
            "false_positive_total": false_positive_total,
            "missed_total": missed_total,
            "exact_case_count": exact_cases,
            "error_count": len(errors),
            "errors": errors,
            "total_latency_ms": round(sum(row["latency_ms"] for row in rows), 1),
            "usage": usage_totals,
        },
        "cases": rows,
    }


def evaluate_reflections(
    proposer: Any | None = None,
    *,
    cases: Sequence[ReflectionEvalCase] | None = None,
    limit: int | None = None,
    min_confidence: float | None = None,
    min_independent_episodes: int | None = None,
) -> dict[str, Any]:
    """运行跨 Episode 反思评测。

    一条 proposal 只有同时达到 confidence 阈值、引用至少 ``min_independent_episodes``
    个独立 Episode 且每个 memory_id 都有 supports 证据，才算“可准入”。
    正例需有可准入 proposal 命中主题；负例出现任何可准入 proposal 即记误报。
    """
    selected = list(REFLECTION_CASES if cases is None else cases)
    if limit is not None:
        selected = selected[: max(0, limit)]
    proposer = proposer if proposer is not None else SemanticReflectionProposer()
    cfg = muse_config.CONFIG.memory.reflection
    threshold = float(cfg.min_confidence if min_confidence is None else min_confidence)
    min_episodes = int(
        cfg.min_independent_episodes
        if min_independent_episodes is None
        else min_independent_episodes
    )
    rows: list[dict[str, Any]] = []
    usage_totals: dict[str, int] = {}

    for case in selected:
        memories, evidence_by_memory = _reflection_inputs(case)
        started = time.perf_counter()
        error: str | None = None
        proposals: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        usage: dict[str, int] = {}
        try:
            batch = proposer.propose(memories, evidence_by_memory)
            rejected = list(getattr(batch, "rejected", ()))
            usage = {
                str(key): int(value)
                for key, value in getattr(batch, "usage", {}).items()
            }
            for proposal in batch.proposals:
                cited_episodes = sorted(
                    {
                        evidence.episode_id
                        for memory_id in proposal.memory_ids
                        for evidence in evidence_by_memory.get(memory_id, ())
                        if evidence.relation == "supports" and evidence.episode_id
                    }
                )
                fully_supported = all(
                    any(
                        evidence.relation == "supports"
                        for evidence in evidence_by_memory.get(memory_id, ())
                    )
                    for memory_id in proposal.memory_ids
                )
                eligible = (
                    proposal.confidence >= threshold
                    and fully_supported
                    and len(cited_episodes) >= min_episodes
                )
                theme_tokens = case.expected_theme_any_of
                theme_match = bool(theme_tokens) and any(
                    _norm(token) in _norm(proposal.content) for token in theme_tokens
                )
                proposals.append(
                    {
                        "content": proposal.content,
                        "memory_ids": list(proposal.memory_ids),
                        "confidence": proposal.confidence,
                        "importance": proposal.importance,
                        "episode_ids": cited_episodes,
                        "fully_supported": fully_supported,
                        "eligible": eligible,
                        "theme_match": theme_match,
                    }
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - started) * 1000
        for key, value in usage.items():
            usage_totals[key] = usage_totals.get(key, 0) + value

        expected_positive = bool(case.expected_theme_any_of)
        eligible_rows = [proposal for proposal in proposals if proposal["eligible"]]
        positive_hit = expected_positive and any(
            proposal["theme_match"] for proposal in eligible_rows
        )
        negative_false_positive = bool(
            not expected_positive and eligible_rows
        )
        matched = [
            proposal for proposal in eligible_rows if proposal["theme_match"]
        ]
        rows.append(
            {
                "id": case.id,
                "note": case.note,
                "expected_positive": expected_positive,
                "expected_theme_any_of": list(case.expected_theme_any_of),
                "proposals": proposals,
                "eligible_count": len(eligible_rows),
                "matched_count": len(matched),
                "positive_hit": positive_hit,
                "negative_false_positive": negative_false_positive,
                "error": error,
                "rejected": rejected,
                "latency_ms": round(elapsed_ms, 1),
                "usage": usage,
            }
        )

    positive_cases = sum(1 for row in rows if row["expected_positive"])
    positive_hits = sum(1 for row in rows if row["positive_hit"])
    negative_cases = sum(1 for row in rows if not row["expected_positive"])
    negative_false_positives = sum(
        1 for row in rows if row["negative_false_positive"]
    )
    proposal_total = sum(len(row["proposals"]) for row in rows)
    eligible_total = sum(row["eligible_count"] for row in rows)
    matched_total = sum(row["matched_count"] for row in rows)
    errors = [row["id"] for row in rows if row["error"]]
    exact_positive = sum(
        1
        for row in rows
        if row["expected_positive"]
        and row["positive_hit"]
        and row["eligible_count"] == row["matched_count"]
    )
    exact_negative = sum(
        1
        for row in rows
        if not row["expected_positive"] and not row["negative_false_positive"]
    )
    return {
        "name": "memory_semantic_reflection",
        "dataset_version": DATASET_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": str(getattr(proposer, "model", type(proposer).__name__)),
        "threshold": threshold,
        "min_independent_episodes": min_episodes,
        "case_count": len(rows),
        "metrics": {
            "positive_cases": positive_cases,
            "positive_hits": positive_hits,
            "positive_hit_rate": round(positive_hits / positive_cases, 4)
            if positive_cases
            else 0.0,
            "negative_cases": negative_cases,
            "negative_false_positives": negative_false_positives,
            "proposal_total": proposal_total,
            "eligible_total": eligible_total,
            "matched_total": matched_total,
            "unmatched_eligible_total": eligible_total - matched_total,
            "exact_positive_cases": exact_positive,
            "exact_negative_cases": exact_negative,
            "error_count": len(errors),
            "errors": errors,
            "total_latency_ms": round(sum(row["latency_ms"] for row in rows), 1),
            "usage": usage_totals,
        },
        "cases": rows,
    }


def _print_conflict_report(report: dict[str, Any]) -> None:
    print("== 语义冲突判断 ==")
    for row in report["cases"]:
        if row["error"]:
            mark = "ERR"
        elif not row["missed"] and not row["false_positive"]:
            mark = "PASS"
        else:
            mark = "MISS"
        print(
            f"[{mark}] {row['id']:<28} hit={len(row['hits'])}/{len(row['expected_conflicts'])} "
            f"false_positive={len(row['false_positive'])}"
        )
    metrics = report["metrics"]
    print(
        f"recall={metrics['recall']:.1%} ({metrics['hits']}/{metrics['expected_total']})  "
        f"precision={metrics['precision']:.1%}  "
        f"exact={metrics['exact_case_count']}/{report['case_count']}  "
        f"errors={metrics['error_count']}"
    )
    print(f"model={report['model']}  threshold={report['threshold']}  dataset={report['dataset_version']}")
    if metrics["usage"]:
        print(f"token usage={metrics['usage']}")


def _print_reflection_report(report: dict[str, Any]) -> None:
    print("== 跨 Episode 反思 ==")
    for row in report["cases"]:
        if row["error"]:
            mark = "ERR"
        elif row["expected_positive"]:
            mark = "PASS" if row["positive_hit"] else "MISS"
        else:
            mark = "FAIL" if row["negative_false_positive"] else "PASS"
        print(
            f"[{mark}] {row['id']:<32} eligible={row['eligible_count']} "
            f"matched={row['matched_count']} expected_positive={row['expected_positive']}"
        )
    metrics = report["metrics"]
    print(
        f"positive_hit={metrics['positive_hit_rate']:.1%} "
        f"({metrics['positive_hits']}/{metrics['positive_cases']})  "
        f"negative_false_positives={metrics['negative_false_positives']}/{metrics['negative_cases']}  "
        f"eligible_proposals={metrics['eligible_total']}  "
        f"errors={metrics['error_count']}"
    )
    print(
        f"model={report['model']}  threshold={report['threshold']}  "
        f"min_independent_episodes={report['min_independent_episodes']}  "
        f"dataset={report['dataset_version']}"
    )
    if metrics["usage"]:
        print(f"token usage={metrics['usage']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="真实 LLM 语义审校质量评测（会调用模型）")
    parser.add_argument(
        "--component",
        choices=("all", "conflict", "reflection"),
        default="all",
        help="只跑一个组件，默认两个都跑",
    )
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 个场景，便于试跑")
    parser.add_argument("--model", default=None, help="同时覆盖冲突/反思评测的模型；默认跟随配置")
    parser.add_argument("--no-report", action="store_true", help="只打印结果，不写报告文件")
    args = parser.parse_args(argv)

    report: dict[str, Any] = {
        "name": "memory_semantic_review",
        "dataset_version": DATASET_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    errors = 0
    if args.component in ("all", "conflict"):
        detector = (
            SemanticConflictDetector(model=args.model)
            if args.model
            else SemanticConflictDetector()
        )
        conflict = evaluate_conflicts(detector, limit=args.limit)
        report["conflict"] = conflict
        _print_conflict_report(conflict)
        errors += conflict["metrics"]["error_count"]
        print()
    if args.component in ("all", "reflection"):
        proposer = (
            SemanticReflectionProposer(model=args.model)
            if args.model
            else SemanticReflectionProposer()
        )
        reflection = evaluate_reflections(proposer, limit=args.limit)
        report["reflection"] = reflection
        _print_reflection_report(reflection)
        errors += reflection["metrics"]["error_count"]
        print()

    if not args.no_report:
        DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = DEFAULT_OUT_DIR / f"memory_semantic_{datetime.now():%Y-%m-%d_%H%M}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"评测记录已存 {out}")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
