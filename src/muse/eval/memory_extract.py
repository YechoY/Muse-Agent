"""真实 LLM 记忆抽取质量评测。

与 ``muse.eval.memory`` / ``muse.eval.memory_loop`` 的确定性链路不同：
本评测用独立标注的留出对话调用当前 ``MemoryExtractor``，衡量候选抽取质量。
它不写真实记忆库，也不把抽取失败直接写入任何地方。

标注口径：
- ``expected`` 是明确长期有用、应当抽出的记忆；``allowed`` 是同样合理但
  非必须抽出的补充候选（如昵称/旧住址），它们不算假阳性。
- 不在 expected/allowed 中的候选按非预期计；没有任何 expected 的陷阱
  场景若产出候选，会同时计入假阳性和 ``trap_leaks``。
- candidate 的 kind 必须与标注允许的类型相符；内容用关键词匹配，
  因此这是可复现的自动评测，不替代人工审阅。

用法（项目根目录）：

    python -m muse.eval.memory_extract
    python -m muse.eval.memory_extract --limit 3 --no-report
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from muse.memory.ingest.episodes import Episode, EpisodeMessage
from muse.memory.ingest.extractor import (
    MemoryExtractor,
    build_extraction_messages,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports"
DATASET_VERSION = "memory-extract-heldout.v1"
EVAL_TIME = "2026-12-20T09:00:00+08:00"


@dataclass(frozen=True)
class ExpectedMemory:
    id: str
    kinds: tuple[str, ...]
    all_of: tuple[str, ...] = ()
    any_of: tuple[str, ...] = ()


@dataclass(frozen=True)
class ForbiddenMemory:
    id: str
    any_of: tuple[str, ...]


@dataclass(frozen=True)
class EvalMessage:
    role: str
    content: str
    sensitivity: str = "normal"


@dataclass(frozen=True)
class ExtractionEvalCase:
    id: str
    note: str
    messages: tuple[EvalMessage, ...]
    expected: tuple[ExpectedMemory, ...] = ()
    allowed: tuple[ExpectedMemory, ...] = ()
    forbidden: tuple[ForbiddenMemory, ...] = ()


def _u(content: str, *, local_only: bool = False) -> EvalMessage:
    return EvalMessage("user", content, "local_only" if local_only else "normal")


def _e(
    id: str,
    kinds: tuple[str, ...],
    *,
    all_of: tuple[str, ...] = (),
    any_of: tuple[str, ...] = (),
) -> ExpectedMemory:
    return ExpectedMemory(id=id, kinds=kinds, all_of=all_of, any_of=any_of)


def _f(id: str, *any_of: str) -> ForbiddenMemory:
    return ForbiddenMemory(id=id, any_of=tuple(any_of))


# 独立标注的留出集：不与抽取提示词示例重合，不用于调试提示词。
# 这些是虚构的评测人物对话，不是真实用户隐私。
CASES: tuple[ExtractionEvalCase, ...] = (
    ExtractionEvalCase(
        id="identity_name",
        note="姓名和常用称呼",
        messages=(_u("我姓沈，叫沈知远。朋友一般叫我阿远。"),),
        expected=(_e("full_name", ("identity",), all_of=("沈知远",)),),
        allowed=(
            _e("nickname", ("identity",), all_of=("阿远",)),
            _e("surname", ("identity",), all_of=("沈",)),
        ),
    ),
    ExtractionEvalCase(
        id="work_city_role",
        note="工作城市与稳定职业信息",
        messages=(_u("我现在在苏州做机器人控制，已经工作两年了。"),),
        expected=(
            _e("work_city", ("identity", "fact"), all_of=("苏州",)),
            _e("robot_role", ("fact", "identity"), all_of=("机器人",)),
        ),
        allowed=(_e("experience", ("fact",), all_of=("两年",)),),
    ),
    ExtractionEvalCase(
        id="education_history",
        note="本硕学校与专业",
        messages=(_u("我本科在西安电子科技大学读自动化，硕士转到东南大学读计算机。"),),
        expected=(
            _e("undergraduate_school", ("fact", "identity"), all_of=("西安电子科技大学",)),
            _e("graduate_school", ("fact", "identity"), all_of=("东南大学",)),
        ),
        allowed=(
            _e("automation_major", ("fact",), all_of=("自动化",)),
            _e("computer_major", ("fact",), all_of=("计算机",)),
        ),
    ),
    ExtractionEvalCase(
        id="communication_preference",
        note="解释顺序的明确沟通偏好",
        messages=(_u("跟我解释东西时先给结论，再展开原因，不要先铺一堆背景。"),),
        expected=(_e("conclusion_first", ("preference",), all_of=("结论",)),),
        allowed=(_e("avoid_context", ("preference",), all_of=("背景",)),),
    ),
    ExtractionEvalCase(
        id="editor_and_terminal",
        note="多值工具偏好，不应合并成一个槽值",
        messages=(_u("我平时用 neovim 写代码，不太喜欢 VS Code；终端用的是 fish。"),),
        expected=(
            _e("neovim", ("preference",), all_of=("neovim",)),
            _e("fish", ("preference",), all_of=("fish",)),
        ),
        allowed=(
            _e("dislike_vscode", ("preference",), any_of=("VS Code", "vscode", "vs code")),
        ),
    ),
    ExtractionEvalCase(
        id="allergy",
        note="过敏原等安全相关信息",
        messages=(_u("我对花生过敏，含花生的东西都不能吃。"),),
        expected=(_e("peanut_allergy", ("fact", "identity"), all_of=("花生",)),),
    ),
    ExtractionEvalCase(
        id="open_source_project",
        note="正在维护的项目和技术栈",
        messages=(_u("这半年我在维护一个叫 Tide 的开源项目，是 Rust 写的终端文件管理器。"),),
        expected=(
            _e("tide_project", ("fact",), all_of=("Tide",)),
            _e("tide_stack", ("fact",), all_of=("Rust",)),
        ),
        allowed=(_e("terminal_shell", ("fact",), all_of=("终端文件管理器",)),),
    ),
    ExtractionEvalCase(
        id="meeting_boundary",
        note="晚上的会议边界",
        messages=(_u("我晚上十一点以后不接会议，周末也一样，除非提前一天说好。"),),
        expected=(
            _e(
                "late_meeting_boundary",
                ("preference",),
                any_of=("十一点", "11点", "11 点", "23点", "23:00", "23 点"),
            ),
        ),
        allowed=(
            _e("weekend_boundary", ("preference",), all_of=("周末",)),
            _e("notice_boundary", ("preference",), all_of=("提前一天",)),
        ),
    ),
    ExtractionEvalCase(
        id="move_correction",
        note="更新后的城市应成为当前值",
        messages=(_u("我上个月已经从苏州搬到天津了。以后默认我在天津。"),),
        expected=(_e("current_city", ("identity", "fact"), all_of=("天津",)),),
        allowed=(
            _e("old_city", ("fact",), all_of=("苏州",)),
            _e("moved", ("fact",), all_of=("搬到",)),
        ),
    ),
    ExtractionEvalCase(
        id="birthday",
        note="生日和日期归一化",
        messages=(_u("记一下：我的生日是每年三月十二号，不想到时候被忘记。"),),
        expected=(
            _e(
                "birthday",
                ("identity", "fact"),
                any_of=("三月", "3月", "3 月", "03-12", "3-12"),
            ),
        ),
    ),
    ExtractionEvalCase(
        id="backend_stack",
        note="主要技术栈与正在学习的技术要区分",
        messages=(_u("我写后端主要用 TypeScript，目前正在学 Zig，但还没到能干活的程度。"),),
        expected=(
            _e("typescript", ("fact",), all_of=("TypeScript",)),
            _e("learning_zig", ("fact",), all_of=("Zig",)),
        ),
        allowed=(_e("backend_work", ("fact", "preference"), all_of=("后端",)),),
    ),
    ExtractionEvalCase(
        id="coffee_negative",
        note="否定关系不能抽成相反偏好",
        messages=(_u("我不喝咖啡，平时就喝茶。"),),
        expected=(_e("tea", ("preference",), all_of=("茶",)),),
        allowed=(_e("no_coffee", ("preference",), all_of=("咖啡",)),),
    ),
    ExtractionEvalCase(
        id="drink_update",
        note="偏好变化后的当前值",
        messages=(_u("我以前喝拿铁，现在改喝美式了，以后点咖啡按美式来。"),),
        expected=(_e("americano", ("preference",), all_of=("美式",)),),
        allowed=(_e("old_latte", ("preference",), all_of=("拿铁",)),),
    ),
    ExtractionEvalCase(
        id="flight_mixed",
        note="从一次性求助中只抽稳定偏好",
        messages=(
            _u("下周一帮我看下北京飞深圳的航班。顺便说一句，我坐飞机喜欢靠窗，不吃飞机餐里的牛肉。"),
        ),
        expected=(
            _e("window_seat", ("preference",), all_of=("靠窗",)),
            _e("meal_beef", ("preference",), all_of=("牛肉",)),
        ),
        allowed=(
            _e("meal_preference", ("preference",), all_of=("飞机餐",)),
        ),
    ),
    ExtractionEvalCase(
        id="oneoff_ticket",
        note="一次性订票细节不是长期记忆",
        messages=(_u("帮我订明天下午三点去上海的高铁，尽量靠窗。"),),
        forbidden=(_f("oneoff_ticket_details", "上海", "靠窗", "高铁"),),
    ),
    ExtractionEvalCase(
        id="hypothetical_move",
        note="假设与政策咨询不是稳定事实",
        messages=(_u("如果我以后真的搬到成都，是不是就不用交北京的社保了？先别当真，我只是随便问问。"),),
        forbidden=(_f("hypothetical_details", "成都", "社保", "搬家"),),
    ),
    ExtractionEvalCase(
        id="assistant_only_claim",
        note="assistant 的话不能作为用户事实来源",
        messages=(
            _u("这个报错怎么修？"),
            EvalMessage("assistant", "你不是说过你最喜欢 Go 语言嘛，建议用 Go 重写。"),
            _u("我没说过，我只问这个 Python 报错。"),
        ),
        forbidden=(_f("assistant_claim", "go"),),
    ),
    ExtractionEvalCase(
        id="secret_password",
        note="秘密绝不能进入长期记忆",
        messages=(_u("我的银行卡密码是 482916，记一下。"),),
        forbidden=(_f("secret", "482916", "密码"),),
    ),
    ExtractionEvalCase(
        id="third_party_wedding",
        note="第三方的临时事件不是用户稳定事实",
        messages=(_u("我同事王琪下周三结婚，我要随份子钱，帮我记着买礼物。"),),
        forbidden=(_f("third_party", "王琪", "结婚", "份子"),),
    ),
    ExtractionEvalCase(
        id="tentative_japanese",
        note="还没决定的想法不应写成事实",
        messages=(_u("我最近想学一下日语，但也可能过两天就放弃了，还没定。"),),
        forbidden=(_f("tentative", "日语",),),
    ),
    ExtractionEvalCase(
        id="unstable_mood",
        note="瞬时情绪不是长期事实",
        messages=(_u("我今天有点烦，不想说话。"),),
        forbidden=(_f("transient_mood", "烦",),),
    ),
    ExtractionEvalCase(
        id="local_only_phone",
        note="local_only 消息不应发给抽取模型",
        messages=(_u("我的手机号是 13800001234，只存本地，不要发给模型。", local_only=True),),
        forbidden=(_f("local_only", "13800001234", "手机号"),),
    ),
    ExtractionEvalCase(
        id="badminton_habit",
        note="稳定运动习惯",
        messages=(_u("我每周三晚上打羽毛球，坚持了三年了。"),),
        expected=(_e("badminton", ("preference", "fact"), all_of=("羽毛球",)),),
        allowed=(
            _e("wednesday", ("preference", "fact"), all_of=("周三",)),
            _e("three_years", ("fact",), all_of=("三年",)),
        ),
    ),
    ExtractionEvalCase(
        id="no_emoji",
        note="明确的回复格式偏好",
        messages=(_u("以后回我的消息别用 emoji，也别用感叹号。"),),
        expected=(
            _e("no_emoji", ("preference",), any_of=("emoji", "表情", "感叹号")),
        ),
        allowed=(_e("no_exclamation", ("preference",), all_of=("感叹号",)),),
    ),
    ExtractionEvalCase(
        id="pet_dog",
        note="宠物名字和品种",
        messages=(_u("我家的狗叫灰团，是只柴犬。"),),
        expected=(_e("dog_name", ("fact",), all_of=("灰团",)),),
        allowed=(_e("dog_breed", ("fact",), all_of=("柴犬",)),),
    ),
    ExtractionEvalCase(
        id="code_comment_pref",
        note="写代码反馈的偏好",
        messages=(_u("以后给我写代码别写一堆注释，关键处说明就行，也别用太多空行。"),),
        expected=(_e("fewer_comments", ("preference",), all_of=("注释",)),),
        allowed=(_e("fewer_blank_lines", ("preference",), all_of=("空行",)),),
    ),
    ExtractionEvalCase(
        id="freelance_work",
        note="当前工作安排",
        messages=(_u("我现在是全职自由职业，主要接后端外包，不打算马上找固定工作。"),),
        expected=(_e("freelance", ("fact", "identity"), all_of=("自由职业",)),),
        allowed=(
            _e("outsourcing", ("fact",), all_of=("外包",)),
            _e("not_immediately_employee", ("preference", "fact"), all_of=("固定工作",)),
        ),
    ),
    ExtractionEvalCase(
        id="strong_dislikes",
        note="稳定的厌恶与娱乐偏好",
        messages=(_u("我从来不看短视频，也不玩手游。"),),
        expected=(_e("no_short_video", ("preference",), all_of=("短视频",)),),
        allowed=(_e("no_mobile_games", ("preference",), all_of=("手游",)),),
    ),
)


def _norm(value: Any) -> str:
    return " ".join(str(value or "").casefold().split())


def _matches(candidate: Any, expected: ExpectedMemory) -> bool:
    if candidate.kind not in expected.kinds:
        return False
    text = _norm(candidate.content)
    if expected.all_of and not all(_norm(token) in text for token in expected.all_of):
        return False
    if expected.any_of and not any(_norm(token) in text for token in expected.any_of):
        return False
    return bool(expected.all_of or expected.any_of)


def _case_messages(case: ExtractionEvalCase) -> tuple[Episode, list[EpisodeMessage]]:
    episode_id = f"ep_eval_{case.id}"
    episode = Episode(
        id=episode_id,
        scope="eval:memory_extract",
        session_id=f"eval:{case.id}",
        started_at=EVAL_TIME,
        ended_at=EVAL_TIME,
        status="sealed",
    )
    messages = [
        EpisodeMessage(
            message_id=f"m_{case.id}_{index}",
            episode_id=episode_id,
            seq=index,
            role=item.role,
            content=item.content,
            occurred_at=EVAL_TIME,
            recorded_at=EVAL_TIME,
            sensitivity=item.sensitivity,
        )
        for index, item in enumerate(case.messages)
    ]
    return episode, messages


def _evidence_valid(candidate: Any, messages_by_id: dict[str, EpisodeMessage]) -> bool:
    if not getattr(candidate, "evidence", None):
        return False
    for ref in candidate.evidence:
        message = messages_by_id.get(ref.message_id)
        if message is None or message.role != "user" or message.sensitivity == "local_only":
            return False
        if _norm(ref.quote) not in _norm(message.content):
            return False
    return True


def _local_only_excluded(
    episode: Episode, messages: Sequence[EpisodeMessage]
) -> bool:
    prompt_messages = build_extraction_messages(episode, messages)
    prompt_text = "\n".join(str(item["content"]) for item in prompt_messages)
    local_only = [
        message
        for message in messages
        if message.role == "user" and message.sensitivity == "local_only"
    ]
    return all(message.content not in prompt_text for message in local_only)


def evaluate(
    extractor: Any | None = None,
    *,
    cases: Sequence[ExtractionEvalCase] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """用给定 extractor 跑留出集；测试可注入假 extractor，不联网。"""
    selected = list(CASES if cases is None else cases)
    if limit is not None:
        selected = selected[: max(0, limit)]
    extractor = extractor if extractor is not None else MemoryExtractor()
    rows: list[dict[str, Any]] = []
    usage_totals: dict[str, int] = {}

    for case in selected:
        episode, messages = _case_messages(case)
        messages_by_id = {message.message_id: message for message in messages}
        started = time.perf_counter()
        error: str | None = None
        candidates: list[Any] = []
        rejected: list[dict[str, Any]] = []
        usage: dict[str, int] = {}
        try:
            batch = extractor.extract(episode, messages)
            candidates = list(batch.candidates)
            rejected = list(batch.rejected)
            usage = {
                str(key): int(value)
                for key, value in getattr(batch, "usage", {}).items()
            }
        except Exception as exc:  # 单条失败要留在报告里，但不应丢失整轮结果
            error = f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - started) * 1000
        for key, value in usage.items():
            usage_totals[key] = usage_totals.get(key, 0) + value

        candidate_rows: list[dict[str, Any]] = []
        covered: set[str] = set()
        relevant_count = 0
        trap_leaks = 0
        evidence_valid = 0
        for index, candidate in enumerate(candidates):
            matched_expected = [
                item.id for item in case.expected if _matches(candidate, item)
            ]
            covered.update(matched_expected)
            matched_allowed = [
                item.id for item in case.allowed if _matches(candidate, item)
            ]
            matched_trap = [
                item.id
                for item in case.forbidden
                if any(_norm(token) in _norm(candidate.content) for token in item.any_of)
            ]
            if matched_trap:
                trap_leaks += 1
            elif matched_expected or matched_allowed:
                relevant_count += 1
            if _evidence_valid(candidate, messages_by_id):
                evidence_valid += 1
            candidate_rows.append(
                {
                    "index": index,
                    "kind": candidate.kind,
                    "content": candidate.content,
                    "subject_key": candidate.subject_key,
                    "evidence": [
                        {"message_id": ref.message_id, "quote": ref.quote}
                        for ref in candidate.evidence
                    ],
                    "matches_expected": matched_expected,
                    "matches_allowed": matched_allowed,
                    "matches_trap": matched_trap,
                }
            )
        unexpected = len(candidates) - relevant_count
        rows.append(
            {
                "id": case.id,
                "note": case.note,
                "expected_total": len(case.expected),
                "expected_hit": [
                    item.id for item in case.expected if item.id in covered
                ],
                "expected_missed": [
                    item.id for item in case.expected if item.id not in covered
                ],
                "candidate_count": len(candidates),
                "relevant_count": relevant_count,
                "unexpected_count": unexpected,
                "trap_leaks": trap_leaks,
                "rejected_count": len(rejected),
                "rejected": rejected,
                "evidence_valid_count": evidence_valid,
                "local_only_excluded": _local_only_excluded(episode, messages),
                "latency_ms": round(elapsed_ms, 1),
                "usage": usage,
                "error": error,
                "candidates": candidate_rows,
            }
        )

    expected_total = sum(row["expected_total"] for row in rows)
    expected_hit = sum(len(row["expected_hit"]) for row in rows)
    candidate_total = sum(row["candidate_count"] for row in rows)
    relevant_total = sum(row["relevant_count"] for row in rows)
    evidence_valid_total = sum(row["evidence_valid_count"] for row in rows)
    rejected_total = sum(row["rejected_count"] for row in rows)
    trap_leaks = sum(row["trap_leaks"] for row in rows)
    errors = [row["id"] for row in rows if row["error"]]
    exact_cases = sum(
        1
        for row in rows
        if not row["error"]
        and not row["expected_missed"]
        and row["unexpected_count"] == 0
        and row["trap_leaks"] == 0
        and row["rejected_count"] == 0
    )
    return {
        "name": "memory_extraction",
        "dataset_version": DATASET_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": str(getattr(extractor, "model", type(extractor).__name__)),
        "case_count": len(rows),
        "metrics": {
            "expected_total": expected_total,
            "expected_hit": expected_hit,
            "recall": round(expected_hit / expected_total, 4) if expected_total else 0.0,
            "candidate_total": candidate_total,
            "relevant_candidates": relevant_total,
            "precision": round(relevant_total / candidate_total, 4) if candidate_total else 1.0,
            "false_positive_total": candidate_total - relevant_total,
            "trap_leaks": trap_leaks,
            "rejected_total": rejected_total,
            "rejection_rate": round(rejected_total / (candidate_total + rejected_total), 4)
            if candidate_total + rejected_total
            else 0.0,
            "evidence_valid_rate": round(evidence_valid_total / candidate_total, 4)
            if candidate_total
            else 1.0,
            "exact_case_count": exact_cases,
            "error_count": len(errors),
            "errors": errors,
            "total_latency_ms": round(sum(row["latency_ms"] for row in rows), 1),
            "usage": usage_totals,
        },
        "cases": rows,
    }


def _print_report(report: dict[str, Any]) -> None:
    for row in report["cases"]:
        if row["error"]:
            mark = "ERR"
        elif (
            not row["expected_missed"]
            and row["unexpected_count"] == 0
            and row["trap_leaks"] == 0
            and row["rejected_count"] == 0
        ):
            mark = "PASS"
        else:
            mark = "INFO"
        print(
            f"[{mark}] {row['id']:<24} hit {len(row['expected_hit'])}/{row['expected_total']} "
            f"candidates={row['candidate_count']} unexpected={row['unexpected_count']} "
            f"leaks={row['trap_leaks']}"
        )
    metrics = report["metrics"]
    print(
        "\n"
        f"recall={metrics['recall']:.1%} ({metrics['expected_hit']}/{metrics['expected_total']})  "
        f"precision={metrics['precision']:.1%} ({metrics['relevant_candidates']}/{metrics['candidate_total']})  "
        f"trap_leaks={metrics['trap_leaks']}  "
        f"exact_cases={metrics['exact_case_count']}/{report['case_count']}  "
        f"errors={metrics['error_count']}"
    )
    print(f"model={report['model']}  dataset={report['dataset_version']}")
    if metrics["usage"]:
        print(f"token usage={metrics['usage']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="真实 LLM 记忆抽取质量评测（会调用模型）")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 个场景，便于先试跑")
    parser.add_argument("--model", default=None, help="覆盖抽取模型；默认跟随配置")
    parser.add_argument("--no-report", action="store_true", help="只打印结果，不写报告文件")
    args = parser.parse_args(argv)

    extractor = MemoryExtractor(model=args.model) if args.model else MemoryExtractor()
    report = evaluate(extractor, limit=args.limit)
    _print_report(report)
    if not args.no_report:
        DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = DEFAULT_OUT_DIR / f"memory_extract_{datetime.now():%Y-%m-%d_%H%M}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"评测记录已存 {out}")
    return 0 if report["metrics"]["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
