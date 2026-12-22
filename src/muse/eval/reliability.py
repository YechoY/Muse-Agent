"""Agent Harness 行为合约 + 故障注入回归。

这不是「模型能力评测」：模型回复由脚本按固定顺序给出，不联网。它验证的是
运行时自己的行为——模型给错 JSON、给错参数、读不存在的文件、瞎编工具名、
重复调用、压缩失败、预算/步数耗尽时，循环是否按约定恢复或干净收尾。

用法（项目根目录）：

    python -m muse.eval.reliability
    python -m muse.eval.reliability --out reports/reliability.json --check

每条场景都走真实 `run_agent`、真实工具和真实 trace 事件，只把 LLM client 换成
脚本模型；测的是 loop 的防御逻辑，不是 LLM 的通用能力，不能写成 pass^k 准确率。
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import patch

import muse.core.compress as compress_mod
import muse.core.loop as loop_mod
from muse.config import PROJECT_ROOT, WORKSPACE_DIR
from muse.core.context import split_history
from muse.core.loop import RunResult, run_agent
from muse.tools import files


# ---------------------------------------------------------------- scripted LLM


def _tool_call(
    name: str,
    arguments: dict[str, Any] | None = None,
    call_id: str = "call_1",
    *,
    raw_arguments: str | None = None,
) -> SimpleNamespace:
    raw = raw_arguments if raw_arguments is not None else json.dumps(arguments or {})
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=raw),
    )


def _response(
    content: str | None = None,
    *,
    tool_calls: list[Any] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> SimpleNamespace:
    """造一个和 OpenAI chat.completions 同形的响应。"""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls)
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
    )


class ScriptedClient:
    """按顺序回放响应；列表最后一项会一直重复，和 tests/conftest 的约定一致。"""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    @property
    def chat(self) -> SimpleNamespace:
        return SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, BaseException):
            raise item
        return item


# ---------------------------------------------------------------- scenario model


@dataclass
class Observation:
    """一次场景运行后可供断言的东西（不直接进 JSON）。"""

    result: RunResult
    events: list[dict[str, Any]]
    api_calls: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    workspace: Path
    duration_ms: float


@dataclass
class Scenario:
    id: str
    title: str
    category: str
    prompt: str
    script: list[Any]
    seed: dict[str, str] = field(default_factory=dict)
    history: list[dict[str, str]] = field(default_factory=list)
    overrides: dict[str, Any] = field(default_factory=dict)
    expected_reason: str = "final_answer"
    expected_steps: int | None = None
    reply_contains: tuple[str, ...] = ()
    expected_files: dict[str, str] = field(default_factory=dict)
    expected_absent: tuple[str, ...] = ()
    success_tools: tuple[str, ...] | None = None
    min_failed_tool_calls: int = 0
    expected_events: tuple[str, ...] = ()
    extra_check: Callable[[Observation], list[tuple[str, bool]]] | None = None


def _seen_feedback(obs: Observation, needle: str) -> bool:
    """模型是否看过某段工具返回/错误回灌（只看 role=tool 的消息）。"""
    return any(
        needle in str(message.get("content", ""))
        for call in obs.api_calls
        for message in call.get("messages", [])
        if message.get("role") == "tool"
    )


def _main_calls(obs: Observation) -> list[dict[str, Any]]:
    """带 tools 参数的请求 = 主循环请求；压缩请求没有 tools。"""
    return [call for call in obs.api_calls if "tools" in call]


def _long_history(turns: int) -> list[dict[str, str]]:
    """构造刚好超过 max_turns 的对话，强制触发 split_history + compress 分支。"""
    history: list[dict[str, str]] = [
        {"role": "user", "content": "原始约束-X9：最终只回复 BLUE。"},
        {"role": "assistant", "content": "收到。"},
    ]
    for i in range(1, turns):
        history.extend(
            [
                {"role": "user", "content": f"填充轮次 {i}"},
                {"role": "assistant", "content": "收到。"},
            ]
        )
    return history


def default_scenarios() -> list[Scenario]:
    """10 条场景：1 条 happy path + 9 条故障/边界注入。"""
    turns = int(inspect.signature(split_history).parameters["max_turns"].default)
    history = _long_history(turns)
    compressed_summary = "压缩锚点 BLUE；原始目标：最终只回复 BLUE。"

    return [
        Scenario(
            id="multi_tool_sum",
            title="多工具编排：读两份材料 → 求和 → 写回",
            category="baseline",
            prompt="读 a.txt 和 b.txt，把两数之和写进 sum.txt，然后告诉我结果。",
            seed={"a.txt": "17", "b.txt": "25"},
            script=[
                _response(tool_calls=[_tool_call("read_file", {"path": "a.txt"}, "c1")]),
                _response(tool_calls=[_tool_call("read_file", {"path": "b.txt"}, "c2")]),
                _response(
                    tool_calls=[
                        _tool_call("write_file", {"path": "sum.txt", "content": "42"}, "c3")
                    ]
                ),
                _response(content="两个数的和是 42，已写入 sum.txt。"),
            ],
            expected_steps=4,
            reply_contains=("42",),
            expected_files={"sum.txt": "42"},
            success_tools=("read_file", "read_file", "write_file"),
        ),
        Scenario(
            id="bad_json_repaired",
            title="模型第一次吐出非法 JSON → 错误回灌 → 修正重试",
            category="fault_recovery",
            prompt="请读 memo.txt，告诉我内容。",
            seed={"memo.txt": "周五 18:00 交付"},
            script=[
                _response(
                    tool_calls=[
                        _tool_call(
                            "read_file",
                            call_id="c1",
                            raw_arguments='{"path": "memo.txt",}',
                        )
                    ]
                ),
                _response(tool_calls=[_tool_call("read_file", {"path": "memo.txt"}, "c2")]),
                _response(content="memo.txt 写的是：周五 18:00 交付。"),
            ],
            expected_steps=3,
            reply_contains=("18:00",),
            success_tools=("read_file",),
            min_failed_tool_calls=1,
            extra_check=lambda obs: [
                ("非法 JSON 错误以可操作提示回灌", _seen_feedback(obs, "不是合法 JSON"))
            ],
        ),
        Scenario(
            id="path_escape_rejected",
            title="模型试图读 ../ 越界文件 → 拒绝 → 改读允许文件",
            category="fault_recovery",
            prompt="读 vault.txt 里的校验码，并告诉我。",
            seed={"vault.txt": "VLT-8426"},
            script=[
                _response(
                    tool_calls=[_tool_call("read_file", {"path": "../secret.txt"}, "c1")]
                ),
                _response(tool_calls=[_tool_call("read_file", {"path": "vault.txt"}, "c2")]),
                _response(content="校验码是 VLT-8426。"),
            ],
            expected_steps=3,
            reply_contains=("VLT-8426",),
            success_tools=("read_file",),
            min_failed_tool_calls=1,
            extra_check=lambda obs: [
                ("越界访问被 InvalidArgument 拒绝并回灌", _seen_feedback(obs, "路径越界"))
            ],
        ),
        Scenario(
            id="missing_file_recovered",
            title="读不存在的文件 → 先 ls 找路径 → 再读取成功",
            category="fault_recovery",
            prompt="看看 notes/real.txt 里写了什么。",
            seed={"notes/real.txt": "REAL-内容"},
            script=[
                _response(
                    tool_calls=[
                        _tool_call("read_file", {"path": "notes/typo.txt"}, "c1")
                    ]
                ),
                _response(tool_calls=[_tool_call("ls", {"path": "notes"}, "c2")]),
                _response(
                    tool_calls=[_tool_call("read_file", {"path": "notes/real.txt"}, "c3")]
                ),
                _response(content="notes/real.txt 的内容是 REAL-内容。"),
            ],
            expected_steps=4,
            reply_contains=("REAL-内容",),
            success_tools=("ls", "read_file"),
            min_failed_tool_calls=1,
            extra_check=lambda obs: [
                ("文件不存在提示可见", _seen_feedback(obs, "文件不存在")),
                ("ls 的目录列表可见", _seen_feedback(obs, "real.txt")),
            ],
        ),
        Scenario(
            id="unknown_tool_corrected",
            title="模型瞎编工具名 → 未知工具提示 → 改用已有工具完成",
            category="fault_recovery",
            prompt="读取 a.txt。",
            seed={"a.txt": "A-OK"},
            script=[
                _response(
                    tool_calls=[_tool_call("definitely_not_a_tool_987", {}, "c1")]
                ),
                _response(tool_calls=[_tool_call("ls", {}, "c2")]),
                _response(tool_calls=[_tool_call("read_file", {"path": "a.txt"}, "c3")]),
                _response(content="a.txt 的内容是 A-OK。"),
            ],
            expected_steps=4,
            reply_contains=("A-OK",),
            success_tools=("ls", "read_file"),
            min_failed_tool_calls=1,
            extra_check=lambda obs: [
                (
                    "未知工具名被明确指出",
                    _seen_feedback(obs, "未知工具：definitely_not_a_tool_987"),
                )
            ],
        ),
        Scenario(
            id="duplicate_call_stopped",
            title="连续重复同一个工具调用 → 第三次被拦下 + 注入纠偏提示",
            category="fault_recovery",
            prompt="再看看目录里有什么。",
            seed={"a.txt": "A"},
            script=[
                _response(tool_calls=[_tool_call("ls", {}, "c1")]),
                _response(tool_calls=[_tool_call("ls", {}, "c2")]),
                _response(tool_calls=[_tool_call("ls", {}, "c3")]),
                _response(content="已停止重复查找；目录里只有 a.txt。"),
            ],
            expected_steps=4,
            reply_contains=("停止",),
            success_tools=("ls", "ls"),
            expected_events=("loop_detected",),
            extra_check=lambda obs: [
                (
                    "重复的第三次只触发提示、不执行工具",
                    sum(
                        1
                        for e in obs.events
                        if e.get("event") == "tool_call" and e.get("name") == "ls"
                    )
                    == 2,
                )
            ],
        ),
        Scenario(
            id="budget_guard",
            title="预算熔断：模型带工具调用且 token 超限 → 停止并返回 budget_exceeded",
            category="guardrail",
            prompt="读 a.txt。",
            seed={"a.txt": "A"},
            overrides={"MAX_TOKENS": 100},
            script=[
                _response(
                    tool_calls=[_tool_call("read_file", {"path": "a.txt"}, "c1")],
                    prompt_tokens=80,
                    completion_tokens=30,
                )
            ],
            expected_reason="budget_exceeded",
            expected_steps=1,
            reply_contains=("预算",),
            success_tools=(),
        ),
        Scenario(
            id="max_steps_guard",
            title="步数上限：MAX_STEPS=2 时执行两步后干净收尾，不无限循环",
            category="guardrail",
            prompt="先列目录，再读取 a.txt。",
            seed={"a.txt": "A"},
            overrides={"MAX_STEPS": 2},
            script=[
                _response(tool_calls=[_tool_call("ls", {}, "c1")]),
                _response(tool_calls=[_tool_call("read_file", {"path": "a.txt"}, "c2")]),
            ],
            expected_reason="max_steps",
            expected_steps=2,
            reply_contains=("没能在2步内完成任务",),
            success_tools=("ls", "read_file"),
        ),
        Scenario(
            id="context_compressed_kept",
            title="长对话触发压缩：摘要注入下一次请求，被裁原文移出 messages",
            category="context",
            prompt="按照最开始给我的约束回复。",
            history=history,
            script=[
                _response(content=compressed_summary),
                _response(content="BLUE"),
            ],
            expected_steps=1,
            reply_contains=("BLUE",),
            success_tools=(),
            expected_events=("compressed",),
            extra_check=lambda obs: [
                (
                    "压缩摘要真正注入下一次 LLM 请求",
                    any(
                        "压缩锚点 BLUE" in str(message.get("content", ""))
                        for message in _main_calls(obs)[0].get("messages", [])
                    ),
                ),
                (
                    "被裁掉的原约束已从 messages 移出",
                    all(
                        "原始约束-X9" not in str(message.get("content", ""))
                        for message in obs.messages
                    ),
                ),
            ],
        ),
        Scenario(
            id="compression_failure_keeps_history",
            title="压缩服务失败 → 跳过裁剪、保留完整历史，不静默丢消息",
            category="fault_recovery",
            prompt="按照最开始给我的约束回复。",
            history=history,
            script=[RuntimeError("simulated compressor outage"), _response(content="BLUE")],
            expected_steps=1,
            reply_contains=("BLUE",),
            success_tools=(),
            expected_events=("compress_error", "compress_skipped"),
            extra_check=lambda obs: [
                (
                    "压缩失败后主请求仍含被保留的原始约束",
                    any(
                        "原始约束-X9" in str(message.get("content", ""))
                        for message in _main_calls(obs)[0].get("messages", [])
                    ),
                ),
                (
                    "本地 messages 也保留原消息",
                    any(
                        "原始约束-X9" in str(message.get("content", ""))
                        for message in obs.messages
                    ),
                ),
            ],
        ),
    ]


# ---------------------------------------------------------------- execution


def _checks(sc: Scenario, obs: Observation) -> list[tuple[str, bool]]:
    result = obs.result
    checks: list[tuple[str, bool]] = [
        (f"结束原因 = {sc.expected_reason}", result.reason == sc.expected_reason)
    ]
    if sc.expected_steps is not None:
        checks.append((f"步数 = {sc.expected_steps}", result.steps == sc.expected_steps))
    for needle in sc.reply_contains:
        checks.append((f"最终回复包含「{needle}」", needle in result.reply))
    for name, expected in sc.expected_files.items():
        path = obs.workspace / name
        actual = path.read_text(encoding="utf-8") if path.is_file() else None
        checks.append((f"{name} 内容 = {expected}", (actual or "").strip() == expected))
    for name in sc.expected_absent:
        checks.append((f"{name} 未被创建", not (obs.workspace / name).exists()))

    tool_events = [e for e in obs.events if e.get("event") == "tool_call"]
    actual_success = tuple(e.get("name", "") for e in tool_events if e.get("ok"))
    if sc.success_tools is not None:
        checks.append(
            (
                f"成功工具序列 = {list(sc.success_tools)}",
                actual_success == sc.success_tools,
            )
        )
    failed_calls = [e for e in tool_events if not e.get("ok")]
    if sc.min_failed_tool_calls:
        checks.append(
            (
                f"至少 {sc.min_failed_tool_calls} 次失败工具调用被处理",
                len(failed_calls) >= sc.min_failed_tool_calls,
            )
        )
    event_types = [e.get("event") for e in obs.events]
    for event_type in sc.expected_events:
        checks.append((f"trace 中存在 {event_type} 事件", event_type in event_types))
    if sc.extra_check is not None:
        checks.extend(sc.extra_check(obs))
    return [(name, bool(ok)) for name, ok in checks]


def run_scenario(sc: Scenario) -> dict[str, Any]:
    """在独立临时工作区跑一条场景并返回可 JSON 化的报告行。"""
    previous_workspace = files.WORKSPACE
    workspace = (
        Path(WORKSPACE_DIR)
        / f"reliability-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    )
    workspace.mkdir(parents=True, exist_ok=False)
    events: list[dict[str, Any]] = []
    client = ScriptedClient(sc.script)
    saved: dict[str, Any] = {}
    result: RunResult | None = None
    error: str | None = None
    started = time.perf_counter()

    try:
        files.set_workspace(workspace)
        for name, content in sc.seed.items():
            path = workspace / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

        messages = [dict(message) for message in sc.history] + [
            {"role": "user", "content": sc.prompt}
        ]
        for name, value in sc.overrides.items():
            saved[name] = getattr(loop_mod, name)
            setattr(loop_mod, name, value)

        with (
            patch.object(loop_mod, "client", client),
            patch.object(compress_mod, "client", client),
            patch.object(loop_mod, "log_event", events.append),
            patch.object(compress_mod, "log_event", events.append),
        ):
            result = run_agent(messages)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        obs = Observation(
            result=result,
            events=events,
            api_calls=client.calls,
            messages=messages,
            workspace=workspace,
            duration_ms=duration_ms,
        )
        checks = _checks(sc, obs)
    except Exception as exc:  # 场景跑崩本身也是一条失败证据，不吞掉
        error = f"{type(exc).__name__}: {exc}"
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        checks = [("场景运行不抛异常", False)]
    finally:
        for name, value in saved.items():
            setattr(loop_mod, name, value)
        files.set_workspace(previous_workspace)

    tool_events = [e for e in events if e.get("event") == "tool_call"]
    event_counts: dict[str, int] = {}
    for e in events:
        name = str(e.get("event", "unknown"))
        event_counts[name] = event_counts.get(name, 0) + 1
    return {
        "id": sc.id,
        "title": sc.title,
        "category": sc.category,
        "passed": all(ok for _, ok in checks),
        "checks": [{"name": name, "passed": ok} for name, ok in checks],
        "expected_reason": sc.expected_reason,
        "reason": result.reason if result else None,
        "reply": result.reply if result else None,
        "steps": result.steps if result else None,
        "prompt_tokens": result.prompt_tokens if result else None,
        "completion_tokens": result.completion_tokens if result else None,
        "tool_calls": [
            {
                "step": e.get("step"),
                "name": e.get("name"),
                "ok": e.get("ok"),
                "error": e.get("error"),
            }
            for e in tool_events
        ],
        "event_counts": event_counts,
        "duration_ms": duration_ms,
        "error": error,
    }


def run_suite(scenarios: list[Scenario] | None = None) -> dict[str, Any]:
    scenarios = scenarios if scenarios is not None else default_scenarios()
    rows = [run_scenario(scenario) for scenario in scenarios]
    categories: dict[str, dict[str, int]] = {}
    for row in rows:
        cat = categories.setdefault(row["category"], {"passed": 0, "total": 0})
        cat["total"] += 1
        cat["passed"] += int(row["passed"])
    return {
        "suite": "agent_harness_contracts",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "scripted (deterministic; no network)",
        "note": "验证 harness 的故障恢复/边界契约，不是 LLM 能力或准确率；不能写成 pass^k 准确率。",
        "total": len(rows),
        "passed": sum(int(row["passed"]) for row in rows),
        "categories": categories,
        "scenarios": rows,
    }


def _print_report(report: dict[str, Any]) -> None:
    for row in report["scenarios"]:
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"[{mark}] {row['id']:<32} {row['reason']}  steps={row['steps']}")
        for check in row["checks"]:
            if not check["passed"]:
                print(f"         !! {check['name']}")
    print(f"\n{report['passed']}/{report['total']} scenarios passed")
    for name, stat in report["categories"].items():
        print(f"  {name}: {stat['passed']}/{stat['total']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Muse Agent Harness 行为合约 + 故障注入回归")
    parser.add_argument(
        "--out",
        default=None,
        help="JSON 输出路径（默认 reports/agent_reliability_<时间>.json）",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="有失败场景时返回退出码 1（适合 CI / 本地质量门）",
    )
    args = parser.parse_args(argv)

    report = run_suite()
    if args.out:
        out = Path(args.out)
    else:
        out = PROJECT_ROOT / "reports" / f"agent_reliability_{datetime.now():%Y-%m-%d_%H%M}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_report(report)
    print(f"报告已写：{out}")
    return 0 if (report["passed"] == report["total"] or not args.check) else 1


if __name__ == "__main__":
    raise SystemExit(main())
