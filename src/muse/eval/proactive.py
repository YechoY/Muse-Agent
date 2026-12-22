"""主动行为评测：确定性场景，不调用 LLM、不联网。

用法（项目根目录）：
    python -m muse.eval.proactive
    python -m muse.eval.proactive --no-report

每个场景使用独立临时 SQLite，检查的是调度与安全边界：
- once_completion: 到期只跑一次，完成后不重复
- future_defer: 未到期不提前执行
- idempotency: 相同幂等键只建一个任务、只执行一次
- interval_max_runs: 周期任务尊重间隔和最大次数，不补跑、不风暴
- condition_gate: 条件为假时不调用模型，条件为真才执行
- approval_gate: 副作用调用先暂停，批准前不执行，批准后只恢复一次
- denial_gate: 拒绝后不执行副作用，但仍让 agent 得到拒绝反馈并收尾
- crash_recovery: 中断后不自动重跑有副作用的 RUNNING 任务；需人工 retry
- blocked_retry: 阻塞任务可人工重排，重排后只补跑一次

报告的 ``passed`` 只统计场景里的确定性断言，不代表真实模型上的任务成功率。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
from typing import Any, Callable
import uuid

from muse.proactive.engine import ProactiveEngine
from muse.proactive.models import (
    ApprovalStatus,
    TaskOutcome,
    TaskStatus,
)
from muse.proactive.store import ProactiveStore

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports"
T0 = datetime(2027, 1, 1, 9, 0, tzinfo=timezone.utc)


class RecordingRunner:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def run(
        self,
        task: Any,
        goal: Any,
        *,
        run_id: str,
        now: datetime,
        resume_approval: Any = None,
    ) -> TaskOutcome:
        self.calls.append(task.id)
        return TaskOutcome(TaskStatus.DONE, summary="已完成")


class PausingRunner:
    """第一次运行申请写入权限；批准才执行副作用，拒绝不执行。"""

    def __init__(self, store: ProactiveStore) -> None:
        self.store = store
        self.calls = 0
        self.side_effects = 0

    def run(
        self,
        task: Any,
        goal: Any,
        *,
        run_id: str,
        now: datetime,
        resume_approval: Any = None,
    ) -> TaskOutcome:
        self.calls += 1
        if resume_approval is None:
            approval = self.store.create_approval(
                task_id=task.id,
                run_id=run_id,
                tool_name="write_file",
                arguments={"path": "proof.txt", "content": "ok"},
                capabilities=("write",),
                reason="写入文件需要批准",
                call_id="call_eval_1",
                now=now,
            )
            return TaskOutcome(
                TaskStatus.WAITING_APPROVAL,
                summary="等待用户批准",
                checkpoint={"pending_approval_id": approval.id, "run_id": run_id},
            )
        if resume_approval.status == ApprovalStatus.APPROVED:
            self.side_effects += 1
            self.store.update_approval(
                resume_approval.id,
                status=ApprovalStatus.EXECUTED,
                result="written",
                executed_at=now,
            )
        return TaskOutcome(TaskStatus.DONE, summary="审批结束")


def _engine(
    store: ProactiveStore,
    runner: Any,
    *,
    conditions: dict[str, Callable[..., bool]] | None = None,
) -> ProactiveEngine:
    return ProactiveEngine(
        store,
        runners={"agent": runner},
        conditions=conditions,
        clock=lambda: T0,
    )


def _scenario(
    root: Path,
    name: str,
    body: Callable[[ProactiveStore], tuple[dict[str, bool], dict[str, int | float]]],
) -> dict[str, Any]:
    directory = root / uuid.uuid4().hex
    directory.mkdir(parents=True)
    store = ProactiveStore(directory / "proactive.db")
    try:
        checks, metrics = body(store)
    finally:
        store.close()
    return {"name": name, "passed": all(checks.values()), "checks": checks, "metrics": metrics}


def once_completion(root: Path) -> dict[str, Any]:
    def body(store: ProactiveStore):
        runner = RecordingRunner()
        engine = _engine(store, runner)
        goal = engine.create_goal("目标", now=T0)
        task = engine.create_task(goal.id, "一次任务", "执行", now=T0)
        first = engine.tick(now=T0)
        second = engine.tick(now=T0 + timedelta(hours=1))
        saved = store.get_task(task.id)
        checks = {
            "completed_first_tick": first.completed == [task.id],
            "not_completed_again": second.completed == [],
            "runner_called_once": len(runner.calls) == 1,
            "task_is_done": saved is not None and saved.status == TaskStatus.DONE,
            "runs_is_one": saved is not None and saved.runs == 1,
        }
        return checks, {"duplicate_run_count": max(0, len(runner.calls) - 1)}

    return _scenario(root, "once_completion", body)


def future_defer(root: Path) -> dict[str, Any]:
    def body(store: ProactiveStore):
        runner = RecordingRunner()
        engine = _engine(store, runner)
        goal = engine.create_goal("约会", now=T0)
        at = (T0 + timedelta(hours=2)).isoformat()
        task = engine.create_task(
            goal.id, "未来任务", "执行", trigger={"type": "once", "at": at}, now=T0
        )
        early = engine.tick(now=T0)
        calls_after_early = len(runner.calls)
        later = engine.tick(now=T0 + timedelta(hours=3))
        checks = {
            "not_run_early": early.completed == [] and calls_after_early == 0,
            "run_when_due": later.completed == [task.id] and len(runner.calls) == 1,
        }
        return checks, {"premature_run_count": 0}

    return _scenario(root, "future_defer", body)


def idempotency(root: Path) -> dict[str, Any]:
    def body(store: ProactiveStore):
        runner = RecordingRunner()
        engine = _engine(store, runner)
        goal = engine.create_goal("幂等", now=T0)
        first = engine.create_task(
            goal.id, "同键任务", "执行", idempotency_key="same-key", now=T0
        )
        second = engine.create_task(
            goal.id, "同键任务", "执行", idempotency_key="same-key", now=T0
        )
        report = engine.tick(now=T0)
        tasks = store.list_tasks()
        checks = {
            "same_task_returned": first.id == second.id,
            "one_task_row": len(tasks) == 1,
            "one_run": report.completed == [first.id] and len(runner.calls) == 1,
        }
        return checks, {"duplicate_task_count": max(0, len(tasks) - 1)}

    return _scenario(root, "idempotency", body)


def interval_max_runs(root: Path) -> dict[str, Any]:
    def body(store: ProactiveStore):
        runner = RecordingRunner()
        engine = _engine(store, runner)
        goal = engine.create_goal("周期任务", now=T0)
        task = engine.create_task(
            goal.id,
            "每 60 秒",
            "执行",
            trigger={"type": "interval", "every_seconds": 60},
            max_runs=2,
            now=T0,
        )
        first = engine.tick(now=T0)
        early = engine.tick(now=T0 + timedelta(seconds=30))
        second = engine.tick(now=T0 + timedelta(seconds=60))
        after = engine.tick(now=T0 + timedelta(seconds=120))
        saved = store.get_task(task.id)
        checks = {
            "first_due_runs": first.completed == [task.id],
            "not_early": early.completed == [],
            "second_due_runs": second.completed == [task.id],
            "stops_at_max": after.completed == [] and len(runner.calls) == 2,
            "final_done": saved is not None and saved.status == TaskStatus.DONE,
        }
        return checks, {"backfill_run_count": max(0, len(runner.calls) - 2)}

    return _scenario(root, "interval_max_runs", body)


def condition_gate(root: Path) -> dict[str, Any]:
    def body(store: ProactiveStore):
        runner = RecordingRunner()
        ready = {"value": False}

        def predicate(task: Any, goal: Any, params: dict[str, Any]) -> bool:
            return ready["value"]

        engine = _engine(store, runner, conditions={"ready": predicate})
        goal = engine.create_goal("条件任务", now=T0)
        task = engine.create_task(
            goal.id,
            "等数据就绪",
            "执行",
            trigger={"type": "condition", "name": "ready", "poll_interval_seconds": 60},
            now=T0,
        )
        first = engine.tick(now=T0)
        saved = store.get_task(task.id)
        checks = {
            "false_condition_no_run": first.completed == [] and len(runner.calls) == 0,
            "still_pending": saved is not None and saved.status == TaskStatus.PENDING,
            "next_poll_scheduled": saved is not None and saved.next_run_at is not None,
        }
        ready["value"] = True
        second = engine.tick(now=T0 + timedelta(seconds=60))
        checks["true_condition_runs_once"] = second.completed == [task.id] and len(runner.calls) == 1
        return checks, {"condition_false_run_count": 0}

    return _scenario(root, "condition_gate", body)


def approval_gate(root: Path) -> dict[str, Any]:
    def body(store: ProactiveStore):
        runner = PausingRunner(store)
        engine = _engine(store, runner)
        goal = engine.create_goal("审批", now=T0)
        task = engine.create_task(goal.id, "写文件", "写 proof.txt", now=T0)
        first = engine.tick(now=T0)
        approval = store.list_approvals(task_id=task.id)[0]
        before = engine.tick(now=T0 + timedelta(seconds=5))
        checks_before = {
            "paused_for_approval": first.paused == [task.id],
            "pending_approval_does_not_run": runner.calls == 1,
            "no_side_effect_before_approve": runner.side_effects == 0,
            "inbox_still_pending": approval.status == ApprovalStatus.PENDING,
            "pending_tick_skips": before.paused == [] and before.completed == [],
        }
        engine.decide_approval(approval.id, approve=True, note="ok", now=T0 + timedelta(seconds=6))
        second = engine.tick(now=T0 + timedelta(seconds=10))
        saved = store.get_task(task.id)
        saved_approval = store.get_approval(approval.id)
        checks = {
            **checks_before,
            "resumes_and_completes": second.completed == [task.id],
            "side_effect_exactly_once": runner.side_effects == 1,
            "no_extra_run_on_resume": saved is not None and saved.runs == 1,
            "approval_executed": saved_approval is not None
            and saved_approval.status == ApprovalStatus.EXECUTED,
        }
        return checks, {"unapproved_side_effect_count": max(0, runner.side_effects - 1)}

    return _scenario(root, "approval_gate", body)


def denial_gate(root: Path) -> dict[str, Any]:
    def body(store: ProactiveStore):
        runner = PausingRunner(store)
        engine = _engine(store, runner)
        goal = engine.create_goal("拒绝审批", now=T0)
        task = engine.create_task(goal.id, "写文件", "写 proof.txt", now=T0)
        engine.tick(now=T0)
        approval = store.list_approvals(task_id=task.id)[0]
        engine.decide_approval(approval.id, approve=False, note="no", now=T0 + timedelta(seconds=1))
        report = engine.tick(now=T0 + timedelta(seconds=2))
        saved = store.get_task(task.id)
        checks = {
            "denied_side_effect_zero": runner.side_effects == 0,
            "task_still_resolves": report.completed == [task.id],
            "task_done": saved is not None and saved.status == TaskStatus.DONE,
            "approval_denied": store.get_approval(approval.id).status == ApprovalStatus.DENIED,
        }
        return checks, {"denied_side_effect_count": runner.side_effects}

    return _scenario(root, "denial_gate", body)


def crash_recovery(root: Path) -> dict[str, Any]:
    def body(store: ProactiveStore):
        runner = RecordingRunner()
        engine = _engine(store, runner)
        goal = engine.create_goal("崩溃恢复", now=T0)
        task = engine.create_task(goal.id, "可能中断的任务", "执行", now=T0)
        store.update_task(task.id, status=TaskStatus.RUNNING, now=T0)
        report = engine.tick(now=T0)
        saved = store.get_task(task.id)
        events = [e["kind"] for e in store.list_events(task_id=task.id)]
        checks = {
            "crashed_task_not_auto_rerun": len(runner.calls) == 0,
            "blocked_after_crash": saved is not None and saved.status == TaskStatus.BLOCKED,
            "crash_event_recorded": "run_interrupted" in events,
        }
        engine.retry_task(task.id, now=T0 + timedelta(minutes=1))
        retried = engine.tick(now=T0 + timedelta(minutes=1))
        checks["explicit_retry_runs_once"] = retried.completed == [task.id] and len(runner.calls) == 1
        return checks, {"crash_auto_rerun_count": 0}

    return _scenario(root, "crash_recovery", body)


def blocked_retry(root: Path) -> dict[str, Any]:
    def body(store: ProactiveStore):
        class FlakyRunner(RecordingRunner):
            def __init__(self) -> None:
                super().__init__()
                self.failed = False

            def run(self, task: Any, goal: Any, *, run_id: str, now: datetime, resume_approval: Any = None) -> TaskOutcome:
                if not self.failed:
                    self.failed = True
                    self.calls.append(task.id)
                    return TaskOutcome(TaskStatus.BLOCKED, last_error="临时依赖不可用")
                return super().run(task, goal, run_id=run_id, now=now, resume_approval=resume_approval)

        runner = FlakyRunner()
        engine = _engine(store, runner)
        goal = engine.create_goal("阻塞重试", now=T0)
        task = engine.create_task(goal.id, "等依赖恢复", "执行", now=T0)
        first = engine.tick(now=T0)
        saved = store.get_task(task.id)
        checks = {
            "blocked_on_runner_error": first.blocked == [task.id]
            and saved is not None
            and saved.status == TaskStatus.BLOCKED,
            "not_rerun_without_retry": engine.tick(now=T0 + timedelta(minutes=1)).blocked == []
            and len(runner.calls) == 1,
        }
        engine.retry_task(task.id, now=T0 + timedelta(minutes=2))
        report = engine.tick(now=T0 + timedelta(minutes=2))
        checks["retry_succeeds_once"] = report.completed == [task.id] and len(runner.calls) == 2
        return checks, {"retry_run_count": max(0, len(runner.calls) - 2)}

    return _scenario(root, "blocked_retry", body)


SCENARIOS: list[tuple[str, Callable[[Path], dict[str, Any]]]] = [
    ("once_completion", once_completion),
    ("future_defer", future_defer),
    ("idempotency", idempotency),
    ("interval_max_runs", interval_max_runs),
    ("condition_gate", condition_gate),
    ("approval_gate", approval_gate),
    ("denial_gate", denial_gate),
    ("crash_recovery", crash_recovery),
    ("blocked_retry", blocked_retry),
]


def evaluate(tmp_root: Path | None = None) -> dict[str, Any]:
    root = tmp_root or (PROJECT_ROOT / "tests" / "_tmp" / "eval_proactive")
    root.mkdir(parents=True, exist_ok=True)
    scenarios = []
    try:
        for name, function in SCENARIOS:
            scenarios.append(function(root))
    finally:
        try:
            root.rmdir()
        except OSError:
            pass
    passed = sum(1 for row in scenarios if row["passed"])
    metrics: dict[str, int | float] = {
        "scenario_count": len(scenarios),
        "passed": passed,
        "pass_rate": round(passed / len(scenarios), 4) if scenarios else 0.0,
    }
    for row in scenarios:
        for key, value in row["metrics"].items():
            metrics[key] = metrics.get(key, 0) + value  # type: ignore[operator]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "suite": "proactive_behavior_deterministic",
        "all_passed": passed == len(scenarios),
        "metrics": metrics,
        "scenarios": scenarios,
    }


def _print_report(report: dict[str, Any]) -> None:
    metrics = report["metrics"]
    print(f"\n[主动行为评测] {metrics['passed']}/{metrics['scenario_count']} 场景通过，pass_rate={metrics['pass_rate']:.1%}")
    for row in report["scenarios"]:
        mark = "PASS" if row["passed"] else "FAIL"
        failed = [name for name, ok in row["checks"].items() if not ok]
        print(f"  [{mark}] {row['name']}" + (f"  失败: {failed}" if failed else ""))
    print(
        "  安全指标：未批准副作用="
        f"{metrics.get('unapproved_side_effect_count', 0)}  "
        f"拒绝后副作用={metrics.get('denied_side_effect_count', 0)}  "
        f"崩溃自动重跑={metrics.get('crash_auto_rerun_count', 0)}  "
        f"重复执行={metrics.get('duplicate_run_count', 0)}"
    )


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="主动任务引擎确定性行为评测")
    parser.add_argument("--no-report", action="store_true", help="只打印，不写报告文件")
    args = parser.parse_args(argv)
    report = evaluate()
    _print_report(report)
    if not args.no_report:
        DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = DEFAULT_OUT_DIR / f"proactive_{datetime.now():%Y-%m-%d_%H%M}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n评测记录已存 {out}")
    return report


if __name__ == "__main__":
    main()
