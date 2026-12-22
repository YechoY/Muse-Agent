"""持久化主动任务引擎。

设计约束：
- 引擎只认 Trigger 注册表和 TaskRunner 注册表，不 import 具体模型/工具；
- 每次 tick 前，先把上次异常中断留下的 RUNNING 任务标成 BLOCKED，
  不静默重试可能有副作用的工具；
- 周期任务每次完成后回到 PENDING 并计算下次时间；错过的周期不补跑；
- 需要审批的调用暂停为 WAITING_APPROVAL，批准/拒绝后由 runner 恢复，
  审批通过的工具调用只执行一次（执行前状态改为 EXECUTING）。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from muse.proactive.models import (
    Approval,
    ApprovalStatus,
    Goal,
    GoalStatus,
    Task,
    TaskOutcome,
    TaskStatus,
    iso_time,
    new_id,
    parse_time,
)
from muse.proactive.notify import Notifier, NullNotifier
from muse.proactive.runner import TaskRunner
from muse.proactive.store import ProactiveStore
from muse.proactive.triggers import TriggerRegistry, default_trigger_registry

ConditionPredicate = Callable[[Task, Goal, dict[str, Any]], bool]


@dataclass
class TickReport:
    now: str
    completed: list[str] = field(default_factory=list)
    paused: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "now": self.now,
            "completed": list(self.completed),
            "paused": list(self.paused),
            "blocked": list(self.blocked),
            "skipped": list(self.skipped),
            "errors": list(self.errors),
        }


class ProactiveEngine:
    def __init__(
        self,
        store: ProactiveStore,
        *,
        runners: Mapping[str, TaskRunner] | None = None,
        triggers: TriggerRegistry | None = None,
        conditions: Mapping[str, ConditionPredicate] | None = None,
        notifier: Notifier | None = None,
        clock: Callable[[], datetime] | None = None,
        max_tasks_per_tick: int = 8,
    ) -> None:
        self.store = store
        self.runners = dict(runners or {})
        self.triggers = triggers or default_trigger_registry()
        self.conditions = dict(conditions or {})
        self.notifier = notifier or NullNotifier()
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.max_tasks_per_tick = max_tasks_per_tick
        self._tick_lock = threading.Lock()

    # ------------------------------------------------------------ authoring
    def _now(self, now: datetime | None = None) -> datetime:
        moment = now or self.clock()
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc)

    def create_goal(
        self, title: str, description: str = "", *, now: datetime | None = None
    ) -> Goal:
        return self.store.create_goal(title, description, now=self._now(now))

    def create_task(
        self,
        goal_id: str,
        title: str,
        instructions: str,
        *,
        trigger: dict[str, Any] | None = None,
        handler: str = "agent",
        approval_policy: str = "default",
        max_runs: int | None = None,
        idempotency_key: str | None = None,
        now: datetime | None = None,
    ) -> Task:
        moment = self._now(now)
        if idempotency_key:
            existing = self.store.get_task_by_idempotency(idempotency_key)
            if existing is not None:
                return existing
        if self.store.get_goal(goal_id) is None:
            raise ValueError(f"找不到 Goal：{goal_id}")
        spec = trigger or {"type": "once"}
        next_run = self.triggers.initial_next_run(spec, now=moment)
        return self.store.create_task(
            goal_id,
            title,
            instructions,
            trigger=spec,
            handler=handler,
            approval_policy=approval_policy,
            max_runs=max_runs,
            next_run_at=next_run,
            idempotency_key=idempotency_key,
            now=moment,
        )

    def decide_approval(
        self,
        approval_id: str,
        *,
        approve: bool,
        note: str = "",
        now: datetime | None = None,
    ) -> Approval:
        """记录用户的批准/拒绝；下一次 tick 由 runner 恢复任务。"""
        moment = self._now(now)
        with self._tick_lock:
            approval = self.store.get_approval(approval_id)
            if approval is None:
                raise ValueError(f"找不到审批：{approval_id}")
            if approval.status != ApprovalStatus.PENDING:
                raise ValueError(
                    f"审批 {approval_id} 已是 {approval.status}，不能重复决定"
                )
            updated = self.store.update_approval(
                approval_id,
                status=ApprovalStatus.APPROVED if approve else ApprovalStatus.DENIED,
                note=note,
                decided_at=moment,
            )
            self.store.add_event(
                approval.task_id,
                "approval_decided",
                {
                    "approval_id": approval_id,
                    "approved": approve,
                    "note": note,
                    "tool_name": approval.tool_name,
                },
                now=moment,
            )
            assert updated is not None
            return updated

    def retry_task(self, task_id: str, *, now: datetime | None = None) -> Task:
        moment = self._now(now)
        with self._tick_lock:
            task = self.store.get_task(task_id)
            if task is None:
                raise ValueError(f"找不到任务：{task_id}")
            if task.status != TaskStatus.BLOCKED:
                raise ValueError(f"只有 blocked 任务可以重试，当前是 {task.status}")
            updated = self.store.update_task(
                task_id,
                status=TaskStatus.PENDING,
                next_run_at=moment,
                last_error="",
                checkpoint={},
                now=moment,
            )
            self.store.add_event(task_id, "task_retried", {}, now=moment)
            assert updated is not None
            return updated

    # -------------------------------------------------------------- ticking
    def _notify(
        self, kind: str, task: Task, now: datetime, summary: str = "", **extra: Any
    ) -> None:
        payload = {
            "event": kind,
            "at": iso_time(now),
            "task_id": task.id,
            "goal_id": task.goal_id,
            "title": task.title,
            "summary": summary,
            **extra,
        }
        try:
            self.notifier.notify(payload)
        except Exception as exc:
            self.store.add_event(
                task.id,
                "notify_error",
                {"error": f"{type(exc).__name__}: {exc}"},
                now=now,
            )

    def _block(
        self,
        task: Task,
        now: datetime,
        report: TickReport,
        error: str,
        *,
        notify: bool = True,
    ) -> None:
        self.store.update_task(
            task.id,
            status=TaskStatus.BLOCKED,
            next_run_at=None,
            last_error=error,
            now=now,
        )
        self.store.add_event(task.id, "task_blocked", {"error": error}, now=now)
        report.blocked.append(task.id)
        if notify:
            self._notify("task_blocked", task, now, error=error)

    def _check_condition(self, task: Task, goal: Goal) -> bool:
        trigger = task.trigger
        name = trigger.get("name")
        predicate = self.conditions.get(name)
        if not callable(predicate):
            raise ValueError(
                f"condition trigger {name!r} 没有注册谓词（已注册：{sorted(self.conditions)}）"
            )
        return bool(predicate(task, goal, trigger.get("params") or {}))

    def tick(self, now: datetime | None = None) -> TickReport:
        moment = self._now(now)
        report = TickReport(now=iso_time(moment))
        if not self._tick_lock.acquire(blocking=False):
            report.errors.append("另一个 tick 正在执行")
            return report
        try:
            self._recover_orphans(moment, report)
            processed = 0
            for snapshot in self.store.list_tasks():
                if processed >= self.max_tasks_per_tick:
                    break
                task = self.store.get_task(snapshot.id)
                if task is None:
                    continue
                goal = self.store.get_goal(task.goal_id)
                if goal is None or goal.status != GoalStatus.ACTIVE:
                    report.skipped.append(task.id)
                    continue

                if task.status == TaskStatus.WAITING_APPROVAL:
                    approval_id = task.checkpoint.get("pending_approval_id")
                    approval = self.store.get_approval(approval_id) if approval_id else None
                    if approval is None:
                        self.store.update_task(
                            task.id, status=TaskStatus.RUNNING, now=moment
                        )
                        processed += 1
                        self._block(
                            task, moment, report, "任务在等待审批，但找不到审批记录"
                        )
                        continue
                    if approval.status == ApprovalStatus.PENDING:
                        continue
                    if approval.status in (ApprovalStatus.APPROVED, ApprovalStatus.DENIED):
                        processed += 1
                        self._run_and_record(
                            task, goal, moment, report, resume=approval
                        )
                        continue
                    if approval.status == ApprovalStatus.EXECUTING:
                        self.store.update_approval(
                            approval.id, status=ApprovalStatus.UNCERTAIN
                        )
                        self.store.update_task(
                            task.id, status=TaskStatus.RUNNING, now=moment
                        )
                        processed += 1
                        self._block(
                            task,
                            moment,
                            report,
                            "审批执行中断，工具副作用状态未知；请先核实结果再决定是否重建任务",
                        )
                        continue
                    # 已执行/拒绝等终态：保持原状，等待用户处理或审计。
                    continue

                if task.status != TaskStatus.PENDING:
                    continue
                if task.next_run_at:
                    due = parse_time(task.next_run_at)
                    if due is not None and due > moment:
                        continue
                if task.max_runs is not None and task.runs >= task.max_runs:
                    self.store.update_task(
                        task.id,
                        status=TaskStatus.DONE,
                        next_run_at=None,
                        completed_at=moment,
                        now=moment,
                    )
                    report.skipped.append(task.id)
                    continue

                if task.trigger.get("type") == "condition":
                    try:
                        hit = self._check_condition(task, goal)
                    except Exception as exc:
                        self._block(
                            task,
                            moment,
                            report,
                            f"condition trigger 失败：{type(exc).__name__}: {exc}",
                        )
                        continue
                    if not hit:
                        next_time = self.triggers.next_after(
                            task.trigger, now=moment, last_run_at=None
                        )
                        self.store.update_task(
                            task.id, next_run_at=next_time, now=moment
                        )
                        self.store.add_event(
                            task.id,
                            "condition_false",
                            {"next_check_at": iso_time(next_time) if next_time else None},
                            now=moment,
                        )
                        report.skipped.append(task.id)
                        continue

                processed += 1
                self._run_and_record(task, goal, moment, report)
        finally:
            self._tick_lock.release()
        return report

    def _recover_orphans(self, moment: datetime, report: TickReport) -> None:
        for task in self.store.list_tasks(status=TaskStatus.RUNNING):
            checkpoint = task.checkpoint or {}
            approval_id = checkpoint.get("pending_approval_id")
            approval = self.store.get_approval(approval_id) if approval_id else None
            if approval is not None and approval.status == ApprovalStatus.EXECUTING:
                self.store.update_approval(
                    approval.id, status=ApprovalStatus.UNCERTAIN
                )
            error = "上次 tick 在执行中异常中断；请检查工具副作用后再 retry"
            self.store.update_task(task.id, status=TaskStatus.BLOCKED, now=moment)
            self.store.add_event(task.id, "run_interrupted", {"error": error}, now=moment)
            self._block(task, moment, report, error)

    def _run_and_record(
        self,
        task: Task,
        goal: Goal,
        moment: datetime,
        report: TickReport,
        *,
        resume: Approval | None = None,
    ) -> None:
        run_id = new_id("run")
        if resume is None:
            task = self.store.update_task(
                task.id,
                status=TaskStatus.RUNNING,
                runs=task.runs + 1,
                last_run_at=moment,
                next_run_at=None,
                completed_at=None,
                checkpoint={},
                last_error="",
                now=moment,
            ) or task
            self.store.add_event(
                task.id, "task_started", {"run_id": run_id}, now=moment
            )
        else:
            task = self.store.update_task(
                task.id,
                status=TaskStatus.RUNNING,
                next_run_at=None,
                completed_at=None,
                last_error="",
                now=moment,
            ) or task
            self.store.add_event(
                task.id,
                "task_resumed",
                {"run_id": run_id, "approval_id": resume.id, "approved": resume.status == ApprovalStatus.APPROVED},
                now=moment,
            )

        runner = self.runners.get(task.handler)
        if runner is None:
            outcome = TaskOutcome(
                TaskStatus.BLOCKED, last_error=f"未注册任务 handler：{task.handler}"
            )
        else:
            try:
                outcome = runner.run(
                    task, goal, run_id=run_id, now=moment, resume_approval=resume
                )
            except Exception as exc:
                if resume is not None:
                    latest = self.store.get_approval(resume.id)
                    if latest is not None and latest.status == ApprovalStatus.EXECUTING:
                        self.store.update_approval(
                            resume.id, status=ApprovalStatus.UNCERTAIN
                        )
                outcome = TaskOutcome(
                    TaskStatus.BLOCKED,
                    last_error=f"runner 异常：{type(exc).__name__}: {exc}",
                )
                self.store.add_event(
                    task.id,
                    "runner_error",
                    {"run_id": run_id, "error": outcome.last_error},
                    now=moment,
                )
        self._apply_outcome(task, outcome, moment, report)

    def _apply_outcome(
        self,
        task: Task,
        outcome: TaskOutcome,
        moment: datetime,
        report: TickReport,
    ) -> None:
        summary = outcome.summary or ""
        if outcome.status == TaskStatus.WAITING_APPROVAL:
            approval_id = outcome.checkpoint.get("pending_approval_id")
            if not approval_id or self.store.get_approval(approval_id) is None:
                self._block(
                    task,
                    moment,
                    report,
                    "任务进入等待审批但未找到审批记录",
                )
                return
            self.store.update_task(
                task.id,
                status=TaskStatus.WAITING_APPROVAL,
                checkpoint=outcome.checkpoint,
                last_result=summary,
                last_error="",
                next_run_at=None,
                now=moment,
            )
            self.store.add_event(
                task.id,
                "task_paused",
                {"approval_id": approval_id},
                now=moment,
            )
            report.paused.append(task.id)
            self._notify(
                "task_paused", task, moment, summary, approval_id=approval_id
            )
            return

        if outcome.status == TaskStatus.BLOCKED:
            self.store.update_task(
                task.id,
                status=TaskStatus.BLOCKED,
                checkpoint=outcome.checkpoint,
                last_result=summary,
                last_error=outcome.last_error or "runner 返回 blocked",
                next_run_at=None,
                now=moment,
            )
            self.store.add_event(
                task.id,
                "task_blocked",
                {"error": outcome.last_error or "runner 返回 blocked"},
                now=moment,
            )
            report.blocked.append(task.id)
            self._notify(
                "task_blocked", task, moment, summary, error=outcome.last_error
            )
            return

        if outcome.status == TaskStatus.CANCELLED:
            self.store.update_task(
                task.id,
                status=TaskStatus.CANCELLED,
                checkpoint=outcome.checkpoint,
                last_result=summary,
                next_run_at=None,
                now=moment,
            )
            self.store.add_event(task.id, "task_cancelled", {}, now=moment)
            report.completed.append(task.id)
            self._notify("task_cancelled", task, moment, summary)
            return

        if outcome.status != TaskStatus.DONE:
            self._block(
                task,
                moment,
                report,
                f"runner 返回了引擎无法处理的状态：{outcome.status}",
            )
            return

        maxed_out = task.max_runs is not None and task.runs >= task.max_runs
        next_time = None
        if not maxed_out:
            try:
                next_time = self.triggers.next_after(
                    task.trigger, now=moment, last_run_at=moment
                )
            except Exception as exc:
                self._block(
                    task,
                    moment,
                    report,
                    f"计算下一次运行时间失败：{type(exc).__name__}: {exc}",
                )
                return

        if next_time is None or maxed_out:
            self.store.update_task(
                task.id,
                status=TaskStatus.DONE,
                next_run_at=None,
                completed_at=moment,
                checkpoint={},
                last_result=summary,
                last_error="",
                now=moment,
            )
            self.store.add_event(task.id, "task_completed", {}, now=moment)
            report.completed.append(task.id)
            self._notify("task_completed", task, moment, summary)
        else:
            self.store.update_task(
                task.id,
                status=TaskStatus.PENDING,
                next_run_at=next_time,
                checkpoint={},
                last_result=summary,
                last_error="",
                now=moment,
            )
            self.store.add_event(
                task.id,
                "task_cycle_completed",
                {"next_run_at": iso_time(next_time)},
                now=moment,
            )
            report.completed.append(task.id)
            self._notify(
                "task_cycle_completed",
                task,
                moment,
                summary,
                next_run_at=iso_time(next_time),
            )
