from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import uuid
from typing import Any

import pytest

from muse.core.policy import (
    PermissionPolicy,
    PolicyAction,
    policy_from_config,
)
from muse.proactive.engine import ProactiveEngine
from muse.proactive.models import (
    ApprovalStatus,
    TaskOutcome,
    TaskStatus,
)
from muse.proactive.notify import CallbackNotifier
from muse.proactive.store import ProactiveStore

T0 = datetime(2027, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def tmp_path():
    """临时目录放在 tests/_tmp 下，避免系统 Temp 被沙箱限制。"""
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(exist_ok=True)
    directory = base / uuid.uuid4().hex
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


@dataclass
class Call:
    task_id: str
    run_id: str
    now: datetime
    resume: Any


class ScriptedRunner:
    def __init__(self, outcomes: list[TaskOutcome] | None = None) -> None:
        self.outcomes = list(outcomes or [TaskOutcome(TaskStatus.DONE, "ok")])
        self.calls: list[Call] = []

    def run(
        self,
        task: Any,
        goal: Any,
        *,
        run_id: str,
        now: datetime,
        resume_approval: Any = None,
    ) -> TaskOutcome:
        self.calls.append(Call(task.id, run_id, now, resume_approval))
        if len(self.outcomes) > 1:
            return self.outcomes.pop(0)
        return self.outcomes[0]


def _engine(tmp_path: Any, runner: Any, **kwargs: Any) -> ProactiveEngine:
    store = ProactiveStore(tmp_path / "proactive.db")
    kwargs.setdefault("notifier", CallbackNotifier(lambda payload: None))
    return ProactiveEngine(
        store, runners={"agent": runner}, clock=lambda: T0, **kwargs
    )


def test_policy_capability_rules_and_config_alias() -> None:
    policy = PermissionPolicy.from_rules(
        default="ask",
        allow=["cap:read", "read_*"],
        deny=["write_file"],
    )
    assert policy.decide("read_file", {}).action == PolicyAction.ALLOW
    assert policy.decide("write_file", {}).action == PolicyAction.DENY
    # 未声明能力的插件工具按 unknown；不因为有个宽泛默认 allow 就被放行。
    assert PermissionPolicy.permissive().decide("read_file").action == PolicyAction.ALLOW
    assert (
        PolicyAction(
            policy_from_config(
                type("Cfg", (), {"default_action": "deny", "allow": [], "ask": [], "deny": []})()
            ).default
        )
        == PolicyAction.DENY
    )


def test_once_goal_task_and_completion_are_persisted(tmp_path: Any) -> None:
    notifications: list[dict[str, Any]] = []
    runner = ScriptedRunner([TaskOutcome(TaskStatus.DONE, "整理完成")])
    engine = _engine(
        tmp_path, runner, notifier=CallbackNotifier(lambda p: notifications.append(p))
    )
    goal = engine.create_goal("找到真正有用的 Agent 方向", "长期目标", now=T0)
    task = engine.create_task(
        goal.id,
        "今日整理",
        "检查一个候选方向",
        now=T0,
        idempotency_key="daily-2027-01-01",
    )
    assert task.next_run_at == T0.isoformat()
    assert engine.tick(now=T0).completed == [task.id]
    assert len(runner.calls) == 1
    saved = engine.store.get_task(task.id)
    assert saved is not None and saved.status == TaskStatus.DONE
    assert saved.runs == 1 and saved.last_result == "整理完成"
    assert saved.completed_at == T0.isoformat()
    kinds = [event["kind"] for event in engine.store.list_events(task.id)]
    assert "task_started" in kinds and "task_completed" in kinds
    assert notifications[-1]["event"] == "task_completed"
    assert notifications[-1]["summary"] == "整理完成"
    # 幂等键重复创建不产生第二条任务。
    same = engine.create_task(
        goal.id, "另一个标题", "不应执行", now=T0, idempotency_key="daily-2027-01-01"
    )
    assert same.id == task.id
    engine.tick(now=T0 + timedelta(seconds=1))
    assert len(runner.calls) == 1
    engine.store.close()


def test_interval_recurring_respects_due_time_and_max_runs(tmp_path: Any) -> None:
    runner = ScriptedRunner()
    engine = _engine(tmp_path, runner)
    goal = engine.create_goal("周期汇总", now=T0)
    task = engine.create_task(
        goal.id,
        "每小时检查",
        "汇报",
        trigger={"type": "interval", "every_seconds": 3600},
        max_runs=2,
        now=T0,
    )
    assert engine.tick(now=T0).completed == [task.id]
    saved = engine.store.get_task(task.id)
    assert saved is not None and saved.status == TaskStatus.PENDING
    assert saved.next_run_at == (T0 + timedelta(seconds=3600)).isoformat()
    engine.tick(now=T0 + timedelta(seconds=1800))
    assert len(runner.calls) == 1
    engine.tick(now=T0 + timedelta(seconds=3600))
    assert len(runner.calls) == 2
    saved = engine.store.get_task(task.id)
    assert saved is not None and saved.status == TaskStatus.DONE
    assert saved.runs == 2 and saved.next_run_at is None
    engine.store.close()


def test_condition_trigger_false_polls_without_running_then_true_runs(tmp_path: Any) -> None:
    state = {"ready": False}
    runner = ScriptedRunner()
    engine = _engine(
        tmp_path,
        runner,
        conditions={"is_ready": lambda task, goal, params: state["ready"]},
    )
    goal = engine.create_goal("等条件", now=T0)
    task = engine.create_task(
        goal.id,
        "条件任务",
        "条件为真后执行",
        trigger={"type": "condition", "name": "is_ready", "poll_interval_seconds": 30},
        now=T0,
    )
    report = engine.tick(now=T0)
    assert report.skipped == [task.id] and not runner.calls
    saved = engine.store.get_task(task.id)
    assert saved is not None and saved.status == TaskStatus.PENDING
    assert saved.next_run_at == (T0 + timedelta(seconds=30)).isoformat()
    state["ready"] = True
    engine.tick(now=T0 + timedelta(seconds=29))
    assert not runner.calls
    engine.tick(now=T0 + timedelta(seconds=30))
    assert len(runner.calls) == 1
    engine.store.close()


def test_approval_pause_then_resume_without_incrementing_runs(tmp_path: Any) -> None:
    notifications: list[dict[str, Any]] = []
    created: list[Any] = []

    class ApprovalRunner:
        def __init__(self) -> None:
            self.calls: list[Call] = []

        def run(self, task: Any, goal: Any, *, run_id: str, now: datetime, resume_approval: Any = None) -> TaskOutcome:
            self.calls.append(Call(task.id, run_id, now, resume_approval))
            if resume_approval is None:
                approval = engine.store.create_approval(
                    task_id=task.id,
                    run_id=run_id,
                    tool_name="write_file",
                    arguments={"path": "a.txt", "content": "x"},
                    capabilities=("write",),
                    reason="写文件需要确认",
                    call_id="c1",
                    now=now,
                )
                created.append(approval)
                return TaskOutcome(
                    TaskStatus.WAITING_APPROVAL,
                    "等待批准",
                    {"pending_approval_id": approval.id},
                )
            assert resume_approval.status in (ApprovalStatus.APPROVED, ApprovalStatus.DENIED)
            return TaskOutcome(TaskStatus.DONE, "已恢复并完成")

    runner = ApprovalRunner()
    engine = _engine(
        tmp_path, runner, notifier=CallbackNotifier(lambda p: notifications.append(p))
    )
    goal = engine.create_goal("审批", now=T0)
    task = engine.create_task(goal.id, "需要写文件", "写入", now=T0)
    first = engine.tick(now=T0)
    assert first.paused == [task.id]
    assert engine.store.get_task(task.id).status == TaskStatus.WAITING_APPROVAL
    approval = created[0]
    assert engine.tick(now=T0 + timedelta(seconds=1)).completed == []
    assert len(runner.calls) == 1
    decided = engine.decide_approval(approval.id, approve=True, now=T0 + timedelta(seconds=2))
    assert decided.status == ApprovalStatus.APPROVED
    report = engine.tick(now=T0 + timedelta(seconds=3))
    assert report.completed == [task.id]
    assert len(runner.calls) == 2
    assert runner.calls[1].resume.id == approval.id
    assert runner.calls[1].resume.status == ApprovalStatus.APPROVED
    saved = engine.store.get_task(task.id)
    assert saved is not None and saved.status == TaskStatus.DONE and saved.runs == 1
    assert [n["event"] for n in notifications] == ["task_paused", "task_completed"]
    kinds = [event["kind"] for event in engine.store.list_events(task.id)]
    assert "approval_decided" in kinds and "task_resumed" in kinds
    # 已决定的审批不能再次改票。
    with pytest.raises(ValueError):
        engine.decide_approval(approval.id, approve=False)
    engine.store.close()


def test_denied_approval_is_resumed_as_denied(tmp_path: Any) -> None:
    class DenyRunner:
        def __init__(self) -> None:
            self.calls: list[Call] = []

        def run(self, task: Any, goal: Any, *, run_id: str, now: datetime, resume_approval: Any = None) -> TaskOutcome:
            self.calls.append(Call(task.id, run_id, now, resume_approval))
            if resume_approval is None:
                approval = engine.store.create_approval(
                    task_id=task.id,
                    run_id=run_id,
                    tool_name="send",
                    arguments={},
                    capabilities=("send",),
                    reason="外发",
                    call_id="c1",
                    now=now,
                )
                return TaskOutcome(TaskStatus.WAITING_APPROVAL, "", {"pending_approval_id": approval.id})
            return TaskOutcome(TaskStatus.DONE, "换个办法")

    runner = DenyRunner()
    engine = _engine(tmp_path, runner)
    goal = engine.create_goal("拒绝", now=T0)
    task = engine.create_task(goal.id, "外发", "发消息", now=T0)
    engine.tick(now=T0)
    approval = engine.store.list_approvals(task_id=task.id)[0]
    engine.decide_approval(approval.id, approve=False, note="不要外发", now=T0 + timedelta(seconds=1))
    engine.tick(now=T0 + timedelta(seconds=2))
    assert len(runner.calls) == 2
    assert runner.calls[1].resume.status == ApprovalStatus.DENIED
    assert engine.store.get_task(task.id).status == TaskStatus.DONE
    engine.store.close()


def test_executing_approval_after_crash_becomes_uncertain_and_blocks(tmp_path: Any) -> None:
    runner = ScriptedRunner()
    engine = _engine(tmp_path, runner)
    goal = engine.create_goal("崩溃恢复", now=T0)
    task = engine.store.create_task(
        goal.id, "已批准执行", "执行", status=TaskStatus.WAITING_APPROVAL,
        now=T0, next_run_at=None, checkpoint={"pending_approval_id": "appr_stub"},
    )
    approval = engine.store.create_approval(
        task_id=task.id, run_id="run_1", tool_name="write_file", arguments={},
        capabilities=("write",), reason="写", call_id="c1", approval_id="appr_stub",
        status=ApprovalStatus.EXECUTING, now=T0,
    )
    report = engine.tick(now=T0 + timedelta(seconds=1))
    assert report.blocked == [task.id]
    assert not runner.calls
    assert engine.store.get_approval(approval.id).status == ApprovalStatus.UNCERTAIN
    assert engine.store.get_task(task.id).status == TaskStatus.BLOCKED
    engine.store.close()


def test_orphaned_running_task_is_blocked_not_retried(tmp_path: Any) -> None:
    runner = ScriptedRunner()
    engine = _engine(tmp_path, runner)
    goal = engine.create_goal("孤儿", now=T0)
    task = engine.store.create_task(
        goal.id, "跑一半", "执行", status=TaskStatus.RUNNING, now=T0,
        next_run_at=None, checkpoint={"pending_approval_id": "missing"},
    )
    report = engine.tick(now=T0 + timedelta(seconds=1))
    assert task.id in report.blocked
    assert not runner.calls
    saved = engine.store.get_task(task.id)
    assert saved is not None and saved.status == TaskStatus.BLOCKED
    assert "异常中断" in saved.last_error
    engine.store.close()


def test_blocked_runner_needs_manual_retry(tmp_path: Any) -> None:
    runner = ScriptedRunner(
        [TaskOutcome(TaskStatus.BLOCKED, "暂时卡住", last_error="凭证过期"),
         TaskOutcome(TaskStatus.DONE, "重试成功")]
    )
    engine = _engine(tmp_path, runner)
    goal = engine.create_goal("重试", now=T0)
    task = engine.create_task(goal.id, "调用接口", "执行", now=T0)
    assert engine.tick(now=T0).blocked == [task.id]
    engine.tick(now=T0 + timedelta(seconds=1))
    assert len(runner.calls) == 1
    engine.retry_task(task.id, now=T0 + timedelta(seconds=2))
    assert engine.tick(now=T0 + timedelta(seconds=2)).completed == [task.id]
    assert len(runner.calls) == 2
    engine.store.close()


def test_missing_condition_predicate_blocks_instead_of_crashing(tmp_path: Any) -> None:
    engine = _engine(tmp_path, ScriptedRunner())
    goal = engine.create_goal("缺谓词", now=T0)
    task = engine.create_task(
        goal.id, "坏触发", "执行",
        trigger={"type": "condition", "name": "does_not_exist"}, now=T0,
    )
    report = engine.tick(now=T0)
    assert report.blocked == [task.id]
    saved = engine.store.get_task(task.id)
    assert "没有注册谓词" in saved.last_error
    engine.store.close()


def test_tick_respects_max_tasks_per_tick(tmp_path: Any) -> None:
    runner = ScriptedRunner()
    engine = _engine(tmp_path, runner, max_tasks_per_tick=1)
    goal = engine.create_goal("限流", now=T0)
    first = engine.create_task(goal.id, "一", "执行", now=T0)
    second = engine.create_task(goal.id, "二", "执行", now=T0)
    assert engine.tick(now=T0).completed == [first.id]
    assert engine.store.get_task(second.id).status == TaskStatus.PENDING
    assert engine.tick(now=T0 + timedelta(seconds=1)).completed == [second.id]
    engine.store.close()


def test_trigger_persistence_and_validation(tmp_path: Any) -> None:
    engine = _engine(tmp_path, ScriptedRunner())
    goal = engine.create_goal("触发校验", now=T0)
    with pytest.raises(ValueError):
        engine.create_task(goal.id, "坏", "x", trigger={"type": "cron"}, now=T0)
    with pytest.raises(ValueError):
        engine.create_task(
            goal.id, "坏2", "x",
            trigger={"type": "interval", "every_seconds": True}, now=T0,
        )
    task = engine.create_task(
        goal.id, "持久化", "x",
        trigger={"type": "condition", "name": "x", "poll_interval_seconds": 12},
        now=T0,
    )
    reloaded = engine.store.get_task(task.id)
    assert reloaded is not None
    assert reloaded.trigger == task.trigger
    engine.store.close()
