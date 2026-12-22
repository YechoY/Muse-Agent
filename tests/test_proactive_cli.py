from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import uuid
from typing import Any

import pytest

from muse.app import proactive_cli
from muse.proactive.engine import ProactiveEngine
from muse.proactive.models import ApprovalStatus, TaskOutcome, TaskStatus
from muse.proactive.store import ProactiveStore

T0 = datetime(2027, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def tmp_path():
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


class DoneRunner:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def run(self, task: Any, goal: Any, *, run_id: str, now: datetime, resume_approval: Any = None) -> TaskOutcome:
        self.calls.append(task.id)
        return TaskOutcome(TaskStatus.DONE, summary="CLI 任务完成")


class PauseRunner:
    def __init__(self, store: ProactiveStore) -> None:
        self.store = store
        self.calls = 0

    def run(self, task: Any, goal: Any, *, run_id: str, now: datetime, resume_approval: Any = None) -> TaskOutcome:
        self.calls += 1
        if resume_approval is None:
            approval = self.store.create_approval(
                task_id=task.id,
                run_id=run_id,
                tool_name="write_file",
                arguments={"path": "proof.txt", "content": "ok"},
                capabilities=("write",),
                reason="需要授权写入文件",
                call_id="call_cli_1",
                now=now,
            )
            return TaskOutcome(
                TaskStatus.WAITING_APPROVAL,
                summary="等待批准后写入",
                checkpoint={"pending_approval_id": approval.id, "run_id": run_id},
            )
        if resume_approval.status == ApprovalStatus.APPROVED:
            self.store.update_approval(
                resume_approval.id,
                status=ApprovalStatus.EXECUTED,
                result="已写入 proof.txt",
                executed_at=now,
            )
        return TaskOutcome(
            TaskStatus.DONE, summary=f"审批结果：{resume_approval.status.value}"
        )


def _json_output(capsys: Any) -> Any:
    return json.loads(capsys.readouterr().out)


def test_cli_creates_task_ticks_shows_and_lists(tmp_path: Any, capsys: Any) -> None:
    store = ProactiveStore(tmp_path / "proactive.db")
    runner = DoneRunner()
    engine = ProactiveEngine(store, runners={"agent": runner}, clock=lambda: T0)
    try:
        code = proactive_cli.run(["--json", "goal", "add", "拿到 Agent 实习"], engine=engine)
        assert code == 0
        goal_id = _json_output(capsys)["id"]

        code = proactive_cli.run(
            [
                "--json",
                "task",
                "add",
                goal_id,
                "--title",
                "整理项目证据",
                "--instructions",
                "总结当前可复现的指标",
                "--trigger",
                '{"type":"once"}',
            ],
            engine=engine,
        )
        assert code == 0
        task_id = _json_output(capsys)["id"]

        code = proactive_cli.run(["--json", "tick"], engine=engine)
        assert code == 0
        report = _json_output(capsys)
        assert report["completed"] == [task_id]

        code = proactive_cli.run(["--json", "show", task_id], engine=engine)
        assert code == 0
        data = _json_output(capsys)
        assert data["task"]["status"] == "done"
        assert data["task"]["last_result"] == "CLI 任务完成"
        assert "task_completed" in [event["kind"] for event in data["events"]]

        code = proactive_cli.run(["--json", "task", "list"], engine=engine)
        assert code == 0
        rows = _json_output(capsys)
        assert rows[0]["id"] == task_id

        code = proactive_cli.run(["goal", "list"], engine=engine)
        assert code == 0
        assert "拿到 Agent 实习" in capsys.readouterr().out
    finally:
        store.close()


def test_cli_inbox_approve_and_tick_resumes_paused_task(
    tmp_path: Any, capsys: Any
) -> None:
    store = ProactiveStore(tmp_path / "proactive.db")
    runner = PauseRunner(store)
    engine = ProactiveEngine(store, runners={"agent": runner}, clock=lambda: T0)
    try:
        goal = engine.create_goal("写文件", now=T0)
        task = engine.create_task(goal.id, "写证明文件", "写 proof.txt", now=T0)

        code = proactive_cli.run(["--json", "tick"], engine=engine)
        assert code == 0
        report = _json_output(capsys)
        assert report["paused"] == [task.id]

        code = proactive_cli.run(["--json", "inbox"], engine=engine)
        assert code == 0
        approvals = _json_output(capsys)
        assert len(approvals) == 1
        approval_id = approvals[0]["id"]
        assert approvals[0]["tool_name"] == "write_file"
        assert approvals[0]["arguments"]["path"] == "proof.txt"
        assert approvals[0]["status"] == "pending"

        code = proactive_cli.run(
            ["--json", "approve", approval_id, "--note", "同意"], engine=engine
        )
        assert code == 0
        assert _json_output(capsys)["status"] == "approved"

        code = proactive_cli.run(["--json", "tick"], engine=engine)
        assert code == 0
        report = _json_output(capsys)
        assert report["completed"] == [task.id]

        code = proactive_cli.run(["--json", "show", task.id], engine=engine)
        assert code == 0
        data = _json_output(capsys)
        assert data["task"]["status"] == "done"
        assert data["task"]["runs"] == 1
        assert data["approvals"][0]["status"] == "executed"
        kinds = [event["kind"] for event in data["events"]]
        assert "task_paused" in kinds
        assert "approval_decided" in kinds
        assert "task_resumed" in kinds
        assert "task_completed" in kinds
        assert runner.calls == 2
    finally:
        store.close()


def test_cli_deny_and_retry_error_paths(tmp_path: Any, capsys: Any) -> None:
    store = ProactiveStore(tmp_path / "proactive.db")
    runner = PauseRunner(store)
    engine = ProactiveEngine(store, runners={"agent": runner}, clock=lambda: T0)
    try:
        goal = engine.create_goal("拒绝", now=T0)
        task = engine.create_task(goal.id, "写文件", "写 proof.txt", now=T0)
        proactive_cli.run(["tick"], engine=engine)
        capsys.readouterr()
        approval = store.list_approvals(task_id=task.id)[0]
        code = proactive_cli.run(["deny", approval.id], engine=engine)
        assert code == 0
        assert "denied" in capsys.readouterr().out
        code = proactive_cli.run(["--json", "tick"], engine=engine)
        assert code == 0
        assert _json_output(capsys)["completed"] == [task.id]
        # 已是 done 的任务不能 retry。
        code = proactive_cli.run(["task", "retry", task.id], engine=engine)
        assert code == 1
        assert "只有 blocked" in capsys.readouterr().err
    finally:
        store.close()


def test_cli_accepts_custom_handler_name(tmp_path: Any, capsys: Any) -> None:
    store = ProactiveStore(tmp_path / "proactive.db")
    runner = DoneRunner()
    engine = ProactiveEngine(store, runners={"echo": runner}, clock=lambda: T0)
    try:
        goal_id = engine.create_goal("扩展", now=T0).id
        code = proactive_cli.run(
            [
                "--json",
                "task",
                "add",
                goal_id,
                "--title",
                "自定义 handler",
                "--instructions",
                "随便",
                "--handler",
                "echo",
            ],
            engine=engine,
        )
        assert code == 0
        task_id = _json_output(capsys)["id"]
        proactive_cli.run(["--json", "tick"], engine=engine)
        assert _json_output(capsys)["completed"] == [task_id]
        assert runner.calls == [task_id]
    finally:
        store.close()
