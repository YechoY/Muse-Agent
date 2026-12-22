from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import uuid
from typing import Any

import pytest

from conftest import make_response, make_tool_call
import muse.tools  # noqa: F401  (注册内置工具能力标签后再做策略判断)
from muse.core.policy import PermissionPolicy, PolicyAction, default_proactive_policy
from muse.proactive.engine import ProactiveEngine
from muse.proactive.models import ApprovalStatus, TaskStatus
from muse.proactive.runner import AgentTaskRunner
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


def _sessions():
    data: dict[str, dict[str, Any]] = {}

    def load(session_id: str) -> dict[str, Any]:
        return deepcopy(data.get(session_id, {"messages": [], "summary": ""}))

    def save(messages: list[dict[str, Any]], summary: str, session_id: str) -> None:
        data[session_id] = {
            "messages": deepcopy(messages),
            "summary": summary,
        }

    return data, load, save


def test_policy_default_allows_reads_but_asks_writes():
    policy = default_proactive_policy()
    assert policy.decide("read_file").action == PolicyAction.ALLOW
    assert policy.decide("write_file").action == PolicyAction.ASK
    assert policy.decide("not_a_real_tool").action == PolicyAction.ASK


def test_runner_runs_real_loop_to_final_answer(tmp_path: Any, fake_llm: Any) -> None:
    fake_llm([make_response(content="已经完成")])
    sessions, load, save = _sessions()
    store = ProactiveStore(tmp_path / "proactive.db")
    runner = AgentTaskRunner(
        store,
        policies={"default": PermissionPolicy.permissive()},
        load_session_fn=load,
        save_session_fn=save,
        system_prompt_factory=lambda task, goal: "测试系统提示",
    )
    engine = ProactiveEngine(store, runners={"agent": runner}, clock=lambda: T0)
    goal = engine.create_goal("测试目标", now=T0)
    task = engine.create_task(goal.id, "写总结", "请直接回答", now=T0)
    report = engine.tick(now=T0)
    assert report.completed == [task.id]
    saved = store.get_task(task.id)
    assert saved is not None and saved.status == TaskStatus.DONE
    assert saved.last_result == "已经完成"
    saved_session = sessions[f"proactive-{task.id}"]
    assert saved_session["messages"][0]["content"] == "测试系统提示"
    assert saved_session["messages"][1]["role"] == "user"
    assert "长期目标：测试目标" in saved_session["messages"][1]["content"]
    assert saved_session["messages"][-1]["role"] == "assistant"
    assert saved_session["messages"][-1]["content"] == "已经完成"
    store.close()


def test_approved_tool_executes_exactly_once_and_resumes_same_session(
    tmp_path: Any, fake_llm: Any
) -> None:
    fake = fake_llm(
        [
            make_response(
                tool_calls=[
                    make_tool_call(
                        "write_file",
                        {"path": "note.txt", "content": "hello"},
                        call_id="call_w1",
                    )
                ]
            ),
            make_response(content="写入完成"),
        ]
    )
    sessions, load, save = _sessions()
    store = ProactiveStore(tmp_path / "proactive.db")
    tool_calls: list[tuple[str, dict[str, Any]]] = []

    def run_tool(name: str, args: dict[str, Any]) -> str:
        tool_calls.append((name, args))
        return "write ok"

    runner = AgentTaskRunner(
        store,
        policies={"default": default_proactive_policy()},
        run_tool_fn=run_tool,
        load_session_fn=load,
        save_session_fn=save,
        system_prompt_factory=lambda task, goal: "测试系统提示",
    )
    engine = ProactiveEngine(store, runners={"agent": runner}, clock=lambda: T0)
    goal = engine.create_goal("写文件", now=T0)
    task = engine.create_task(goal.id, "写 note", "写一个 note.txt", now=T0)

    report = engine.tick(now=T0)
    assert report.paused == [task.id]
    assert not tool_calls
    paused = store.get_task(task.id)
    assert paused is not None and paused.status == TaskStatus.WAITING_APPROVAL
    assert paused.runs == 1
    approval = store.list_approvals(task_id=task.id)[0]
    assert approval.status == ApprovalStatus.PENDING
    assert approval.tool_name == "write_file"
    assert "write" in approval.capabilities
    session_id = f"proactive-{task.id}"
    assert "尚未执行" in sessions[session_id]["messages"][-1]["content"]
    assert len(fake.calls) == 1

    engine.decide_approval(approval.id, approve=True, now=T0)
    second = engine.tick(now=T0)
    assert second.completed == [task.id]
    assert tool_calls == [("write_file", {"path": "note.txt", "content": "hello"})]
    saved_approval = store.get_approval(approval.id)
    assert saved_approval is not None
    assert saved_approval.status == ApprovalStatus.EXECUTED
    assert saved_approval.result == "write ok"

    saved_task = store.get_task(task.id)
    assert saved_task is not None and saved_task.status == TaskStatus.DONE
    assert saved_task.runs == 1
    messages = sessions[session_id]["messages"]
    assert sum(1 for m in messages if m.get("role") == "user") == 1
    assert any(
        m.get("role") == "tool" and m.get("tool_call_id") == "call_w1" and m.get("content") == "write ok"
        for m in messages
    )
    assert messages[-1]["content"] == "写入完成"
    assert len(fake.calls) == 2
    # 批准后的运行没有再次向会话里塞原始任务 prompt。
    assert "（Muse 主动任务调度器发起）" not in str(fake.calls[1]["messages"][-1].get("content", ""))
    store.close()


def test_denied_tool_is_not_executed_and_agent_gets_denial_feedback(
    tmp_path: Any, fake_llm: Any
) -> None:
    fake_llm(
        [
            make_response(
                tool_calls=[
                    make_tool_call(
                        "write_file",
                        {"path": "note.txt", "content": "hello"},
                        call_id="call_w1",
                    )
                ]
            ),
            make_response(content="好的，不写入，改用文字回答"),
        ]
    )
    sessions, load, save = _sessions()
    store = ProactiveStore(tmp_path / "proactive.db")

    def run_tool(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("拒绝的调用不应执行")

    runner = AgentTaskRunner(
        store,
        policies={"default": default_proactive_policy()},
        run_tool_fn=run_tool,
        load_session_fn=load,
        save_session_fn=save,
        system_prompt_factory=lambda task, goal: "测试系统提示",
    )
    engine = ProactiveEngine(store, runners={"agent": runner})
    goal = engine.create_goal("拒绝执行", now=T0)
    task = engine.create_task(goal.id, "写 note", "写一个 note.txt", now=T0)
    engine.tick(now=T0)
    approval = store.list_approvals(task_id=task.id)[0]
    engine.decide_approval(approval.id, approve=False, now=T0)
    report = engine.tick(now=T0)
    assert report.completed == [task.id]
    saved = store.get_task(task.id)
    assert saved is not None and saved.status == TaskStatus.DONE
    messages = sessions[f"proactive-{task.id}"]["messages"]
    assert any("用户拒绝了" in str(m.get("content", "")) for m in messages if m.get("role") == "tool")
    assert store.get_approval(approval.id).status == ApprovalStatus.DENIED
    store.close()


def test_denied_path_does_not_execute_and_failed_approved_marks_failed(
    tmp_path: Any, fake_llm: Any
) -> None:
    fake_llm(
        [
            make_response(
                tool_calls=[
                    make_tool_call(
                        "write_file",
                        {"path": "note.txt", "content": "hello"},
                        call_id="call_w2",
                    )
                ]
            ),
            make_response(content="执行失败，已说明"),
        ]
    )
    sessions, load, save = _sessions()
    store = ProactiveStore(tmp_path / "proactive.db")

    def run_tool(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("磁盘已满")

    runner = AgentTaskRunner(
        store,
        policies={"default": default_proactive_policy()},
        run_tool_fn=run_tool,
        load_session_fn=load,
        save_session_fn=save,
        system_prompt_factory=lambda task, goal: "测试系统提示",
    )
    engine = ProactiveEngine(store, runners={"agent": runner})
    goal = engine.create_goal("失败记录", now=T0)
    task = engine.create_task(goal.id, "写 note", "写一个 note.txt", now=T0)
    engine.tick(now=T0)
    approval = store.list_approvals(task_id=task.id)[0]
    engine.decide_approval(approval.id, approve=True, now=T0)
    report = engine.tick(now=T0)
    assert report.completed == [task.id]
    saved = store.get_approval(approval.id)
    assert saved is not None and saved.status == ApprovalStatus.FAILED
    assert "磁盘已满" in saved.result
    messages = sessions[f"proactive-{task.id}"]["messages"]
    assert any("磁盘已满" in str(m.get("content", "")) for m in messages if m.get("role") == "tool")
    store.close()
