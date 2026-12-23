"""运行中补充消息：线程安全队列 + 循环在安全边界注入，不另开一局。"""

from threading import Event, Thread
from time import sleep

import io

from conftest import make_response, make_tool_call

from muse.core.loop import run_agent
from muse.core.steering import SteeringInbox
from muse.app.cli import _start_stdin_reader


def _messages() -> list[dict]:
    return [
        {"role": "system", "content": "测试用"},
        {"role": "user", "content": "现在几点"},
    ]


def test_inbox_preserves_order_and_drains_atomically():
    inbox = SteeringInbox()
    assert inbox.put("第一条\n")
    assert inbox.put("  ")
    assert inbox.put("第二条")
    assert inbox.pending == 3
    assert inbox.drain() == ["第一条", "  ", "第二条"]
    assert inbox.drain() == []
    assert inbox.pending == 0
    inbox.close()
    assert not inbox.put("关闭后不再接收")


def test_inbox_get_wakes_from_another_thread_and_close_unblocks():
    inbox = SteeringInbox()
    got: list[str] = []
    worker = Thread(target=lambda: got.append(inbox.get(timeout=2) or ""))
    worker.start()
    sleep(0.02)
    inbox.put("来自输入线程")
    worker.join(2)
    assert got == ["来自输入线程"]
    inbox.close()
    assert inbox.get(timeout=0.05) is None


def test_stdin_reader_pushes_lines_into_inbox(monkeypatch):
    inbox = SteeringInbox()
    monkeypatch.setattr("muse.app.cli.sys.stdin", io.StringIO("第一条\n\n第二条\n"))
    reader = _start_stdin_reader(inbox)
    reader.join(1)

    assert not reader.is_alive()
    assert inbox.drain() == ["第一条", "", "第二条"]
    assert inbox.closed


def test_steering_injected_before_next_model_call(fake_llm):
    fake = fake_llm([
        make_response(tool_calls=[make_tool_call("get_time")]),
        make_response(content="已完成"),
    ])
    inbox = SteeringInbox()
    seen: list[str] = []

    def on_tool(event: dict) -> None:
        if event["event"] == "tool_start":
            inbox.put("补充：回答里顺便告诉我日期")

    messages = _messages()
    result = run_agent(
        messages,
        steering_inbox=inbox,
        on_steer=seen.append,
        on_tool=on_tool,
    )

    assert result.reason == "final_answer"
    assert result.steered == 1
    assert seen == ["补充：回答里顺便告诉我日期"]
    assert inbox.pending == 0
    assert len(fake.calls) == 2
    injected = [
        m for m in fake.calls[1]["messages"]
        if m["role"] == "user" and "补充：回答里顺便告诉我日期" in m["content"]
    ]
    assert len(injected) == 1
    assert "不是新开一局" in injected[0]["content"]
    # 补充消息已进入原对话，后续持久化会一起保存
    assert any("补充：回答里顺便告诉我日期" in str(m.get("content")) for m in messages)


class _SteerOnceAfterFirstFinal:
    """第一次 drain 为空；第一次最终回答后返回一条补充。"""

    def __init__(self) -> None:
        self.calls = 0

    def drain(self) -> list[str]:
        self.calls += 1
        return ["再补充一个条件"] if self.calls == 2 else []


def test_steering_after_final_answer_continues_same_run(fake_llm):
    fake = fake_llm([
        make_response(content="第一版回答"),
        make_response(content="按补充条件修改后的回答"),
    ])
    inbox = _SteerOnceAfterFirstFinal()
    messages = _messages()

    result = run_agent(messages, steering_inbox=inbox)

    assert result.reason == "final_answer"
    assert result.steps == 2
    assert result.steered == 1
    assert result.reply == "按补充条件修改后的回答"
    assert len(fake.calls) == 2
    second_context = fake.calls[1]["messages"]
    assert any(m["role"] == "assistant" and m.get("content") == "第一版回答" for m in second_context)
    assert any(
        m["role"] == "user" and "再补充一个条件" in str(m.get("content"))
        for m in second_context
    )


def test_steering_blank_lines_are_ignored(fake_llm):
    inbox = SteeringInbox()
    inbox.put("")
    inbox.put("   \n")
    fake_llm([make_response(content="好的")])

    result = run_agent(_messages(), steering_inbox=inbox)

    assert result.steered == 0
    assert result.reason == "final_answer"


def test_cancel_before_model_call_preserves_queued_steering(fake_llm):
    """取消检查在 drain 之前：排队的补充不能从 inbox 消失。"""
    fake = fake_llm([make_response(content="不该被调用")])
    inbox = SteeringInbox()
    assert inbox.put("还没发出的补充")
    cancel = Event()
    cancel.set()
    messages = _messages()
    seen: list[str] = []

    result = run_agent(
        messages,
        steering_inbox=inbox,
        on_steer=seen.append,
        cancel_event=cancel,
    )

    assert result.reason == "cancelled"
    assert fake.calls == []
    assert inbox.pending == 1
    assert inbox.drain() == ["还没发出的补充"]
    assert seen == []
    assert not any("还没发出的补充" in str(m.get("content")) for m in messages)
    inbox.close()
