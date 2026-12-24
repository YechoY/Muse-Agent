"""循环行为约束：每一步模型说什么都由假模型固定"""

from types import SimpleNamespace
import time as real_time

from conftest import make_response, make_tool_call

from muse.config import MAX_STEPS
import muse.core.loop as loop_mod
from muse.core.loop import run_agent


def _messages() -> list[dict]:
    return [
        {"role": "system", "content": "测试用"},
        {"role": "user", "content": "现在几点"},
    ]


def test_final_answer_at_first_step(fake_llm):
    """模型直接给答案：1 步结束，不调工具"""
    fake_llm([make_response(content="现在是中午")])

    result = run_agent(_messages())

    assert result.steps == 1
    assert result.reason == "final_answer"
    assert "中午" in result.reply


def test_one_tool_call_then_answer(fake_llm):
    """模型先调工具、再给答案：2 步"""
    fake = fake_llm([
        make_response(tool_calls=[make_tool_call("get_time")]),
        make_response(content="报时完毕"),
    ])

    result = run_agent(_messages())

    assert result.steps == 2
    assert result.reason == "final_answer"
    assert len(fake.calls) == 2


def test_tool_error_is_fed_back_to_model(fake_llm):
    """工具报错不抛异常，而是变成一条 tool 消息喂回去"""
    fake = fake_llm([
        make_response(tool_calls=[make_tool_call("read_file", {"path": "nope.txt"})]),
        make_response(content="文件不存在"),
    ])

    run_agent(_messages())

    second_messages = fake.calls[1]["messages"]
    tool_msgs = [m for m in second_messages if m["role"] == "tool"]
    assert tool_msgs, "工具结果没有回灌给模型"
    assert "参数错误" in tool_msgs[0]["content"]


def test_stops_at_max_steps(fake_llm):
    """模型一直要求调工具：到步数上限必须停"""
    fake_llm([make_response(tool_calls=[make_tool_call("get_time")])])

    result = run_agent(_messages())

    assert result.reason == "max_steps"
    assert result.steps == MAX_STEPS


def test_llm_error_returns_result_instead_of_raising(fake_llm):
    """模型调用失败：返回结果对象，不能让异常穿透"""
    fake_llm([RuntimeError("network down")])

    result = run_agent(_messages())

    assert result.reason == "error"
    assert "失败" in result.reply


def _tool_msg_of_second_call(fake) -> str:
    """取第二次模型调用时收到的那条 tool 消息内容"""
    second_messages = fake.calls[1]["messages"]
    tool_msgs = [m for m in second_messages if m["role"] == "tool"]
    assert tool_msgs, "工具结果没有回灌给模型"
    return tool_msgs[0]["content"]


def test_bad_json_is_fed_back_as_json_error(fake_llm):
    """模型吐出坏 JSON：要告诉它是 JSON 错了，不能报成工具内部错误"""
    fake = fake_llm([
        make_response(tool_calls=[make_tool_call("read_file", raw_arguments="{path: nope.txt}")]),
        make_response(content="我重新写一次参数"),
    ])

    run_agent(_messages())

    content = _tool_msg_of_second_call(fake)
    assert "JSON" in content
    assert "工具内部错误" not in content


def test_empty_arguments_treated_as_no_params(fake_llm):
    """模型给空串参数：当成没参数处理，不能报错"""
    fake = fake_llm([
        make_response(tool_calls=[make_tool_call("get_time", raw_arguments="")]),
        make_response(content="报时完毕"),
    ])

    run_agent(_messages())

    content = _tool_msg_of_second_call(fake)
    assert "错误" not in content


def test_non_object_json_rejected(fake_llm):
    """合法 JSON 但不是对象：要当成参数错误拒掉，不能往下传"""
    fake = fake_llm([
        make_response(tool_calls=[make_tool_call("ls", raw_arguments="[1, 2]")]),
        make_response(content="好的"),
    ])

    run_agent(_messages())

    content = _tool_msg_of_second_call(fake)
    assert "参数错误" in content


def test_timeout_mid_batch_closes_every_tool_call(fake_llm, monkeypatch):
    """一批工具还没执行完就超时，也不能留下没有结果的 tool_calls。"""
    fake_llm([
        make_response(tool_calls=[
            make_tool_call("get_time", call_id="call_a"),
            make_tool_call("get_time", call_id="call_b"),
        ]),
    ])
    now = {"value": 0.0}

    def on_tool(event):
        if event["event"] == "tool_start":
            now["value"] = 2.0

    monkeypatch.setattr(loop_mod, "MAX_RUN_SECONDS", 1)
    monkeypatch.setattr(
        loop_mod,
        "time",
        SimpleNamespace(
            monotonic=lambda: now["value"],
            perf_counter=real_time.perf_counter,
        ),
    )
    messages = _messages()

    result = run_agent(messages, on_tool=on_tool)

    assert result.reason == "timeout"
    assistant = next(m for m in messages if m["role"] == "assistant")
    tool_messages = [m for m in messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call_a", "call_b"]
    assert [tc["id"] for tc in assistant["tool_calls"]] == ["call_a", "call_b"]
    assert "取消" in tool_messages[-1]["content"]
