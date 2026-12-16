"""压缩模块：render 是纯函数，compress 只测"拿到/拿不到摘要"这一层"""

from conftest import FakeClient, make_response

from muse.core.compress import compress, render


def _history() -> list[dict]:
    return [
        {"role": "user", "content": "把 notes 下的 TODO 改成 DONE"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "ls", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "todo.md"},
        {"role": "assistant", "content": "我看看这个文件"},
    ]


def test_render_keeps_user_constraints_and_tool_names():
    """拍平之后，用户的约束、工具名、工具结果都要能认出来"""
    text = render(_history())

    assert "把 notes 下的 TODO 改成 DONE" in text
    assert "ls" in text
    assert "todo.md" in text
    assert "我看看这个文件" in text


def test_compress_returns_model_text(monkeypatch):
    monkeypatch.setattr(
        "muse.core.compress.client",
        FakeClient([make_response(content="  目标：改 TODO  ")]),
    )

    assert compress(_history()) == "目标：改 TODO"


def test_compress_returns_none_on_llm_error(monkeypatch):
    """压缩失败必须返回 None，让调用方降级，不能让任务挂掉"""
    monkeypatch.setattr("muse.core.compress.client", FakeClient([RuntimeError("boom")]))

    assert compress(_history()) is None


def test_compress_returns_none_on_empty_input():
    assert compress([]) is None