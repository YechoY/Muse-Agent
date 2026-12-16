"""上下文裁剪逻辑：纯函数，最容易测、也最容易写错"""

from muse.core.context import MAX_TOOL_CHARS, MAX_TURNS, split_history, trim_messages


def _turn(i: int) -> list[dict]:
    return [
        {"role": "user", "content": f"问题{i}"},
        {"role": "assistant", "content": f"回答{i}"},
    ]


def test_keeps_system_and_last_n_turns():
    """超出轮数时，只保留 system + 最近 MAX_TURNS 轮，且从 user 开始切"""
    messages: list[dict] = [{"role": "system", "content": "sys"}]
    for i in range(MAX_TURNS + 2):
        messages += _turn(i)

    out = trim_messages(messages)

    assert out[0]["role"] == "system"
    users = [m for m in out if m["role"] == "user"]
    assert len(users) == MAX_TURNS
    assert "问题0" not in [m.get("content") for m in out]
    assert out[1]["role"] == "user"


def test_short_history_untouched():
    """没超轮数时原样返回（含 system）"""
    messages = [{"role": "system", "content": "sys"}] + _turn(0)

    out = trim_messages(messages)

    assert len(out) == 3


def test_long_tool_message_truncated():
    """单条工具结果超长要截断，否则一条就能吃掉整个窗口"""
    long_content = "x" * (MAX_TOOL_CHARS + 100)
    messages = [
        {"role": "user", "content": "读文件"},
        {"role": "tool", "tool_call_id": "c1", "content": long_content},
    ]

    out = trim_messages(messages)

    tool_msg = [m for m in out if m["role"] == "tool"][0]
    assert len(tool_msg["content"]) < len(long_content)
    assert "已截断" in tool_msg["content"]
    assert messages[1]["content"] == long_content, "不能改动原对象"


def test_long_user_and_assistant_messages_not_truncated():
    """用户输入和模型回复不能被当作工具结果砍掉"""
    long_user = "u" * (MAX_TOOL_CHARS + 500)
    long_reply = "a" * (MAX_TOOL_CHARS + 500)
    messages = [
        {"role": "user", "content": long_user},
        {"role": "assistant", "content": long_reply},
    ]

    out = trim_messages(messages)

    assert out[0]["content"] == long_user
    assert out[1]["content"] == long_reply


def test_split_returns_nothing_dropped_when_short():
    """没超轮数时，被裁区必须为空"""
    messages = [{"role": "system", "content": "sys"}] + _turn(0)

    kept, dropped = split_history(messages)

    assert dropped == []
    assert kept == trim_messages(messages)


def test_split_keeps_system_out_of_dropped():
    """system 永远在保留区，被裁区一条都不能有"""
    messages: list[dict] = [{"role": "system", "content": "sys"}]
    for i in range(MAX_TURNS + 3):
        messages += _turn(i)

    kept, dropped = split_history(messages)

    assert kept[0]["role"] == "system"
    assert all(m["role"] != "system" for m in dropped)
    assert len(dropped) == 6, "3 轮 × 2 条"


def test_split_boundary_starts_at_user():
    """被裁区和保留区的交界必须落在 user 上：保留区第一条是 user"""
    messages: list[dict] = [{"role": "system", "content": "sys"}]
    for i in range(MAX_TURNS + 2):
        messages += _turn(i)

    kept, dropped = split_history(messages)

    assert kept[1]["role"] == "user"
    assert dropped[-1]["role"] == "assistant"
    assert sorted(m["content"] for m in kept + dropped if m["role"] != "system") == sorted(
        m["content"] for m in messages if m["role"] != "system"
    ), "两段拼起来必须等于原来的全部对话，不能丢也不能重"