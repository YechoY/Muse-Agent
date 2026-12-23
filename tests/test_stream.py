"""流式输出：chunk 拼装 + loop 里的回调与失败处理"""

import threading
from io import StringIO
from types import SimpleNamespace

from rich.console import Console

from conftest import make_response, make_tool_call

from muse.app.cli import ConsoleRenderer
from muse.core.loop import run_agent
from muse.core.steering import SteeringInbox
from muse.core.stream import collect_stream


def _chunk(content=None, tool_calls=None, usage=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta)] if content is not None or tool_calls else [],
        usage=usage,
    )


def _tc(index, *, id=None, name=None, arguments=None):
    return SimpleNamespace(
        index=index,
        id=id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _messages():
    return [
        {"role": "system", "content": "测试用"},
        {"role": "user", "content": "你好"},
    ]


def test_collect_stream_text_and_callback():
    tokens: list[str] = []
    chunks = [
        _chunk("你"),
        _chunk("好"),
        _chunk("！"),
        _chunk(usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2)),
    ]

    message, usage = collect_stream(iter(chunks), tokens.append)

    assert message.content == "你好！"
    assert message.tool_calls is None
    assert tokens == ["你", "好", "！"]
    assert usage.prompt_tokens == 3
    assert usage.completion_tokens == 2


def test_collect_stream_merges_tool_call_fragments():
    tokens: list[str] = []
    chunks = [
        _chunk(tool_calls=[_tc(0, id="call_1", name="get_time", arguments="{")]),
        _chunk(tool_calls=[_tc(0, arguments='"tz": "UTC"')]),
        _chunk(tool_calls=[_tc(0, arguments="}")]),
    ]

    message, _ = collect_stream(iter(chunks), tokens.append)

    assert message.content is None
    assert tokens == []
    assert len(message.tool_calls) == 1
    tc = message.tool_calls[0]
    assert tc.id == "call_1"
    assert tc.function.name == "get_time"
    assert tc.function.arguments == '{"tz": "UTC"}'


def test_stream_in_loop_emits_tokens_and_returns_reply(fake_llm):
    tokens: list[str] = []
    fake = fake_llm([iter([_chunk("流式"), _chunk("回答")])])

    result = run_agent(_messages(), on_token=tokens.append)

    assert result.reply == "流式回答"
    assert tokens == ["流式", "回答"]
    assert fake.calls[0]["stream"] is True


def test_stream_tool_call_then_final_answer(fake_llm):
    tokens: list[str] = []
    tc = _tc(0, id="call_1", name="get_time", arguments="{}")
    fake = fake_llm([
        iter([_chunk("先查一下"), _chunk(tool_calls=[tc])]),
        iter([_chunk("好了")]),
    ])

    result = run_agent(_messages(), on_token=tokens.append)

    assert result.steps == 2
    assert tokens == ["先查一下", "好了"]
    assert fake.calls[0]["stream"] is True
    assert fake.calls[1]["stream"] is True


class _BrokenStream:
    """吐出一个 token 后断线"""

    def __init__(self):
        self.closed = False

    def __iter__(self):
        yield _chunk("半截")
        raise RuntimeError("connection reset")

    def close(self):
        self.closed = True


def test_stream_error_after_token_not_retried(fake_llm):
    stream = _BrokenStream()
    fake = fake_llm([stream])
    tokens: list[str] = []

    result = run_agent(_messages(), on_token=tokens.append)

    assert result.reason == "error"
    assert tokens == ["半截"]
    # 已经输出过 token，不能再重发请求
    assert len(fake.calls) == 1
    assert stream.closed


class _ClosableStream:
    """可观察 close 的流；可在读完时触发回调或抛错。"""

    def __init__(self, chunks, *, on_end=None, error=None):
        self._chunks = iter(chunks)
        self._on_end = on_end
        self._error = error
        self.closed = False

    def __iter__(self):
        for chunk in self._chunks:
            yield chunk
        if self._on_end is not None:
            self._on_end()
        if self._error is not None:
            raise self._error

    def close(self):
        self.closed = True


def test_stream_closed_when_cancelled_midway(fake_llm):
    stream = _ClosableStream([_chunk("已经显示"), _chunk("不该显示")])
    fake = fake_llm([stream])
    cancel = threading.Event()
    tokens: list[str] = []

    def on_token(text: str) -> None:
        tokens.append(text)
        cancel.set()

    result = run_agent(_messages(), on_token=on_token, cancel_event=cancel)

    assert result.reason == "cancelled"
    assert tokens == ["已经显示"]
    assert len(fake.calls) == 1
    assert stream.closed


def test_cancel_after_stream_finishes_keeps_complete_answer(fake_llm):
    """流已完整结束才被取消：回答仍要返回并写入 messages。"""
    cancel = threading.Event()
    stream = _ClosableStream(
        [
            _chunk("完整回答"),
            _chunk(usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2)),
        ],
        on_end=cancel.set,
    )
    fake = fake_llm([stream])
    tokens: list[str] = []
    messages = _messages()

    result = run_agent(messages, on_token=tokens.append, cancel_event=cancel)

    assert result.reason == "final_answer"
    assert result.reply == "完整回答"
    assert tokens == ["完整回答"]
    assert messages[-1] == {"role": "assistant", "content": "完整回答"}
    assert len(fake.calls) == 1
    assert stream.closed


def test_cancel_after_complete_answer_keeps_queued_steering(fake_llm):
    """回答完整结束后取消：不吞回答，也不提前取走排队补充。"""
    inbox = SteeringInbox()
    cancel = threading.Event()

    def on_token(text: str) -> None:
        inbox.put("下一条补充")
        cancel.set()

    fake = fake_llm([iter([_chunk("完整回答")])])
    messages = _messages()
    result = run_agent(
        messages,
        steering_inbox=inbox,
        on_token=on_token,
        cancel_event=cancel,
    )

    assert result.reason == "final_answer"
    assert messages[-1] == {"role": "assistant", "content": "完整回答"}
    assert inbox.pending == 1
    assert len(fake.calls) == 1
    assert cancel.is_set()
    inbox.close()


def _reasoning_chunk(text=None, content=None, reasoning_key="reasoning_content"):
    delta = SimpleNamespace(content=content, tool_calls=None)
    setattr(delta, reasoning_key, text)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)


def test_collect_stream_reasoning_callback_and_field():
    thoughts: list[str] = []
    tokens: list[str] = []
    chunks = [
        _reasoning_chunk("先想"),
        _reasoning_chunk("一下"),
        _reasoning_chunk(content="答案"),
    ]

    message, _ = collect_stream(iter(chunks), tokens.append, thoughts.append)

    assert thoughts == ["先想", "一下"]
    assert tokens == ["答案"]
    assert message.content == "答案"
    assert message.reasoning_content == "先想一下"


def test_collect_stream_accepts_reasoning_alias():
    thoughts: list[str] = []
    chunks = [_reasoning_chunk("别名", reasoning_key="reasoning")]
    message, _ = collect_stream(iter(chunks), None, thoughts.append)
    assert thoughts == ["别名"]
    assert message.reasoning_content == "别名"


def test_stream_in_loop_forwards_reasoning_to_callback(fake_llm):
    thoughts: list[str] = []
    tokens: list[str] = []
    fake = fake_llm([iter([
        _reasoning_chunk("思考中"),
        _reasoning_chunk(content="回答"),
    ])])

    result = run_agent(_messages(), on_token=tokens.append, on_reasoning=thoughts.append)

    assert thoughts == ["思考中"]
    assert tokens == ["回答"]
    assert result.reply == "回答"
    assert fake.calls[0]["stream"] is True


def test_on_reasoning_alone_uses_stream(fake_llm):
    """只传 on_reasoning 也应走流式，否则思考内容拿不到"""
    thoughts: list[str] = []
    fake = fake_llm([iter([_reasoning_chunk("想一想"), _reasoning_chunk(content="好")])])

    result = run_agent(_messages(), on_reasoning=thoughts.append)

    assert fake.calls[0]["stream"] is True
    assert thoughts == ["想一想"]
    assert result.reply == "好"


def test_reasoning_is_not_passed_back_to_model(fake_llm):
    """思考只用于展示，不进 messages、不回传模型"""
    tc = _tc(0, id="call_1", name="get_time", arguments="{}")
    fake = fake_llm([
        iter([_reasoning_chunk("先查时间"), _chunk(tool_calls=[tc])]),
        iter([_chunk("现在是中午")]),
    ])
    thoughts: list[str] = []

    messages = _messages()
    run_agent(messages, on_token=lambda _: None, on_reasoning=thoughts.append)

    assert thoughts == ["先查时间"]
    for m in messages:
        assert "reasoning_content" not in m
        assert m.get("content") is None or "先查时间" not in m.get("content", "")
    # 第二次请求的 messages 里也没有思考内容
    for m in fake.calls[1]["messages"]:
        assert "先查时间" not in (m.get("content") or "")
        assert "reasoning_content" not in m


def test_reasoning_emitted_prevents_retry(fake_llm):
    """已经开始展示思考后断线，也不能重发请求，否则用户看到重复思考"""
    class _BrokenAfterReasoning:
        def __iter__(self):
            yield _reasoning_chunk("想到一半")
            raise RuntimeError("connection reset")

    fake = fake_llm([_BrokenAfterReasoning()])
    thoughts: list[str] = []
    result = run_agent(_messages(), on_token=lambda _: None, on_reasoning=thoughts.append)

    assert result.reason == "error"
    assert thoughts == ["想到一半"]
    assert len(fake.calls) == 1


def test_tool_events_emitted_around_tool_execution(fake_llm):
    tc = _tc(0, id="call_1", name="get_time", arguments="{}")
    fake_llm([
        iter([_chunk(tool_calls=[tc])]),
        iter([_chunk("好了")]),
    ])
    events: list[dict] = []

    result = run_agent(_messages(), on_token=lambda _: None, on_tool=events.append)

    assert result.reason == "final_answer"
    starts = [e for e in events if e["event"] == "tool_start"]
    ends = [e for e in events if e["event"] == "tool_end"]
    assert len(starts) == 1 and starts[0]["name"] == "get_time"
    assert starts[0]["arguments"] == "{}"
    assert len(ends) == 1 and ends[0]["name"] == "get_time"
    assert ends[0]["ok"] is True
    assert ends[0]["error"] is None
    assert ends[0]["content"]
    assert events.index(starts[0]) < events.index(ends[0])


def test_tool_end_reports_failure(fake_llm):
    tc = _tc(0, id="call_1", name="read_file", arguments='{"path": "../outside.txt"}')
    fake_llm([
        iter([_chunk(tool_calls=[tc])]),
        iter([_chunk("读不到")]),
    ])
    events: list[dict] = []

    run_agent(_messages(), on_token=lambda _: None, on_tool=events.append)

    ends = [e for e in events if e["event"] == "tool_end"]
    assert ends and ends[0]["ok"] is False
    assert ends[0]["error"]
    assert "参数错误" in ends[0]["content"]


def test_tool_events_not_emitted_on_non_object_arguments(fake_llm):
    """arguments 不是 JSON 对象时同样要有 start/end 事件，方便界面展示失败"""
    tc = _tc(0, id="call_1", name="get_time", arguments="[1,2]")
    fake_llm([
        iter([_chunk(tool_calls=[tc])]),
        iter([_chunk("好")]),
    ])
    events: list[dict] = []

    run_agent(_messages(), on_token=lambda _: None, on_tool=events.append)

    starts = [e for e in events if e["event"] == "tool_start"]
    ends = [e for e in events if e["event"] == "tool_end"]
    assert len(starts) == 1 and len(ends) == 1
    assert ends[0]["ok"] is False and "参数错误" in ends[0]["content"]


def _capture_renderer(**kwargs):
    buf = StringIO()
    console = Console(file=buf, force_terminal=True, color_system="truecolor", width=120,
                      highlight=False, no_color=False)
    return ConsoleRenderer(console=console, **kwargs), console, buf


def test_renderer_prints_roles_with_colors():
    renderer, console, buf = _capture_renderer()

    renderer.reasoning("先想想")
    renderer.token("最终")
    renderer.token("回答")
    renderer.tool({"event": "tool_start", "name": "get_time", "arguments": "{}"})
    renderer.tool({"event": "tool_end", "name": "get_time", "ok": True,
                   "content": "2026-12-15", "error": None, "latency_ms": 1.2})
    renderer.tool({"event": "tool_start", "name": "read_file", "arguments": '{"path":"x"}'})
    renderer.tool({"event": "tool_end", "name": "read_file", "ok": False,
                   "content": "", "error": "参数错误", "latency_ms": 0.3})
    renderer.close()

    ansi = buf.getvalue()
    text = _strip_ansi(ansi)
    assert "✻ 思考  先想想" in text
    assert "● 最终回答" in text
    assert "Muse>" not in text
    # 空参数的工具（arguments == "{}"）不再显示一对空花括号。
    assert "  ⏺  get_time" in text and "  ⏺  get_time  {}" not in text
    assert "2026-12-15" in text
    assert "失败  参数错误" in text

    # 强调色与正文用固定的淡紫白调色板（truecolor），不写死 256 色或终端背景。
    assert "\x1b[" in ansi
    assert "38;5;" not in ansi
    assert "48;2;" not in ansi
    assert "48;5;" not in ansi
    assert "48;" not in ansi
    # 分层配色：思考是更淡的紫、回答是柔白淡紫正文 + 淡紫强调前缀；
    # 工具图标淡紫、名字加粗、参数灰紫、成功结果绿、失败红、用时弱化。
    assert "\x1b[38;2;182;163;218m✻ 思考  \x1b[0m" in ansi
    assert "\x1b[3;38;2;146;137;166m先想想\x1b[0m" in ansi
    assert "\x1b[1;38;2;201;165;255m● \x1b[0m" in ansi
    assert "\x1b[38;2;232;223;255m最终回答\x1b[0m" in ansi
    assert "  \x1b[38;2;201;165;255m⏺\x1b[0m  " in ansi
    assert "\x1b[1;38;2;242;234;255mget_time\x1b[0m" in ansi
    assert "\x1b[38;2;167;155;189m{\"path\":\"x\"}\x1b[0m" in ansi
    assert "\x1b[38;2;143;214;148m⎿\x1b[0m" in ansi
    assert "\x1b[32m2026-12-15\x1b[0m" not in ansi
    assert "\x1b[1;38;2;255;123;134m⎿  失败\x1b[0m" in ansi
    assert "\x1b[31m参数错误\x1b[0m" in ansi
    assert "\x1b[38;2;155;145;178m  (1.2 ms)\x1b[0m" in ansi
    assert "38;5;247m" not in ansi


def test_renderer_hides_reasoning_when_disabled():
    renderer, console, buf = _capture_renderer(show_reasoning=False)
    renderer.reasoning("不应出现")
    renderer.token("回答")
    renderer.close()

    text = _strip_ansi(buf.getvalue())
    assert "不应出现" not in text
    assert "● 回答" in text


def test_renderer_keeps_answer_body_on_soft_white_palette():
    """回答正文用柔白淡紫正文 + 淡紫强调前缀，而不是交给终端默认前景色。"""
    renderer, console, buf = _capture_renderer()
    renderer.token("普通正文")
    renderer.close()
    ansi = buf.getvalue()
    assert ansi.endswith(
        "\x1b[1;38;2;201;165;255m● \x1b[0m\x1b[38;2;232;223;255m普通正文\x1b[0m\n"
    )


def test_renderer_line_buffered_holds_partial_line_until_newline():
    """交互模式下没换行的半行只进 preview，整行结束才提交到 scrollback。"""
    renderer, console, buf = _capture_renderer(line_buffered=True, smooth=False)

    renderer.token("第一")
    assert buf.getvalue() == ""
    assert renderer.preview_state() == ("● 第一", "answer")

    renderer.token("行\n第二")
    assert _strip_ansi(buf.getvalue()) == "● 第一行\n"
    assert renderer.preview_state() == ("  第二", "answer")

    renderer.token("行\n")
    assert _strip_ansi(buf.getvalue()) == "● 第一行\n  第二行\n"
    assert renderer.preview_state() == ("", None)

    renderer.close()
    assert _strip_ansi(buf.getvalue()) == "● 第一行\n  第二行\n"


def test_renderer_line_buffered_previews_reasoning_and_commits_on_mode_switch():
    renderer, console, buf = _capture_renderer(line_buffered=True, smooth=False)
    renderer.reasoning("先想")
    assert renderer.preview_state() == ("✻ 思考  先想", "reasoning")
    assert buf.getvalue() == ""

    renderer.token("答案")
    # 从思考切到回答：半截思考先整行提交，再开始回答段落
    assert _strip_ansi(buf.getvalue()) == "✻ 思考  先想\n\n"
    assert renderer.preview_state() == ("● 答案", "answer")

    renderer.tool({"event": "tool_start", "name": "get_time", "arguments": "{}"})
    text = _strip_ansi(buf.getvalue())
    assert "● 答案\n" in text
    assert "  ⏺  get_time" in text and "get_time  {}" not in text
    assert renderer.preview_state() == ("", None)
    renderer.close()


def test_renderer_line_buffered_close_flushes_partial_line():
    renderer, console, buf = _capture_renderer(line_buffered=True, smooth=False)
    renderer.token("最后半行")
    assert buf.getvalue() == ""
    renderer.close()
    assert _strip_ansi(buf.getvalue()) == "● 最后半行\n"
    assert renderer.preview_state() == ("", None)


def test_renderer_escapes_markup_in_tool_output():
    """工具输出/模型文本里的方括号不能当 rich markup 解析"""
    renderer, console, buf = _capture_renderer()
    renderer.tool({"event": "tool_start", "name": "rag_search", "arguments": '{"q":"[片段1]"}'})
    renderer.tool({"event": "tool_end", "name": "rag_search", "ok": True,
                   "content": "见 [片段1] 与 [bold] 标签", "error": None, "latency_ms": 2})
    renderer.close()

    text = _strip_ansi(buf.getvalue())
    assert "[片段1]" in text
    assert "[bold]" in text


def _strip_ansi(text: str) -> str:
    import re
    return re.sub(r"\x1b\[[0-9;]*m", "", text)
