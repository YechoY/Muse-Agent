"""流式输出：chunk 拼装 + loop 里的回调与失败处理"""

from io import StringIO
from types import SimpleNamespace

from rich.console import Console

from conftest import make_response, make_tool_call

from muse.app.cli import ConsoleRenderer
from muse.core.loop import run_agent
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

    def __iter__(self):
        yield _chunk("半截")
        raise RuntimeError("connection reset")


def test_stream_error_after_token_not_retried(fake_llm):
    fake = fake_llm([_BrokenStream()])
    tokens: list[str] = []

    result = run_agent(_messages(), on_token=tokens.append)

    assert result.reason == "error"
    assert tokens == ["半截"]
    # 已经输出过 token，不能再重发请求
    assert len(fake.calls) == 1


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
    assert "Muse> 最终回答" in text
    assert "  ⏺  get_time  {}" in text
    assert "2026-12-15" in text
    assert "失败  参数错误" in text

    # 样式产生 ANSI 转义码，并且各类输出颜色不同：不是全白的一段落
    assert "\x1b[" in ansi
    # 思考是紫色（medium_purple1 → 256 色 141），不再和工具内容一样是浅灰
    assert "38;5;141m" in ansi
    assert "38;5;247m" not in ansi
    assert "36m" not in ansi
    # 回答前缀亮青、工具名亮黄、工具参数亮青、成功结果亮绿、失败信息红色
    assert "96m" in ansi
    assert "93m" in ansi
    assert "92m" in ansi
    assert "31m" in ansi


def test_renderer_hides_reasoning_when_disabled():
    renderer, console, buf = _capture_renderer(show_reasoning=False)
    renderer.reasoning("不应出现")
    renderer.token("回答")
    renderer.close()

    text = _strip_ansi(buf.getvalue())
    assert "不应出现" not in text
    assert "Muse> 回答" in text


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
