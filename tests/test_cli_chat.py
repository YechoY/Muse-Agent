"""原生终端对话界面的确定性测试：会话层、命令、取消、注入、输入与补全。

交互部分用 prompt_toolkit 的管道输入 + DummyOutput 驱动真实的 PromptSession，
不依赖真实终端窗口；输出控制器使用 StringIO Console。
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import threading
import uuid
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.cursor_shapes import CursorShape
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import to_formatted_text
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from conftest import make_response

import muse.app.chat as chat
import muse.core.session as session_mod
from muse.app.open_loop_runtime import OpenLoopRuntime, OpenLoopRuntimeResult
from muse.app.chat import MuseChat, SlashCompleter, _parse_command, _render_transcript
from muse.config import CONFIG
from muse.core.loop import RunResult, run_agent
from muse.core.session import (
    delete_session,
    list_sessions,
    load_session,
    new_session_id,
    normalize_session_id,
    rename_session,
    save_session,
    session_exists,
)
from muse.memory.ingest.episodes import EpisodeRecorder
from muse.memory.storage.store import SqliteMemoryStore


@pytest.fixture
def temp_dir():
    path = Path(__file__).resolve().parent / "_tmp" / f"chat-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class _FakeRecorder:
    """把 Episode 持久化隔离掉；这里只验证控制器生命周期会调用它。"""

    def __init__(self, *args, **kwargs) -> None:
        self.store = object()
        self.appended: list[tuple] = []
        self.recorded: list[tuple] = []
        self.sealed: list[str] = []

    def get_open_episode(self, session_id: str):
        return None

    def ensure_open_episode(self, session_id: str):
        return SimpleNamespace(id=f"ep-{session_id}")

    def append_message(self, *args, **kwargs) -> None:
        self.appended.append(args)

    def record_messages(self, episode_id: str, messages) -> int:
        self.recorded.append((episode_id, [dict(m) for m in messages]))
        return 0

    def seal_episode(self, episode_id: str) -> None:
        self.sealed.append(episode_id)


@pytest.fixture
def chat_env(temp_dir, monkeypatch):
    monkeypatch.setattr(session_mod, "SESSION_DIR", temp_dir / "sessions")
    monkeypatch.setattr(chat, "DATA_DIR", temp_dir)
    monkeypatch.setattr(chat, "EpisodeRecorder", _FakeRecorder)
    monkeypatch.setattr(chat, "build_system_prompt", lambda user="": "system")
    return temp_dir


def _app() -> MuseChat:
    args = SimpleNamespace(hide_thinking=True, no_memory_worker=True, no_smooth=True)
    return MuseChat(args, "default")


def _make_chat() -> tuple[MuseChat, StringIO]:
    """带捕获 Console 的控制器：输出是纯文本，便于断言。"""
    buf = StringIO()
    console = Console(
        file=buf,
        width=120,
        highlight=False,
        markup=False,
        no_color=True,
        force_terminal=False,
        color_system=None,
    )
    args = SimpleNamespace(hide_thinking=True, no_memory_worker=True, no_smooth=True)
    return MuseChat(args, "default", console=console), buf


def _strip_ansi(text: str) -> str:
    import re

    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _plain(formatted) -> str:
    return "".join(fragment[1] for fragment in to_formatted_text(formatted))


def _chunk(content: str | None = None):
    delta = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)


def _messages() -> list[dict]:
    return [
        {"role": "system", "content": "测试用"},
        {"role": "user", "content": "你好"},
    ]


async def _wait_until(predicate, timeout: float = 4.0, what: str = "条件") -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError(f"等待超时：{what}")
        await asyncio.sleep(0.01)


# ---------------------------------------------------------------------------
# 会话层 / 纯函数
# ---------------------------------------------------------------------------


def test_session_id_validation_and_lifecycle(chat_env):
    for bad in ("", " ", "..", ".hidden", "a/b", "x" * 65):
        with pytest.raises(ValueError):
            normalize_session_id(bad)
    assert normalize_session_id(" chat-1.json ") == "chat-1"

    assert not session_exists("default")
    messages = [{"role": "user", "content": "第一句"}]
    save_session(messages, "摘要", session_id="default")
    assert session_exists("default")
    assert load_session("default") == {"messages": messages, "summary": "摘要"}
    assert not list((chat_env / "sessions").glob("*.tmp"))

    generated = new_session_id("my-chat")
    assert generated.startswith("my-chat-")
    assert normalize_session_id(generated) == generated

    save_session([], session_id="other")
    entries = list_sessions()
    assert {entry["id"] for entry in entries} == {"default", "other"}
    assert next(e for e in entries if e["id"] == "default")["messages"] == 1

    rename_session("other", "renamed")
    assert session_exists("renamed") and not session_exists("other")
    with pytest.raises(FileExistsError):
        rename_session("default", "renamed")


def test_list_sessions_skips_malformed_schema_and_keeps_good_sessions(chat_env):
    save_session([{"role": "user", "content": "好会话"}], "摘要", session_id="good")
    folder = chat_env / "sessions"
    bad_files = {
        "root-not-object.json": json.dumps("just a string"),
        "messages-not-list.json": json.dumps({"messages": "oops", "summary": ""}),
        "message-not-object.json": json.dumps({"messages": ["oops"], "summary": ""}),
        "summary-not-string.json": json.dumps({"messages": [], "summary": 3}),
        "not-json.json": "{",
    }
    for name, payload in bad_files.items():
        (folder / name).write_text(payload, encoding="utf-8")

    entries = list_sessions()
    assert [entry["id"] for entry in entries] == ["good"]
    assert entries[0]["preview"] == "好会话"
    for session_id in ("root-not-object", "messages-not-list", "message-not-object", "summary-not-string"):
        with pytest.raises(ValueError):
            load_session(session_id)


def test_delete_session_removes_saved_file(chat_env):
    save_session([{"role": "user", "content": "临时会话"}], session_id="to-delete")
    assert session_exists("to-delete")
    delete_session("to-delete")
    assert not session_exists("to-delete")
    with pytest.raises(FileNotFoundError):
        delete_session("to-delete")
    with pytest.raises(ValueError):
        delete_session("../bad")


def test_parse_command_and_transcript_renderer():
    assert _parse_command(" /NEW  work-chat ") == ("/new", "work-chat")
    assert _parse_command("/help") == ("/help", "")
    assert _parse_command("今天怎么样") == ("", "今天怎么样")

    messages = [
        {"role": "system", "content": "不能导出的系统提示词"},
        {"role": "user", "content": "昨天那件事"},
        {"role": "assistant", "content": "我记得"},
        {"role": "tool", "content": "工具输出"},
    ]
    text = _render_transcript("chat-1", messages, "这是摘要")
    assert "不能导出的系统提示词" not in text
    assert "## 你" in text and "## Muse" in text and "## 工具" in text
    assert "昨天那件事" in text and "这是摘要" in text


def test_slash_completer_lists_commands_with_descriptions():
    completer = SlashCompleter()

    def completions(text: str):
        return list(
            completer.get_completions(Document(text, len(text)), CompleteEvent())
        )

    everything = completions("/")
    assert [c.text for c in everything] == [cmd + " " for cmd, _ in chat.COMMANDS]
    assert [_plain(c.display) for c in everything] == [cmd for cmd, _ in chat.COMMANDS]
    assert [_plain(c.display_meta) for c in everything] == [
        desc for _, desc in chat.COMMANDS
    ]
    assert all(c.start_position == -1 for c in everything)
    assert "/loops" in [cmd for cmd, _ in chat.COMMANDS]
    assert "/loops" in chat.PARAMETERIZED_COMMANDS
    assert [c.text for c in completions("/lo")] == ["/loops "]

    only_re = completions("/re")
    assert {c.text for c in only_re} == {"/rename ", "/resume ", "/retry "}
    assert all(c.start_position == -3 for c in only_re)

    only_h = completions("/h")
    assert [c.text for c in only_h] == ["/help "]
    assert _plain(only_h[0].display_meta) == "显示命令帮助"

    # 精确命令不弹菜单（Enter 可以直接执行）；带参数/空白或不是开头也不弹。
    assert completions("/help") == []
    assert completions("/help ") == []
    assert completions("/help extra") == []
    assert completions("abc /h") == []
    assert completions("hello") == []
    assert completions("/unknown") == []


def test_prompt_style_uses_purple_palette_and_terminal_default_background():
    style = chat.build_prompt_style(no_color=False)
    accent = chat.ACCENT_STYLE.lstrip("#")
    muted = chat.MUTED_STYLE.lstrip("#")
    # prompt 类保持中性；真正带样式的片段都用子类：焦点用淡紫，正文用柔白淡紫。
    assert style.get_attrs_for_style_str("class:prompt").color == ""
    prompt = style.get_attrs_for_style_str("class:prompt.chevron")
    assert prompt.color == accent and prompt.bold is True
    accent_classes = (
        "prompt.continuation",
        "rule",
        "hud.rule",
        "hud.model",
        "hud.session",
        "hud.tokens",
        "hud.info",
    )
    for name in accent_classes:
        attrs = style.get_attrs_for_style_str(f"class:{name}")
        assert attrs.color == accent, name

    for name in ("hud.muted", "auto-suggestion"):
        assert style.get_attrs_for_style_str(f"class:{name}").color == "ansibrightblack"
    assert style.get_attrs_for_style_str("class:hud.hint").color == ""
    for name in (
        "toolbar.sep",
        "slash.desc",
        "slash.hint",
    ):
        attrs = style.get_attrs_for_style_str(f"class:{name}")
        assert attrs.color == muted, name
    reasoning_class = style.get_attrs_for_style_str("class:toolbar.reasoning")
    assert reasoning_class.color == muted and reasoning_class.italic is True
    preview = style.get_attrs_for_style_str("class:toolbar.preview")
    assert preview.color == "" and preview.bgcolor == ""

    menu = style.get_attrs_for_style_str("class:completion-menu")
    assert menu.bgcolor == "ansidefault"
    marker = style.get_attrs_for_style_str("class:slash.marker")
    assert marker.color == accent and marker.bold is False
    command = style.get_attrs_for_style_str("class:slash.command")
    assert command.color == "" and command.bgcolor == ""
    current = style.get_attrs_for_style_str("class:slash.command.current")
    assert current.color == accent and current.bgcolor == "" and current.bold is False
    desc_current = style.get_attrs_for_style_str("class:slash.desc.current")
    assert desc_current.color == "b7a7d6"
    toolbar = style.get_attrs_for_style_str("class:bottom-toolbar")
    assert toolbar.bgcolor == "ansidefault" and toolbar.reverse is False
    status = style.get_attrs_for_style_str("class:toolbar.status")
    assert status.color == "" and status.bold is True
    spinner = style.get_attrs_for_style_str("class:toolbar.spinner")
    assert spinner.color == accent and spinner.bold is True

    # 旧默认高亮（蓝底白字 / 反色块）不能再回来。
    for _, rule in style.style_rules:
        assert "ansiblue" not in rule and "ansiwhite" not in rule

    plain = chat.build_prompt_style(no_color=True)
    no_color_prompt = plain.get_attrs_for_style_str("class:prompt.chevron")
    assert no_color_prompt.color == "" and no_color_prompt.bold is False
    assert plain.get_attrs_for_style_str("class:rule").color == ""
    assert plain.get_attrs_for_style_str("class:slash.command.current").color == ""
    assert plain.get_attrs_for_style_str("class:slash.desc.current").color == ""
    assert plain.get_attrs_for_style_str("class:toolbar.reasoning").italic is False
    assert plain.get_attrs_for_style_str("class:toolbar.spinner").color == ""
    assert plain.get_attrs_for_style_str("class:hud.model").color == ""
    assert (
        plain.get_attrs_for_style_str("class:completion-menu.completion.current").reverse
        is True
    )


def test_prompt_style_respects_no_color_env(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    assert chat.build_prompt_style().get_attrs_for_style_str("class:prompt.chevron").color == ""
    monkeypatch.delenv("NO_COLOR")
    assert (
        chat.build_prompt_style().get_attrs_for_style_str("class:prompt.chevron").color
        == chat.ACCENT_STYLE.lstrip("#")
    )


def test_cli_history_jsonl_dedupes_and_trims(chat_env, monkeypatch):
    chat._remember_history("第一条")
    chat._remember_history("第一条")
    chat._remember_history("第二条\n带换行")
    assert chat._load_history_entries() == ["第一条", "第二条\n带换行"]

    monkeypatch.setattr(chat, "HISTORY_LIMIT", 3)
    chat._remember_history("第三条")
    chat._remember_history("第四条")
    assert chat._load_history_entries() == ["第二条\n带换行", "第三条", "第四条"]

    app = _app()
    assert app._history.get_strings() == ["第二条\n带换行", "第三条", "第四条"]


def test_cancel_before_model_call(fake_llm):
    fake = fake_llm([make_response(content="不该被调用")])
    cancel = threading.Event()
    cancel.set()

    result = run_agent(_messages(), cancel_event=cancel)

    assert result.reason == "cancelled"
    assert result.reply == ""
    assert fake.calls == []


def test_cancel_during_stream_keeps_partial_text(fake_llm):
    fake = fake_llm([iter([_chunk("已经显示的"), _chunk("不该显示")])])
    cancel = threading.Event()
    tokens: list[str] = []

    def on_token(text: str) -> None:
        tokens.append(text)
        cancel.set()

    result = run_agent(_messages(), on_token=on_token, cancel_event=cancel)

    assert result.reason == "cancelled"
    assert tokens == ["已经显示的"]
    assert len(fake.calls) == 1


# ---------------------------------------------------------------------------
# 控制器：一轮对话 / 排队补充 / 命令
# ---------------------------------------------------------------------------


def test_chat_turn_streams_final_answer_and_persists(chat_env, monkeypatch):
    def fake_agent(messages, summary="", **kwargs):
        on_token = kwargs.get("on_token")
        if on_token:
            on_token("你好")
            on_token("，我是 Muse")
        messages.append({"role": "assistant", "content": "你好，我是 Muse"})
        return RunResult(
            reply="你好，我是 Muse",
            steps=1,
            reason="final_answer",
            prompt_tokens=10,
            completion_tokens=2,
            summary="更新摘要",
        )

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, buf = _make_chat()
        await app._handle_line("嗨")
        task = app._turn_task
        assert task is not None
        await task
        await asyncio.sleep(0)

        assert app.busy is False
        assert app.tokens == 12
        assert app.summary == "更新摘要"
        assert app.last_reason == "final_answer"
        assert app.messages[-1] == {"role": "assistant", "content": "你好，我是 Muse"}
        assert session_exists("default")
        state = load_session("default")
        assert state["summary"] == "更新摘要"
        assert state["messages"][-1]["role"] == "assistant"
        text = _strip_ansi(buf.getvalue())
        assert "● 你好，我是 Muse" in text
        assert "✻ 用时" in text and "完成" in text
        # 流式回答只出现一次正文，不会在 _run_turn 末尾再补一遍。
        assert text.count("你好，我是 Muse") == 1
        # 这一轮的用户消息和 assistant 回复都记录进 episode；用户消息先于回复。
        assert app.recorder.appended == [("ep-default", "user", "嗨")]
        assert app.recorder.recorded == [
            ("ep-default", [{"role": "assistant", "content": "你好，我是 Muse"}])
        ]

    asyncio.run(scenario())


def test_chat_turn_falls_back_to_say_when_reply_was_not_streamed(chat_env, monkeypatch):
    def fake_agent(messages, summary="", **kwargs):
        messages.append({"role": "assistant", "content": "只返回文本"})
        return RunResult(
            reply="只返回文本",
            steps=1,
            reason="final_answer",
            prompt_tokens=1,
            completion_tokens=1,
            summary="",
        )

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, buf = _make_chat()
        await app._handle_line("嗨")
        assert app._turn_task is not None
        await app._turn_task
        text = _strip_ansi(buf.getvalue())
        assert "● 只返回文本" in text
        assert text.count("只返回文本") == 1

    asyncio.run(scenario())


def test_chat_turn_shows_thinking_and_tool_events_unless_hidden(chat_env, monkeypatch):
    """真实控制器必须把 on_reasoning / on_tool 回调接到终端，而不是只流最终回复。"""

    def fake_agent(messages, summary="", **kwargs):
        kwargs["on_reasoning"]("先查一下现在几点")
        kwargs["on_tool"](
            {"event": "tool_start", "name": "get_time", "arguments": "{}"}
        )
        kwargs["on_tool"](
            {
                "event": "tool_end",
                "name": "get_time",
                "ok": True,
                "content": "2026-12-23 19:05",
                "latency_ms": 3,
            }
        )
        kwargs["on_reasoning"]("把时间整理成一句话")
        kwargs["on_token"]("现在是 19:05\n")
        messages.append({"role": "assistant", "content": "现在是 19:05"})
        return RunResult(
            reply="现在是 19:05",
            steps=2,
            reason="final_answer",
            prompt_tokens=20,
            completion_tokens=4,
            summary="",
        )

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, buf = _make_chat()
        # 运行中可以通过 /thinking 切换；这里直接打开这个开关。
        app.show_thinking = True
        await app._handle_line("几点了")
        assert app._turn_task is not None
        await app._turn_task
        text = _strip_ansi(buf.getvalue())
        assert "✻ 思考" in text and "先查一下现在几点" in text
        assert "把时间整理成一句话" in text
        assert "⏺" in text and "get_time" in text
        assert "⎿" in text and "2026-12-23 19:05" in text and "(3 ms)" in text
        assert "● 现在是 19:05" in text

        hidden_app, hidden_buf = _make_chat()
        assert hidden_app.args.hide_thinking is True
        assert hidden_app.show_thinking is False
        await hidden_app._handle_line("几点了")
        assert hidden_app._turn_task is not None
        await hidden_app._turn_task
        hidden_text = _strip_ansi(hidden_buf.getvalue())
        assert "✻ 思考" not in hidden_text
        # --hide-thinking 只隐藏思考，工具调用和最终回答照常显示。
        assert "⏺" in hidden_text and "get_time" in hidden_text
        assert "● 现在是 19:05" in hidden_text

    asyncio.run(scenario())


def test_chat_turn_error_is_contained_by_controller(chat_env, monkeypatch):
    def fake_agent(messages, summary="", **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, buf = _make_chat()
        await app._handle_line("嗨")
        assert app._turn_task is not None
        await app._turn_task
        text = _strip_ansi(buf.getvalue())
        assert "✗ 失败" in text
        assert "RuntimeError: boom" in text
        assert app.busy is False
        assert app.last_reason == "error"
        assert app._renderer is None
        assert app._cancel_event is None

    asyncio.run(scenario())


def test_live_preview_is_shown_in_toolbar_then_committed_on_newline(chat_env, monkeypatch):
    """半行只在 toolbar 预览；换行后整行提交，用户输入补排进 inbox 在结束后续跑。"""
    started = threading.Event()
    release = threading.Event()

    def fake_agent(messages, summary="", **kwargs):
        on_token = kwargs.get("on_token")
        on_token("半")
        started.set()
        assert release.wait(3.0)
        on_token("行\n")
        messages.append({"role": "assistant", "content": "半行"})
        return RunResult(
            reply="半行",
            steps=1,
            reason="final_answer",
            prompt_tokens=3,
            completion_tokens=2,
            summary="",
        )

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, buf = _make_chat()
        # 关掉 ticker 的平滑延迟，让 preview 立即出现（smooth 由 args.no_smooth=True 关闭）。
        await app._handle_line("开始")
        task = app._turn_task
        assert task is not None
        await _wait_until(started.is_set, what="fake_agent 开始")
        await _wait_until(lambda: app._renderer is not None and app._renderer.preview_state()[0] == "● 半", what="preview 更新")

        before = _strip_ansi(buf.getvalue())
        assert "❯ 开始" in before  # 用户消息块已经先留在 scrollback
        assert "● 半" not in before  # 半行还没提交到 scrollback
        assert app.busy is True
        toolbar = _plain(app._toolbar())
        assert "回复中…" in toolbar and "Esc 中断" in toolbar and "● 半" in toolbar

        # 运行中输入普通文字：进 SteeringInbox，不重启任务，且提示写到 scrollback。
        await app._handle_line("补充一条信息")
        assert app.inbox.drain() == ["补充一条信息"]
        assert "补充已排队" in _strip_ansi(buf.getvalue())

        release.set()
        await task
        text = _strip_ansi(buf.getvalue())
        assert "● 半行" in text
        assert "✻ 用时" in text
        assert app.busy is False
        assert app._renderer is None

    asyncio.run(scenario())


def test_inbox_messages_arriving_at_turn_end_auto_start_next_turn(chat_env, monkeypatch):
    received: list[str] = []

    def fake_agent(messages, summary="", **kwargs):
        received.append(messages[-1]["content"])
        on_token = kwargs.get("on_token")
        if on_token:
            on_token(f"回答{len(received)}")
        messages.append({"role": "assistant", "content": f"回答{len(received)}"})
        if len(received) == 1:
            app.inbox.put("补充一问")
        return RunResult(
            reply=f"回答{len(received)}",
            steps=1,
            reason="final_answer",
            prompt_tokens=1,
            completion_tokens=1,
            summary="",
        )

    app = _app()
    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        await app._handle_line("第一问")
        while app.busy or app._turn_task is not None:
            task = app._turn_task
            if task is None:
                break
            await task
            await asyncio.sleep(0)
        assert received == ["第一问", "补充一问"]
        assert [m["content"] for m in app.messages if m["role"] == "user"] == ["第一问", "补充一问"]
        assert [m["content"] for m in app.messages if m["role"] == "assistant"] == ["回答1", "回答2"]

    asyncio.run(scenario())


def test_chat_busy_input_queues_and_stop_cancels(chat_env):
    async def scenario() -> None:
        app, buf = _make_chat()
        app.busy = True
        app._cancel_event = threading.Event()
        app._started_at = 0.0

        await app._handle_line("补充一条信息")
        assert app.inbox.drain() == ["补充一条信息"]
        text = _strip_ansi(buf.getvalue())
        assert "补充已排队" in text

        await app._handle_line("/stop")
        assert app._cancel_event.is_set()
        assert app.inbox.drain() == []
        assert "正在停止当前任务…（/stop）" in _strip_ansi(buf.getvalue())

        app.inbox.close()
        await app._handle_line("收尾时又发一条")
        assert "补充没有排上" in _strip_ansi(buf.getvalue())

    asyncio.run(scenario())


def test_chat_busy_rejects_session_commands_and_quit_stops_then_exits(chat_env):
    async def scenario() -> None:
        app, buf = _make_chat()
        app.busy = True
        app._cancel_event = threading.Event()
        app._started_at = 0.0

        await app._handle_line("/new other")
        assert app.session_id == "default"
        assert "先 /stop 再执行 /new" in _strip_ansi(buf.getvalue())

        await app._handle_line("/help")
        assert "Muse 命令" in _strip_ansi(buf.getvalue())

        await app._handle_line("/status")
        assert "正在回复" in _strip_ansi(buf.getvalue())

        await app._handle_line("/exit")
        assert app._quit_after_turn is True
        assert app._cancel_event.is_set()
        assert "正在停止当前任务，随后退出" in _strip_ansi(buf.getvalue())

    asyncio.run(scenario())


def test_chat_quit_while_busy_exits_after_turn_finishes(chat_env, monkeypatch):
    started = threading.Event()

    def fake_agent(messages, summary="", **kwargs):
        started.set()
        cancel = kwargs["cancel_event"]
        cancel.wait(3.0)
        assert cancel.is_set()
        return RunResult(
            reply="",
            steps=1,
            reason="cancelled",
            prompt_tokens=0,
            completion_tokens=0,
            summary="",
        )

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, buf = _make_chat()
        await app._handle_line("长任务")
        assert app._turn_task is not None
        await _wait_until(started.is_set, what="fake_agent 开始")
        await app._handle_line("/exit")
        assert app._quit_after_turn is True
        await app._turn_task
        assert app._exiting is True
        assert app.busy is False
        text = _strip_ansi(buf.getvalue())
        assert "正在停止当前任务…（/exit）" in text
        assert "已停止当前任务。" in text
        assert "✻ 已停止" in text

    asyncio.run(scenario())


def test_chat_session_commands(chat_env):
    async def scenario() -> None:
        app, buf = _make_chat()
        # 让 default 会话落盘，后面 /resume 才有东西可恢复。
        app.messages.append({"role": "user", "content": "导出这一句"})
        app._save_current_session()

        await app._handle_line("/new work")
        assert app.session_id == "work"
        assert session_exists("work")
        assert "已新建会话 work" in _strip_ansi(buf.getvalue())

        await app._handle_line("/new work")
        assert app.session_id == "work"
        assert "会话已存在：work" in _strip_ansi(buf.getvalue())

        await app._handle_line("/rename renamed")
        assert app.session_id == "renamed"
        assert session_exists("renamed") and not session_exists("work")
        assert "已重命名为 renamed" in _strip_ansi(buf.getvalue())

        await app._handle_line("/rename default")
        assert app.session_id == "renamed"
        assert "会话已存在：default" in _strip_ansi(buf.getvalue())

        await app._handle_line("/resume default")
        assert app.session_id == "default"
        assert "已切换到会话 default" in _strip_ansi(buf.getvalue())
        assert any(m.get("content") == "导出这一句" for m in app.messages)

        out_dir = chat_env / "out"
        out_dir.mkdir()
        await app._handle_line(f"/export {out_dir}")
        exported = next(out_dir.glob("muse-default-*.md"))
        assert exported.exists()
        exported_text = exported.read_text(encoding="utf-8")
        assert "导出这一句" in exported_text
        assert "## 你" in exported_text

        await app._handle_line("/sessions")
        sessions_text = _strip_ansi(buf.getvalue())
        assert "default" in sessions_text and "renamed" in sessions_text
        assert "● default" in sessions_text

        await app._handle_line("/exit")
        assert app._exiting is True

    asyncio.run(scenario())


def test_chat_command_errors_and_empty_states(chat_env):
    async def scenario() -> None:
        app, buf = _make_chat()
        await app._handle_line("/unknown")
        assert "未知命令 /unknown" in _strip_ansi(buf.getvalue())

        await app._handle_line("/stop")
        assert "当前没有运行中的任务。" in _strip_ansi(buf.getvalue())

        await app._handle_line("/sessions")
        assert "还没有保存过会话。" in _strip_ansi(buf.getvalue())

        await app._handle_line("/resume")
        assert "用法：/resume" in _strip_ansi(buf.getvalue())

        await app._handle_line("/resume nope")
        assert "会话不存在：nope" in _strip_ansi(buf.getvalue())

        await app._handle_line("/rename")
        assert "用法：/rename" in _strip_ansi(buf.getvalue())

        await app._handle_line("/rename ../bad")
        assert "会话 id" in _strip_ansi(buf.getvalue()) or "非法" in _strip_ansi(buf.getvalue())

        await app._handle_line("/new ../bad")
        assert app.session_id == "default"

        await app._handle_line("/status")
        status = _strip_ansi(buf.getvalue())
        assert "Muse 状态" in status and "思考过程：隐藏" in status
        assert "会话：default" in status and "状态：空闲" in status
        assert "模型：" in status and "记忆 worker：关闭" in status

        await app._handle_line("/help")
        help_text = _strip_ansi(buf.getvalue())
        assert "Muse 命令" in help_text and "快捷键" not in help_text
        assert "/export [路径]" in help_text
        assert "/thinking [on|off]" in help_text
        assert "/loops [子命令]" in help_text
        assert "/retry" in help_text and "/delete <会话id>" in help_text
        assert "/exit" in help_text and "/quit" not in help_text
        assert "Shift+Enter" not in help_text and "Ctrl+J" not in help_text

        # 空行、空白不产生任何输出。
        before = buf.getvalue()
        await app._handle_line("   ")
        assert buf.getvalue() == before

    asyncio.run(scenario())


def test_chat_thinking_toggles_when_idle_and_during_a_turn(chat_env, monkeypatch):
    async def scenario() -> None:
        app, buf = _make_chat()
        assert app.show_thinking is False

        app.args.hide_thinking = True
        app.show_thinking = True
        live_renderer = SimpleNamespace(show_reasoning=False)
        app._renderer = live_renderer
        app.busy = True
        app._cancel_event = threading.Event()
        app._started_at = 0.0
        await app._handle_line("/thinking on")
        assert app.show_thinking is True and live_renderer.show_reasoning is True
        assert "思考过程：已开启。" in _strip_ansi(buf.getvalue())

        app.busy = False
        app._renderer = None
        await app._handle_line("/thinking off")
        assert app.show_thinking is False
        assert "思考过程：已隐藏。" in _strip_ansi(buf.getvalue())

        app.show_thinking = False
        await app._handle_line("/thinking maybe")
        assert app.show_thinking is False
        assert "用法：/thinking [on|off]" in _strip_ansi(buf.getvalue())

        await app._handle_line("/thinking")
        assert app.show_thinking is True
        await app._handle_line("/status")
        assert "思考过程：显示" in _strip_ansi(buf.getvalue())

    asyncio.run(scenario())


def test_chat_retry_rewinds_to_before_last_user_message(chat_env, monkeypatch):
    calls: list[list[dict]] = []

    def fake_agent(messages, summary="", **kwargs):
        calls.append([dict(message) for message in messages])
        reply = f"回答{len(calls)}"
        on_token = kwargs.get("on_token")
        if on_token:
            on_token(reply)
        messages.append({"role": "assistant", "content": reply})
        return RunResult(
            reply=reply,
            steps=1,
            reason="final_answer",
            prompt_tokens=5 * len(calls),
            completion_tokens=2,
            summary=f"摘要{len(calls)}",
        )

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, buf = _make_chat()
        await app._handle_line("/retry")
        assert "还没有可以重试的消息。" in _strip_ansi(buf.getvalue())
        assert not calls

        await app._handle_line("第一问")
        assert app._turn_task is not None
        await app._turn_task
        await asyncio.sleep(0)
        assert len(calls) == 1
        assert [message["content"] for message in calls[0]] == ["system", "第一问"]
        assert app.summary == "摘要1" and app.tokens == 7

        app.summary = "临时摘要"
        app.tokens = 999
        app.last_reason = "error"
        await app._handle_line("/retry")
        # /retry 只把上一轮用户消息填回输入框，不直接发给模型。
        assert app._turn_task is None
        assert len(calls) == 1
        assert app._prefill == "第一问"
        assert app._retry_pending is not None
        assert [m["content"] for m in app.messages] == ["system", "第一问", "回答1"]
        assert "编辑后按 Enter 重新发送" in _strip_ansi(buf.getvalue())
        assert [m["content"] for m in calls[0]] == ["system", "第一问"]

        # 用户编辑后提交：先回退到这条消息发送前，再用新文本开始这一轮。
        await app._handle_line("第一问（改）")
        assert app._turn_task is not None
        await app._turn_task
        await asyncio.sleep(0)

        assert len(calls) == 2
        assert [m["content"] for m in calls[1]] == ["system", "第一问（改）"]
        assert [m["content"] for m in app.messages] == ["system", "第一问（改）", "回答2"]
        assert app.summary == "摘要2"
        assert app.tokens == 12
        assert app.last_reason == "final_answer"

    asyncio.run(scenario())


def test_chat_retry_without_snapshot_uses_last_plain_user_message(chat_env, monkeypatch):
    received: list[list[str]] = []

    def fake_agent(messages, summary="", **kwargs):
        received.append([str(message.get("content") or "") for message in messages])
        messages.append({"role": "assistant", "content": "重答"})
        return RunResult(
            reply="重答",
            steps=1,
            reason="final_answer",
            prompt_tokens=1,
            completion_tokens=1,
            summary="",
        )

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, _ = _make_chat()
        app.messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "旧问题"},
            {"role": "assistant", "content": "旧回答"},
            {"role": "user", "content": "新问题"},
            {"role": "assistant", "content": "新回答"},
            {"role": "user", "content": "（用户在你执行任务途中补充的新消息；补充）"},
            {"role": "user", "content": "（系统提示）注入"},
        ]
        app._last_turn = None
        assert app._last_user_message_index() == 3

        await app._handle_line("/retry")
        assert app._turn_task is None
        assert not received
        assert app._retry_pending is not None
        assert app._prefill == "新问题"
        # 还没提交时历史保持原样，取消不会丢上一轮。
        assert len(app.messages) == 7

        await app._handle_line("新问题（改）")
        assert app._turn_task is not None
        await app._turn_task
        await asyncio.sleep(0)

        assert received == [["system", "旧问题", "旧回答", "新问题（改）"]]
        assert [m["content"] for m in app.messages] == [
            "system",
            "旧问题",
            "旧回答",
            "新问题（改）",
            "重答",
        ]

    asyncio.run(scenario())


def test_prompt_retry_prefills_last_message_for_editing_and_ctrl_c_cancels(chat_env, monkeypatch):
    received: list[str] = []

    def fake_agent(messages, summary="", **kwargs):
        received.append(messages[-1]["content"])
        reply = f"回答{len(received)}"
        on_token = kwargs.get("on_token")
        if on_token:
            on_token(reply)
        messages.append({"role": "assistant", "content": reply})
        return RunResult(
            reply=reply,
            steps=1,
            reason="final_answer",
            prompt_tokens=1,
            completion_tokens=1,
            summary="",
        )

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, buf = _make_chat()
        run_task, context, pipe, session = await _start_prompt(app)
        try:
            pipe.send_text("第一问\r")
            await _wait_until(
                lambda: received == ["第一问"] and not app.busy,
                what="第一轮完成",
            )

            pipe.send_text("/retry\r")
            await _wait_until(
                lambda: session.default_buffer.text == "第一问",
                what="/retry 把上一条消息预填进输入框",
            )
            assert app._retry_pending is not None
            assert received == ["第一问"]
            assert "编辑后按 Enter 重新发送" in _strip_ansi(buf.getvalue())

            # 在预填文本后继续编辑，再按 Enter 才会开始新一轮。
            pipe.send_text("（改）\r")
            await _wait_until(
                lambda: received == ["第一问", "第一问（改）"] and not app.busy,
                what="编辑后的消息发送并完成",
            )
            assert [m["content"] for m in app.messages] == [
                "system",
                "第一问（改）",
                "回答2",
            ]

            # 预填后按 Ctrl+C 取消重试：消息不回退，再提交换行后的新消息也不会误当重试。
            pipe.send_text("/retry\r")
            await _wait_until(
                lambda: session.default_buffer.text == "第一问（改）",
                what="再次 /retry 预填编辑后的消息",
            )
            pipe.send_text("\x03")
            await _wait_until(
                lambda: app._retry_pending is None,
                what="Ctrl+C 取消重试",
            )
            assert "已取消重试。" in _strip_ansi(buf.getvalue())
            assert [m["content"] for m in app.messages] == [
                "system",
                "第一问（改）",
                "回答2",
            ]
        finally:
            await _stop_prompt(run_task, context, pipe, app)

    asyncio.run(scenario())


def test_chat_delete_uses_enter_or_y_confirmation(chat_env, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(chat.time, "monotonic", lambda: now[0])

    async def scenario() -> None:
        app, buf = _make_chat()
        save_session([{"role": "user", "content": "临时会话"}], session_id="old")

        await app._handle_line("/delete")
        assert "用法：/delete <会话id>" in _strip_ansi(buf.getvalue())
        await app._handle_line("/delete default")
        assert "不能删除当前会话 default" in _strip_ansi(buf.getvalue())
        await app._handle_line("/delete ../bad")
        bad_text = _strip_ansi(buf.getvalue())
        assert "会话 id" in bad_text or "非法" in bad_text

        await app._handle_line("/delete old")
        assert session_exists("old")
        assert app._pending_delete is not None and app._pending_delete[0] == "old"
        assert "确认删除会话 old" in _strip_ansi(buf.getvalue())
        assert "Enter" in _strip_ansi(buf.getvalue())
        assert "确认删除会话 old" in _plain(app._toolbar())

        # 输入其他内容会取消删除，并照常处理这条输入。
        await app._handle_line("/help")
        assert app._pending_delete is None
        assert session_exists("old")
        text = _strip_ansi(buf.getvalue())
        assert "已取消删除会话 old。" in text and "Muse 命令" in text

        # 超时后按 Enter 不会删除。
        await app._handle_line("/delete old")
        now[0] += chat.DELETE_CONFIRM_SECONDS + 1
        await app._handle_line("")
        assert app._pending_delete is None
        assert session_exists("old")
        assert "确认已超时，已取消删除会话 old。" in _strip_ansi(buf.getvalue())

        # 重新发起后，直接再按一次 Enter 就确认删除。
        await app._handle_line("/delete old")
        await app._handle_line("")
        assert app._pending_delete is None
        assert not session_exists("old")
        assert "已删除会话 old。" in _strip_ansi(buf.getvalue())

        await app._handle_line("/delete old")
        assert "会话不存在：old" in _strip_ansi(buf.getvalue())

        # y 也是一键确认。
        save_session([{"role": "user", "content": "临时会话 2"}], session_id="alt")
        await app._handle_line("/delete alt")
        await app._handle_line("y")
        assert not session_exists("alt")
        assert "已删除会话 alt。" in _strip_ansi(buf.getvalue())

    asyncio.run(scenario())


def test_chat_sessions_view_has_readable_hierarchy(chat_env):
    async def scenario() -> None:
        app, buf = _make_chat()
        save_session(
            [{"role": "user", "content": "第一问"}, {"role": "assistant", "content": "答"}],
            "摘要",
            session_id="default",
        )
        save_session([{"role": "user", "content": "另一问"}], "", session_id="other")

        await app._handle_line("/sessions")
        text = _strip_ansi(buf.getvalue())
        assert "会话" in text and "2 个" in text
        assert "● default" in text and "·  当前" in text
        assert "○ other" in text
        assert "2 条消息" in text and "摘要 2 字" in text
        assert "1 条消息" in text and "│ 第一问" in text and "│ 另一问" in text
        assert "用 /resume <会话id> 继续" in text

    asyncio.run(scenario())


def test_chat_idle_handles_exit_words_and_banner(chat_env):
    async def scenario() -> None:
        app, buf = _make_chat()
        app.print_banner()
        banner = _strip_ansi(buf.getvalue())
        assert "Muse" in banner and "本地个人 Agent" in banner
        assert "default" in banner and "/help 查看命令" in banner

        await app._handle_line("exit")
        assert app._exiting is True
        app._exiting = False
        await app._handle_line("EXIT")
        assert app._exiting is True
        # 旧 /quit 保留为不写进菜单/帮助的兼容别名。
        app._exiting = False
        await app._handle_line("/quit")
        assert app._exiting is True
        commands = [command for command, _ in chat.COMMANDS]
        assert "/exit" in commands and "/quit" not in commands

    asyncio.run(scenario())


def test_banner_and_replay_history_are_printed(chat_env):
    save_session(
        [
            {"role": "user", "content": "之前的问题"},
            {"role": "assistant", "content": "之前的回答"},
        ],
        "",
        session_id="default",
    )

    async def scenario() -> None:
        app, buf = _make_chat()
        app.print_banner()
        text = _strip_ansi(buf.getvalue())
        assert "❯ 之前的问题" in text
        assert "● 之前的回答" in text
        assert "2 条历史" in text

    asyncio.run(scenario())


def test_replay_history_truncates_old_messages(chat_env, monkeypatch):
    monkeypatch.setattr(chat, "HISTORY_REPLAY_LIMIT", 2)
    save_session(
        [
            {"role": "user", "content": "第一条"},
            {"role": "assistant", "content": "第二条"},
            {"role": "user", "content": "第三条"},
        ],
        "",
        session_id="default",
    )

    async def scenario() -> None:
        app, buf = _make_chat()
        app._replay_history()
        text = _strip_ansi(buf.getvalue())
        assert "第一条" not in text
        assert "第二条" in text and "第三条" in text
        assert "省略更早的 1 条消息" in text

    asyncio.run(scenario())


def test_ctrl_c_handler_requires_two_presses_when_idle(chat_env, monkeypatch):
    app, buf = _make_chat()
    clock = {"now": 100.0}
    monkeypatch.setattr(chat.time, "monotonic", lambda: clock["now"])

    app._handle_ctrl_c()
    assert app._exiting is False
    assert "再按一次 Ctrl+C 退出" in _strip_ansi(buf.getvalue())

    clock["now"] = 100.6
    app._handle_ctrl_c()
    assert app._exiting is True

    # 间隔太久则重新计数（新实例）。
    app2, buf2 = _make_chat()
    clock["now"] = 200.0
    app2._handle_ctrl_c()
    clock["now"] = 202.0
    app2._handle_ctrl_c()
    assert app2._exiting is False
    assert _strip_ansi(buf2.getvalue()).count("再按一次 Ctrl+C 退出") == 2


def test_ctrl_c_handler_stops_running_task_once(chat_env):
    app, buf = _make_chat()
    app.busy = True
    app._cancel_event = threading.Event()
    app._handle_ctrl_c()
    assert app._cancel_event.is_set()
    first = _strip_ansi(buf.getvalue())
    assert first.count("正在停止当前任务…（Ctrl+C）") == 1
    app._handle_ctrl_c()
    assert app._exiting is False
    assert _strip_ansi(buf.getvalue()).count("正在停止当前任务…（Ctrl+C）") == 1


def test_toolbar_has_full_width_rule_then_one_quiet_status_line(
    chat_env, monkeypatch
):
    app, _ = _make_chat()
    app.busy = True
    app._started_at = 100.0
    monkeypatch.setattr(chat.time, "monotonic", lambda: 112.5)
    renderer = SimpleNamespace(preview_state=lambda: ("这是一段很长的回复" * 20, "answer"))
    app._renderer = renderer

    toolbar = _plain(app._toolbar())
    lines = toolbar.split("\n")
    assert len(lines) == 2
    assert lines[0] == "─" * 120
    status_line = lines[1]
    assert "回复中… 12.5s · Esc 中断" in status_line
    assert "│" not in status_line
    assert "…" in status_line and "这是一段很长的回复" * 20 not in status_line
    assert chat._display_width(status_line) <= 120
    classes = [fragment[0] for fragment in app._toolbar()]
    assert classes[:2] == ["class:hud.rule", ""]
    assert "class:toolbar.preview" in classes and "class:toolbar.reasoning" not in classes

    # 思考中时预览用 reasoning 样式类，且状态动词是“思考中”。
    renderer.preview_state = lambda: ("想想", "reasoning")
    fragments = list(app._toolbar())
    preview_text = "".join(text for style, text in fragments if style == "class:toolbar.reasoning")
    assert preview_text == "想想"
    assert "思考中" in "".join(fragment[1] for fragment in fragments)

    # 空闲时分割线下面只有一行安静的提示；模型/会话/用量右对齐，不换行。
    app.busy = False
    idle = _plain(app._toolbar())
    idle_lines = idle.split("\n")
    assert len(idle_lines) == 2 and idle_lines[0] == "─" * 120
    idle_line = idle_lines[1]
    assert "/ 命令" in idle_line and "Shift+Enter 换行" in idle_line and "Ctrl+J" not in idle_line
    assert chat.LLM_MODEL in idle_line and "default" in idle_line
    assert "0 条消息" not in idle_line and "tokens" not in idle_line
    assert chat._display_width(idle_line) <= 120

    # 有过一轮用量时，tokens 跟在同一行右对齐的 meta 尾部。
    app.tokens = 1234
    with_tokens = _plain(app._toolbar())
    with_tokens_lines = with_tokens.split("\n")
    assert len(with_tokens_lines) == 2 and with_tokens_lines[0] == "─" * 120
    assert with_tokens_lines[1].endswith("1,234 tokens  ")
    assert chat._display_width(with_tokens_lines[1]) == 120
    classes = [fragment[0] for fragment in app._toolbar()]
    assert classes == ["class:hud.rule", "", "class:hud.hint", "", "class:hud.info"]

    # 很窄的窗口里分割线跟着窗口缩短；状态栏宁可只留提示，也不折行或超宽。
    monkeypatch.setattr(app, "_terminal_columns", lambda: 40)
    narrow = _plain(app._toolbar())
    narrow_lines = narrow.split("\n")
    assert len(narrow_lines) == 2 and narrow_lines[0] == "─" * 40
    assert "tokens" not in narrow_lines[1] and chat._display_width(narrow_lines[1]) <= 40


def test_prompt_message_has_full_width_rule_then_quiet_chevron(chat_env, monkeypatch):
    app, _ = _make_chat()
    message = app._prompt_message()
    assert _plain(message) == "\n" + "─" * 120 + "\n❯ "
    classes = [fragment[0] for fragment in message]
    assert classes == ["", "class:rule", "", "class:prompt.chevron"]

    # 每次渲染都从当前窗口宽度取新值：窗口缩小时旧分割线不会留在屏幕上。
    monkeypatch.setattr(app, "_terminal_columns", lambda: 44)
    resized = app._prompt_message()
    assert _plain(resized) == "\n" + "─" * 44 + "\n❯ "
    assert [fragment[0] for fragment in resized] == ["", "class:rule", "", "class:prompt.chevron"]


def test_console_soft_wraps_instead_of_baking_in_a_fixed_width(chat_env):
    app = _app()
    # 不传 width：换行交给终端，窗口 resize 时 Rich 不会写出断在旧列宽上的硬换行。
    assert app.console.soft_wrap is True
    assert app.console._width is None


def _win_key_event(char: str = "\r", vk: int = 0x0D, state: int = 0):
    """WIN32 KEY_EVENT_RECORD 的最小替身，只覆盖 Shift+Enter 判定要读的字段。"""
    return SimpleNamespace(
        VirtualKeyCode=vk,
        uChar=SimpleNamespace(UnicodeChar=char),
        ControlKeyState=state,
    )


def test_shift_enter_requested_uses_event_modifiers_and_physical_fallback(monkeypatch):
    monkeypatch.setattr(chat, "_shift_is_physically_down", lambda: False)
    # 带 SHIFT_PRESSED 的 Enter（Windows Terminal 新版能报出来）。
    assert chat._shift_enter_requested(_win_key_event(state=chat._WIN_SHIFT_PRESSED))
    # 普通 Enter 不是换行。
    assert not chat._shift_enter_requested(_win_key_event())
    # Ctrl+Enter / Alt+Enter 不抢原有绑定。
    assert not chat._shift_enter_requested(
        _win_key_event(state=chat._WIN_SHIFT_PRESSED | chat._WIN_CTRL_PRESSED)
    )
    assert not chat._shift_enter_requested(
        _win_key_event(state=chat._WIN_SHIFT_PRESSED | chat._WIN_ALT_PRESSED)
    )
    # 其他键或带字符的 Shift 输入不受影响。
    assert not chat._shift_enter_requested(_win_key_event(char="\x00", state=chat._WIN_SHIFT_PRESSED))
    assert not chat._shift_enter_requested(_win_key_event(char="x", state=chat._WIN_SHIFT_PRESSED))
    # 旧版 Windows Terminal 不填修饰位：退回读物理 Shift 状态。
    monkeypatch.setattr(chat, "_shift_is_physically_down", lambda: True)
    assert chat._shift_enter_requested(_win_key_event(state=0))
    assert not chat._shift_enter_requested(_win_key_event(state=chat._WIN_CTRL_PRESSED))


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 键盘事件读取只在 Windows 注册")
def test_win32_reader_maps_shift_enter_to_ctrl_j(monkeypatch):
    from prompt_toolkit.keys import Keys

    monkeypatch.setattr(chat, "_shift_is_physically_down", lambda: False)
    reader = object.__new__(chat._ShiftEnterConsoleReader)
    presses = reader._event_to_key_presses(_win_key_event(state=chat._WIN_SHIFT_PRESSED))
    assert [press.key for press in presses] == [Keys.ControlJ]


# ---------------------------------------------------------------------------
# 真实 PromptSession 集成：管道输入驱动，DummyOutput 不出屏幕
# ---------------------------------------------------------------------------


async def _start_prompt(app: MuseChat, monkeypatch=None, fake_agent=None):
    """启动 app.run_async()，返回 (run_task, pipe_cm, pipe, session)。"""
    context = create_pipe_input()
    pipe = context.__enter__()
    session = app._build_prompt_session(input=pipe, output=DummyOutput())
    app._prompt_session = session
    run_task = asyncio.create_task(app.run_async())
    await _wait_until(lambda: session.app.is_running, what="prompt_toolkit 启动")
    return run_task, context, pipe, session


async def _stop_prompt(run_task, context, pipe, app: MuseChat) -> None:
    try:
        if not run_task.done():
            pipe.send_text("/exit\r")
            try:
                await asyncio.wait_for(run_task, timeout=3.0)
            except asyncio.TimeoutError:
                app._exiting = True
                if app._cancel_event is not None:
                    app._cancel_event.set()
                run_task.cancel()
                try:
                    await run_task
                except BaseException:
                    pass
        else:
            await run_task
    finally:
        context.__exit__(None, None, None)


def test_prompt_enter_sends_and_ctrl_j_inserts_newline(chat_env, monkeypatch):
    received: list[str] = []

    def fake_agent(messages, summary="", **kwargs):
        received.append(messages[-1]["content"])
        on_token = kwargs.get("on_token")
        if on_token:
            on_token("收到了")
        messages.append({"role": "assistant", "content": "收到了"})
        return RunResult(
            reply="收到了",
            steps=1,
            reason="final_answer",
            prompt_tokens=1,
            completion_tokens=1,
            summary="",
        )

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, buf = _make_chat()
        run_task, context, pipe, session = await _start_prompt(app)
        try:
            pipe.send_text("第一行")
            pipe.send_text("\n")  # Ctrl+J：插入换行而不是发送
            pipe.send_text("第二行")
            pipe.send_text("\r")  # Enter：发送整条多行消息
            await _wait_until(lambda: received == ["第一行\n第二行"], what="多行消息提交")
            await _wait_until(lambda: not app.busy, what="第一轮完成")
            assert "● 收到了" in _strip_ansi(buf.getvalue())
            assert session.default_buffer.text == ""
        finally:
            await _stop_prompt(run_task, context, pipe, app)

    asyncio.run(scenario())


def test_prompt_slash_menu_enter_fills_parameterized_command_into_input(chat_env):
    async def scenario() -> None:
        app, buf = _make_chat()
        run_task, context, pipe, session = await _start_prompt(app)
        try:
            pipe.send_text("/")
            await _wait_until(
                lambda: getattr(session.default_buffer, "complete_state", None) is not None,
                what="命令菜单弹出",
            )
            rename_index = [cmd for cmd, _ in chat.COMMANDS].index("/rename")
            pipe.send_text("\x1b[B" * rename_index)
            await _wait_until(
                lambda: app._menu_selected == rename_index, what="选中 /rename"
            )

            pipe.send_text("\r")
            await _wait_until(
                lambda: session.default_buffer.text == "/rename ",
                what="Enter 把有参数的命令填进输入框",
            )
            assert getattr(session.default_buffer, "complete_state", None) is None
            assert app.session_id == "default"
            assert "已重命名为 renamed" not in _strip_ansi(buf.getvalue())

            pipe.send_text("renamed\r")
            await _wait_until(lambda: app.session_id == "renamed", what="补上参数后执行 /rename")
            await _wait_until(
                lambda: "已重命名为 renamed" in _strip_ansi(buf.getvalue()),
                what="重命名结果提示",
            )
        finally:
            await _stop_prompt(run_task, context, pipe, app)

    asyncio.run(scenario())


def test_prompt_tab_completion_keeps_menu_selection_in_sync(chat_env):
    async def scenario() -> None:
        app, _ = _make_chat()
        run_task, context, pipe, session = await _start_prompt(app)
        try:
            pipe.send_text("/ex")
            await _wait_until(
                lambda: getattr(session.default_buffer, "complete_state", None) is not None,
                what="输入 /ex 后弹出补全菜单",
            )
            state = session.default_buffer.complete_state
            assert [c.text for c in state.completions] == ["/export ", "/exit "]

            pipe.send_text("\t")
            await _wait_until(
                lambda: session.default_buffer.text == "/export "
                and app._menu_selected == 0,
                what="第一次 Tab 把 /export 补进输入框",
            )
            pipe.send_text("\t")
            await _wait_until(
                lambda: session.default_buffer.text == "/exit "
                and app._menu_selected == 1,
                what="第二次 Tab 把 /exit 补进输入框并同步菜单选中项",
            )
            assert "❯ /exit" in _plain(app._toolbar())

            # Tab 填进候选后，方向键切换时输入框跟着高亮项走，不能各说各话。
            pipe.send_text("\x1b[A")
            await _wait_until(
                lambda: session.default_buffer.text == "/export "
                and app._menu_selected == 0,
                what="方向上键回到 /export",
            )
            pipe.send_text("\x1b[B")
            await _wait_until(
                lambda: session.default_buffer.text == "/exit "
                and app._menu_selected == 1,
                what="方向下键回到 /exit",
            )

            pipe.send_text("\r")
            await asyncio.wait_for(run_task, timeout=3.0)
            assert app._exiting is True
        finally:
            await _stop_prompt(run_task, context, pipe, app)

    asyncio.run(scenario())


def test_prompt_slash_menu_lives_in_toolbar_and_enter_executes_selected(chat_env):
    async def scenario() -> None:
        app, buf = _make_chat()
        run_task, context, pipe, session = await _start_prompt(app)
        try:
            assert session.cursor == CursorShape.BLOCK
            assert session.placeholder is None
            # 输入区只占自己的真实高度，菜单由底部 toolbar 绘制。
            dim = session._get_default_buffer_control_height()
            assert not dim.min

            pipe.send_text("/")
            await _wait_until(
                lambda: getattr(session.default_buffer, "complete_state", None) is not None,
                what="命令菜单弹出",
            )
            state = session.default_buffer.complete_state
            assert [c.text for c in state.completions] == [cmd + " " for cmd, _ in chat.COMMANDS]
            assert [_plain(c.display_meta) for c in state.completions][0] == "显示命令帮助"
            menu = _plain(app._toolbar())
            assert "❯ /help" in menu and "  /status" in menu
            assert "more" not in menu

            # 方向键只移动菜单选中项，不把候选写进输入框。
            pipe.send_text("\x1b[B")
            await _wait_until(lambda: app._menu_selected == 1, what="向下移动菜单选中项")
            assert session.default_buffer.text == "/"
            assert "❯ /status" in _plain(app._toolbar())

            # 终端更矮时按实际高度裁切菜单，并告诉用户还有多少项。
            original_rows = app._terminal_rows
            try:
                app._terminal_rows = lambda: 9
                short = _plain(app._toolbar())
                assert "/help" in short and f"↓ {len(chat.COMMANDS) - 4} more" in short
                assert len(short.split("\n")) == 6  # 顶分割线 + 4 个可见项 + more 提示
            finally:
                app._terminal_rows = original_rows

            # 回到第一项后按一次 Enter：采用 /help 并立即执行（不用按两次）。
            pipe.send_text("\x1b[A")
            await _wait_until(lambda: app._menu_selected == 0, what="回到第一项")
            pipe.send_text("\r")
            await _wait_until(lambda: "Muse 命令" in _strip_ansi(buf.getvalue()), what="一次 Enter 执行 /help")
            await _wait_until(lambda: session.default_buffer.text == "", what="输入框清空")
            assert getattr(session.default_buffer, "complete_state", None) is None
            assert "❯ /help" in _strip_ansi(buf.getvalue())
        finally:
            await _stop_prompt(run_task, context, pipe, app)
            assert app._exiting is True

    asyncio.run(scenario())


def test_prompt_escape_stops_running_turn_and_busy_input_queues(chat_env, monkeypatch):
    started = threading.Event()
    cancel_seen = threading.Event()

    def fake_agent(messages, summary="", **kwargs):
        started.set()
        cancel = kwargs["cancel_event"]
        if cancel.wait(4.0):
            cancel_seen.set()
        return RunResult(
            reply="",
            steps=1,
            reason="cancelled" if cancel.is_set() else "final_answer",
            prompt_tokens=0,
            completion_tokens=0,
            summary="",
        )

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, buf = _make_chat()
        run_task, context, pipe, session = await _start_prompt(app)
        try:
            pipe.send_text("做点事\r")
            await _wait_until(started.is_set, what="任务开始")
            assert app.busy is True

            # 运行中输入普通文字：进 inbox，提示出现在 scrollback，prompt 继续等待输入。
            pipe.send_text("补充一条信息\r")
            await _wait_until(lambda: "补充已排队" in _strip_ansi(buf.getvalue()), what="补充排队提示")
            assert app.inbox.drain() == ["补充一条信息"]

            # Esc：取消当前任务（先关命令菜单的过滤器不适用：此时无菜单）。
            pipe.send_text("\x1b")
            await _wait_until(cancel_seen.is_set, timeout=4.0, what="Esc 触发取消")
            await _wait_until(lambda: not app.busy, what="任务结束")
            assert "已停止当前任务。" in _strip_ansi(buf.getvalue())
        finally:
            await _stop_prompt(run_task, context, pipe, app)

    asyncio.run(scenario())


def test_prompt_ctrl_c_twice_exits_and_single_does_not(chat_env):
    async def scenario() -> None:
        app, buf = _make_chat()
        run_task, context, pipe, session = await _start_prompt(app)
        try:
            pipe.send_text("\x03")
            await _wait_until(
                lambda: "再按一次 Ctrl+C 退出" in _strip_ansi(buf.getvalue()),
                what="Ctrl+C 第一次提示",
            )
            assert app._exiting is False and not run_task.done()
            pipe.send_text("\x03")
            await asyncio.wait_for(run_task, timeout=3.0)
            assert app._exiting is True
        finally:
            if not run_task.done():
                run_task.cancel()
                try:
                    await run_task
                except BaseException:
                    pass
            context.__exit__(None, None, None)

    asyncio.run(scenario())


def test_prompt_ctrl_d_exits_when_idle(chat_env):
    async def scenario() -> None:
        app, buf = _make_chat()
        run_task, context, pipe, session = await _start_prompt(app)
        try:
            pipe.send_text("\x04")
            await asyncio.wait_for(run_task, timeout=3.0)
            assert app._exiting is True
        finally:
            if not run_task.done():
                run_task.cancel()
                try:
                    await run_task
                except BaseException:
                    pass
            context.__exit__(None, None, None)

    asyncio.run(scenario())


def test_prompt_delete_confirms_with_empty_enter_and_escape_cancels(chat_env):
    async def scenario() -> None:
        app, buf = _make_chat()
        save_session([{"role": "user", "content": "临时会话"}], session_id="old")
        run_task, context, pipe, session = await _start_prompt(app)
        try:
            pipe.send_text("/delete old\r")
            await _wait_until(
                lambda: app._pending_delete is not None and session.default_buffer.text == "",
                what="/delete 进入确认状态",
            )
            assert session_exists("old")
            assert "确认删除会话 old" in _strip_ansi(buf.getvalue())
            assert "确认删除会话 old" in _plain(app._toolbar())

            pipe.send_text("\r")
            await _wait_until(lambda: not session_exists("old"), what="空 Enter 确认删除")
            await _wait_until(
                lambda: "已删除会话 old。" in _strip_ansi(buf.getvalue()),
                what="删除结果提示",
            )
            assert app._pending_delete is None

            save_session([{"role": "user", "content": "临时会话 2"}], session_id="alt")
            pipe.send_text("/delete alt\r")
            await _wait_until(
                lambda: app._pending_delete is not None and session.default_buffer.text == "",
                what="/delete 再次进入确认状态",
            )
            pipe.send_text("\x1b")
            await _wait_until(lambda: app._pending_delete is None, what="Esc 取消删除")
            await _wait_until(
                lambda: "已取消删除会话 alt。" in _strip_ansi(buf.getvalue()),
                what="取消删除提示",
            )
            assert session_exists("alt")
        finally:
            await _stop_prompt(run_task, context, pipe, app)

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 持续在线：真实轮次、tick 与 /loops 的运行层集成
# ---------------------------------------------------------------------------


def _chat_with_open_loops(temp_dir, recorder, runtime, *, no_memory_worker: bool = True):
    buf = StringIO()
    console = Console(
        file=buf,
        width=120,
        highlight=False,
        markup=False,
        no_color=True,
        force_terminal=False,
        color_system=None,
    )
    args = SimpleNamespace(
        hide_thinking=True,
        no_memory_worker=no_memory_worker,
        no_smooth=True,
    )
    app = MuseChat(
        args,
        "default",
        console=console,
        recorder=recorder,
        open_loops=runtime,
    )
    return app, buf


def test_chat_turns_drive_open_loop_suggest_confirm_act_and_feedback(chat_env, monkeypatch):
    from muse.core.policy import PermissionPolicy

    now = {"value": "2026-12-24T01:00:00+00:00"}
    clock = lambda: now["value"]
    store = SqliteMemoryStore(chat_env / "open_loops_chat.db")
    recorder = EpisodeRecorder(store, scope="default", now=clock)
    runtime = OpenLoopRuntime(
        store,
        scope="default",
        policy=PermissionPolicy.from_rules(default="allow"),
        clock=clock,
    )

    def fake_agent(messages, summary="", **kwargs):
        messages.append({"role": "assistant", "content": "好的，收到。"})
        return RunResult(
            reply="好的，收到。",
            steps=1,
            reason="final_answer",
            prompt_tokens=1,
            completion_tokens=1,
            summary="",
        )

    monkeypatch.setattr(chat, "run_agent", fake_agent)

    async def scenario() -> None:
        app, buf = _chat_with_open_loops(chat_env, recorder, runtime)
        try:
            app._start_turn("提醒我明天下午3点给客户回电话")
            await app._turn_task
            text = _strip_ansi(buf.getvalue())
            assert "待确认承诺" in text
            assert "确认后才会成为 active open loop" in text
            candidate = runtime.service.list_candidates(scope="default")[0]
            assert candidate.message_id in text

            await app._handle_command("/loops", f"confirm {candidate.id}")
            assert "已确认并持久化为 active open loop" in _strip_ansi(buf.getvalue())
            loop = runtime.service.list_loops(scope="default")[0]
            assert loop.status == "active" and loop.message_id == candidate.message_id

            now["value"] = "2026-12-25T06:50:00+00:00"
            await app._run_open_loop_tick()
            after_tick = _strip_ansi(buf.getvalue())
            assert "已发出提醒" in after_tick
            assert "动作已发出，不代表这件事已完成" in after_tick
            assert app.busy is False

            app._start_turn("完成了")
            await app._turn_task
            final_text = _strip_ansi(buf.getvalue())
            assert "结果已写回" in final_text and "已完成" in final_text
            assert runtime.service.get_loop(loop.id).status == "completed"
            assert runtime.service.list_outcomes(loop_id=loop.id)[0].action_id
        finally:
            await app._cleanup()

    asyncio.run(scenario())


def test_prompt_lifecycle_runs_periodic_open_loop_ticks_and_loops_command(chat_env, monkeypatch):
    monkeypatch.setattr(chat.CONFIG.memory.open_loops, "tick_interval_seconds", 0.02)

    class StubRuntime:
        def __init__(self) -> None:
            self.ticks = 0
            self.commands: list[str] = []

        def tick(self) -> OpenLoopRuntimeResult:
            self.ticks += 1
            return OpenLoopRuntimeResult(lines=(f"后台 tick {self.ticks}",))

        def handle_command(self, arg: str) -> OpenLoopRuntimeResult:
            self.commands.append(arg)
            return OpenLoopRuntimeResult(lines=(f"命令输出：{arg}",))

        def observe_user_message(self, message) -> OpenLoopRuntimeResult:
            return OpenLoopRuntimeResult()

    runtime = StubRuntime()

    async def scenario() -> None:
        app, buf = _make_chat()
        app.open_loops = runtime  # type: ignore[assignment]
        run_task, context, pipe, session = await _start_prompt(app)
        try:
            await _wait_until(lambda: runtime.ticks >= 3, what="启动后周期 tick")
            await _wait_until(
                lambda: "后台 tick 1" in _strip_ansi(buf.getvalue()),
                what="后台 tick 输出到终端",
            )
            await app._handle_command("/loops", "list")
            assert runtime.commands == ["list"]
            assert "命令输出：list" in _strip_ansi(buf.getvalue())
            await _wait_until(lambda: app._tick_task is not None and not app._tick_task.done(), what="ticker 存活")
        finally:
            await _stop_prompt(run_task, context, pipe, app)
        assert app._cleaned and app._tick_task is None
        stopped_at = runtime.ticks
        await asyncio.sleep(0.08)
        assert runtime.ticks == stopped_at, "退出后 ticker 不能继续触发"

    asyncio.run(scenario())


def test_chat_auto_enables_open_loops_only_for_real_runtime_and_config(chat_env):
    store = SqliteMemoryStore(chat_env / "auto_open_loops.db")
    recorder = EpisodeRecorder(store, scope="default")
    buf = StringIO()
    console = Console(
        file=buf,
        width=120,
        highlight=False,
        markup=False,
        no_color=True,
        force_terminal=False,
        color_system=None,
    )
    args = SimpleNamespace(hide_thinking=True, no_memory_worker=False, no_smooth=True)
    app = MuseChat(args, "default", console=console, recorder=recorder)
    assert isinstance(app.open_loops, OpenLoopRuntime)
    assert app.open_loops.service.scope == recorder.scope
    assert "开启（每" in app._status_text() and "/loops 查看" in app._status_text()
    # 构造器本身不启动 worker；测试收尾不触发记忆 worker 的磁盘工作。
    args.no_memory_worker = True
    asyncio.run(app._cleanup())

    disabled_args = SimpleNamespace(hide_thinking=True, no_memory_worker=True, no_smooth=True)
    disabled = MuseChat(disabled_args, "disabled-check", console=console, recorder=recorder)
    assert disabled.open_loops is None
    assert "持续跟进：关闭" in disabled._status_text()
