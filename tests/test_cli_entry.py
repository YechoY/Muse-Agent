"""入口层测试：cli.main 的参数路由、--new 落盘与 run_chat 启动顺序。

不启动 prompt_toolkit 的真实终端，也不访问真实用户会话目录。
"""

from __future__ import annotations

from contextlib import contextmanager
import shutil
from types import SimpleNamespace
import uuid
from pathlib import Path

import pytest

import muse.app.chat as chat
import muse.app.cli as cli
import muse.core.session as session_mod
from muse.core.session import load_session, save_session, session_exists


class _TTY:
    def __init__(self, value: bool) -> None:
        self._value = value

    def isatty(self) -> bool:
        return self._value


def _set_tty(monkeypatch: pytest.MonkeyPatch, *, stdin: bool, stdout: bool) -> None:
    monkeypatch.setattr(cli.sys, "stdin", _TTY(stdin))
    monkeypatch.setattr(cli.sys, "stdout", _TTY(stdout))


def _fail_engine(*args, **kwargs):
    raise AssertionError("不应启动对话引擎")


@pytest.fixture
def session_dir(monkeypatch):
    root = Path(__file__).resolve().parent / "_tmp" / f"entry-{uuid.uuid4().hex}"
    folder = root / "sessions"
    folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(session_mod, "SESSION_DIR", folder)
    try:
        yield folder
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_main_non_tty_defaults_to_plain_default_session(monkeypatch, session_dir):
    _set_tty(monkeypatch, stdin=False, stdout=False)
    calls = []
    monkeypatch.setattr(cli, "_run_plain", lambda args, sid: calls.append((args, sid)))
    monkeypatch.setattr(chat, "run_chat", _fail_engine)

    cli.main([])

    assert len(calls) == 1
    args, session_id = calls[0]
    assert session_id == "default"
    assert args.plain is False


def test_main_plain_flag_forces_plain_even_in_tty(monkeypatch, session_dir):
    _set_tty(monkeypatch, stdin=True, stdout=True)
    calls = []
    monkeypatch.setattr(cli, "_run_plain", lambda args, sid: calls.append(sid))
    monkeypatch.setattr(chat, "run_chat", _fail_engine)

    cli.main(["--plain"])

    assert calls == ["default"]


def test_main_session_flag_routes_requested_session(monkeypatch, session_dir):
    _set_tty(monkeypatch, stdin=False, stdout=False)
    history = [{"role": "user", "content": "继续这个话题"}]
    save_session(history, session_id="work")
    observed = []

    def fake_plain(args, session_id):
        observed.append((session_id, load_session(session_id)["messages"]))

    monkeypatch.setattr(cli, "_run_plain", fake_plain)
    monkeypatch.setattr(chat, "run_chat", _fail_engine)

    cli.main(["-s", "work"])

    assert observed == [("work", history)]


def test_main_interactive_routes_to_run_chat(monkeypatch, session_dir):
    _set_tty(monkeypatch, stdin=True, stdout=True)
    calls = []
    monkeypatch.setattr(cli, "_run_plain", _fail_engine)
    monkeypatch.setattr(
        chat,
        "run_chat",
        lambda args, sid: calls.append((args.new, args.session, sid)),
    )

    cli.main(["-s", "work"])

    assert calls == [(None, "work", "work")]


def test_main_new_persists_empty_session_before_starting_plain(monkeypatch, session_dir):
    _set_tty(monkeypatch, stdin=False, stdout=False)
    observed = []

    def fake_plain(args, session_id):
        observed.append(session_id)
        assert session_exists(session_id)
        assert load_session(session_id) == {"messages": [], "summary": ""}

    monkeypatch.setattr(cli, "_run_plain", fake_plain)
    monkeypatch.setattr(chat, "run_chat", _fail_engine)

    cli.main(["--new", "fresh"])

    assert observed == ["fresh"]
    assert session_exists("fresh")
    assert cli.list_sessions()[0]["id"] == "fresh"
    assert cli.list_sessions()[0]["messages"] == 0


def test_main_new_without_id_generates_and_persists_session(monkeypatch, session_dir):
    _set_tty(monkeypatch, stdin=False, stdout=False)
    observed = []

    def fake_plain(args, session_id):
        observed.append(session_id)
        assert session_exists(session_id)

    monkeypatch.setattr(cli, "_run_plain", fake_plain)
    monkeypatch.setattr(chat, "run_chat", _fail_engine)

    cli.main(["--new"])

    assert len(observed) == 1
    assert observed[0].startswith("chat-")
    assert session_exists(observed[0])


def test_main_new_interactive_persists_before_run_chat(monkeypatch, session_dir):
    _set_tty(monkeypatch, stdin=True, stdout=True)
    observed = []

    def fake_chat(args, session_id):
        observed.append(session_id)
        assert session_exists(session_id)
        assert load_session(session_id) == {"messages": [], "summary": ""}

    monkeypatch.setattr(cli, "_run_plain", _fail_engine)
    monkeypatch.setattr(chat, "run_chat", fake_chat)

    cli.main(["--new", "tty-new"])

    assert observed == ["tty-new"]


def test_main_new_existing_session_is_rejected_without_overwrite(monkeypatch, session_dir):
    original = [{"role": "user", "content": "旧会话"}]
    save_session(original, "旧摘要", session_id="taken")
    _set_tty(monkeypatch, stdin=False, stdout=False)
    monkeypatch.setattr(cli, "_run_plain", _fail_engine)
    monkeypatch.setattr(chat, "run_chat", _fail_engine)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--new", "taken"])

    assert exc_info.value.code == 2
    assert load_session("taken") == {"messages": original, "summary": "旧摘要"}


def test_main_list_sessions_prints_entries_without_starting_engine(
    monkeypatch, session_dir, capsys
):
    save_session([{"role": "user", "content": "第一条会话内容"}], session_id="alpha")
    monkeypatch.setattr(cli, "_run_plain", _fail_engine)
    monkeypatch.setattr(chat, "run_chat", _fail_engine)

    cli.main(["--list-sessions"])

    out = capsys.readouterr().out
    assert "alpha" in out
    assert "1 条消息" in out
    assert "第一条会话内容" in out


def test_main_list_sessions_with_new_does_not_create_a_file(monkeypatch, session_dir):
    monkeypatch.setattr(cli, "_run_plain", _fail_engine)
    monkeypatch.setattr(chat, "run_chat", _fail_engine)

    cli.main(["--new", "ghost", "--list-sessions"])

    assert not session_exists("ghost")


def test_run_chat_wires_banner_catchup_and_async_loop(monkeypatch):
    calls = []

    class FakeChat:
        def __init__(self, args, session_id):
            calls.append(("init", args, session_id))

        def print_banner(self):
            calls.append(("banner",))

        def _start_memory_catchup(self):
            calls.append(("catchup",))

        async def run_async(self):
            calls.append(("run_async",))

    @contextmanager
    def fake_stdout_above_prompt():
        calls.append(("enter",))
        try:
            yield
        finally:
            calls.append(("leave",))

    monkeypatch.setattr(chat, "MuseChat", FakeChat)
    monkeypatch.setattr(chat, "_stdout_above_prompt", fake_stdout_above_prompt)
    args = SimpleNamespace(hide_thinking=True, no_memory_worker=True, no_smooth=True)

    chat.run_chat(args, "chat-entry")

    assert calls == [
        ("init", args, "chat-entry"),
        ("enter",),
        ("banner",),
        ("catchup",),
        ("run_async",),
        ("leave",),
    ]


def test_plain_interrupt_preserves_previous_summary(monkeypatch, session_dir):
    save_session(
        [{"role": "user", "content": "之前的问题"}],
        "之前的有效摘要",
        session_id="interrupt-summary",
    )
    seen_summaries: list[str] = []

    class FakeInbox:
        def __init__(self, *args, **kwargs):
            self.items = ["再说一次"]

        def take_nowait(self):
            return ""

        def get(self):
            return self.items.pop(0) if self.items else None

        def drain(self):
            return []

        def close(self):
            pass

    class FakeRecorder:
        def __init__(self, *args, **kwargs):
            self.store = None

        def get_open_episode(self, session_id):
            return None

        def ensure_open_episode(self, session_id):
            return SimpleNamespace(id="ep-test")

        def append_message(self, episode_id, role, content):
            pass

        def record_messages(self, episode_id, messages):
            pass

        def seal_episode(self, episode_id):
            pass

    class FakeRenderer:
        printed = False

        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

        def say(self, text):
            pass

        def token(self, text):
            pass

        def reasoning(self, text):
            pass

        def tool(self, event):
            pass

        def steer(self, text):
            pass

    def interrupted_agent(messages, summary="", **kwargs):
        seen_summaries.append(summary)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "SteeringInbox", FakeInbox)
    monkeypatch.setattr(cli, "_start_stdin_reader", lambda inbox: None)
    monkeypatch.setattr(cli, "EpisodeRecorder", FakeRecorder)
    monkeypatch.setattr(cli, "ConsoleRenderer", FakeRenderer)
    monkeypatch.setattr(cli, "build_system_prompt", lambda query: "测试 system")
    monkeypatch.setattr(cli, "run_agent", interrupted_agent)
    args = SimpleNamespace(
        new=None,
        hide_thinking=True,
        no_smooth=True,
        no_memory_worker=True,
    )

    cli._run_plain(args, "interrupt-summary")

    assert seen_summaries == ["之前的有效摘要"]
    assert load_session("interrupt-summary")["summary"] == "之前的有效摘要"
