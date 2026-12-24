"""命令行交互层：只负责输入，打印输出

输出对齐 Claude Code 一类的 Agent CLI：思考、回答、工具调用用柔和的色阶和符号区分。
- 思考（reasoning_content）：灰紫斜体「✻ 思考」，只展示不回传模型
- 回答：淡紫粗体「●」（每段只出现一次）+ 柔和淡紫白正文；标题、加粗、inline code、
  代码块、列表与引用按轻量 Markdown 分行着色
- 工具：调用时淡紫「  ⏺  工具名  参数」，工具名粗体、参数灰紫；返回后
  「⎿  结果」图标绿色、结果默认前景色、耗时灰紫；失败时图标和错误用红色

**主题**：淡紫（ACCENT_STYLE = #c9a5ff）只留给焦点与品牌元素（规则线、输入箭头、
工具图标、转圈动画、回答结束行）；思考、元信息用灰紫；绿色只表示成功，红色只表示
失败；用户消息块使用深灰底、白字。终端主题可以覆盖 ANSI 名色，但强调色保持淡紫。

交互界面（默认，见 muse.app.chat）把回答按行写回终端原生 scrollback，输入交给
prompt_toolkit 画在下方；`--plain` / 管道模式使用这个模块的朴素逐行输出。

上游把流式 chunk 成批送达时（实测网关约 400ms 一批），直接 print 会一弹一卡；
这里用一个 ticker 线程把积压文本按节奏摊开输出（约 60 帧/秒、积压在 ~0.35s 内吐完），
`--no-smooth` 可关闭。
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import threading
import time
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.text import Text

from muse.core.loop import run_agent
from muse.core.session import (
    list_sessions,
    load_session,
    new_session_id,
    normalize_session_id,
    save_session,
    session_exists,
)
from muse.core.steering import SteeringInbox
from muse.memory.ingest.episodes import EpisodeRecorder
from muse.persona.muse import build_system_prompt
from muse.tools.command import interactive_tool_gate

# 语义色板：淡紫负责焦点，正文用柔和的淡紫白；思考、工具、代码各有安静的色相，
# 不再整屏纯白。绿色只报成功，红色只报失败；元信息用比正文暗一档的灰紫。
ACCENT_STYLE = "#c9a5ff"
META_STYLE = "#9b91b2"
MUTED_STYLE = "#9b91b2"
RULE_STYLE = ACCENT_STYLE
REASONING_PREFIX_STYLE = "#b6a3da"
REASONING_STYLE = "italic #9289a6"
ANSWER_PREFIX_STYLE = f"bold {ACCENT_STYLE}"
ANSWER_PREFIX = "●"
ANSWER_STYLE = "#e8dfff"
BLOCK_INDENT = "  "  # 多行回答/思考的续行缩进，让模型消息块一眼看出来
TOOL_STYLE = ACCENT_STYLE  # 工具调用图标归到强调色，名字本身用粗体
TOOL_NAME_STYLE = "bold #f2eaff"
TOOL_ARGS_STYLE = "#a79bbd"
TOOL_OK_STYLE = "#8fd694"
TOOL_FAIL_STYLE = "bold #ff7b86"
INLINE_CODE_STYLE = "#ffd39e"
CODE_BLOCK_STYLE = "#9ed8c6"
HEADING_STYLE = ACCENT_STYLE
QUOTE_STYLE = "italic #a79bbd"

TICK_SECONDS = 0.016
MAX_LATENCY_SECONDS = 0.35

_MD_FENCE_RE = re.compile(r"^\s{0,3}```")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_MD_LIST_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])(\s+)(.*)$")
_MD_QUOTE_RE = re.compile(r"^(\s*)>\s?(.*)$")


def _join_style(*parts: str | None) -> str | None:
    joined = " ".join(part for part in parts if part)
    return joined or None


def _inline_markdown(text: str, base_style: str | None, *, bold: bool = False) -> Text:
    """给一行里的 `code` 和 **粗体** 上色，保留全部文字（不丢标记以外的内容）。"""
    normal_style = _join_style(base_style, "bold" if bold else None)
    out = Text()
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            out.append("".join(buffer), style=normal_style)
            buffer.clear()

    index = 0
    while index < len(text):
        if text[index] == "`":
            end = text.find("`", index + 1)
            if end != -1:
                flush()
                out.append(
                    text[index + 1 : end],
                    style=_join_style(INLINE_CODE_STYLE, "bold" if bold else None),
                )
                index = end + 1
                continue
        if text.startswith("**", index):
            end = text.find("**", index + 2)
            if end != -1 and end > index + 2:
                flush()
                out.append_text(_inline_markdown(text[index + 2 : end], base_style, bold=True))
                index = end + 2
                continue
        buffer.append(text[index])
        index += 1
    flush()
    return out


class MarkdownStyler:
    """把流式回答的完整行转成有层次的 Rich Text（轻量、保守，不假装完整 Markdown）。"""

    def __init__(self) -> None:
        self._in_fence = False

    def reset(self) -> None:
        self._in_fence = False

    def style_line(self, text: str) -> Text | None:
        if _MD_FENCE_RE.match(text):
            self._in_fence = not self._in_fence
            return None
        if self._in_fence:
            return Text(text, style=CODE_BLOCK_STYLE)
        heading = _MD_HEADING_RE.match(text)
        if heading:
            return _inline_markdown(heading.group(1), HEADING_STYLE, bold=True)
        item = _MD_LIST_RE.match(text)
        if item:
            out = Text()
            out.append(item.group(1) + item.group(2) + item.group(3), style=ACCENT_STYLE)
            out.append_text(_inline_markdown(item.group(4), ANSWER_STYLE))
            return out
        quote = _MD_QUOTE_RE.match(text)
        if quote:
            out = Text()
            out.append(quote.group(1) + "│ ", style=ACCENT_STYLE)
            out.append_text(_inline_markdown(quote.group(2), QUOTE_STYLE))
            return out
        return _inline_markdown(text, ANSWER_STYLE)


def format_answer_lines(content: str) -> list[Text]:
    """重放历史消息时，把一整条 assistant Markdown 渲染成和实时输出同样的行。"""
    styler = MarkdownStyler()
    lines: list[Text] = []
    first = True
    for raw in content.split("\n"):
        styled = styler.style_line(raw)
        if styled is None:
            continue
        line = Text()
        if first:
            line.append(f"{ANSWER_PREFIX} ", style=ANSWER_PREFIX_STYLE)
            first = False
        else:
            line.append(BLOCK_INDENT)
        line.append_text(styled)
        lines.append(line)
    return lines


def _preview(text: str, limit: int = 300) -> str:
    """把一段内容压成可读的单行摘要"""
    flat = " ".join(str(text).split())
    if len(flat) > limit:
        return flat[:limit] + "…"
    return flat


def _print_input_rule(console: Console) -> None:
    """输入框上下两行「=」分隔线（宽度跟随终端）"""
    width = max(20, min(console.width, 100))
    console.print("=" * width, style=RULE_STYLE, highlight=False, markup=False)


class ConsoleRenderer:
    """把 run_agent 的回调转成终端输出。

    流式文本先进入 pending 缓冲，由后台 ticker 分批取出打印（smooth=True），
    避免上游成批送达时整段一弹一弹。切换输出类型（思考→回答、回答→工具）前会把
    积压文本同步刷完，保证顺序不乱。
    """

    def __init__(
        self,
        *,
        show_reasoning: bool = True,
        console: Console | None = None,
        smooth: bool = True,
        tick_seconds: float = TICK_SECONDS,
        max_latency: float = MAX_LATENCY_SECONDS,
        line_buffered: bool = False,
    ) -> None:
        self.show_reasoning = show_reasoning
        # 尊重 NO_COLOR，同时不强制颜色系统：颜色全部用终端自己的 ANSI 命名色。
        self.console = console or Console(highlight=False)
        self._smooth = smooth
        self._tick_seconds = tick_seconds
        self._max_latency = max_latency
        self._line_buffered = line_buffered
        self._markdown = MarkdownStyler()
        self._lock = threading.RLock()
        self._mode: str | None = None  # 'reasoning' | 'answer' | None
        self._prefix_pending = False  # 当前段落开头是否还没打印角色前缀
        self._indent_pending = False  # 同一段落换行后的续行是否还要补缩进
        self.printed = False  # 是否已经打印过回答正文
        self._at_line_start = True
        self._pending = ""
        self._has_output = False  # 本轮是否已经出过内容块；块与块之间留一个空行
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # 交互输入框在前台时（line_buffered=True），还没换行的半行不能直接 print：
        # 会立刻被 prompt_toolkit 重绘盖掉。先留在内存里，整行结束再提交到 scrollback。
        self._line_parts: list[tuple[str, str | None]] = []
        self._preview_text = ""
        self._preview_mode: str | None = None

    # ---- 终端写入（所有路径都经 self._lock 串行化） ----

    def _newline_if_needed(self) -> None:
        if self._line_buffered:
            if self._line_parts:
                self._commit_line()
            return
        if not self._at_line_start:
            self.console.print()
            self._at_line_start = True

    def _write(self, text: str, style: str | None) -> None:
        self.console.print(text, style=style, end="", highlight=False, markup=False)

    def preview_state(self) -> tuple[str, str | None]:
        """当前还没换行的半行内容及所属模式（给 prompt_toolkit bottom toolbar 预览用）。"""
        if not self._line_buffered:
            return "", None
        with self._lock:
            return self._preview_text, self._preview_mode

    def _commit_line(self) -> None:
        """把 line_buffered 的当前半行整行提交到 scrollback。"""
        keep_prefix = False
        if not self._line_parts:
            self.console.print()
        elif self._mode == "answer":
            full = "".join(chunk for chunk, _ in self._line_parts)
            prefix_style: str | None = None
            if full.startswith(f"{ANSWER_PREFIX} "):
                prefix, body = full[: len(ANSWER_PREFIX) + 1], full[len(ANSWER_PREFIX) + 1 :]
                prefix_style = ANSWER_PREFIX_STYLE
            elif full.startswith(BLOCK_INDENT):
                prefix, body = full[: len(BLOCK_INDENT)], full[len(BLOCK_INDENT) :]
            else:
                prefix, body = "", full
            styled = self._markdown.style_line(body)
            if styled is None:
                keep_prefix = bool(prefix == f"{ANSWER_PREFIX} ")
            else:
                line = Text()
                if prefix:
                    line.append(prefix, style=prefix_style)
                line.append_text(styled)
                self.console.print(line, end="\n", highlight=False)
        else:
            line = Text()
            for chunk, style in self._line_parts:
                line.append(chunk, style=style or "")
            self.console.print(line, end="\n", highlight=False)
        self._line_parts = []
        self._preview_text = ""
        self._preview_mode = None
        self._at_line_start = True
        self._prefix_pending = keep_prefix

    def _emit_buffered_chunk(self, text: str) -> None:
        """line_buffered 版 _emit_chunk：只把完整的行交给 console。"""
        mode = self._mode
        if mode == "reasoning":
            style: str | None = REASONING_STYLE
            prefix, prefix_style = "✻ 思考  ", REASONING_PREFIX_STYLE
        elif mode == "answer":
            style = ANSWER_STYLE
            prefix, prefix_style = f"{ANSWER_PREFIX} ", ANSWER_PREFIX_STYLE
        else:
            return
        pieces = text.split("\n")
        for index, piece in enumerate(pieces):
            if self._at_line_start:
                if self._prefix_pending:
                    self._line_parts.append((prefix, prefix_style))
                    self._prefix_pending = False
                    self._indent_pending = True
                    self._at_line_start = False
                elif self._indent_pending and piece:
                    self._line_parts.append((BLOCK_INDENT, None))
                    self._at_line_start = False
            if piece:
                self._line_parts.append((piece, style))
                self._at_line_start = False
            if index < len(pieces) - 1:
                self._commit_line()
        self._preview_text = "".join(chunk for chunk, _ in self._line_parts)
        self._preview_mode = mode if self._preview_text else None

    def _emit_chunk(self, text: str) -> None:
        """按当前模式打印一段文本（开头补齐角色前缀，续行补齐缩进）"""
        if self._line_buffered:
            self._emit_buffered_chunk(text)
            return
        if self._mode == "reasoning":
            style: str | None = REASONING_STYLE
            prefix, prefix_style = "✻ 思考  ", REASONING_PREFIX_STYLE
        elif self._mode == "answer":
            style = ANSWER_STYLE
            prefix, prefix_style = f"{ANSWER_PREFIX} ", ANSWER_PREFIX_STYLE
        else:
            style = None
            prefix, prefix_style = "", None
        pieces = text.split("\n")
        for index, piece in enumerate(pieces):
            if self._at_line_start:
                if self._prefix_pending:
                    self._write(prefix, prefix_style)
                    self._prefix_pending = False
                    self._indent_pending = True
                    self._at_line_start = False
                elif self._indent_pending and piece:
                    self._write(BLOCK_INDENT, None)
                    self._at_line_start = False
            if piece:
                self._write(piece, style)
                self._at_line_start = False
            if index < len(pieces) - 1:
                self._write("\n", None)
                self._at_line_start = True

    def _flush_pending(self) -> None:
        if not self._pending:
            return
        pending, self._pending = self._pending, ""
        self._emit_chunk(pending)
        self.console.file.flush()

    # ---- 平滑输出 ----

    def _ensure_ticker(self) -> None:
        if not self._smooth or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run_ticker, name="muse-stream", daemon=True)
        self._thread.start()

    def _run_ticker(self) -> None:
        last = time.monotonic()
        while not self._stop.wait(self._tick_seconds):
            now = time.monotonic()
            elapsed = now - last
            last = now
            with self._lock:
                self._pump(elapsed)

    def _pump(self, elapsed: float) -> None:
        """从 pending 取出一段打印；积压越多这一拍吐得越多，保证总延迟有上界"""
        if not self._pending:
            return
        count = max(1, math.ceil(len(self._pending) * elapsed / self._max_latency))
        chunk, self._pending = self._pending[:count], self._pending[count:]
        self._emit_chunk(chunk)
        self.console.file.flush()

    # ---- on_reasoning / on_token / on_tool 回调 ----

    def reasoning(self, text: str) -> None:
        if not self.show_reasoning:
            return
        with self._lock:
            self._ensure_ticker()
            if self._mode != "reasoning":
                self._flush_pending()
                self._newline_if_needed()
                if self._has_output:
                    self.console.print()
                self._has_output = True
                self._mode = "reasoning"
                self._prefix_pending = True
                self._indent_pending = False
                self._at_line_start = True
            self._pending += text
            if not self._smooth:
                # 不开平滑输出时收到即打印，不能只堆在 pending 里等 close。
                self._flush_pending()

    def token(self, text: str) -> None:
        with self._lock:
            self.printed = True
            self._ensure_ticker()
            if self._mode != "answer":
                self._flush_pending()
                self._newline_if_needed()
                if self._has_output:
                    self.console.print()
                self._has_output = True
                self._mode = "answer"
                self._markdown.reset()
                self._prefix_pending = True
                self._indent_pending = False
                self._at_line_start = True
            self._pending += text
            if not self._smooth:
                self._flush_pending()

    def tool(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._flush_pending()
            self._newline_if_needed()
            if event["event"] == "tool_start":
                if self._has_output:
                    self.console.print()
                self._has_output = True
            self._mode = None
            self._preview_mode = None
            self._preview_text = ""
            ms = event.get("latency_ms")
            duration = f"  ({ms} ms)" if isinstance(ms, (int, float)) else ""
            if event["event"] == "tool_start":
                raw_args = event.get("arguments")
                if isinstance(raw_args, str):
                    args = _preview(raw_args.strip(), 200)
                elif raw_args in (None, {}):
                    args = ""
                else:
                    args = _preview(str(raw_args), 200)
                if args in {"{}", "null"}:
                    args = ""
                line = Text()
                line.append("  ")
                line.append("⏺", style=TOOL_STYLE)
                line.append("  ")
                line.append(str(event["name"]), style=TOOL_NAME_STYLE)
                if args:
                    line.append("  ")
                    line.append(args, style=TOOL_ARGS_STYLE)
                self.console.print(line, highlight=False)
            else:
                line = Text()
                line.append("  ")
                if event.get("ok"):
                    line.append("⎿", style=TOOL_OK_STYLE)
                    line.append("  ")
                    line.append(_preview(event.get("content", "")))
                else:
                    line.append("⎿  失败", style=TOOL_FAIL_STYLE)
                    line.append("  ")
                    line.append(
                        _preview(event.get("error", "") or "未知错误"), style="red"
                    )
                if duration:
                    line.append(duration, style=MUTED_STYLE)
                self.console.print(line, highlight=False)

    def steer(self, text: str) -> None:
        """用户在当前任务运行中补充了一条消息时的提示。"""
        with self._lock:
            self._flush_pending()
            self._newline_if_needed()
            self._mode = None
            self._preview_mode = None
            self._preview_text = ""
            line = Text()
            line.append("  ")
            line.append("↳ 收到补充", style=ACCENT_STYLE)
            line.append("  ")
            line.append(_preview(text, 160))
            line.append("  （会在当前任务中继续处理）", style=MUTED_STYLE)
            self.console.print(line, highlight=False)

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        with self._lock:
            self._flush_pending()
            self._newline_if_needed()

    def say(self, text: str) -> None:
        """非流式兜底输出（例如错误提示）"""
        with self._lock:
            self._flush_pending()
            self._newline_if_needed()
            if self._has_output:
                self.console.print()
            self._has_output = True
            self._mode = "answer"
            self._markdown.reset()
            self._prefix_pending = True
            self._indent_pending = False
            self._at_line_start = True
            self._emit_chunk(text)
            self._flush_pending()
            self.console.file.flush()


def _start_stdin_reader(inbox: SteeringInbox) -> threading.Thread:
    """后台逐行读取 stdin；主线程因此可以在 Agent 运行时也收到新消息。"""

    def _read() -> None:
        try:
            while True:
                line = sys.stdin.readline()
                if line == "":
                    break
                inbox.put(line)
        except Exception:
            pass
        finally:
            inbox.close()

    thread = threading.Thread(target=_read, name="muse-input", daemon=True)
    thread.start()
    return thread


def _print_sessions() -> None:
    entries = list_sessions()
    if not entries:
        print("还没有保存的会话。")
        return
    print("会话：")
    for entry in entries:
        preview = f" · {entry['preview']}" if entry["preview"] else ""
        print(
            f"  {entry['id']}  ·  {entry['messages']} 条消息"
            f" ·  {entry['updated_at']}{preview}"
        )


def _run_plain(args: argparse.Namespace, session_id: str) -> None:
    """不接管终端的旧 REPL（--plain 或 stdin/stdout 不是 TTY 时使用）。"""
    state = load_session(session_id)
    history = [m for m in state["messages"] if m["role"] != "system"]
    summary: str = state["summary"]
    recorder = EpisodeRecorder(scope="default")
    open_episode = recorder.get_open_episode(session_id)
    episode_id: str | None = open_episode.id if open_episode else None

    messages: list[dict[str, Any]] = [{"role": "system", "content": ""}]
    messages += history
    first = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    messages[0] = {"role": "system", "content": build_system_prompt(str(first))}
    tip = "，1 段摘要" if summary else ""
    # 显式忽略 NO_COLOR：有些终端/工具链会注入 NO_COLOR，导致整个界面退化成白色
    console = Console(highlight=False, no_color=False)
    console.print(
        f"[dim]Muse 已启动 · 会话 [bold]{escape(session_id)}[/bold]"
        f" · 载入 {len(history)} 条历史{escape(tip)}"
        f" · 输入 [bold]exit[/]/[bold]quit[/] 退出[/]"
    )
    if args.new is not None:
        console.print(f"[dim]已新建会话 {escape(session_id)}。[/]")
    if sys.stdin.isatty():
        console.print(f"[dim]运行中可以直接输入新消息，我会在当前任务里继续处理（不必等回答结束）。[/]")

    if not args.no_memory_worker:
        # 启动时只做一次有界的追赶，不启动定时器。任何失败都会落回 durable job，
        # 下次启动/退出或手动执行 `muse-memory-worker` 时继续。
        def _catch_up_memory() -> None:
            try:
                from muse.memory.ingest.worker import build_memory_worker

                build_memory_worker(store=recorder.store).drain(
                    scope="default", max_jobs=1
                )
            except Exception:
                pass

        threading.Thread(target=_catch_up_memory, name="muse-memory-catchup", daemon=True).start()

    inbox = SteeringInbox()
    _start_stdin_reader(inbox)
    quit_requested = threading.Event()

    def _drain_for_agent() -> list[str]:
        """把队列交给 Agent 前，先截下退出指令。"""
        accepted: list[str] = []
        for raw in inbox.drain():
            text = raw.strip()
            if not text:
                continue
            if text.lower() in {"exit", "quit"}:
                quit_requested.set()
                continue
            accepted.append(text)
        return accepted

    try:
        while True:
            # 先把运行结束时已经到达的补充消息接进来，不把它误当成下一局。
            user = (inbox.take_nowait() or "").strip()
            if not user:
                console.print()
                _print_input_rule(console)
                sys.stdout.write("> ")
                sys.stdout.flush()
                raw = inbox.get()
                if raw is None:
                    _print_input_rule(console)
                    break
                user = raw.strip()
                _print_input_rule(console)
            if user.lower() in {"exit", "quit"}:
                break
            if not user:
                continue

            if episode_id is None:
                episode_id = recorder.ensure_open_episode(session_id).id
            recorder.append_message(episode_id, "user", user)
            messages.append({"role": "user", "content": user})
            run_start = len(messages)
            # 记忆是动态的：每轮用户输入后重新召回，而不是启动时固化
            messages[0] = {"role": "system", "content": build_system_prompt(user)}

            renderer = ConsoleRenderer(
                show_reasoning=not args.hide_thinking,
                console=console,
                smooth=not args.no_smooth,
            )
            cancel_event = threading.Event()
            try:
                result = run_agent(
                    messages,
                    summary,
                    on_token=renderer.token,
                    on_reasoning=renderer.reasoning,
                    on_tool=renderer.tool,
                    steering_inbox=_drain_for_agent,
                    on_steer=renderer.steer,
                    tool_gate=interactive_tool_gate(),
                    cancel_event=cancel_event,
                )
            except KeyboardInterrupt:
                # Ctrl+C 先通知正在运行的工具（run_command 会据此终止整棵子进程树），
                # 再保存会话退出；否则工具线程里的命令会继续跑到超时。
                cancel_event.set()
                renderer.close()
                renderer.say("已中断当前运行，保留了已进行的对话。")
                # 本轮被中断时没有新结果，保留上一份已成功生成的摘要。
                if messages[run_start:]:
                    recorder.record_messages(episode_id, messages[run_start:])
                save_session(messages, summary, session_id=session_id)
                break
            renderer.close()
            if messages[run_start:]:
                recorder.record_messages(episode_id, messages[run_start:])
            # 摘要必须由调用方接住。字符串不可变，run_agent 内部改的那份传不出来
            summary = result.summary
            if renderer.printed:
                if result.reason != "final_answer" and result.reply:
                    renderer.say(result.reply)
            else:
                renderer.say(result.reply)
            save_session(messages, summary, session_id=session_id)
            console.print()
            if quit_requested.is_set():
                break
    except KeyboardInterrupt:
        console.print()
        _print_input_rule(console)
    finally:
        inbox.close()
        if episode_id is not None:
            try:
                recorder.seal_episode(episode_id)
            except Exception:
                pass
        if episode_id is not None and not args.no_memory_worker:
            # 会话结束是抽取触发器；只处理一项，积压留给下次启动或手动 worker。
            try:
                from muse.memory.ingest.worker import build_memory_worker

                build_memory_worker(store=recorder.store).drain(
                    scope="default", max_jobs=1
                )
            except Exception:
                pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="muse", description="Muse personal agent")
    parser.add_argument("--hide-thinking", action="store_true", help="不显示模型的思考过程")
    parser.add_argument("--no-smooth", action="store_true", help="关闭平滑输出，收到即打印")
    parser.add_argument(
        "--no-memory-worker",
        action="store_true",
        help="不自动处理待抽取的长期记忆任务",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="使用旧版纯文本 REPL（不接管终端按键）",
    )
    parser.add_argument(
        "-s", "--session",
        default="default",
        metavar="ID",
        help="继续指定会话（默认 default）",
    )
    parser.add_argument(
        "--new",
        nargs="?",
        const="",
        default=None,
        metavar="ID",
        help="新建会话；不给 ID 会自动生成",
    )
    parser.add_argument(
        "--list-sessions",
        action="store_true",
        help="列出已保存的会话后退出",
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    try:
        if args.new is not None:
            session_id = normalize_session_id(args.new) if args.new else new_session_id()
            if session_exists(session_id):
                parser.error(
                    f"会话已存在：{session_id}；用 --session {session_id} 继续，或换一个 ID"
                )
        else:
            session_id = normalize_session_id(args.session)
    except ValueError as exc:
        parser.error(str(exc))

    if args.list_sessions:
        _print_sessions()
        return

    if args.new is not None:
        # 启动参数 --new 和 /new 命令保持一致：先落一个空会话文件，
        # 这样不发送消息直接退出，它也会出现在 --list-sessions 里。
        save_session([], "", session_id=session_id)

    interactive = (
        not args.plain
        and sys.stdin.isatty()
        and sys.stdout.isatty()
    )
    if interactive:
        # prompt_toolkit 只在真实终端中需要；管道/测试模式继续走纯文本 REPL。
        from muse.app.chat import run_chat

        run_chat(args, session_id)
        return

    _run_plain(args, session_id)


if __name__ == '__main__':
    main()
