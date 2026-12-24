"""Muse 的原生终端对话界面（inline CLI）。

设计参考 Claude Code 一类 Coding Agent CLI：
- **不接管终端**：没有 alt-screen、没有全屏面板、没有自己铺底色。回答按行软换行
  写进终端原生 scrollback，拖动窗口时由终端重新折行；滚轮、鼠标选中、Ctrl+C
  复制选区都还是终端自己的行为。
- **输入框常驻底部**：由 prompt_toolkit 画在回答下方。空闲时 Enter 发新消息，
  Shift+Enter 换行；运行中也可以直接输入普通文字，会放进 SteeringInbox
  在安全点补充给 Agent。
- **主题**：淡紫（#c9a5ff）只做焦点，正文是柔和淡紫白；回答按轻量 Markdown
  渲染（标题、加粗、inline code、代码块、列表、引用），思考与元信息用灰紫；
  用户消息块用深灰底 + 白字，没有全屏背景。输入框使用块状光标、无占位文字。
- 思考、回答、工具调用由 cli.ConsoleRenderer 输出；交互模式使用 line_buffered：
  还没换行的半行不会直接写到终端（否则会被 prompt_toolkit 重绘盖掉），而是在
  底部 toolbar 实时预览，整行结束再提交进 scrollback（写完后不可变）。
- `/help`、`/status`、`/sessions`、`/new`、`/resume`、`/rename`、`/export`、
  `/stop`、`/exit` 都是本地命令，不发给模型。
- `--plain` 或非 TTY 仍走 cli._run_plain 的纸带式输出。
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from prompt_toolkit import PromptSession
from prompt_toolkit.application.current import get_app
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.cursor_shapes import CursorShape
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings, KeyPress
from prompt_toolkit.layout.containers import FloatContainer
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.patch_stdout import StdoutProxy
from prompt_toolkit.shortcuts import CompleteStyle
from prompt_toolkit.styles import Style as PromptStyle
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.keys import Keys
from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from muse.app.cli import (
    ACCENT_STYLE,
    ANSWER_STYLE,
    ConsoleRenderer,
    MUTED_STYLE,
    format_answer_lines,
)
from muse.app.open_loop_runtime import OpenLoopRuntime, OpenLoopRuntimeResult
from muse.config import CONFIG, DATA_DIR, LLM_MODEL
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
from muse.core.steering import SteeringInbox
from muse.memory.episodes import EpisodeRecorder
from muse.persona.muse import build_system_prompt

COMMANDS: tuple[tuple[str, str], ...] = (
    ("/help", "显示命令帮助"),
    ("/status", "查看会话、token 和运行状态"),
    ("/loops", "持续跟进：确认承诺、反馈、审批、回看决策依据"),
    ("/sessions", "列出历史会话"),
    ("/new", "新建会话"),
    ("/resume", "继续已有会话"),
    ("/rename", "重命名当前会话"),
    ("/thinking", "切换思考过程显示"),
    ("/retry", "把上一条消息填回输入框，编辑后再发送"),
    ("/delete", "删除历史会话"),
    ("/export", "导出为 Markdown"),
    ("/stop", "停止正在运行的任务"),
    ("/exit", "退出 Muse"),
)

COMMAND_DESCRIPTIONS = dict(COMMANDS)
# 菜单选中这些命令时，Enter 只把命令填进输入框，参数由用户接着补。
PARAMETERIZED_COMMANDS = frozenset(
    {"/new", "/resume", "/rename", "/thinking", "/delete", "/export", "/loops"}
)

HELP_TEXT = """Muse 命令
  /help                 显示这份帮助
  /status               查看会话、token 和运行状态
  /loops [子命令]       持续跟进：确认承诺、反馈、审批、回看决策依据
  /sessions             列出历史会话
  /new [会话id]         新建会话（不给 id 会自动生成）
  /resume <会话id>      继续已有会话
  /rename <新会话id>    重命名当前会话
  /thinking [on|off]    切换思考过程显示（默认开启）
  /retry                回退上一轮，把上一条消息填回输入框编辑后再发送
  /delete <会话id>      删除历史会话（随后按 Enter 或 y 确认）
  /export [路径]        导出为 Markdown（也支持目录）
  /stop                 停止正在运行的任务
  /exit                 退出
"""

HISTORY_LIMIT = 200
HISTORY_REPLAY_LIMIT = 30
SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
SPINNER_FRAME_SECONDS = 0.09
PROMPT_REFRESH_SECONDS = 0.05
CTRL_C_WINDOW_SECONDS = 1.5
USER_BLOCK_STYLE = "white on grey23"
CURSOR_COLOR = "#e8dfff"  # 与回答正文一致的柔白淡紫，覆盖终端主题里的默认光标色
DELETE_CONFIRM_SECONDS = 30.0


# ---------------------------------------------------------------------------
# prompt_toolkit：样式、补全、PromptSession
# ---------------------------------------------------------------------------


def build_prompt_style(no_color: bool | None = None) -> PromptStyle:
    """prompt_toolkit 样式：淡紫强调色 + ANSI 转义/默认前景；默认尊重 NO_COLOR。"""
    use_color = (not os.environ.get("NO_COLOR")) if no_color is None else not no_color

    def c(name: str) -> str:
        return name if use_color else ""

    def join(*parts: str) -> str:
        return " ".join(part for part in parts if part)

    default_bg = "bg:ansidefault"
    menu = "completion-menu.completion"
    menu_meta = "completion-menu.meta.completion"
    # 主内容保持终端默认前景；层级靠亮度而不是高饱和色。选中的命令只反色，
    # 在深色、浅色终端里都不会出现「蓝底白字」的刺眼块。
    selected_menu = "reverse bold" if use_color else f"{default_bg} reverse bold"
    # 父类 meta 的 ansibrightblack 会被子类继承；显式写回终端默认前景，
    # 让选中行的命令与说明在反色里是同一种反白效果。
    selected_meta = "fg:ansidefault reverse" if use_color else f"{default_bg} reverse"
    rules = {
        "": "",
        # message 上的 class:prompt 会套到 message 的每个片段上（含上方分隔线），
        # 所以这里保持中性，具体样式交给 prompt.chevron 等子类。
        "prompt": "",
        "prompt.chevron": join(c(ACCENT_STYLE), "bold" if use_color else ""),
        "prompt.continuation": c(ACCENT_STYLE),
        "rule": c(ACCENT_STYLE),
        "bottom-toolbar": f"{default_bg} noreverse",
        "bottom-toolbar.text": default_bg,
        "hud.rule": c(ACCENT_STYLE),
        "hud.model": c(ACCENT_STYLE),
        "hud.session": c(ACCENT_STYLE),
        "hud.muted": c("ansibrightblack"),
        "hud.hint": "",  # 终端默认前景色：浅色/深色主题都能读
        "hud.tokens": c(ACCENT_STYLE),
        "hud.info": c(ACCENT_STYLE),
        "hud.confirm": join(c(ACCENT_STYLE), "bold" if use_color else ""),
        "toolbar.spinner": join(c(ACCENT_STYLE), "bold"),
        "toolbar.status": join("", "bold" if use_color else ""),
        "toolbar.preview": "",
        "toolbar.reasoning": join(c(MUTED_STYLE), "italic" if use_color else ""),
        "toolbar.sep": c(MUTED_STYLE),
        # 命令面板：像 Claude Code 一样干净——未选中行终端默认前景、说明用可读的灰紫；
        # 选中行只有文字变成淡紫，不铺整行底带也不加粗。
        "slash.marker": c(ACCENT_STYLE),
        "slash.command": "",
        "slash.command.current": c(ACCENT_STYLE),
        "slash.desc": c(MUTED_STYLE),
        "slash.desc.current": c("#b7a7d6"),
        "slash.hint": c(MUTED_STYLE),
        # 清掉 prompt_toolkit 默认的灰底，只保留命令名 + 暗色说明；
        # 选中行用反色（而不是高饱和蓝底白字），深色/浅色主题都能读。
        "completion-menu": default_bg,
        menu: f"{default_bg} bold",
        f"{menu}.current": selected_menu,
        menu_meta: f"{default_bg} {c(ACCENT_STYLE)}".strip(),
        f"{menu_meta}.current": selected_meta,
        "completion-menu.multi-column-meta": f"{default_bg} {c(ACCENT_STYLE)}".strip(),
        f"{menu} fuzzymatch.outside": default_bg,
        f"{menu} fuzzymatch.inside": "bold",
        f"{menu} fuzzymatch.inside.character": "bold",
        f"{menu}.current fuzzymatch.outside": selected_menu,
        f"{menu}.current fuzzymatch.inside": selected_menu,
        f"{menu}.current fuzzymatch.inside.character": selected_menu,
        "scrollbar.background": default_bg,
        "scrollbar.button": c("ansibrightblack"),
        "auto-suggestion": c("ansibrightblack"),
    }
    return PromptStyle.from_dict(rules)


class SlashCompleter(Completer):
    """/ 开头时弹出命令名 + 一行说明（两列，无灰底）；命令名后自动补空格。"""

    def get_completions(self, document: Document, complete_event: Any) -> Iterator[Completion]:
        before = document.text_before_cursor
        if not before.startswith("/") or "\n" in before:
            return
        if any(ch.isspace() for ch in before):
            return
        prefix = before.lower()
        for command, description in COMMANDS:
            if not command.startswith(prefix) or command == prefix:
                continue
            yield Completion(
                command + " ",
                start_position=-len(before),
                display=command,
                display_meta=description,
            )


class _MusePromptSession(PromptSession):
    """PromptSession 小改动：把自带浮动菜单换成 toolbar 里的命令面板。

    prompt_toolkit 默认的 CompletionsMenu 是贴着光标浮出来的小窗口：它从光标
    x 坐标开始而不是贴着输入框左缘，宽度只跟文字走，选中行还是整块反色，看起来
    像另一个软件的东西。这里摘掉浮动菜单（MuseChat._toolbar 会自己画列表），
    同时不再让输入缓冲为根本用不到的浮动菜单预留 8 行空白。
    """

    def _create_layout(self) -> Any:
        layout = super()._create_layout()
        # 输入框窗口默认会吃掉布局里多出来的所有高度，把下方 toolbar 顶到
        # 最小可用区域的底部——终端里就表现为「输入行和菜单/提示之间一大片
        # 空白」。让它只占自己内容的真实高度，toolbar 才会紧贴输入框。
        default_window = getattr(layout, "current_window", None)
        if default_window is not None:
            default_window.dont_extend_height = Condition(lambda: True)
        stack: list[Any] = [layout.container]
        seen: set[int] = set()
        while stack:
            node = stack.pop()
            if node is None or id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, FloatContainer):
                node.floats = [
                    fl
                    for fl in node.floats
                    if type(fl.content).__name__
                    not in {"CompletionsMenu", "MultiColumnCompletionsMenu"}
                ]
            children = getattr(node, "children", None)
            if isinstance(children, (list, tuple)):
                stack.extend(children)
            for attr in ("content", "alternative_content"):
                child = getattr(node, attr, None)
                if child is not None and child is not node:
                    stack.append(child)
        return layout

    def _get_default_buffer_control_height(self) -> Dimension:  # noqa: SLF001
        # 菜单已经移到底部 toolbar；输入区只占自己的真实行数。
        return Dimension()


# ---- Windows：Shift+Enter 换行 ------------------------------------------------
#
# prompt_toolkit 3.0 在 Windows 上默认把读控制台的工作交给
# Vt100ConsoleInputReader。它只会解析 ANSI 序列，而普通终端里的
# Shift+Enter 与 Enter 往往发的是同一个 "\r"，到了这一层已经无法区分。
#
# 这里换回 Win32 键盘事件读取：ReadConsoleInputW 的记录带 ControlKeyState，
# 可以看出 Shift。Windows Terminal 较旧的版本连修饰状态都不放进控制台事件，
# 所以再加一层「物理 Shift 是否按下」的兜底。读键盘事件需要关掉 VT 输入模式；
# 输出侧的 VT 序列（颜色、光标移动）不受影响。

_WIN_SHIFT_PRESSED = 0x0010
_WIN_ALT_PRESSED = 0x0002 | 0x0001
_WIN_CTRL_PRESSED = 0x0004 | 0x0008


def _shift_is_physically_down() -> bool:
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x10) & 0x8000)
    except Exception:
        return False


def _shift_enter_requested(event: Any) -> bool:
    """这个 Win32 KEY_EVENT_RECORD 是否应该按 Shift+Enter 换行处理。"""
    if getattr(event, "VirtualKeyCode", None) != 0x0D:
        return False
    record = getattr(event, "uChar", None)
    char = getattr(record, "UnicodeChar", "")
    if char not in ("\r", "\n"):
        return False
    state = int(getattr(event, "ControlKeyState", 0) or 0)
    if state & (_WIN_ALT_PRESSED | _WIN_CTRL_PRESSED):
        return False
    if state & _WIN_SHIFT_PRESSED:
        return True
    return _shift_is_physically_down()


if sys.platform == "win32":
    from prompt_toolkit.input.win32 import ConsoleInputReader, Win32Input

    class _ShiftEnterConsoleReader(ConsoleInputReader):  # type: ignore[misc,no-redef]
        """原样保留 ConsoleInputReader 的所有映射，只把 Shift+Enter 变成换行键。"""

        def _event_to_key_presses(self, ev: Any) -> list[KeyPress]:
            if _shift_enter_requested(ev):
                # 走与 Ctrl+J 相同的多行换行绑定，绕开 Enter 的提交逻辑。
                return [KeyPress(Keys.ControlJ, "\r")]
            return super()._event_to_key_presses(ev)

    def _build_win32_input() -> Any | None:
        try:
            inp = Win32Input()
            reader = _ShiftEnterConsoleReader()  # type: ignore[has-type]
        except Exception:
            return None
        old = getattr(inp, "console_input_reader", None)
        try:
            if old is not None:
                old.close()
        except Exception:
            pass
        inp.console_input_reader = reader
        inp._use_virtual_terminal_input = False  # noqa: SLF001
        return inp

else:

    def _build_win32_input() -> Any | None:
        return None


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _display_width(text: str) -> int:
    return sum(max(0, get_cwidth(ch)) for ch in text)


def _trim_tail(text: str, budget: int) -> str:
    """从头部裁到显示宽度不超过 budget（中文占两格），前面加 …。"""
    if budget <= 0:
        return ""
    if _display_width(text) <= budget:
        return text
    if budget == 1:
        return "…"
    used = 1
    chars: list[str] = []
    for ch in reversed(text):
        width = max(0, get_cwidth(ch))
        if used + width > budget:
            break
        chars.append(ch)
        used += width
    return "…" + "".join(reversed(chars))


def _truncate_text(text: str, budget: int) -> str:
    """从尾部裁到显示宽度不超过 budget（中文占两格），末尾补 …。"""
    if budget <= 0:
        return ""
    if _display_width(text) <= budget:
        return text
    if budget == 1:
        return "…"
    used = 0
    chars: list[str] = []
    for ch in text:
        width = max(0, get_cwidth(ch))
        if used + width > budget - 1:
            break
        chars.append(ch)
        used += width
    return "".join(chars) + "…"


def _history_path() -> Path:
    return Path(DATA_DIR) / "cli_history.jsonl"


def _load_history_entries() -> list[str]:
    path = _history_path()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    values: list[str] = []
    for line in lines:
        try:
            value = json.loads(line)
        except Exception:
            continue
        if isinstance(value, str) and value.strip():
            values.append(value)
    return values[-HISTORY_LIMIT:]


def _remember_history(text: str) -> None:
    """写盘去重：内容同最后一条时不重复写。输入框里的 ↑ 历史由 prompt_toolkit 自己加。"""
    text = text.strip()
    if not text:
        return
    entries = _load_history_entries()
    if entries and entries[-1] == text:
        return
    entries.append(text)
    entries = entries[-HISTORY_LIMIT:]
    try:
        path = _history_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(text, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _parse_command(text: str) -> tuple[str, str]:
    stripped = text.strip()
    if not stripped.startswith("/"):
        return "", stripped
    parts = stripped.split(maxsplit=1)
    return parts[0].lower(), parts[1].strip() if len(parts) > 1 else ""


def _render_transcript(session_id: str, messages: list[dict[str, Any]], summary: str = "") -> str:
    lines = [
        "# Muse 对话导出",
        "",
        f"- 会话：{session_id}",
        f"- 导出时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
    ]
    if summary:
        lines += ["## 摘要", "", summary, ""]
    labels = {"user": "你", "assistant": "Muse", "tool": "工具"}
    for message in messages:
        role = message.get("role")
        if role not in labels:
            continue
        content = message.get("content")
        if not content:
            continue
        lines += [f"## {labels[role]}", "", str(content), ""]
    return "\n".join(lines).rstrip() + "\n"


@contextmanager
def _stdout_above_prompt() -> Iterator[None]:
    """让后台线程的 console 输出安全地写到 prompt_toolkit 输入框上方。

    只替换 sys.stdout / sys.stderr；prompt_toolkit 自己的输出走 app_session 建好的
    output（sys.__stdout__），不经过这里。sleep_between_writes 调小到 30ms，流式
    输出更跟手。退出时先把 sys.stdout/stderr 还原再 close，避免循环内阻塞。
    """
    proxy = StdoutProxy(raw=True, sleep_between_writes=0.03)
    original_out, original_err = sys.stdout, sys.stderr
    sys.stdout = proxy  # type: ignore[assignment]
    sys.stderr = proxy  # type: ignore[assignment]
    try:
        yield
    finally:
        sys.stdout, sys.stderr = original_out, original_err
        try:
            proxy.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 对话控制器
# ---------------------------------------------------------------------------


def _reflowed_cursor_rows(screen: Any, has_style: Any, cursor: tuple[int, int], columns: int) -> int:
    """把上次渲染的屏幕按新列宽「重折行」后，光标距屏幕顶部的行数。

    Windows Terminal 等终端在窗口变窄时会把已经画出的满宽行重新折成两行；
    prompt_toolkit 缓存的 `_cursor_pos.y` 仍是旧宽度下的行数，直接 erase 会少上移，
    留下幽灵行并把输入框一路顶下去。只计算真正写出过内容的列（和 prompt_toolkit
    自己的 get_max_column_index 一致：无样式空格不会写到终端）。
    """
    rows = 0
    widths = has_style or {}
    for y in range(min(cursor[1], screen.height)):
        row = screen.data_buffer.get(y, {})
        last = 0
        for x, cell in row.items():
            if cell.char != " " or widths.get(cell.style, False):
                last = max(last, x + 1)
        rows += max(1, -(-last // columns))
    rows += cursor[0] // columns
    return rows


def _install_reflow_resize_handler(app: Any) -> None:
    """让 resize 时的 erase 以「重折行后」的顶部为目标（Windows Terminal 修复）。"""
    if getattr(app, "_muse_reflow_resize_hooked", False):
        return

    original = app._on_resize

    def on_resize() -> None:
        try:
            renderer = app.renderer
            size = app.output.get_size()
            last = renderer._last_size
            screen = renderer._last_screen
            if (
                screen is not None
                and last is not None
                and not renderer.full_screen
                and size.columns != last.columns
            ):
                cursor = renderer._cursor_pos
                reflowed = _reflowed_cursor_rows(
                    screen, renderer._style_string_has_style, (cursor.x, cursor.y), size.columns
                )
                if reflowed != cursor.y:
                    renderer._cursor_pos = cursor._replace(y=reflowed)
        except Exception:
            # resize 绝不能因为探测失败把界面弄崩；退回 prompt_toolkit 原逻辑。
            pass
        original()

    app._on_resize = on_resize
    app._muse_reflow_resize_hooked = True


class MuseChat:
    """对话状态与命令处理；输入由 prompt_toolkit 提供，输出由 ConsoleRenderer 提供。"""

    def __init__(
        self,
        args: Any,
        session_id: str,
        *,
        console: Console | None = None,
        recorder: EpisodeRecorder | None = None,
        prompt_session: Any | None = None,
        open_loops: OpenLoopRuntime | None = None,
    ) -> None:
        self.args = args
        self.show_thinking = not getattr(args, "hide_thinking", False)
        self.session_id = normalize_session_id(session_id)
        self.recorder = recorder or EpisodeRecorder(scope="default")
        self.inbox = SteeringInbox()
        self.messages: list[dict[str, Any]] = []
        self.summary = ""
        self.episode_id: str | None = None
        self.busy = False
        self.tokens = 0
        self.last_reason = ""

        self._turn_task: asyncio.Task[None] | None = None
        self._cancel_event: threading.Event | None = None
        self._renderer: ConsoleRenderer | None = None
        self._started_at = 0.0
        self._quit_after_turn = False
        self._exiting = False
        self._cleaned = False
        self._last_ctrl_c = 0.0
        self._prompt_session: _MusePromptSession | None = prompt_session
        self._menu_was_open = False
        self._menu_state: Any | None = None
        self._menu_selected = 0
        self._last_turn: dict[str, Any] | None = None
        self._pending_delete: tuple[str, float] | None = None
        self._retry_pending: dict[str, Any] | None = None
        self._prefill: str | None = None
        self._tick_task: asyncio.Task[None] | None = None
        self._open_loop_error_reported = False

        self._style = build_prompt_style()
        self._history = InMemoryHistory()
        for entry in _load_history_entries():
            self._history.append_string(entry)

        if console is None:
            # 不传 width：让 Rich 用终端当前宽度输出，并允许终端对长段落
            # 做软换行（soft_wrap）。窗口 resize 时终端会重新折行已有文本；
            # 若在这里用 get_terminal_size 钉死宽度，旧内容不会再跟着变。
            console = Console(highlight=False, soft_wrap=True)
        self.console = console
        # 显式传入主要用于运行层测试；默认仅在真实对话运行（非 --no-memory-worker）
        # 且配置开启时创建。没有 store 的测试替身不会意外触达磁盘。
        self.open_loops: OpenLoopRuntime | None = None
        if open_loops is not None:
            self.open_loops = open_loops
        elif not getattr(args, "no_memory_worker", False) and CONFIG.memory.open_loops.enabled:
            store = getattr(self.recorder, "store", None)
            if store is not None:
                try:
                    self.open_loops = OpenLoopRuntime(
                        store, scope=getattr(self.recorder, "scope", "default")
                    )
                except Exception:
                    self.open_loops = None
        self._load_session_state()

    # ---- 会话与历史 ----

    def _load_session_state(self) -> None:
        state = load_session(self.session_id)
        history = [m for m in state["messages"] if m.get("role") != "system"]
        self.messages = [{"role": "system", "content": ""}] + history
        first = next(
            (m["content"] for m in reversed(history) if m.get("role") == "user"),
            "",
        )
        self.messages[0] = {"role": "system", "content": build_system_prompt(str(first))}
        self.summary = state["summary"]
        open_episode = self.recorder.get_open_episode(self.session_id)
        self.episode_id = open_episode.id if open_episode else None
        self.busy = False
        self.tokens = 0
        self.last_reason = ""
        self._last_turn = None
        self._pending_delete = None
        self._retry_pending = None
        self._prefill = None

    def _save_current_session(self) -> None:
        save_session(self.messages, self.summary, session_id=self.session_id)

    def _finalize_current_episode(self) -> None:
        if self.episode_id is None:
            return
        try:
            self.recorder.seal_episode(self.episode_id)
        except Exception:
            pass
        self.episode_id = None

    def _switch_session(self, session_id: str) -> None:
        self._save_current_session()
        self._finalize_current_episode()
        self.session_id = normalize_session_id(session_id)
        self._load_session_state()

    # ---- 输出 ----

    def _note(self, text: str) -> None:
        """系统提示：dim 弱化显示，和正文、强调色内容区分开。"""
        self.console.print(text, style=MUTED_STYLE, highlight=False, markup=False)

    def _print_view(self, view: Text) -> None:
        """打印命令的结构化输出块：与上文留一行，并保留各层级的配色。"""
        self.console.print()
        self.console.print(view, highlight=False, markup=False)

    def _user_block_text(self, content: str) -> Text:
        """Claude 风格的整行灰底用户消息块（第一行 ❯，续行两个空格）。"""
        width = max(20, self._terminal_columns() - 1)
        block = Text()
        for index, text_line in enumerate(content.split("\n")):
            if index:
                block.append("\n")
            body = ("❯ " if index == 0 else "  ") + text_line
            block.append(body + " " * max(0, width - cell_len(body)), style=USER_BLOCK_STYLE)
        return block

    def _print_user_block(self, content: str) -> None:
        """把刚提交的消息留在 scrollback 里；上方空一行，和上一条回答分开。"""
        self.console.print()
        self.console.print(self._user_block_text(content), highlight=False, soft_wrap=True)

    def print_banner(self) -> None:
        history = [m for m in self.messages[1:] if m.get("content")]
        # 三行轻量头部：品牌 + 会话信息 + 位置/帮助。没有外框、没有底色，
        # 主标题亮、其余信息暗，视觉上只有「Muse」一行。
        width = self._terminal_columns()
        title = Text()
        title.append("✻ ", style=ACCENT_STYLE)
        title.append("Muse", style="bold")
        title.append("  ·  本地个人 Agent", style=MUTED_STYLE)
        self.console.print(title, highlight=False)
        self.console.print(
            f"{LLM_MODEL}  ·  {self.session_id}  ·  {len(history)} 条历史",
            style=MUTED_STYLE,
            highlight=False,
            markup=False,
        )
        # CWD 很长时只裁路径，保留 /help 入口；窄窗口里头部也不折行。
        cwd = str(Path.cwd())
        for suffix in (
            "  ·  /help 查看命令  ·  / 弹出命令菜单",
            "  ·  /help 查看命令",
            "",
        ):
            budget = width - _display_width(suffix)
            if budget >= min(24, _display_width(cwd)):
                break
        if _display_width(cwd) > budget:
            cwd = _trim_tail(cwd, max(4, budget))
        self.console.print(
            f"{cwd}{suffix}",
            style=MUTED_STYLE,
            highlight=False,
            markup=False,
        )
        if getattr(self.args, "new", None) is not None:
            self._note(f"已新建会话 {self.session_id}。")
        self._replay_history()

    def _replay_history(self) -> None:
        history = [m for m in self.messages[1:] if m.get("content")]
        if not history:
            return
        shown = history[-HISTORY_REPLAY_LIMIT:]
        if len(history) > len(shown):
            self._note(f"… 省略更早的 {len(history) - len(shown)} 条消息（/export 可导出全文）")
        printed = 0
        for message in shown:
            role = message.get("role")
            content = str(message.get("content") or "")
            if not content:
                continue
            if role not in ("user", "assistant"):
                # tool 消息属于上一条 assistant 的执行细节，载入历史时保持安静。
                continue
            if printed:
                self.console.print()
            if role == "user":
                self.console.print(
                    self._user_block_text(content), highlight=False, soft_wrap=True
                )
            elif role == "assistant":
                for line in format_answer_lines(content):
                    self.console.print(line, highlight=False)
            printed += 1

    # ---- prompt_toolkit 会话 ----

    def _continuation(self, width: int, line_number: int, wrap_count: int) -> FormattedText:
        return FormattedText([("class:prompt.continuation", " " * max(1, width))])

    def _preview(self) -> tuple[str, str | None]:
        renderer = self._renderer
        if renderer is None:
            return "", None
        try:
            return renderer.preview_state()
        except Exception:
            return "", None

    def _terminal_columns(self) -> int:
        try:
            app = get_app()
            # 没有 prompt_toolkit 应用在跑时 get_app() 也会返回一个 dummy 应用
            # （输出是 80 列的 DummyOutput）。这种时候以 console 的宽度为准。
            if app.is_running:
                width = app.output.get_size().columns
                if width > 0:
                    return width
        except Exception:
            pass
        return max(1, self.console.width)

    def _terminal_rows(self) -> int:
        try:
            app = get_app()
            if app.is_running:
                rows = app.output.get_size().rows
                if rows > 0:
                    return rows
        except Exception:
            pass
        return 24

    def _input_line_count(self) -> int:
        session = getattr(self, "_prompt_session", None)
        try:
            buffer = getattr(session, "default_buffer", None) or get_app().current_buffer
            return max(1, buffer.document.line_count)
        except Exception:
            return 1

    def _message_count(self) -> int:
        return sum(1 for m in self.messages[1:] if m.get("content"))

    def _prompt_message(self) -> FormattedText:
        """输入框上方：空行、与窗口等宽的分割线、安静的 ❯ 箭头。

        这里每次渲染都会被 prompt_toolkit 重新调用；宽度从当前输出实时读取，
        所以窗口缩小时分割线会跟着缩短，而不是钉在第一次打开时的列数上。
        """
        return FormattedText(
            [
                ("", "\n"),
                ("class:rule", "─" * self._terminal_columns()),
                ("", "\n"),
                ("class:prompt.chevron", "❯ "),
            ]
        )

    def _completion_state(self) -> Any | None:
        session = getattr(self, "_prompt_session", None)
        buffer = getattr(session, "default_buffer", None)
        if buffer is None:
            try:
                buffer = get_app().current_buffer
            except Exception:
                return None
        try:
            state = buffer.complete_state
        except Exception:
            return None
        if state is None or not state.completions:
            return None
        return state

    def _menu_selection(self, state: Any) -> int:
        """菜单选中项：默认第一项；Tab 把候选取进输入框后，以它的选中项为准。"""
        if state is not self._menu_state:
            self._menu_state = state
            self._menu_selected = 0
        count = len(state.completions)
        if count <= 0:
            return 0
        # prompt_toolkit 的 Tab 补全只改 complete_index 和输入框文字，
        # 不会通知我们的菜单；这里同步过来，避免显示 /exit 却执行 /export。
        complete_index = getattr(state, "complete_index", None)
        if complete_index is not None:
            self._menu_selected = complete_index
        self._menu_selected = max(0, min(self._menu_selected, count - 1))
        return self._menu_selected

    def _completion_menu(self, state: Any, width: int) -> list[tuple[str, str]]:
        """画 / 命令面板：面板会吃满终端剩余高度，上下还有多少命令只写一句 more。"""
        completions = list(state.completions)
        if not completions:
            return []
        # 空行 + 上横线 + 输入行 + 下横线 = 3 + 输入行数；有 more 提示时再占一行。
        available = max(1, self._terminal_rows() - 3 - self._input_line_count())
        show_hint = len(completions) > available
        rows = max(1, available - (1 if show_hint else 0))
        selected = self._menu_selection(state)
        start = 0
        if len(completions) > rows:
            start = max(
                0,
                min(selected - rows // 2, len(completions) - rows),
            )
        visible = completions[start : start + rows]
        command_width = min(
            max(_display_width(c.display_text) for c in completions),
            max(1, width - 2),
        )
        desc_budget = width - 2 - command_width - 3 - 1
        fragments: list[tuple[str, str]] = []
        for offset, completion in enumerate(visible):
            current = start + offset == selected
            command = completion.display_text
            desc = " ".join((completion.display_meta_text or "").split())
            if offset:
                fragments.append(("", "\n"))
            shown_command = _truncate_text(command, command_width)
            shown_command += " " * max(0, command_width - _display_width(shown_command))
            fragments += [
                ("class:slash.marker" if current else "", "❯ " if current else "  "),
                (
                    "class:slash.command.current" if current else "class:slash.command",
                    shown_command,
                ),
            ]
            if desc and desc_budget >= 4:
                desc = _truncate_text(desc, desc_budget)
                fragments.append(
                    (
                        "class:slash.desc.current" if current else "class:slash.desc",
                        "   " + desc,
                    )
                )
        more: list[str] = []
        if start > 0:
            more.append(f"↑ {start} more")
        if start + len(visible) < len(completions):
            more.append(f"↓ {len(completions) - start - len(visible)} more")
        if more:
            fragments += [
                ("", "\n"),
                ("class:slash.hint", "  " + _truncate_text(" · ".join(more), max(1, width - 4))),
            ]
        return fragments

    def _toolbar(self) -> FormattedText:
        """输入框下方：全宽分割线，加一行安静的状态栏（/ 命令面板开着时画菜单）。

        所有文字都按当前宽度自适应收短，宁可少显示，也不让状态条折成两行。
        """
        width = self._terminal_columns()
        fragments: list[tuple[str, str]] = [
            ("class:hud.rule", "─" * width),
            ("", "\n"),
        ]
        state = self._completion_state()
        if state is not None:
            self._menu_was_open = True
            fragments += self._completion_menu(state, width)
            return FormattedText(fragments)
        self._menu_state = None
        self._menu_selected = 0
        if self._menu_was_open:
            self._menu_was_open = False
            self._schedule_prompt_collapse()
        if not self.busy:
            if self._pending_delete is not None:
                pending_id, requested_at = self._pending_delete
                if time.monotonic() - requested_at > DELETE_CONFIRM_SECONDS:
                    self._pending_delete = None
                else:
                    variants = (
                        f"确认删除会话 {pending_id}？Enter / y 确认 · 其它输入或 Esc 取消",
                        f"确认删除 {pending_id}？Enter 确认 · Esc 取消",
                        f"删除 {pending_id}？Enter 确认",
                    )
                    text = ""
                    for variant in variants:
                        if _display_width("  " + variant) <= width:
                            text = variant
                            break
                    if not text and width >= 4:
                        text = _truncate_text(variants[-1], width - 3)
                    if text:
                        fragments.append(("class:hud.confirm", "  " + text))
                    return FormattedText(fragments)
            # 宽度不够时逐步省略次要提示，始终只占一条线。
            hint_variants = (
                "/ 命令 · Enter 发送 · Shift+Enter 换行",
                "/ 命令 · Enter 发送",
                "/ 命令",
            )
            hints = ""
            for variant in hint_variants:
                if _display_width("  " + variant) <= width:
                    hints = variant
                    break
            if not hints and width >= 4:
                hints = _truncate_text(hint_variants[-1], width - 3)
            left = "  " + hints if hints else ""
            if left:
                fragments.append(("class:hud.hint", left))
            meta_bits = [LLM_MODEL, self.session_id]
            if self.tokens > 0:
                meta_bits.append(f"{self.tokens:,} tokens")
            meta = "  " + " · ".join(meta_bits) + "  "
            gap = width - _display_width(left) - _display_width(meta)
            if gap >= 2:
                fragments += [("", " " * gap), ("class:hud.info", meta)]
            return FormattedText(fragments)
        elapsed = max(0.0, time.monotonic() - self._started_at)
        frame = SPINNER_FRAMES[int(elapsed / SPINNER_FRAME_SECONDS) % len(SPINNER_FRAMES)]
        preview, mode = self._preview()
        verb = {"reasoning": "思考中", "answer": "回复中"}.get(mode or "", "运行中")
        # 状态短语同样按剩余宽度收短：先省略 Esc 提示，再裁掉成时间；窄屏只留
        # 转圈和动词，不让状态条折行。
        room = width - 2 - _display_width(frame)
        status = ""
        for candidate in (
            f" {verb}… {elapsed:.1f}s · Esc 中断",
            f" {verb}… {elapsed:.1f}s",
        ):
            if _display_width(candidate) <= room:
                status = candidate
                break
        if not status and room > 1:
            status = " " + _truncate_text(f"{verb}… {elapsed:.1f}s", room - 1)
        if width >= 3:
            fragments += [
                ("", "  "),
                ("class:toolbar.spinner", frame),
            ]
            used = 2 + _display_width(frame)
        else:
            fragments.append(("class:toolbar.spinner", frame))
            used = _display_width(frame)
        if status:
            fragments.append(("class:toolbar.status", status))
            used += _display_width(status)
        preview_line = " ".join(preview.split())
        if preview_line:
            budget = width - used - 2
            if budget >= 6:
                style = "class:toolbar.reasoning" if mode == "reasoning" else "class:toolbar.preview"
                fragments += [("", "  "), (style, _trim_tail(preview_line, budget))]
            return FormattedText(fragments)
        hint = "Enter 排队补充 · Shift+Enter 换行"
        if width - used >= _display_width(hint) + 5:
            fragments += [("class:toolbar.sep", "  ·  "), ("class:hud.hint", hint)]
        return FormattedText(fragments)

    def _schedule_prompt_collapse(self) -> None:
        """菜单关闭后收回输入区高度：prompt_toolkit 非全屏渲染会记住上一屏的
        高度（默认不往下缩），菜单撑高出来的空白不会自己消失。这里在下一轮
        事件循环里丢掉 last_screen；下一次重绘就会按真实布局高度重画，并把
        之前撑开的区域清掉。
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        def _collapse() -> None:
            session = getattr(self, "_prompt_session", None)
            app = getattr(session, "app", None)
            if app is None or not app.is_running:
                return
            # 只清 last_screen，保留 _cursor_pos：下一帧 diff 才会先从当前输入行
            # 移回 prompt 顶部再 erase_down，把整块旧区域清掉后重画。
            app.renderer._last_screen = None
            app.invalidate()

        try:
            loop.call_soon(_collapse)
        except RuntimeError:
            pass

    def _menu_active(self) -> bool:
        try:
            return getattr(get_app().current_buffer, "complete_state", None) is not None
        except Exception:
            return False

    def _move_menu(self, delta: int) -> None:
        state = self._completion_state()
        if state is None:
            return
        count = len(state.completions)
        if count <= 0:
            return
        selected = self._menu_selection(state)
        self._menu_selected = max(0, min(selected + delta, count - 1))
        # 用 Tab 选过命令后，输入框显示的是当前候选；方向键继续切换时
        # 让输入框跟着高亮项走。还没按过 Tab 时保持原样：只动高亮，不改输入。
        if getattr(state, "complete_index", None) is not None:
            try:
                buffer = get_app().current_buffer
                if buffer.complete_state is state:
                    buffer.go_to_completion(self._menu_selected)
            except Exception:
                pass
        try:
            get_app().invalidate()
        except Exception:
            pass

    def _build_key_bindings(self) -> KeyBindings:
        kb = KeyBindings()

        @kb.add("enter")
        def _submit(event: Any) -> None:
            buf = event.current_buffer
            state = buf.complete_state
            if state is not None and state.completions:
                # 菜单选中项由 _menu_selected 管理（默认第一项）；方向键浏览时
                # 输入框保持用户输入的 `/`。无参数命令按 Enter 直接执行；有参数
                # 的命令只补进输入框并留下一个空格，等用户输入参数后再按 Enter。
                chosen = state.completions[self._menu_selection(state)]
                buf.apply_completion(chosen)
                if chosen.text.strip().lower() in PARAMETERIZED_COMMANDS:
                    return
                buf.validate_and_handle()
                return
            buf.validate_and_handle()

        @kb.add("up", filter=Condition(self._menu_active))
        def _menu_previous(event: Any) -> None:
            self._move_menu(-1)

        @kb.add("down", filter=Condition(self._menu_active))
        def _menu_next(event: Any) -> None:
            self._move_menu(1)

        @kb.add("tab", filter=Condition(self._menu_active))
        def _menu_tab(event: Any) -> None:
            buf = event.current_buffer
            buf.complete_next()
            state = buf.complete_state
            if state is None or not state.completions:
                return
            complete_index = getattr(state, "complete_index", None)
            self._menu_selected = 0 if complete_index is None else complete_index
            try:
                get_app().invalidate()
            except Exception:
                pass

        @kb.add("c-j")  # 旧终端的换行兜底；Shift+Enter 在 Windows 读取层映射到这里
        def _newline(event: Any) -> None:
            event.current_buffer.insert_text("\n")

        @kb.add("escape", filter=Condition(lambda: self.busy and not self._menu_active()))
        def _interrupt(event: Any) -> None:
            self._request_stop("Esc")

        @kb.add("escape", filter=Condition(lambda: self._pending_delete is not None))
        def _cancel_delete(event: Any) -> None:
            self._cancel_pending_delete()

        return kb

    def _build_prompt_session(
        self, *, input: Any | None = None, output: Any | None = None
    ) -> _MusePromptSession:
        if input is None and sys.platform == "win32":
            input = _build_win32_input()
        session = _MusePromptSession(
            message=self._prompt_message,
            input=input,
            output=output,
            history=self._history,
            completer=SlashCompleter(),
            style=self._style,
            multiline=True,
            cursor=CursorShape.BLOCK,
            complete_while_typing=True,
            complete_style=CompleteStyle.COLUMN,
            prompt_continuation=self._continuation,
            bottom_toolbar=self._toolbar,
            key_bindings=self._build_key_bindings(),
            refresh_interval=PROMPT_REFRESH_SECONDS,
            erase_when_done=True,
        )
        _install_reflow_resize_handler(session.app)
        return session

    # ---- 提交入口 ----

    async def _handle_line(self, raw: str) -> None:
        value = raw.strip()
        if not value:
            if self._pending_delete is not None:
                self._confirm_pending_delete()
            elif self._retry_pending is not None:
                self._retry_pending = None
                self._note("已取消重试。")
            return
        if self._pending_delete is not None and value.lower() in {"y", "yes", "确认"}:
            self._confirm_pending_delete()
            return
        _remember_history(value)
        command, arg = _parse_command(value)
        if self._retry_pending is not None:
            if command or value.lower() in {"exit", "quit"}:
                # 用户改写成了命令或 exit：取消重试，不再回退历史。
                self._retry_pending = None
            else:
                self._apply_pending_retry()
        # prompt_toolkit 的输入框提交后已经擦掉；这里把用户原文以 Claude 式消息块留在 scrollback。
        self._print_user_block(value)
        if self._pending_delete is not None:
            pending_id = self._pending_delete[0]
            self._pending_delete = None
            self._note(f"已取消删除会话 {pending_id}。")
        if self.busy:
            await self._handle_busy_input(value, command, arg)
            return
        # 可见命令是 exit；保留 quit 作为不写进帮助的兼容别名，旧习惯不会突然失效。
        if value.lower() in {"exit", "quit"}:
            self._exiting = True
            return
        if command:
            await self._handle_command(command, arg)
            return
        self._start_turn(value)

    async def _handle_busy_input(self, value: str, command: str, arg: str) -> None:
        if command == "/stop":
            self._request_stop("/stop")
            return
        if command in {"/exit", "/quit"} or value.lower() in {"exit", "quit"}:
            self._quit_after_turn = True
            self._request_stop("/exit")
            self._note("正在停止当前任务，随后退出…")
            return
        if command == "/thinking":
            self._toggle_thinking(arg)
            return
        if command == "/help":
            self._print_view(self._help_view())
            return
        if command == "/status":
            self._print_view(self._status_view())
            return
        if command:
            self._note(f"任务正在运行，先 /stop 再执行 {command}。")
            return
        if self.inbox.put(value):
            self._note("↳ 补充已排队，会在当前任务的下一个安全点接入。")
        else:
            self._note("任务正在收尾，补充没有排上；等这一轮结束后再发一次。")

    def _request_stop(self, source: str = "Esc") -> None:
        event = self._cancel_event
        if self.busy and event is not None and not event.is_set():
            event.set()
            self._note(f"正在停止当前任务…（{source}）")

    def _handle_ctrl_c(self) -> None:
        if self._retry_pending is not None:
            self._retry_pending = None
            self._note("已取消重试。")
            return
        if self._pending_delete is not None:
            self._cancel_pending_delete()
            return
        if self.busy:
            self._request_stop("Ctrl+C")
            return
        now = time.monotonic()
        if now - self._last_ctrl_c <= CTRL_C_WINDOW_SECONDS:
            self._exiting = True
            return
        self._last_ctrl_c = now
        self._note("再按一次 Ctrl+C 退出（或输入 /exit）。")

    def _kick_prompt(self) -> None:
        """让正在等待输入的 prompt_async 返回，用于 /exit 在当前任务结束后退出。"""
        session = self._prompt_session
        if session is None:
            return
        try:
            app = session.app
        except Exception:
            return
        try:
            if app.is_running:
                app.exit()
        except Exception:
            pass

    def _set_terminal_cursor_color(self) -> None:
        """把终端光标染成与正文一致的柔白淡紫，避免主题默认的青色块过于抢眼。"""
        session = self._prompt_session
        try:
            output = session.app.output
            output.write_raw(f"\x1b]12;{CURSOR_COLOR}\x07")
            output.flush()
        except Exception:
            pass

    def _reset_terminal_cursor_color(self) -> None:
        """退出时恢复终端自己的光标颜色（Windows Terminal 1.23+ 支持 OSC 112）。"""
        session = self._prompt_session
        try:
            output = session.app.output
            output.write_raw("\x1b]112\x07")
            output.flush()
        except Exception:
            pass

    async def _handle_command(self, command: str, arg: str) -> None:
        if command == "/help":
            self._print_view(self._help_view())
        elif command == "/status":
            self._print_view(self._status_view())
        elif command == "/loops":
            if self.open_loops is None:
                self._note("持续跟进未启用（需要运行记忆 worker 且配置 memory.open_loops.enabled=true）。")
            else:
                result = self.open_loops.handle_command(arg)
                self._emit_open_loop_result(result)
        elif command == "/sessions":
            self._print_view(self._sessions_view())
        elif command == "/thinking":
            self._toggle_thinking(arg)
        elif command == "/retry":
            await self._cmd_retry()
        elif command == "/delete":
            await self._cmd_delete(arg)
        elif command == "/new":
            await self._cmd_new(arg)
        elif command == "/resume":
            await self._cmd_resume(arg)
        elif command == "/rename":
            await self._cmd_rename(arg)
        elif command == "/export":
            await self._cmd_export(arg)
        elif command == "/stop":
            self._note("当前没有运行中的任务。")
        elif command in {"/exit", "/quit"}:
            self._exiting = True
        else:
            self._note(f"未知命令 {command}；输入 /help 查看可用命令。")

    def _status_text(self) -> str:
        state = "正在回复（可直接输入补充）" if self.busy else "空闲"
        count = sum(1 for m in self.messages if m.get("role") != "system")
        lines = [
            f"会话：{self.session_id}",
            f"状态：{state}",
            f"消息：{count} 条（不含 system） · 摘要 {len(self.summary)} 字符",
            f"最近一轮：{self.tokens:,} tokens"
            + (f" · {self.last_reason}" if self.last_reason else ""),
            f"模型：{LLM_MODEL}",
            f"思考过程：{'显示' if self.show_thinking else '隐藏'}",
            "记忆 worker："
            + (
                "关闭"
                if getattr(self.args, "no_memory_worker", False)
                else "开启（启动/退出/切换会话时追赶）"
            ),
            "持续跟进："
            + (
                f"开启（每 {CONFIG.memory.open_loops.tick_interval_seconds:g} 秒 tick；/loops 查看）"
                if self.open_loops is not None
                else "关闭"
            ),
        ]
        return "\n".join(lines)

    def _status_view(self) -> Text:
        """把状态行做成两列层级：弱化的标签 + 淡紫白的值。"""
        view = Text()
        view.append("Muse 状态", style=f"bold {ACCENT_STYLE}")
        view.append("\n\n")
        lines = self._status_text().splitlines()
        for index, line in enumerate(lines):
            if index:
                view.append("\n")
            label, sep, value = line.partition("：")
            if sep:
                view.append(label + "：", style=MUTED_STYLE)
                view.append(value, style=ANSWER_STYLE)
            else:
                view.append(line, style=ANSWER_STYLE)
        return view

    def _help_view(self) -> Text:
        """帮助面板：强调命令名、弱化说明，并保持两列对齐。"""
        rows: list[tuple[str, str]] = []
        for line in HELP_TEXT.splitlines()[1:]:
            command, sep, description = line.strip().partition("  ")
            if sep:
                rows.append((command, description.lstrip()))
        width = max((cell_len(command) for command, _ in rows), default=0)
        view = Text()
        view.append("Muse 命令", style=f"bold {ACCENT_STYLE}")
        view.append("\n\n")
        for index, (command, description) in enumerate(rows):
            if index:
                view.append("\n")
            view.append("  ")
            view.append(command, style=ACCENT_STYLE)
            view.append(" " * (width - cell_len(command) + 2))
            view.append(description, style=MUTED_STYLE)
        return view

    @staticmethod
    def _session_time(value: str) -> str:
        """把 ISO 时间转成本地、适合扫读的相对日期。"""
        try:
            stamp = datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return value
        now = datetime.now().astimezone()
        if stamp.tzinfo is None:
            stamp = stamp.astimezone()
        if stamp.date() == now.date():
            return f"今天 {stamp:%H:%M}"
        if (now.date() - stamp.date()).days == 1:
            return f"昨天 {stamp:%H:%M}"
        if stamp.year == now.year:
            return f"{stamp:%m-%d %H:%M}"
        return f"{stamp:%Y-%m-%d %H:%M}"

    def _sessions_view(self) -> Text:
        """会话列表：当前会话淡紫强调，元信息和摘要分层，时间可读。"""
        entries = list_sessions()
        view = Text()
        view.append("会话", style=f"bold {ACCENT_STYLE}")
        if not entries:
            view.append("\n\n")
            view.append("还没有保存过会话。", style=MUTED_STYLE)
            return view
        view.append(f"  ·  {len(entries)} 个", style=MUTED_STYLE)
        width = self._terminal_columns()
        for entry in entries[:20]:
            current = entry["id"] == self.session_id
            view.append("\n\n")
            view.append(
                "● " if current else "○ ",
                style=ACCENT_STYLE if current else MUTED_STYLE,
            )
            view.append(
                _truncate_text(str(entry["id"]), max(8, width - 14)),
                style=f"bold {ANSWER_STYLE}",
            )
            if current:
                view.append("  ·  当前", style=ACCENT_STYLE)
            meta = [f"{entry['messages']} 条消息"]
            if entry.get("summary_chars"):
                meta.append(f"摘要 {int(entry['summary_chars']):,} 字")
            meta.append(self._session_time(str(entry.get("updated_at") or "")))
            view.append("\n  " + " · ".join(meta), style=MUTED_STYLE)
            preview = " ".join(str(entry.get("preview") or "").split())
            if preview:
                view.append("\n  ")
                view.append("│ ", style=ACCENT_STYLE)
                view.append(
                    _truncate_text(preview, max(12, width - 4)),
                    style=ANSWER_STYLE,
                )
        if len(entries) > 20:
            view.append(f"\n\n… 还有 {len(entries) - 20} 个会话", style=MUTED_STYLE)
        view.append("\n\n")
        view.append("用 /resume <会话id> 继续", style=MUTED_STYLE)
        return view

    def _toggle_thinking(self, arg: str = "") -> None:
        """切换思考过程显示；运行中切换时同时更新当前这一轮的渲染器。"""
        setting = arg.strip().lower()
        if setting:
            if setting in {"on", "show", "开", "开启"}:
                self.show_thinking = True
            elif setting in {"off", "hide", "关", "关闭"}:
                self.show_thinking = False
            else:
                self._note("用法：/thinking [on|off]")
                return
        else:
            self.show_thinking = not self.show_thinking
        if self._renderer is not None:
            self._renderer.show_reasoning = self.show_thinking
        self._note("思考过程：已开启。" if self.show_thinking else "思考过程：已隐藏。")

    def _last_user_message_index(self) -> int | None:
        """找到最后一条真实用户消息，跳过运行中补充和系统注入的 user 消息。"""
        for index in range(len(self.messages) - 1, 0, -1):
            message = self.messages[index]
            if message.get("role") != "user":
                continue
            content = str(message.get("content") or "")
            if not content.strip():
                continue
            if content.startswith("（用户在你执行任务途中补充的新消息；") or content.startswith("（系统提示）"):
                continue
            return index
        return None

    async def _cmd_retry(self) -> None:
        """把上一条用户消息填回输入框，让用户编辑后再发送。"""
        snapshot = self._last_turn
        if snapshot is None:
            index = self._last_user_message_index()
            if index is None:
                self._note("还没有可以重试的消息。")
                return
            snapshot = {
                "messages": list(self.messages[:index]),
                "summary": self.summary,
                "tokens": self.tokens,
                "last_reason": self.last_reason,
                "user": str(self.messages[index].get("content") or ""),
            }
        user = str(snapshot.get("user") or "")
        if not user.strip():
            self._note("还没有可以重试的消息。")
            return
        # 只暂存回退点并预填输入框；等用户改完并 Enter 后再真正回退上下文，
        # 这样 /retry 后取消不会丢掉上一轮，提交的也是编辑后的新消息。
        self._retry_pending = dict(snapshot)
        self._pending_delete = None
        self._prefill = user
        self._note("↻ 已把上一轮消息填回输入框，编辑后按 Enter 重新发送（Ctrl+C 取消重试）。")

    def _apply_pending_retry(self) -> None:
        """在用户提交编辑后的重试消息时，把会话回退到这条消息发送之前。"""
        snapshot = self._retry_pending
        self._retry_pending = None
        self._prefill = None
        if snapshot is None:
            return
        self.messages = list(snapshot.get("messages") or [{"role": "system", "content": ""}])
        self.summary = str(snapshot.get("summary") or "")
        self.tokens = int(snapshot.get("tokens") or 0)
        self.last_reason = str(snapshot.get("last_reason") or "")
        self._last_turn = None
        self._pending_delete = None
        try:
            self._save_current_session()
        except OSError:
            pass

    async def _cmd_delete(self, arg: str) -> None:
        if not arg:
            self._note("用法：/delete <会话id>（用 /sessions 查看）")
            return
        try:
            session_id = normalize_session_id(arg)
        except ValueError as exc:
            self._note(str(exc))
            return
        if session_id == self.session_id:
            self._note(f"不能删除当前会话 {session_id}；先 /new 或 /resume 切到其他会话。")
            return
        if not session_exists(session_id):
            self._note(f"会话不存在：{session_id}；用 /sessions 查看。")
            return
        self._pending_delete = (session_id, time.monotonic())
        self._note(
            f"确认删除会话 {session_id}？（消息与摘要不可恢复；{int(DELETE_CONFIRM_SECONDS)} 秒内有效）"
            " 按 Enter 或 y 确认；输入其它内容或按 Esc 取消。"
        )

    def _confirm_pending_delete(self) -> None:
        """确认当前待删除会话；空 Enter、y 或第二次确认入口都会走到这里。"""
        pending = self._pending_delete
        if pending is None:
            return
        session_id, requested_at = pending
        self._pending_delete = None
        if time.monotonic() - requested_at > DELETE_CONFIRM_SECONDS:
            self._note(f"确认已超时，已取消删除会话 {session_id}。")
            return
        if not session_exists(session_id):
            self._note(f"会话不存在：{session_id}。")
            return
        try:
            delete_session(session_id)
        except OSError as exc:
            self._note(f"删除失败：{exc}")
            return
        self._note(f"已删除会话 {session_id}。")

    def _cancel_pending_delete(self) -> None:
        pending = self._pending_delete
        if pending is None:
            return
        self._pending_delete = None
        self._note(f"已取消删除会话 {pending[0]}。")

    async def _cmd_new(self, arg: str) -> None:
        if arg:
            try:
                session_id = normalize_session_id(arg)
            except ValueError as exc:
                self._note(str(exc))
                return
        else:
            session_id = new_session_id()
        if session_exists(session_id):
            self._note(
                f"会话已存在：{session_id}；用 /resume {session_id} 继续，或换一个 id。"
            )
            return
        self._switch_session(session_id)
        try:
            self._save_current_session()
        except OSError as exc:
            self._note(f"无法保存新会话：{exc}")
        self._note(f"已新建会话 {session_id}。")

    async def _cmd_resume(self, arg: str) -> None:
        if not arg:
            self._note("用法：/resume <会话id>（用 /sessions 查看）")
            return
        try:
            session_id = normalize_session_id(arg)
        except ValueError as exc:
            self._note(str(exc))
            return
        if not session_exists(session_id):
            self._note(f"会话不存在：{session_id}；用 /sessions 查看。")
            return
        if session_id == self.session_id:
            self._note(f"已经在这个会话：{session_id}。")
            return
        self._switch_session(session_id)
        self._note(f"已切换到会话 {session_id}。")
        self._replay_history()

    async def _cmd_rename(self, arg: str) -> None:
        if not arg:
            self._note("用法：/rename <新会话id>")
            return
        try:
            new_id = normalize_session_id(arg)
        except ValueError as exc:
            self._note(str(exc))
            return
        if new_id == self.session_id:
            self._note("新 id 和当前会话一样。")
            return
        if session_exists(new_id):
            self._note(f"会话已存在：{new_id}")
            return
        try:
            self._save_current_session()
            rename_session(self.session_id, new_id)
        except OSError as exc:
            self._note(f"重命名失败：{exc}")
            return
        self._finalize_current_episode()
        self.session_id = new_id
        self._note(f"已重命名为 {new_id}。")

    async def _cmd_export(self, arg: str) -> None:
        if self.busy:
            self._note("任务正在运行，先 /stop 再导出会话。")
            return
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        default_name = f"muse-{self.session_id}-{stamp}.md"
        if not arg:
            target = Path.cwd() / default_name
        else:
            target = Path(arg).expanduser()
            if not target.is_absolute():
                target = Path.cwd() / target
            if target.is_dir():
                target = target / default_name
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                _render_transcript(self.session_id, self.messages, self.summary),
                encoding="utf-8",
            )
        except OSError as exc:
            self._note(f"导出失败：{exc}")
            return
        self._note(f"已导出：{target.resolve()}")

    # ---- 一轮对话 ----

    def _emit_open_loop_result(self, result: OpenLoopRuntimeResult) -> None:
        if result.lines:
            self._note(result.text)

    async def _run_open_loop_tick(self) -> None:
        """在后台线程推进同步 service，再把可见动作/审批提示交回前台输出。"""
        runtime = self.open_loops
        if runtime is None:
            return
        try:
            result = await asyncio.to_thread(runtime.tick)
        except Exception as exc:  # noqa: BLE001 - 持续在线不能因一次 tick 失败断开
            if not self._open_loop_error_reported:
                self._open_loop_error_reported = True
                self._note(f"持续跟进 tick 失败：{type(exc).__name__}: {exc}")
            return
        self._open_loop_error_reported = False
        self._emit_open_loop_result(result)

    async def _open_loop_interval_loop(self) -> None:
        try:
            while not self._exiting:
                interval = max(1.0, float(CONFIG.memory.open_loops.tick_interval_seconds))
                await asyncio.sleep(interval)
                if self._exiting:
                    break
                # 模型正在回答或任务尚在收尾时不抢输出；下一轮 tick 再判断。
                if self.busy or self._turn_task is not None:
                    continue
                await self._run_open_loop_tick()
        except asyncio.CancelledError:
            pass

    def _start_turn(self, user: str) -> None:
        if self.busy or not user.strip():
            return
        try:
            if self.episode_id is None:
                self.episode_id = self.recorder.ensure_open_episode(self.session_id).id
            user_message = self.recorder.append_message(self.episode_id, "user", user)
        except Exception as exc:
            self._note(f"无法记录这一轮对话：{type(exc).__name__}: {exc}")
            return
        if self.open_loops is not None and user_message is not None:
            try:
                self._emit_open_loop_result(self.open_loops.observe_user_message(user_message))
            except Exception as exc:  # noqa: BLE001 - 跟进失败不阻断正常对话
                self._note(f"持续跟进暂不可用：{type(exc).__name__}: {exc}")
        self._last_turn = {
            "messages": list(self.messages),
            "summary": self.summary,
            "tokens": self.tokens,
            "last_reason": self.last_reason,
            "user": user,
        }
        self.messages.append({"role": "user", "content": user})
        run_start = len(self.messages)
        self.busy = True
        self._started_at = time.monotonic()
        self._last_ctrl_c = 0.0
        cancel_event = threading.Event()
        self._cancel_event = cancel_event
        renderer = ConsoleRenderer(
            show_reasoning=self.show_thinking,
            console=self.console,
            smooth=not getattr(self.args, "no_smooth", False),
            line_buffered=True,
        )
        self._renderer = renderer
        try:
            self._turn_task = asyncio.create_task(
                self._run_turn(user, run_start, renderer, cancel_event)
            )
        except RuntimeError:
            # 不在事件循环里（只会在测试/误用中出现）：退回同步执行。
            self._renderer = None
            self.busy = False
            raise

    async def _run_turn(
        self,
        user: str,
        run_start: int,
        renderer: ConsoleRenderer,
        cancel_event: threading.Event,
    ) -> None:
        started = time.monotonic()
        # 用户输入和助手内容块之间留一行空白，避免紧贴着上一行。
        if self._prompt_session is not None:
            self.console.print()
        error: Exception | None = None
        result: RunResult | None = None
        try:
            result = await asyncio.to_thread(
                self._run_agent_worker, user, renderer, cancel_event
            )
        except Exception as exc:  # 一轮异常不能把整个 CLI 带走
            error = exc

        renderer.close()
        if result is not None:
            self.summary = result.summary
            if self.messages[run_start:]:
                try:
                    self.recorder.record_messages(self.episode_id, self.messages[run_start:])
                except Exception:
                    pass
            if result.reply and (
                not renderer.printed or result.reason not in {"final_answer", "cancelled"}
            ):
                renderer.say(result.reply)
            if result.reason == "cancelled":
                renderer.say("已停止当前任务。")
            try:
                self._save_current_session()
            except Exception:
                pass
            self.tokens = result.prompt_tokens + result.completion_tokens
            self.last_reason = result.reason
        else:
            if self.messages[run_start:]:
                try:
                    self.recorder.record_messages(self.episode_id, self.messages[run_start:])
                except Exception:
                    pass
            try:
                self._save_current_session()
            except Exception:
                pass
            self.last_reason = "error"
            renderer.say(f"本轮运行失败：{type(error).__name__}: {error}")
        renderer.close()

        elapsed = time.monotonic() - started
        star_style = ACCENT_STYLE
        if error is not None:
            footer = Text(f"✗ 失败 · {elapsed:.1f}s", style="bold red")
        elif result is not None and result.reason == "cancelled":
            footer = Text()
            footer.append("✻ ", style=star_style)
            footer.append(f"已停止 · {elapsed:.1f}s", style=ACCENT_STYLE)
        else:
            footer = Text()
            footer.append("✻ ", style=star_style)
            footer.append(
                f"用时 {elapsed:.1f}s · 完成 {datetime.now().strftime('%H:%M')}",
                style=ACCENT_STYLE,
            )
        self.console.print()
        self.console.print(footer, highlight=False)
        self._renderer = None
        self.busy = False
        self._cancel_event = None

        if self._quit_after_turn:
            self._quit_after_turn = False
            self._exiting = True
            self._turn_task = None
            self._kick_prompt()
            return

        self._turn_task = None
        pending = [p.strip() for p in self.inbox.drain() if p.strip()]
        if pending:
            for extra in pending[1:]:
                self.inbox.put(extra)
            self._start_turn(pending[0])
        else:
            # 回答完成的空档立即推进一次；周期 ticker 负责之后的持续在线。
            await self._run_open_loop_tick()

    def _run_agent_worker(
        self,
        user: str,
        renderer: ConsoleRenderer,
        cancel_event: threading.Event,
    ) -> RunResult:
        self.messages[0] = {"role": "system", "content": build_system_prompt(user)}
        return run_agent(
            self.messages,
            self.summary,
            on_token=renderer.token,
            on_reasoning=renderer.reasoning,
            on_tool=renderer.tool,
            steering_inbox=self.inbox.drain,
            on_steer=renderer.steer,
            cancel_event=cancel_event,
        )

    # ---- 记忆 worker ----

    def _start_memory_catchup(self) -> None:
        if getattr(self.args, "no_memory_worker", False):
            return

        def _catch_up() -> None:
            try:
                from muse.memory.worker import build_memory_worker

                build_memory_worker(store=self.recorder.store).drain(
                    scope="default", max_jobs=1
                )
            except Exception:
                pass

        threading.Thread(target=_catch_up, name="muse-memory-catchup", daemon=True).start()

    def _drain_memory(self) -> None:
        if getattr(self.args, "no_memory_worker", False):
            return
        try:
            from muse.memory.worker import build_memory_worker

            build_memory_worker(store=self.recorder.store).drain(scope="default", max_jobs=1)
        except Exception:
            pass

    # ---- 生命周期 ----

    async def _cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        self._exiting = True
        ticker = self._tick_task
        self._tick_task = None
        if ticker is not None and not ticker.done():
            ticker.cancel()
            try:
                await asyncio.gather(ticker, return_exceptions=True)
            except BaseException:
                pass
        task = self._turn_task
        if task is not None and not task.done():
            if self._cancel_event is not None:
                self._cancel_event.set()
            try:
                await asyncio.shield(task)
            except BaseException:
                pass
        try:
            self.inbox.close()
        except Exception:
            pass
        self._finalize_current_episode()
        try:
            await asyncio.to_thread(self._drain_memory)
        except Exception:
            pass

    async def run_async(self) -> None:
        if self._prompt_session is None:
            self._prompt_session = self._build_prompt_session()
        session = self._prompt_session
        assert session is not None
        self._set_terminal_cursor_color()
        try:
            if self.open_loops is not None:
                await self._run_open_loop_tick()
                self._tick_task = asyncio.create_task(self._open_loop_interval_loop())
            while not self._exiting:
                prefill = self._prefill or ""
                self._prefill = None
                try:
                    raw = await session.prompt_async(default=prefill)
                except KeyboardInterrupt:
                    self._handle_ctrl_c()
                    continue
                except EOFError:
                    if self.busy:
                        self._note("任务仍在运行。按 Esc 停止，或输入 /exit 停止后退出。")
                        continue
                    self._exiting = True
                    break
                if self._exiting:
                    break
                if not raw:
                    if self._pending_delete is not None:
                        self._confirm_pending_delete()
                    continue
                try:
                    await self._handle_line(raw)
                except Exception as exc:
                    self._note(f"处理输入出错：{type(exc).__name__}: {exc}")
            task = self._turn_task
            if task is not None and not task.done():
                try:
                    await asyncio.shield(task)
                except BaseException:
                    pass
        finally:
            self._reset_terminal_cursor_color()
            await self._cleanup()


def run_chat(args: Any, session_id: str) -> None:
    """启动 Muse 的原生终端内联对话界面。"""
    chat = MuseChat(args, session_id)
    with _stdout_above_prompt():
        chat.print_banner()
        chat._start_memory_catchup()
        asyncio.run(chat.run_async())


# 旧名字保留为别名，外部脚本若还按 ChatApp 引用不会 ImportError（Textual 组件已移除）。
ChatApp = MuseChat

__all__ = [
    "COMMANDS",
    "HELP_TEXT",
    "MuseChat",
    "ChatApp",
    "SlashCompleter",
    "build_prompt_style",
    "run_chat",
]
