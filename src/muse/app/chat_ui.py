"""Muse 交互式终端界面的命令表与 prompt_toolkit 输入 / 展示辅助。

样式、补全、提示符会话、Shift+Enter 处理、Transcript 渲染与窗口 reflow 修复都在这里；
``MuseChat`` 与外部调用方继续从 ``muse.app.chat`` 使用这些入口。
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.layout.containers import FloatContainer
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.patch_stdout import StdoutProxy
from prompt_toolkit.styles import Style as PromptStyle
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.keys import Keys

from muse.app.cli import ACCENT_STYLE, MUTED_STYLE

COMMANDS: tuple[tuple[str, str], ...] = (
    ("/help", "显示命令帮助"),
    ("/status", "查看会话、token 和运行状态"),
    ("/loops", "持续跟进：确认承诺、反馈、审批、回看决策依据"),
    ("/trust", "本机命令 run_command：查看风险与信任状态 / 显式信任当前工作区"),
    ("/untrust", "撤销当前工作区的 run_command 信任"),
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
    {"/new", "/resume", "/rename", "/thinking", "/delete", "/export", "/loops", "/trust"}
)

HELP_TEXT = """Muse 命令
  /help                 显示这份帮助
  /status               查看会话、token 和运行状态
  /loops [子命令]       持续跟进：确认承诺、反馈、审批、回看决策依据
  /trust [list|yes]     本机命令 run_command：风险说明 / 已信任路径 / 显式信任当前工作区
  /untrust              撤销当前工作区的 run_command 信任（立即对新命令生效）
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
