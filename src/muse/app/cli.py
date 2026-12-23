"""命令行交互层：只负责输入，打印输出

输出风格对齐 Claude Code 一类的 Agent CLI：思考、回答、工具调用用颜色和符号区分。
- 思考（reasoning_content）：紫色斜体「✻ 思考」，只展示不回传模型
- 回答：「Muse>」亮青前缀（每段只出现一次，不逐行重复）+ 跟随终端主题的正文
- 工具：调用时「⏺  工具名  参数」，参数青色；返回后「⎿  结果」，成功绿、失败红
- 输入框：上下两行「=」之间写输入，不再用「你>」

配色避开了 dim cyan 这类在纯黑终端上偏深蓝、几乎看不清的风格，
也避免思考/参数/结果全部用灰色堆在一起：思考紫、工具名亮黄、参数青、结果绿。

上游把流式 chunk 成批送达时（实测网关约 400ms 一批），直接 print 会一弹一卡；
这里用一个 ticker 线程把积压文本按节奏摊开输出（约 60 帧/秒、积压在 ~0.35s 内吐完），
`--no-smooth` 可关闭。
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from typing import Any

from rich.console import Console
from rich.markup import escape

from muse.core.loop import run_agent
from muse.core.session import load_session, save_session
from muse.core.steering import SteeringInbox
from muse.memory.episodes import EpisodeRecorder
from muse.persona.muse import build_system_prompt

REASONING_PREFIX_STYLE = "bold medium_purple1"
REASONING_STYLE = "medium_purple1 italic"
ANSWER_PREFIX_STYLE = "bold bright_cyan"
ANSWER_PREFIX = "Muse>"
ANSWER_STYLE: str | None = None  # 跟随终端默认前景色，浅色/深色主题都能看
TOOL_STYLE = "bold bright_yellow"
TOOL_ARGS_STYLE = "bright_cyan"
TOOL_OK_STYLE = "green"
TOOL_RESULT_STYLE = "bright_green"
TOOL_FAIL_STYLE = "bold red"
META_STYLE = "grey50"
RULE_STYLE = "grey54"

TICK_SECONDS = 0.016
MAX_LATENCY_SECONDS = 0.35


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
    ) -> None:
        self.show_reasoning = show_reasoning
        self.console = console or Console(highlight=False, no_color=False)
        self._smooth = smooth
        self._tick_seconds = tick_seconds
        self._max_latency = max_latency
        self._lock = threading.RLock()
        self._mode: str | None = None  # 'reasoning' | 'answer' | None
        self._prefix_pending = False  # 当前段落开头是否还没打印角色前缀
        self.printed = False  # 是否已经打印过回答正文
        self._at_line_start = True
        self._pending = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- 终端写入（所有路径都经 self._lock 串行化） ----

    def _newline_if_needed(self) -> None:
        if not self._at_line_start:
            self.console.print()
            self._at_line_start = True

    def _write(self, text: str, style: str | None) -> None:
        self.console.print(text, style=style, end="", highlight=False, markup=False)

    def _emit_chunk(self, text: str) -> None:
        """按当前模式打印一段文本（开头补齐角色前缀）"""
        if self._mode == "reasoning":
            if self._prefix_pending and self._at_line_start:
                self._write("✻ 思考  ", REASONING_PREFIX_STYLE)
                self._prefix_pending = False
            style: str | None = REASONING_STYLE
        elif self._mode == "answer":
            if self._prefix_pending and self._at_line_start:
                self._write(f"{ANSWER_PREFIX} ", ANSWER_PREFIX_STYLE)
                self._prefix_pending = False
            style = ANSWER_STYLE
        else:
            style = None
        self._write(text, style)
        self._at_line_start = text.endswith("\n")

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
                self._mode = "reasoning"
                self._prefix_pending = True
                self._at_line_start = True
            self._pending += text

    def token(self, text: str) -> None:
        with self._lock:
            self.printed = True
            self._ensure_ticker()
            if self._mode != "answer":
                self._flush_pending()
                self._newline_if_needed()
                self._mode = "answer"
                self._prefix_pending = True
                self._at_line_start = True
            self._pending += text

    def tool(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._flush_pending()
            self._newline_if_needed()
            self._mode = None
            if event["event"] == "tool_start":
                args = _preview(event.get("arguments") or "{}", 200)
                self.console.print(
                    f"  [{TOOL_STYLE}]⏺[/]  [bold]{escape(str(event['name']))}[/]"
                    f"  [{TOOL_ARGS_STYLE}]{escape(args)}[/]"
                )
            else:
                ms = event.get("latency_ms")
                if event.get("ok"):
                    self.console.print(
                        f"  [{TOOL_OK_STYLE}]⎿[/]  [{TOOL_RESULT_STYLE}]"
                        f"{escape(_preview(event.get('content', '')))}[/]"
                        f"  [{META_STYLE}]({ms} ms)[/{META_STYLE}]"
                    )
                else:
                    self.console.print(
                        f"  [{TOOL_FAIL_STYLE}]⎿  失败[/]  [red]{escape(_preview(event.get('error', '') or '未知错误'))}[/]"
                        f"  [{META_STYLE}]({ms} ms)[/{META_STYLE}]"
                    )

    def steer(self, text: str) -> None:
        """用户在当前任务运行中补充了一条消息时的提示。"""
        with self._lock:
            self._flush_pending()
            self._newline_if_needed()
            self._mode = None
            self.console.print(
                f"  [bold bright_yellow]↳ 收到补充[/]  [bright_cyan]{escape(_preview(text, 160))}[/]"
                f"  [{META_STYLE}]（会在当前任务中继续处理）[/]"
            )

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
            self._mode = "answer"
            self._prefix_pending = True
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="muse", description="Muse personal agent")
    parser.add_argument("--hide-thinking", action="store_true", help="不显示模型的思考过程")
    parser.add_argument("--no-smooth", action="store_true", help="关闭平滑输出，收到即打印")
    parser.add_argument(
        "--no-memory-worker",
        action="store_true",
        help="不自动处理待抽取的长期记忆任务",
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    state = load_session()
    history = [m for m in state["messages"] if m["role"] != "system"]
    summary: str = state["summary"]
    recorder = EpisodeRecorder(scope="default")
    open_episode = recorder.get_open_episode("default")
    episode_id: str | None = open_episode.id if open_episode else None

    messages: list[dict[str, Any]] = [{"role": "system", "content": ""}]
    messages += history
    first = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    messages[0] = {"role": "system", "content": build_system_prompt(str(first))}
    tip = "，1 段摘要" if summary else ""
    # 显式忽略 NO_COLOR：有些终端/工具链会注入 NO_COLOR，导致整个界面退化成白色
    console = Console(highlight=False, no_color=False)
    console.print(f"[dim]Muse 已启动 · 载入 {len(history)} 条历史{escape(tip)} · 输入 [bold]exit[/]/[bold]quit[/] 退出[/]")
    if sys.stdin.isatty():
        console.print(f"[dim]运行中可以直接输入新消息，我会在当前任务里继续处理（不必等回答结束）。[/]")

    if not args.no_memory_worker:
        # 启动时只做一次有界的追赶，不启动定时器。任何失败都会落回 durable job，
        # 下次启动/退出或手动执行 `muse-memory-worker` 时继续。
        def _catch_up_memory() -> None:
            try:
                from muse.memory.worker import build_memory_worker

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
                episode_id = recorder.ensure_open_episode("default").id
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
            try:
                result = run_agent(
                    messages,
                    summary,
                    on_token=renderer.token,
                    on_reasoning=renderer.reasoning,
                    on_tool=renderer.tool,
                    steering_inbox=_drain_for_agent,
                    on_steer=renderer.steer,
                )
            except KeyboardInterrupt:
                renderer.close()
                renderer.say("已中断当前运行，保留了已进行的对话。")
                summary = ""
                if messages[run_start:]:
                    recorder.record_messages(episode_id, messages[run_start:])
                save_session(messages, summary)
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
            save_session(messages, summary)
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
                from muse.memory.worker import build_memory_worker

                build_memory_worker(store=recorder.store).drain(
                    scope="default", max_jobs=1
                )
            except Exception:
                pass


if __name__ == '__main__':
    main()
