"""``run_command(mode="detach")``：在 Windows 上启动独立、持久的进程。

只负责程序解析、启动参数、观察窗口与结果说明；不加入 run_command 的 Job，
不捕获输出、不等待、不设超时。观察窗口结束时仍存活不等于已确认启动成功。
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

from muse.core.errors import FatalToolError
from muse.tools.command.format import _display_path
from muse.tools.command.process import (
    _POLL_SECONDS,
    _find_windows_shell,
    _windows_shell_argv,
)

# run_command(mode="detach") 启动后只观察这么久：窗口内退出如实报告退出码；
# 观察结束时仍存活只说明当时尚未退出，不能据此确认持续运行或窗口已出现。
_DETACH_OBSERVE_SECONDS = 1.0


def _split_first_program(command: str) -> str:
    """取命令行的第一个 token（可执行文件 / 程序名），只用于决定怎样启动进程。"""
    text = command.lstrip()
    if not text:
        return ""
    if text[0] == '"':
        end = text.find('"', 1)
        return text[1:end] if end != -1 else text[1:]
    return text.split(None, 1)[0]


def _resolve_windows_program(token: str) -> str | None:
    """在 PATH / 显式路径里找第一个程序；找不到返回 None（交给 PowerShell 包装层解释）。"""
    if not token or "\x00" in token:
        return None
    try:
        if "\\" in token or "/" in token or ":" in token:
            if os.path.isfile(token):
                return token
            for ext in (".exe", ".com", ".cmd", ".bat"):
                if os.path.isfile(token + ext):
                    return token + ext
            return None
        return shutil.which(token)
    except OSError:
        return None


def _windows_pe_subsystem(path: str) -> int | None:
    """读 PE OptionalHeader.Subsystem：2 = GUI，3 = 控制台。

    不是 PE 或读不到（例如应用执行别名 WindowsApps\\pwsh.exe）时返回 None。
    """
    try:
        with open(path, "rb") as handle:
            dos = handle.read(0x40)
            if len(dos) < 0x40 or dos[:2] != b"MZ":
                return None
            pe_offset = struct.unpack_from("<I", dos, 0x3C)[0]
            handle.seek(pe_offset)
            head = handle.read(24 + 70)
    except (OSError, ValueError, struct.error):
        return None
    if len(head) < 24 + 70 or head[:4] != b"PE\x00\x00":
        return None
    return int(struct.unpack_from("<H", head, 24 + 68)[0])


def _spawn_windows_detached(
    command: str, cwd: Path
) -> tuple[subprocess.Popen[Any], str, str]:
    """启动 detach 进程，返回 (proc, layer, window_kind)。

    layer 是 "direct"（直接 CreateProcess 该程序，PID 就是它自己）、"pwsh" 或
    "powershell"（PowerShell 包装层，PID 是 shell 而不是它启动的程序/窗口）。
    window_kind 是 "gui" / "console" / "console-unknown" / "powershell"。
    全部带 CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB（脱离 Muse / 测试宿主
    的 Job，关闭 Muse 或 Job 不会结束它），并且不接管道（不捕获 stdout/stderr）。
    """
    token = _split_first_program(command)
    resolved = _resolve_windows_program(token)
    base_flags = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)) | int(
        getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x1000000)
    )
    new_console = int(getattr(subprocess, "CREATE_NEW_CONSOLE", 0x10))

    wrapper = resolved is None or Path(resolved).suffix.lower() in (".cmd", ".bat")
    if wrapper:
        # .cmd/.bat 与无法在磁盘上直接解析到程序的命令（PowerShell 函数/别名/语法等）
        # 需要 shell 包装：与 wait 用同一套 PowerShell 选择和参数规则（优先 pwsh，
        # 找不到才回退 powershell.exe；不会回退 cmd）。PID 属于 PowerShell 包装层。
        selected = _find_windows_shell()
        if selected is None:
            raise FatalToolError(
                "Windows 上找不到 PowerShell（优先 pwsh，找不到时回退 Windows PowerShell 的 "
                "powershell.exe），无法启动 run_command 的 shell 包装层（不会回退 cmd）；"
                "本次没有启动任何进程。"
            )
        shell_path, shell_name = selected
        proc = subprocess.Popen(
            _windows_shell_argv(command, shell_path),
            cwd=str(cwd),
            shell=False,
            creationflags=base_flags | new_console,
        )
        return proc, shell_name, "powershell"

    subsystem = _windows_pe_subsystem(resolved)
    if subsystem == 2:  # IMAGE_SUBSYSTEM_WINDOWS_GUI
        # GUI 程序：不创建新控制台（避免残留空控制台窗口）；stdin/stdout/stderr
        # 不接 Muse 的终端与管道，用 DEVNULL。
        proc = subprocess.Popen(
            command,
            executable=resolved,
            cwd=str(cwd),
            shell=False,
            creationflags=base_flags,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return proc, "direct", "gui"

    # 控制台程序（或读不到 PE 头的应用执行别名，如 WindowsApps\\pwsh.exe）：
    # CREATE_NEW_CONSOLE 给它一个自己的、可交互的新控制台（不接 Muse 的 TTY，不捕获输出）。
    proc = subprocess.Popen(
        command,
        executable=resolved,
        cwd=str(cwd),
        shell=False,
        creationflags=base_flags | new_console,
    )
    return proc, "direct", "console-unknown" if subsystem is None else "console"


def _observe_detached_process(proc: subprocess.Popen[Any], seconds: float) -> int | None:
    """在观察窗口内轮询：仍存活返回 None；已退出返回退出码。

    None 只表示观察窗口结束时进程尚未退出，不证明它会持续运行或窗口已经出现。
    """
    deadline = time.monotonic() + seconds
    while True:
        code = proc.poll()
        if code is not None:
            return int(code)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(_POLL_SECONDS, remaining))


def _detach_layer_text(layer: str, window_kind: str, pid: int) -> str:
    if layer in ("pwsh", "powershell"):
        shell_label = "pwsh" if layer == "pwsh" else "powershell.exe"
        return (
            f"PID {pid} 是 shell 包装层（{shell_label} -Command）的 PID，"
            "不是命令实际启动的程序或窗口的 PID；"
            "它启动的程序/窗口可能有自己的 PID，本工具不做确认。"
        )
    launcher_note = (
        "如果这个文件是启动器或应用执行别名，实际程序/窗口可能是它的子进程，PID 会不同；本工具不做确认。"
    )
    if window_kind == "gui":
        return (
            f"PID {pid} 是本次直接启动的可执行文件本身（不是 shell 包装进程；GUI 子系统程序，"
            f"未创建额外的控制台窗口）。{launcher_note}"
        )
    if window_kind == "console-unknown":
        return (
            f"PID {pid} 是本次直接启动的可执行文件本身（不是 shell 包装进程；读不到 PE 头，"
            f"按控制台程序处理，已创建独立控制台窗口）。{launcher_note}"
        )
    return (
        f"PID {pid} 是本次直接启动的可执行文件本身（不是 shell 包装进程；控制台子系统程序，"
        f"已创建独立控制台窗口）。{launcher_note}"
    )


def _format_detached_outcome(
    proc: subprocess.Popen[Any],
    layer: str,
    window_kind: str,
    cwd: Path,
    exit_code: int | None,
    observed_seconds: float,
) -> str:
    if exit_code is None:
        status = (
            f"[状态] 启动请求已发出（mode=detach，未确认持续运行）：观察 {observed_seconds:.1f}s 内"
            "进程仍存活；无法确认它会持续运行，也无法确认窗口已经出现。"
            "run_command 已返回，不等待它结束（不提供它的退出码或超时）"
        )
    elif exit_code != 0:
        status = (
            f"[状态] 启动失败：进程在观察窗口 {observed_seconds:.1f}s 内退出（退出码 {exit_code}），"
            "没有保持运行；没有确认任何持续运行的进程或窗口"
        )
    else:
        status = (
            f"[状态] 启动失败（无法确认持续运行）：进程在观察窗口 {observed_seconds:.1f}s 内"
            "以退出码 0 退出。窗口或持续进程可能已经出现（例如请求交给了已有实例），"
            "但本工具无法确认，不能声称已打开"
        )
    lines = [
        status,
        f"[PID 层] {_detach_layer_text(layer, window_kind, proc.pid)}",
        f"[工作目录] {_display_path(cwd)}",
        "[说明] 该启动请求 / 进程不受 Muse 管理：不在 run_command 的 Job 里，不捕获它的 stdout/stderr，"
        "也不会因调用返回 / 工具超时 / 任务截止 / Ctrl+C / Muse 退出而被结束。"
        "需要关闭时由用户自己关闭窗口或退出程序。它拥有当前用户权限，可以访问工作区外的文件和网络（不是沙箱）。",
    ]
    return "\n".join(lines)


def _run_detached_command(command: str, target_cwd: Path) -> str:
    if os.name != "nt":
        raise FatalToolError(
            "run_command 的 mode=\"detach\" 目前只支持 Windows（需要独立控制台/GUI 进程并脱离 Muse 的 Job）："
            "本次没有启动任何进程。需要等待结果请用 mode=\"wait\"。"
        )
    try:
        proc, layer, window_kind = _spawn_windows_detached(command, target_cwd)
    except OSError as exc:
        raise FatalToolError(
            f"无法启动独立进程（cwd={_display_path(target_cwd)}）：{type(exc).__name__}: {exc}"
        ) from exc

    observed = _DETACH_OBSERVE_SECONDS
    try:
        exit_code = _observe_detached_process(proc, observed)
    except OSError as exc:
        raise FatalToolError(
            f"启动请求已发出（{_detach_layer_text(layer, window_kind, proc.pid)}），但无法确认它是否存活"
            f"（{type(exc).__name__}: {exc}）；按“无法确认”处理，没有报告启动成功。"
        ) from exc

    report = _format_detached_outcome(
        proc, layer, window_kind, target_cwd, exit_code, observed
    )
    # 进程在观察窗口内退出（无论退出码是否为 0）都不能报告启动成功：
    # 退出码 0 只说明启动请求被接受，不能证明窗口或常驻进程仍在运行。
    # 观察结束时仍存活也同样不证明持续运行或窗口已出现，报告里必须写明“无法确认”。
    if exit_code is not None:
        raise FatalToolError(report)
    return report
