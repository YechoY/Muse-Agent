"""run_command 的进程执行层：系统 shell 选择、Job Object 提交与进程树清理。

Windows：每个命令放进带 KILL_ON_JOB_CLOSE 的 Job Object，以 CREATE_SUSPENDED 启动 →
入 Job → 恢复执行；超时 / 取消 / 正常结束后清理整棵树。POSIX：start_new_session 后
按进程组 TERM → KILL。这里不涉及权限判断，授权由 run_command 入口与 gate 决定。
"""

from __future__ import annotations

import locale
import os
import shutil
import signal
import struct
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from muse.core.errors import FatalToolError
from muse.tools.command.format import CommandResult

# 取消后给 POSIX 子进程组的优雅退出宽限期；超时后 SIGKILL。
_TERMINATE_GRACE_SECONDS = 2.0
_POLL_SECONDS = 0.05
_READER_JOIN_SECONDS = 3.0


# Windows 子进程树清理：每个 run_command 启动的 shell 放进一个 Job Object，
# 以 CREATE_SUSPENDED 启动 → 入 Job → 恢复执行，保证命令自己派生的后代也在 Job 里。
# 超时 / 取消时 TerminateJobObject(整棵树)；命令正常结束后 CloseHandle（Job 带
# KILL_ON_JOB_CLOSE），后台残留的后代也被结束。这里不使用 taskkill：它会受宿主
# 环境限制（例如本仓库的 DSH 沙箱里 taskkill 返回 Access denied）。
if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _K32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _NTDLL = ctypes.WinDLL("ntdll")

    _K32.CreateJobObjectW.restype = wintypes.HANDLE
    _K32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _K32.SetInformationJobObject.restype = wintypes.BOOL
    _K32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _K32.AssignProcessToJobObject.restype = wintypes.BOOL
    _K32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _K32.TerminateJobObject.restype = wintypes.BOOL
    _K32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _K32.CloseHandle.restype = wintypes.BOOL
    _K32.CloseHandle.argtypes = [wintypes.HANDLE]
    _NTDLL.NtResumeProcess.restype = ctypes.c_long
    _NTDLL.NtResumeProcess.argtypes = [wintypes.HANDLE]

    class _JobBasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _JobExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobBasicLimitInformation),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _CREATE_SUSPENDED = 0x00000004

    def _create_windows_job() -> int | None:
        job = _K32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JobExtendedLimitInformation()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = _K32.SetInformationJobObject(
            wintypes.HANDLE(job),
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            _K32.CloseHandle(wintypes.HANDLE(job))
            return None
        return int(job)

    def _close_windows_job(job: int) -> None:
        try:
            _K32.CloseHandle(wintypes.HANDLE(job))
        except OSError:
            pass

    def _terminate_windows_job(job: int) -> None:
        try:
            _K32.TerminateJobObject(wintypes.HANDLE(job), 1)
        except OSError:
            pass

    def _start_windows_job_process(
        proc: subprocess.Popen[Any], job: int
    ) -> bool:
        """把挂起的子进程放进 Job 再恢复；失败返回 False。"""
        handle = wintypes.HANDLE(int(proc._handle))
        if not _K32.AssignProcessToJobObject(wintypes.HANDLE(job), handle):
            return False
        return _NTDLL.NtResumeProcess(handle) == 0


# ---------------------------------------------------------------------------
# 进程执行与清理
# ---------------------------------------------------------------------------


def _decode_bytes(data: bytes) -> str:
    """优先 UTF-8；不是合法 UTF-8 时退回系统首选编码并替换坏字节。"""
    if not data:
        return ""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        encoding = locale.getpreferredencoding(False) or "utf-8"
        try:
            text = data.decode(encoding)
        except (LookupError, UnicodeDecodeError):
            text = data.decode("utf-8", errors="replace")
    return text


def _read_stream(
    stream: Any, cap_bytes: int
) -> tuple[bytes, bytes, int]:
    """读取管道，只保留开头 cap_bytes 与结尾 cap_bytes 字节，避免大日志吃内存。

    必须持续读空管道（不能因为超出上限就停读），否则子进程会阻塞在写管道上。
    """
    head = bytearray()
    tail: deque[bytes] = deque()
    tail_size = 0
    total = 0
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            total += len(chunk)
            if len(head) < cap_bytes:
                take = min(cap_bytes - len(head), len(chunk))
                head.extend(chunk[:take])
                chunk = chunk[take:]
            if chunk:
                tail.append(chunk)
                tail_size += len(chunk)
                while tail and tail_size - len(tail[0]) >= cap_bytes:
                    tail_size -= len(tail.popleft())
    except (OSError, ValueError):
        pass
    if tail_size > cap_bytes:
        tail = deque([b"".join(tail)[-cap_bytes:]])
    return bytes(head), b"".join(tail), total


def _terminate_process_tree(proc: subprocess.Popen[Any], job: int | None) -> None:
    """终止整个子进程树并等待组长进程退出。

    Windows：TerminateJobObject 结束 Job 里的所有进程（命令启动时已入 Job 并
    CREATE_SUSPENDED，后代天然在 Job 里，不存在“先派生子进程再入 Job”的竞态）；
    若进程仍未退出，再退回 proc.kill()。
    POSIX：命令由 start_new_session 启动，独立进程组；先 SIGTERM 整个组，
    宽限期后只要组内还有进程就 SIGKILL 整个组（即使组长已退出）。
    """
    if os.name == "nt":
        if job is not None:
            _terminate_windows_job(job)
        try:
            proc.wait(timeout=5)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        return

    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    grace_end = time.monotonic() + _TERMINATE_GRACE_SECONDS
    while time.monotonic() < grace_end:
        if proc.poll() is not None:
            try:
                os.killpg(proc.pid, 0)
            except (ProcessLookupError, PermissionError, OSError):
                break
        time.sleep(0.05)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


# ---------------------------------------------------------------------------
# Windows 默认 shell：PowerShell（优先 pwsh，其次 Windows PowerShell 5.1）
# ---------------------------------------------------------------------------

# PowerShell 启动参数：不打印 logo、不加载任何用户 / 系统 profile、不进入交互提示。
_WINDOWS_SHELL_ARGS = ("-NoLogo", "-NoProfile", "-NonInteractive")
# `pwsh -Command` 命令失败时默认只返回 1，而不是原生程序自己的退出码。
# 紧随用户命令之后追加这一句，按 PowerShell 状态带回退出码：
#   - 最后一条命令成功（$? 为真）→ 0（不沿用更早原生命令残留的 $LASTEXITCODE）
#   - 最后一条命令失败且 $LASTEXITCODE 是非零整数 → $LASTEXITCODE
#   - 否则（没有非零 $LASTEXITCODE：单独的 cmdlet 报错、命令不存在、throw 等）→ 1
# 注意 $LASTEXITCODE 是 PowerShell 的全局状态，不会因后续 cmdlet 失败自动清零。
# 如果先前有原生命令失败留下非零值，随后 cmdlet 也失败并走到这里，返回的是那个旧值，
# 不能据此区分最后失败的是原生命令还是 cmdlet。这是有意保持的简单保证，文档如实说明。
# 用户命令文本本身作为一个完整的 -Command 参数传递；这一句只是在它结束后读取状态。
# 用户命令里的 `exit N` 会直接结束进程，不会走到这里。
_WINDOWS_EXIT_CODE_SUFFIX = (
    "\nif ($?) { exit 0 } elseif ($LASTEXITCODE -is [int] -and $LASTEXITCODE -ne 0) "
    "{ exit $LASTEXITCODE } else { exit 1 }"
)


def _resolve_pwsh_execution_alias(path: str) -> str:
    """把 Windows Store 版 pwsh 的“应用执行别名”解析成真正的 pwsh.exe 路径。

    ``%LOCALAPPDATA%\\Microsoft\\WindowsApps\\...\\pwsh.exe`` 只是应用执行别名
    （AppExecLink）：启动它时由别名桩再拉起真正的 pwsh.exe，而真正的那层进程不在
    run_command 的 Job Object 里 —— TerminateJobObject 只结束别名桩，留下的 pwsh
    和后代不会随超时/取消被清理。别名重解析点的数据里带着真实可执行文件路径，
    直接启动真实 exe 才能恢复“后代都在 Job 里”的进程树清理保证。

    非 AppExecLink、读取失败或解析不到存在的目标时原样返回（MSI 安装的 pwsh、
    其它启动器不受影响）。
    """
    if os.name != "nt":
        return path
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel32.DeviceIoControl.restype = wintypes.BOOL
        kernel32.DeviceIoControl.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            ctypes.c_void_p,
        ]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        _fsctl_get_reparse_point = 0x000900A8
        _io_reparse_tag_appexeclink = 0x8000001B
        _file_read_attributes = 0
        kernel32.CreateFileW.restype = wintypes.HANDLE
        handle = kernel32.CreateFileW(
            path,
            _file_read_attributes,
            0x7,  # FILE_SHARE_READ | WRITE | DELETE：不干扰同时运行的 pwsh
            None,
            3,  # OPEN_EXISTING
            0x02000000 | 0x00200000,  # FILE_FLAG_BACKUP_SEMANTICS | OPEN_REPARSE_POINT
            None,
        )
        if not handle or handle == wintypes.HANDLE(-1).value:
            return path
        try:
            buffer = ctypes.create_string_buffer(16 * 1024)
            returned = wintypes.DWORD()
            ok = kernel32.DeviceIoControl(
                handle,
                _fsctl_get_reparse_point,
                None,
                0,
                buffer,
                len(buffer),
                ctypes.byref(returned),
                None,
            )
            if not ok:
                return path
            data = buffer.raw[: returned.value]
            if len(data) < 12 or struct.unpack_from("<I", data, 0)[0] != _io_reparse_tag_appexeclink:
                return path
            # AppExecLink 数据：4 字节版本 + NUL 分隔的 UTF-16 字符串
            # （包族名、AppUserModelId、真实 exe 路径、...）。
            for part in data[8:].decode("utf-16-le", errors="replace").split("\x00"):
                if part.lower().endswith("pwsh.exe") and os.path.isabs(part) and os.path.isfile(part):
                    return part
            return path
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return path


def _find_windows_shell() -> tuple[str, str] | None:
    """选择 Windows 的 PowerShell 解释器：(路径, "pwsh" | "powershell")。

    优先 PowerShell 7 的 `pwsh`；只有找不到 `pwsh` 时才回退 Windows PowerShell 5.1 的
    `powershell.exe`。**不会**回退到 cmd.exe；两者都找不到返回 None（调用方必须拒绝
    执行并给出明确错误）。
    """
    pwsh = shutil.which("pwsh")
    if pwsh:
        return _resolve_pwsh_execution_alias(pwsh), "pwsh"
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if powershell:
        return powershell, "powershell"
    # Windows PowerShell 5.1 固定在 System32 下；PATH 被裁剪时仍按回退顺序找到它。
    system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
    if system_root:
        candidate = (
            Path(system_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        )
        try:
            if candidate.is_file():
                return str(candidate), "powershell"
        except OSError:
            pass
    return None


def _windows_shell_argv(command: str, shell_path: str) -> list[str]:
    """把命令字符串原样作为**一个** `-Command` 参数交给 PowerShell（不拼 shell 命令行）。"""
    return [shell_path, *_WINDOWS_SHELL_ARGS, "-Command", command + _WINDOWS_EXIT_CODE_SUFFIX]


def execute_shell_command(
    command: str,
    cwd: Path,
    timeout_seconds: float,
    *,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
    capture_bytes: int = 4096,
) -> CommandResult:
    """执行一条命令；不提供交互式 TTY，stdin 为 DEVNULL。

    Windows 上默认用 PowerShell 解释命令（优先 `pwsh`，找不到才回退
    `powershell.exe`；参数 `-NoLogo -NoProfile -NonInteractive`，不会回退 cmd）；
    非 Windows 上仍用系统 shell（/bin/sh）。命令字符串原样交给解释器，
    cwd 与 env 通过 Popen 参数传递，不做字符串拼接。默认继承当前用户环境。
    """
    started = time.monotonic()
    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "env": os.environ.copy(),
    }
    launch_args: str | list[str]
    job: int | None = None
    if os.name == "nt":
        selected = _find_windows_shell()
        if selected is None:
            raise FatalToolError(
                "Windows 上找不到 PowerShell（优先 pwsh，找不到时回退 Windows PowerShell 的 "
                "powershell.exe）：run_command 的默认 shell 是 PowerShell，不会静默回退到 cmd。"
                "请安装 PowerShell 7 或确认 powershell.exe 可用；本次没有执行任何命令。"
            )
        shell_path, _shell_name = selected
        launch_args = _windows_shell_argv(command, shell_path)
        popen_kwargs["shell"] = False
        job = _create_windows_job()
        if job is None:
            raise FatalToolError(
                "Windows 上无法创建用于清理子进程树的 Job Object；"
                "无法保证超时/取消时终止整棵进程树，已拒绝执行这条命令。"
            )
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | _CREATE_SUSPENDED
        )
    else:
        launch_args = command
        popen_kwargs["shell"] = True
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(launch_args, **popen_kwargs)
    except BaseException:
        if job is not None:
            _close_windows_job(job)
        raise
    if os.name == "nt":
        assert job is not None
        # 挂起状态下入 Job 再恢复：命令自己派生的所有后代都留在 Job 里，
        # 超时 / 取消时 TerminateJobObject 能一并结束。
        if not _start_windows_job_process(proc, job):
            _terminate_windows_job(job)
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            _close_windows_job(job)
            raise FatalToolError(
                "Windows 上无法把子进程纳入 Job Object（无法保证超时/取消时清理整棵进程树）；"
                "已终止并拒绝执行这条命令。"
            )

    captured: dict[str, tuple[bytes, bytes, int]] = {}

    def pump(key: str, stream: Any) -> None:
        try:
            captured[key] = _read_stream(stream, capture_bytes)
        except Exception:
            pass

    threads = [
        threading.Thread(
            target=pump, args=("stdout", proc.stdout), name="muse-cmd-stdout", daemon=True
        ),
        threading.Thread(
            target=pump, args=("stderr", proc.stderr), name="muse-cmd-stderr", daemon=True
        ),
    ]
    for thread in threads:
        thread.start()

    effective_deadline = started + timeout_seconds
    if deadline is not None:
        effective_deadline = min(effective_deadline, deadline)

    timed_out = False
    cancelled = False
    while True:
        try:
            proc.wait(timeout=_POLL_SECONDS)
            break
        except subprocess.TimeoutExpired:
            pass
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        if time.monotonic() >= effective_deadline:
            timed_out = True
            break

    if timed_out or cancelled:
        _terminate_process_tree(proc, job)
    else:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _terminate_process_tree(proc, job)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass

    if job is not None:
        # Windows：命令（成功/失败/超时/取消）结束后关闭 Job。KILL_ON_JOB_CLOSE
        # 会结束还留在后台的后代，输出管道也随之 EOF，读线程能正常退出。
        _close_windows_job(job)
        job = None

    duration = time.monotonic() - started
    for thread in threads:
        thread.join(timeout=_READER_JOIN_SECONDS)
    # 若仍有后代持有管道导致读线程没退出（例如 POSIX 上自行 setsid 脱离进程组的
    # 进程），它们是守护线程；不要从别的线程 close 一个正在 read 的管道（会死锁），
    # 直接带着已读取的部分返回。

    def render(key: str) -> tuple[str, int]:
        head, tail, total = captured.get(key, (b"", b"", 0))
        omitted = max(0, total - len(head) - len(tail))
        if omitted > 0:
            text = (
                _decode_bytes(head)
                + f"\n...（原始输出共 {total} 字节，中间约 {omitted} 字节未保留）...\n"
                + _decode_bytes(tail)
            )
        else:
            text = _decode_bytes(head + tail)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        return text, omitted

    stdout_text, stdout_dropped = render("stdout")
    stderr_text, stderr_dropped = render("stderr")
    return CommandResult(
        exit_code=proc.returncode,
        stdout=stdout_text,
        stderr=stderr_text,
        timed_out=timed_out,
        cancelled=cancelled,
        duration_seconds=duration,
        cwd=str(cwd),
        stdout_dropped_bytes=stdout_dropped,
        stderr_dropped_bytes=stderr_dropped,
    )
