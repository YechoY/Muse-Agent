"""run_command：交互式 CLI 在显式信任的工作区里直接执行本机命令。

覆盖：默认拒绝 / 显式信任后直接执行 / 信任绑定与撤销 / 非零退出与 stderr /
真实超时与取消清理子进程树 / 输出截断 / 不自动重试 / 权限策略不被绕过 /
主动任务与 Open Loop 不自动执行 / 环境变量不泄露。
"""

from __future__ import annotations

import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from rich.console import Console

from conftest import make_response, make_tool_call

import muse.app.chat as chat
import muse.app.cli as cli
from muse import config as muse_config
from muse.app.chat import MuseChat
from muse.core import tool as tool_module
from muse.core.capabilities import Capability
from muse.core.context import truncate_message
from muse.core.errors import FatalToolError, InvalidArgumentError
from muse.core.loop import RunResult, run_agent
from muse.core.policy import (
    PermissionPolicy,
    PolicyAction,
    default_proactive_policy,
    get_tool_capabilities,
)
from muse.core.tool import run_tool
from muse.tools import command as command_module
from muse.tools.command import detach as detach_module
from muse.tools.command import process as process_module
from muse.tools import files as files_tool
from muse.tools.command import (
    InteractiveToolGate,
    interactive_tool_gate,
    is_workspace_trusted,
    revoke_workspace_trust,
    run_command,
    run_command_authorization,
    trust_risk_notice,
    trust_status_text,
    trust_workspace,
    trusted_workspace_paths,
)


@pytest.fixture
def tmp_path():
    """本模块的临时目录：覆盖 pytest 内置 tmp_path（它用 0o700 建目录，
    在限制更严的宿主沙箱里会连创建者自己都无法列目录）。"""
    base = Path(tempfile.gettempdir()) / f"muse-run-command-{uuid.uuid4().hex}"
    base.mkdir()
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


_FAKE_SECRET = "muse-test-fake-token-not-a-real-secret-0123456789"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _ps_quote(text: str) -> str:
    """PowerShell 单引号字符串：内部的单引号写成两个，不展开变量 / 反引号 / $()。"""
    return "'" + text.replace("'", "''") + "'"


def _sh_quote(text: str) -> str:
    """POSIX sh 单引号字符串。"""
    return "'" + text.replace("'", "'\\''") + "'"


def _py(code: str) -> str:
    """用当前解释器跑一段 Python 代码（Windows 下经默认的 PowerShell，其它平台经 /bin/sh）。"""
    assert '"' not in code
    if os.name == "nt":
        return f"& {_ps_quote(sys.executable)} -c {_ps_quote(code)}"
    return f"{_sh_quote(sys.executable)} -c {_sh_quote(code)}"


def _sentinel_cmd(path: Path) -> str:
    return _py(f"from pathlib import Path; Path('{path.as_posix()}').write_text('ran', encoding='utf-8')")


@pytest.fixture
def cmd_env(tmp_path, monkeypatch):
    """临时工作区 + 临时信任文件；总开关打开，但工作区默认未信任。"""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(files_tool, "WORKSPACE", workspace)
    cfg = muse_config.CONFIG.run_command
    monkeypatch.setattr(cfg, "enabled", True)
    monkeypatch.setattr(cfg, "trust_file", str(tmp_path / "state" / "run_command_trust.json"))
    monkeypatch.setattr(cfg, "default_timeout_seconds", 10.0)
    monkeypatch.setattr(cfg, "max_timeout_seconds", 30.0)
    monkeypatch.setattr(cfg, "max_output_chars", 4000)
    return SimpleNamespace(workspace=workspace, tmp=tmp_path, cfg=cfg)


@pytest.fixture
def writer_scripts(tmp_path):
    """父进程拉起一个持续写文件的孙进程；用于验证整棵进程树被清理。"""
    child = tmp_path / "child_writer.py"
    parent = tmp_path / "parent_spawner.py"
    child.write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "target = Path(sys.argv[1])\n"
        "Path(str(target) + '.writer').write_text(str(os.getpid()), encoding='utf-8')\n"
        "while True:\n"
        "    with target.open('a', encoding='utf-8') as handle:\n"
        "        handle.write('tick\\n')\n"
        "    time.sleep(0.05)\n",
        encoding="utf-8",
    )
    parent.write_text(
        "import os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, sys.argv[2], sys.argv[1]],\n"
        "    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
        ")\n"
        "Path(sys.argv[3]).write_text(f'{os.getpid()} {child.pid}', encoding='utf-8')\n"
        "while True:\n"
        "    time.sleep(0.2)\n",
        encoding="utf-8",
    )
    return SimpleNamespace(parent=parent, child=child)


def _writer_command(scripts, sentinel: Path, pid_file: Path) -> str:
    if os.name == "nt":
        return (
            f"& {_ps_quote(sys.executable)} {_ps_quote(scripts.parent.as_posix())}"
            f" {_ps_quote(sentinel.as_posix())} {_ps_quote(scripts.child.as_posix())}"
            f" {_ps_quote(pid_file.as_posix())}"
        )
    return (
        f'"{sys.executable}" "{scripts.parent.as_posix()}"'
        f' "{sentinel.as_posix()}" "{scripts.child.as_posix()}" "{pid_file.as_posix()}"'
    )


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        if stat.rsplit(")", 1)[1].split()[0] == "Z":
            return False
    except OSError:
        pass
    return True


def _wait_dead(pids: list[int], timeout: float = 10.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if all(not _pid_alive(pid) for pid in pids):
            return True
        time.sleep(0.05)
    return False


def _read_pids(pid_file: Path) -> list[int]:
    assert pid_file.exists(), "父进程尚未写出 PID 文件"
    return [int(part) for part in pid_file.read_text(encoding="utf-8").split()]


def _events(events: list[dict], name: str) -> list[dict]:
    return [event for event in events if event.get("event") == name]


# ---------------------------------------------------------------------------
# 1. 默认不信任 / 总开关关闭
# ---------------------------------------------------------------------------


def test_default_disabled_denies_and_never_falls_back_to_host(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setattr(files_tool, "WORKSPACE", workspace)
    cfg = muse_config.CONFIG.run_command
    monkeypatch.setattr(cfg, "trust_file", str(tmp_path / "trust.json"))
    monkeypatch.setattr(cfg, "enabled", False)
    sentinel = tmp_path / "sentinel.txt"
    command = _sentinel_cmd(sentinel)

    decision = interactive_tool_gate()("run_command", {"command": command})
    assert decision.action == PolicyAction.DENY
    assert decision.allow_local_command is False
    assert "默认关闭" in decision.reason

    # 即使有人直接调 run_tool，没有交互式授权上下文也不会执行。
    with pytest.raises(FatalToolError) as info:
        run_tool("run_command", {"command": command})
    assert "只允许在交互式 CLI" in str(info.value)
    assert not sentinel.exists()

    # 直接调用工具函数也拒绝（不依赖 loop / gate）。
    with pytest.raises(FatalToolError):
        run_command(command=command)
    assert not sentinel.exists()


def test_enabled_but_untrusted_denies_and_executes_nothing(cmd_env, fake_llm):
    sentinel = cmd_env.tmp / "sentinel.txt"
    command = _sentinel_cmd(sentinel)

    decision = interactive_tool_gate()("run_command", {"command": command})
    assert decision.action == PolicyAction.DENY
    assert decision.allow_local_command is False
    assert "未被显式信任" in decision.reason

    fake = fake_llm(
        [
            make_response(tool_calls=[make_tool_call("run_command", {"command": command})]),
            make_response(content="好的"),
        ]
    )
    events: list[dict] = []
    messages = [{"role": "user", "content": "跑个命令"}]
    result = run_agent(messages, "", on_tool=events.append, tool_gate=interactive_tool_gate())
    assert result.reason == "final_answer"
    assert not sentinel.exists()
    ends = _events(events, "tool_end")
    assert len(ends) == 1 and ends[0]["ok"] is False
    assert "PermissionDenied" in (ends[0]["error"] or "")
    assert "未被显式信任" in ends[0]["content"]
    assert len(fake.calls) == 2  # 一次工具调用 + 一次最终回答，没有额外执行


# ---------------------------------------------------------------------------
# 2. 显式信任后交互式直接执行
# ---------------------------------------------------------------------------


def test_trusted_interactive_loop_executes_without_per_call_approval(cmd_env, fake_llm):
    subdir = cmd_env.workspace / "sub"
    subdir.mkdir()
    out_file = cmd_env.tmp / "out.txt"
    cwd_file = cmd_env.tmp / "cwd.txt"
    code = (
        "import os;from pathlib import Path;"
        f"Path('{out_file.as_posix()}').write_text('written', encoding='utf-8');"
        f"Path('{cwd_file.as_posix()}').write_text(os.getcwd(), encoding='utf-8');"
        "print('HELLO-FROM-COMMAND')"
    )
    assert trust_workspace(cmd_env.workspace) == os.path.realpath(str(cmd_env.workspace))
    assert is_workspace_trusted() is True

    fake = fake_llm(
        [
            make_response(
                tool_calls=[
                    make_tool_call(
                        "run_command", {"command": _py(code), "cwd": "sub"}, call_id="cmd_1"
                    )
                ]
            ),
            make_response(content="命令执行完了"),
        ]
    )
    events: list[dict] = []
    messages = [{"role": "user", "content": "请用 run_command 做点事"}]
    result = run_agent(messages, "", on_tool=events.append, tool_gate=interactive_tool_gate())

    assert result.reason == "final_answer"
    assert out_file.read_text(encoding="utf-8") == "written"
    assert os.path.normcase(os.path.realpath(cwd_file.read_text(encoding="utf-8"))) == (
        os.path.normcase(os.path.realpath(str(subdir)))
    )
    ends = _events(events, "tool_end")
    assert len(ends) == 1 and ends[0]["ok"] is True
    report = ends[0]["content"]
    assert "[状态] 成功（退出码 0）" in report
    assert "[退出码] 0" in report
    assert "HELLO-FROM-COMMAND" in report

    tool_messages = [m for m in messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["content"] == report
    # 直接执行：第一次模型响应带了 run_command，第二次就是最终回答，没有审批往返。
    assert len(fake.calls) == 2
    specs = fake.calls[0]["tools"]
    run_command_specs = [s for s in specs if s["function"]["name"] == "run_command"]
    assert run_command_specs, "run_command 应该在工具说明书里"
    assert "不是沙箱" in run_command_specs[0]["function"]["description"]


def test_system_shell_works_and_stdin_is_closed(cmd_env):
    trust_workspace(cmd_env.workspace)
    shell_command = "Write-Output 'shell-ok'" if os.name == "nt" else "printf 'shell-ok\\n'"
    with run_command_authorization(True):
        echoed = run_tool("run_command", {"command": shell_command})
        eof = run_tool(
            "run_command",
            {"command": _py("import sys;print('eof:' + repr(sys.stdin.read()))")},
        )
    assert "shell-ok" in echoed
    assert "[状态] 成功（退出码 0）" in echoed
    assert "eof:''" in eof


def test_tool_spec_is_small_and_not_retry_safe():
    spec = next(
        s["function"] for s, _ in tool_module._tools.values() if s["function"]["name"] == "run_command"
    )
    assert set(spec["parameters"]["properties"]) == {"command", "cwd", "timeout_seconds", "mode"}
    assert spec["parameters"]["required"] == ["command"]
    assert "不是沙箱" in spec["description"]
    assert "工作区外" in spec["description"]
    assert "PowerShell" in spec["description"]
    assert "pwsh" in spec["description"] and "powershell.exe" in spec["description"]
    assert "cmd.exe /c" in spec["description"]
    assert tool_module._retry_safe["run_command"] is False
    assert tool_module._timeout_managed["run_command"] is True
    assert get_tool_capabilities("run_command") == frozenset({Capability.EXECUTE})


# ---------------------------------------------------------------------------
# 3. 信任绑定路径 / 撤销立即拒绝 / 持久化往返
# ---------------------------------------------------------------------------


def test_trust_is_bound_to_workspace_and_survives_reload(cmd_env, monkeypatch):
    other = cmd_env.tmp / "other_workspace"
    other.mkdir()
    assert trusted_workspace_paths() == ([], None)
    assert trust_status_text() and "未信任" in trust_status_text()

    saved = trust_workspace(cmd_env.workspace)
    assert saved == os.path.realpath(str(cmd_env.workspace))
    trust_file = Path(cmd_env.cfg.trust_file)
    assert trust_file.exists()
    data = __import__("json").loads(trust_file.read_text(encoding="utf-8"))
    assert data["trusted_workspaces"] == [saved]

    # 模拟“重新启动”：重新从磁盘读取，不需要内存状态。
    assert is_workspace_trusted(cmd_env.workspace) is True
    assert is_workspace_trusted(other) is False
    assert interactive_tool_gate()("run_command", {"command": "echo hi"}).action == PolicyAction.ALLOW

    # 换工作区：另一个路径没有信任，不能沿用。
    monkeypatch.setattr(files_tool, "WORKSPACE", other)
    assert is_workspace_trusted() is False
    moved = interactive_tool_gate()("run_command", {"command": "echo hi"})
    assert moved.action == PolicyAction.DENY and moved.allow_local_command is False

    # 信任另一个工作区不影响原来的；两个都被显式记录。
    trust_workspace(other)
    assert set(trusted_workspace_paths()[0]) == {saved, os.path.realpath(str(other))}
    monkeypatch.setattr(files_tool, "WORKSPACE", cmd_env.workspace)

    # 撤销：立即对新命令生效，并持久化。
    assert revoke_workspace_trust(cmd_env.workspace) is True
    assert is_workspace_trusted(cmd_env.workspace) is False
    data2 = __import__("json").loads(trust_file.read_text(encoding="utf-8"))
    assert data2["trusted_workspaces"] == [os.path.realpath(str(other))]
    denied = interactive_tool_gate()("run_command", {"command": "echo hi"})
    assert denied.action == PolicyAction.DENY and "未被显式信任" in denied.reason
    assert revoke_workspace_trust(cmd_env.workspace) is False


def test_path_traversal_style_spelling_does_not_create_a_second_trust_key(cmd_env):
    trust_workspace(cmd_env.workspace)
    spelled_differently = Path(str(cmd_env.workspace) + os.sep + "sub" + os.sep + "..")
    (cmd_env.workspace / "sub").mkdir()
    assert is_workspace_trusted(spelled_differently) is True
    revoke_workspace_trust(spelled_differently)
    assert is_workspace_trusted(cmd_env.workspace) is False


def test_corrupt_trust_file_fails_closed(cmd_env):
    trust_file = Path(cmd_env.cfg.trust_file)
    trust_file.parent.mkdir(parents=True, exist_ok=True)
    trust_file.write_text("{not json", encoding="utf-8")
    assert is_workspace_trusted(cmd_env.workspace) is False
    entries, error = trusted_workspace_paths()
    assert entries == [] and error and "信任记录无法读取" in error
    with pytest.raises(RuntimeError):
        trust_workspace(cmd_env.workspace)
    # 损坏的记录不会被静默覆盖
    assert trust_file.read_text(encoding="utf-8") == "{not json"
    decision = interactive_tool_gate()("run_command", {"command": "echo hi"})
    assert decision.action == PolicyAction.DENY


# ---------------------------------------------------------------------------
# 4/7. 非零退出、stderr、不自动重试
# ---------------------------------------------------------------------------


def test_nonzero_exit_reports_failure_with_stderr_and_no_retry(cmd_env, fake_llm):
    trust_workspace(cmd_env.workspace)
    code = "import sys;print('stdout-line');print('stderr-line', file=sys.stderr);sys.exit(3)"
    command = _py(code)

    fake = fake_llm(
        [
            make_response(tool_calls=[make_tool_call("run_command", {"command": command})]),
            make_response(content="失败也没关系"),
        ]
    )
    events: list[dict] = []
    messages = [{"role": "user", "content": "运行一个会失败的命令"}]
    result = run_agent(messages, "", on_tool=events.append, tool_gate=interactive_tool_gate())
    assert result.reason == "final_answer"
    end = _events(events, "tool_end")[0]
    assert end["ok"] is False
    assert end["error"].startswith("FatalToolError")
    content = end["content"]
    assert "[状态] 失败（退出码 3）" in content
    assert "[退出码] 3" in content
    assert "[状态] 成功" not in content
    assert "stdout-line" in content
    assert "[stderr]" in content and "stderr-line" in content
    # 只执行了一次命令：两次模型调用分别对应工具调用与最终回答，没有自动重试。
    assert len(fake.calls) == 2
    tool_messages = [m for m in messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1 and "stderr-line" in tool_messages[0]["content"]

    with pytest.raises(FatalToolError) as info:
        with run_command_authorization(True):
            run_command(command=command)
    assert "[状态] 失败（退出码 3）" in str(info.value)
    assert "stderr-line" in str(info.value)


# ---------------------------------------------------------------------------
# 5. 真实超时 / 取消：清理整棵进程树，不留孤儿
# ---------------------------------------------------------------------------


def test_timeout_kills_process_tree_and_leaves_no_orphans(cmd_env, writer_scripts):
    trust_workspace(cmd_env.workspace)
    sentinel = cmd_env.tmp / "ticks_timeout.txt"
    pid_file = cmd_env.tmp / "pids_timeout.txt"
    command = _writer_command(writer_scripts, sentinel, pid_file)

    started = time.monotonic()
    with pytest.raises(FatalToolError) as info:
        with run_command_authorization(True):
            # 超时值要留足 PowerShell → Python 父进程 → 子进程写 PID 文件的启动余量；
            # 被测的是“超时后清理整棵进程树”，不是“辅助程序能在 2 秒内就绪”。
            run_tool("run_command", {"command": command, "timeout_seconds": 5.0})
    elapsed = time.monotonic() - started
    report = str(info.value)
    assert "[状态] 超时" in report and "已终止子进程树" in report
    assert "[超时上限]" not in report  # 5s 在 30s 硬上限内，没有被截断
    assert elapsed < 20, f"超时后返回过慢：{elapsed:.1f}s"

    parent_pid, child_pid = _read_pids(pid_file)
    writer_pid = int(Path(str(sentinel) + ".writer").read_text(encoding="utf-8"))
    assert _wait_dead([parent_pid, child_pid, writer_pid]), (
        f"超时后仍有存活进程：parent={_pid_alive(parent_pid)}, child={_pid_alive(child_pid)}, "
        f"writer={_pid_alive(writer_pid)}"
    )
    assert sentinel.exists() and sentinel.stat().st_size > 0
    size = sentinel.stat().st_size
    time.sleep(0.6)
    assert sentinel.stat().st_size == size, "超时后仍有孤儿进程在写文件"


def test_cancel_through_run_tool_kills_process_tree(cmd_env, writer_scripts):
    trust_workspace(cmd_env.workspace)
    sentinel = cmd_env.tmp / "ticks_cancel.txt"
    pid_file = cmd_env.tmp / "pids_cancel.txt"
    command = _writer_command(writer_scripts, sentinel, pid_file)
    cancel = threading.Event()
    outcome: dict[str, str] = {}

    def target() -> None:
        try:
            with run_command_authorization(True):
                outcome["content"] = run_tool(
                    "run_command",
                    {"command": command, "timeout_seconds": 25.0},
                    cancel_event=cancel,
                )
        except FatalToolError as exc:
            outcome["error"] = str(exc)
        except BaseException as exc:  # pragma: no cover - 失败时帮助定位
            outcome["other"] = f"{type(exc).__name__}: {exc}"

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    end = time.monotonic() + 15
    while time.monotonic() < end and not (pid_file.exists() and sentinel.exists()):
        time.sleep(0.05)
    assert pid_file.exists() and sentinel.exists()
    cancel.set()
    thread.join(timeout=20)
    assert not thread.is_alive(), "取消后 run_tool 迟迟不返回"
    assert "other" not in outcome, outcome.get("other")
    report = outcome.get("error", "")
    assert "[状态] 已取消（已终止子进程树）" in report
    parent_pid, child_pid = _read_pids(pid_file)
    writer_pid = int(Path(str(sentinel) + ".writer").read_text(encoding="utf-8"))
    assert _wait_dead([parent_pid, child_pid, writer_pid]), "取消后仍有存活进程"
    size = sentinel.stat().st_size
    time.sleep(0.6)
    assert sentinel.stat().st_size == size, "取消后仍有孤儿进程在写文件"


# ---------------------------------------------------------------------------
# 6. 输出截断
# ---------------------------------------------------------------------------


def test_large_output_is_truncated_with_head_tail_and_notice(cmd_env):
    cmd_env.cfg.max_output_chars = 800  # 低于 agent.max_tool_chars=2000，budget 取 800
    trust_workspace(cmd_env.workspace)
    code = (
        "import sys;"
        "sys.stdout.write('HEAD_MARKER' + 'x' * 30000 + 'TAIL_MARKER');"
        "sys.stderr.write('ERR_HEAD' + 'y' * 3000 + 'ERR_TAIL')"
    )
    with run_command_authorization(True):
        report = run_tool("run_command", {"command": _py(code)})
    assert len(report) <= 800, len(report)
    assert "[状态] 成功（退出码 0）" in report
    assert "HEAD_MARKER" in report and "TAIL_MARKER" in report
    assert "ERR_HEAD" in report and "ERR_TAIL" in report
    assert "[输出截断]" in report and "省略约" in report
    assert report.count("x") < 400 and report.count("y") < 400
    # 本工具已经按上限裁剪，agent 上下文层不应再从头部截掉结尾/提示。
    wrapped = truncate_message({"role": "tool", "tool_call_id": "t", "content": report})
    assert wrapped["content"] == report
    assert "TAIL_MARKER" in wrapped["content"] and "ERR_TAIL" in wrapped["content"]


def test_failure_message_wrapper_still_fits_the_context_limit(cmd_env):
    cmd_env.cfg.max_output_chars = 20000  # 超过上下文预算：effective = 2000 - 80
    trust_workspace(cmd_env.workspace)
    code = "import sys;sys.stdout.write('HEAD' + 'z' * 40000 + 'TAIL');sys.exit(4)"
    with pytest.raises(FatalToolError) as info:
        with run_command_authorization(True):
            run_tool("run_command", {"command": _py(code)})
    report = str(info.value)
    assert "[输出截断]" in report and "HEAD" in report and "TAIL" in report
    assert "[状态] 失败（退出码 4）" in report
    wrapped = f"工具无法使用：{report}。换个办法。"
    truncated = truncate_message({"role": "tool", "tool_call_id": "t", "content": wrapped})
    assert "(已截断)" not in truncated["content"]
    assert truncated["content"] == wrapped
    assert "TAIL" in truncated["content"] and "换个办法" in truncated["content"]


# ---------------------------------------------------------------------------
# 参数校验 / 超时上限
# ---------------------------------------------------------------------------


def test_timeout_is_clamped_and_validated(cmd_env):
    # 这里验证的是“请求超时被夹紧到上限并生效”。PowerShell + Python 的启动耗时在机器忙时可能
    # 超过 1 秒；上限若贴着启动耗时，测到的就是启动时序而不是夹紧逻辑，因此留出充足余量。
    cmd_env.cfg.default_timeout_seconds = 5.0
    cmd_env.cfg.max_timeout_seconds = 6.0
    trust_workspace(cmd_env.workspace)
    with run_command_authorization(True):
        report = run_tool(
            "run_command", {"command": _py("print('clamped-ok')"), "timeout_seconds": 30}
        )
    assert "clamped-ok" in report
    assert "[超时上限] 请求 30s 超过上限，已按 6s 执行" in report
    assert "[状态] 成功（退出码 0）" in report

    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(InvalidArgumentError):
            with run_command_authorization(True):
                run_tool(
                    "run_command",
                    {"command": _py("print('nope')"), "timeout_seconds": bad},
                )
    with pytest.raises(InvalidArgumentError):
        with run_command_authorization(True):
            run_tool("run_command", {"command": _py("print('nope')"), "timeout_seconds": "soon"})
    with pytest.raises(InvalidArgumentError):
        with run_command_authorization(True):
            run_tool("run_command", {"command": "   "})

    missing = cmd_env.tmp / "does-not-exist"
    with pytest.raises(InvalidArgumentError) as info:
        with run_command_authorization(True):
            run_tool("run_command", {"command": _py("print('nope')"), "cwd": str(missing)})
    assert "cwd 不存在" in str(info.value)
    not_dir = cmd_env.tmp / "a_file.txt"
    not_dir.write_text("x", encoding="utf-8")
    with pytest.raises(InvalidArgumentError) as info2:
        with run_command_authorization(True):
            run_tool("run_command", {"command": _py("print('nope')"), "cwd": str(not_dir)})
    assert "cwd 不是目录" in str(info2.value)


def test_run_command_config_defaults_and_validation():
    cfg = muse_config.RunCommandConfig()
    assert cfg.enabled is False
    assert cfg.trust_file == "data/run_command_trust.json"
    assert cfg.default_timeout_seconds == 60.0
    assert cfg.max_timeout_seconds == 300.0
    assert cfg.max_output_chars == 4000
    with pytest.raises(ValidationError):
        muse_config.RunCommandConfig(default_timeout_seconds=10, max_timeout_seconds=5)
    with pytest.raises(ValidationError):
        muse_config.RunCommandConfig(max_output_chars=50)
    with pytest.raises(ValidationError):
        muse_config.RunCommandConfig(default_timeout_seconds=0)
    # 仓库自带配置里不默认开启
    assert muse_config.RunCommandConfig().enabled is False


# ---------------------------------------------------------------------------
# 8. 权限策略不被绕过 / 能力通配不授权本机命令 / 主动任务与 Open Loop
# ---------------------------------------------------------------------------


def test_trust_scopes_run_command_only_and_respects_ask_deny(cmd_env):
    trust_workspace(cmd_env.workspace)
    gate = interactive_tool_gate()
    allowed = gate("run_command", {"command": "echo hi"})
    assert allowed.action == PolicyAction.ALLOW and allowed.allow_local_command is True

    other = gate("read_file", {"path": "a.txt"})
    assert other.allow_local_command is False

    custom = InteractiveToolGate(
        PermissionPolicy.from_rules(default="allow", ask=("run_command", "write_file"), deny=("delete_file",))
    )
    asked = custom("run_command", {"command": "echo hi"})
    assert asked.action == PolicyAction.ASK and asked.allow_local_command is False
    write = custom("write_file", {"path": "a.txt", "content": "x"})
    assert write.action == PolicyAction.ASK and write.allow_local_command is False
    deleted = custom("delete_file", {"path": "a.txt"})
    assert deleted.action == PolicyAction.DENY and deleted.allow_local_command is False


def test_interactive_policy_ask_and_deny_still_apply(cmd_env, fake_llm, monkeypatch):
    trust_workspace(cmd_env.workspace)
    monkeypatch.setattr(muse_config.CONFIG.interactive, "ask", ["write_file"])
    monkeypatch.setattr(muse_config.CONFIG.interactive, "deny", ["read_file"])

    # 需要确认的 write_file 不会被静默执行，也不会因为工作区已信任而被放行。
    target = cmd_env.workspace / "should-not-exist.txt"
    fake = fake_llm(
        [
            make_response(
                tool_calls=[
                    make_tool_call(
                        "write_file",
                        {"path": "should-not-exist.txt", "content": "x"},
                    )
                ]
            )
        ]
    )
    messages = [{"role": "user", "content": "写文件"}]
    result = run_agent(messages, "", tool_gate=interactive_tool_gate())
    assert result.reason == "awaiting_approval"
    assert not target.exists()
    assert len(fake.calls) == 1
    tool_messages = [m for m in messages if m.get("role") == "tool"]
    assert tool_messages and "尚未执行" in tool_messages[0]["content"]

    # 被拒绝的 read_file 不会执行。
    fake2 = fake_llm(
        [
            make_response(tool_calls=[make_tool_call("read_file", {"path": "a.txt"})]),
            make_response(content="结束"),
        ]
    )
    events: list[dict] = []
    messages2 = [{"role": "user", "content": "读文件"}]
    result2 = run_agent(messages2, "", on_tool=events.append, tool_gate=interactive_tool_gate())
    assert result2.reason == "final_answer"
    end = _events(events, "tool_end")[0]
    assert end["ok"] is False and "PermissionDenied" in (end["error"] or "")

    # 已信任工作区的 run_command 仍然可用（只对这一个内置工具开放）。
    assert interactive_tool_gate()("run_command", {"command": "echo hi"}).action == PolicyAction.ALLOW


def test_capability_allow_rule_alone_does_not_authorize_local_command(cmd_env, fake_llm):
    trust_workspace(cmd_env.workspace)
    sentinel = cmd_env.tmp / "cap_sentinel.txt"
    fake = fake_llm(
        [
            make_response(
                tool_calls=[make_tool_call("run_command", {"command": _sentinel_cmd(sentinel)})]
            ),
            make_response(content="结束"),
        ]
    )
    events: list[dict] = []
    messages = [{"role": "user", "content": "试试"}]
    policy = PermissionPolicy.from_rules(default="allow", allow=("cap:execute",))
    # 即使策略按能力通配放行了 execute，普通 gate 不会给出 allow_local_command。
    authorization = policy.decide("run_command", {"command": "x"})
    assert authorization.action == PolicyAction.ALLOW
    assert authorization.allow_local_command is False
    result = run_agent(messages, "", on_tool=events.append, tool_gate=policy.authorize)
    assert result.reason == "final_answer"
    assert not sentinel.exists()
    end = _events(events, "tool_end")[0]
    assert end["ok"] is False
    assert "只允许在交互式 CLI" in end["content"]
    assert len(fake.calls) == 2


def test_proactive_and_open_loop_defaults_do_not_auto_execute(cmd_env, fake_llm):
    trust_workspace(cmd_env.workspace)
    assert cmd_env.cfg.enabled is True

    # 主动任务默认策略：run_command 需要 ask，不带本机命令授权。
    proactive = default_proactive_policy()
    decision = proactive.decide("run_command", {"command": "echo hi"})
    assert decision.action == PolicyAction.ASK
    assert decision.allow_local_command is False
    # Open Loop 服务默认也是 CONFIG.proactive 构造的同一套策略。
    from muse.core.policy import policy_from_config

    open_loop_policy = policy_from_config(muse_config.CONFIG.proactive)
    loop_decision = open_loop_policy.decide("run_command", {"command": "echo hi"})
    assert loop_decision.action == PolicyAction.ASK
    assert loop_decision.allow_local_command is False

    # 通过主动策略的闸门跑 loop：只挂起等审批，工作区信任不会被带进后台。
    sentinel = cmd_env.tmp / "proactive_sentinel.txt"
    fake = fake_llm(
        [
            make_response(
                tool_calls=[make_tool_call("run_command", {"command": _sentinel_cmd(sentinel)})]
            )
        ]
    )
    events: list[dict] = []
    messages = [{"role": "user", "content": "后台任务"}]
    result = run_agent(messages, "", on_tool=events.append, tool_gate=proactive.authorize)
    assert result.reason == "awaiting_approval"
    assert result.pending_actions and result.pending_actions[0].tool_name == "run_command"
    assert not sentinel.exists()
    end = _events(events, "tool_end")[0]
    assert end["ok"] is False and "需要用户批准" in end["content"]

    # 即使主动策略被配置成 allow，tool 本身也不认这种授权（没有交互式上下文）。
    sentinel2 = cmd_env.tmp / "proactive_sentinel2.txt"
    fake2 = fake_llm(
        [
            make_response(
                tool_calls=[make_tool_call("run_command", {"command": _sentinel_cmd(sentinel2)})]
            ),
            make_response(content="结束"),
        ]
    )
    allow_all = PermissionPolicy.from_rules(default="allow", allow=("run_command",))
    messages2 = [{"role": "user", "content": "后台任务2"}]
    events2: list[dict] = []
    result2 = run_agent(
        messages2, "", on_tool=events2.append, tool_gate=allow_all.authorize
    )
    assert result2.reason == "final_answer"
    assert not sentinel2.exists()
    end2 = _events(events2, "tool_end")[0]
    assert end2["ok"] is False and "只允许在交互式 CLI" in end2["content"]
    assert len(fake2.calls) == 2


# ---------------------------------------------------------------------------
# 9. 环境变量继承但不泄露
# ---------------------------------------------------------------------------


def test_sensitive_environment_is_inherited_but_not_dumped(cmd_env, monkeypatch):
    monkeypatch.setenv("MUSE_RUN_COMMAND_TEST_SECRET", _FAKE_SECRET)
    trust_workspace(cmd_env.workspace)
    code = (
        "import os, sys;"
        "print('env-ok' if os.environ.get('MUSE_RUN_COMMAND_TEST_SECRET') == '"
        + _FAKE_SECRET
        + "' else 'env-missing');"
        "print('error-line', file=sys.stderr);"
        "sys.exit(2)"
    )
    command = _py(code)
    with pytest.raises(FatalToolError) as info:
        with run_command_authorization(True):
            run_tool("run_command", {"command": command})
    report = str(info.value)
    assert "env-ok" in report and "error-line" in report
    assert _FAKE_SECRET not in report
    assert "MUSE_RUN_COMMAND_TEST_SECRET" not in report
    assert "PATH=" not in report

    with pytest.raises(InvalidArgumentError) as info2:
        with run_command_authorization(True):
            run_tool("run_command", {"command": command, "cwd": "missing-dir"})
    assert _FAKE_SECRET not in str(info2.value)

    with run_command_authorization(True):
        ok_report = run_tool("run_command", {"command": _py("print('plain-output')")})
    assert "plain-output" in ok_report
    assert _FAKE_SECRET not in ok_report and "PATH=" not in ok_report

    status = trust_status_text()
    assert _FAKE_SECRET not in status and "PATH=" not in status
    notice = trust_risk_notice(cmd_env.workspace)
    assert "不是沙箱" in notice and "网络" in notice and "工作区以外" in notice


# ---------------------------------------------------------------------------
# CLI 接线：交互式 chat 与 --plain 入口都带交互式 gate
# ---------------------------------------------------------------------------


class _FakeInbox:
    def __init__(self, items: list[str]) -> None:
        self.items = list(items)

    def take_nowait(self):
        return self.items.pop(0) if self.items else None

    def get(self):
        return self.items.pop(0) if self.items else None

    def put(self, *_args, **_kwargs) -> None:
        pass

    def drain(self) -> list[str]:
        items, self.items = self.items, []
        return items

    def close(self) -> None:
        pass


class _FakeRecorder:
    def __init__(self, *args, **kwargs) -> None:
        self.store = object()

    def get_open_episode(self, session_id):
        return None

    def ensure_open_episode(self, session_id):
        return SimpleNamespace(id=f"ep-{session_id}")

    def append_message(self, *args, **kwargs) -> None:
        pass

    def record_messages(self, *args, **kwargs) -> int:
        return 0

    def seal_episode(self, *args, **kwargs) -> None:
        pass


class _FakeRenderer:
    def __init__(self, *args, **kwargs) -> None:
        self.printed = False

    def close(self) -> None:
        pass

    def say(self, text) -> None:
        pass

    def token(self, text) -> None:
        pass

    def reasoning(self, text) -> None:
        pass

    def tool(self, event) -> None:
        pass

    def steer(self, text) -> None:
        pass


def test_plain_cli_runner_passes_interactive_gate(cmd_env, monkeypatch):
    trust_workspace(cmd_env.workspace)
    captured: dict = {}

    def fake_agent(messages, summary="", **kwargs):
        captured.update(kwargs)
        return RunResult(reply="好的", steps=1, reason="final_answer", summary=summary)

    monkeypatch.setattr(cli, "run_agent", fake_agent)
    monkeypatch.setattr(cli, "SteeringInbox", lambda: _FakeInbox(["hello", "exit"]))
    monkeypatch.setattr(cli, "_start_stdin_reader", lambda inbox: None)
    monkeypatch.setattr(cli, "EpisodeRecorder", _FakeRecorder)
    monkeypatch.setattr(cli, "ConsoleRenderer", _FakeRenderer)
    monkeypatch.setattr(cli, "build_system_prompt", lambda user="": "system")
    monkeypatch.setattr(cli, "load_session", lambda sid: {"messages": [], "summary": ""})
    monkeypatch.setattr(cli, "save_session", lambda *args, **kwargs: None)
    args = SimpleNamespace(
        new=None, hide_thinking=True, no_smooth=True, no_memory_worker=True
    )
    cli._run_plain(args, "run-command-test")

    gate = captured.get("tool_gate")
    assert isinstance(gate, InteractiveToolGate)
    decision = gate("run_command", {"command": "echo hi"})
    assert decision.action == PolicyAction.ALLOW and decision.allow_local_command is True
    # gate 在创建时读取 interactive 配置；改配置后用新 gate 验证其他工具仍受策略约束。
    monkeypatch.setattr(
        muse_config.CONFIG.interactive, "ask", ["write_file", "run_command"]
    )
    fresh_gate = InteractiveToolGate()
    assert fresh_gate("write_file", {"path": "a.txt", "content": "x"}).action == PolicyAction.ASK
    assert fresh_gate("run_command", {"command": "echo hi"}).action == PolicyAction.ASK
    monkeypatch.setattr(muse_config.CONFIG.interactive, "ask", [])
    monkeypatch.setattr(muse_config.CONFIG.interactive, "deny", ["run_command"])
    assert InteractiveToolGate()("run_command", {"command": "echo hi"}).action == PolicyAction.DENY


def test_plain_cli_keyboard_interrupt_sets_cancel_event_before_saving(cmd_env, monkeypatch):
    """--plain：每轮都把 cancel_event 传给 run_agent，捕获 Ctrl+C 后先 set 再保存会话。"""
    captured: dict = {}
    saved: dict = {}

    def interrupted_agent(messages, summary="", **kwargs):
        captured["cancel_event"] = kwargs.get("cancel_event")
        raise KeyboardInterrupt

    def fake_save(*args, **kwargs):
        event = captured.get("cancel_event")
        saved["set_at_save"] = isinstance(event, threading.Event) and event.is_set()

    monkeypatch.setattr(cli, "run_agent", interrupted_agent)
    monkeypatch.setattr(cli, "SteeringInbox", lambda: _FakeInbox(["hello", "exit"]))
    monkeypatch.setattr(cli, "_start_stdin_reader", lambda inbox: None)
    monkeypatch.setattr(cli, "EpisodeRecorder", _FakeRecorder)
    monkeypatch.setattr(cli, "ConsoleRenderer", _FakeRenderer)
    monkeypatch.setattr(cli, "build_system_prompt", lambda user="": "system")
    monkeypatch.setattr(cli, "load_session", lambda sid: {"messages": [], "summary": ""})
    monkeypatch.setattr(cli, "save_session", fake_save)
    args = SimpleNamespace(
        new=None, hide_thinking=True, no_smooth=True, no_memory_worker=True
    )

    cli._run_plain(args, "run-command-cancel-event-test")

    event = captured.get("cancel_event")
    assert isinstance(event, threading.Event), "_run_plain 必须为每轮创建 cancel_event 并传给 run_agent"
    assert event.is_set(), "捕获 KeyboardInterrupt 后必须设置传给 agent 的 cancel_event"
    assert saved.get("set_at_save") is True, "应先 set cancel_event，再保存会话"


def test_plain_cli_keyboard_interrupt_cancels_real_run_command_tree(
    cmd_env, writer_scripts, monkeypatch
):
    """--plain 的真实 run_command 子进程：主线程中断后整棵进程树被清理，不再写文件。

    这里用 fake run_agent 在后台线程里走真实的 run_tool + run_command（与 loop 相同：
    run_tool 把命令放进线程池，调用线程阻塞等待），然后在 agent 线程模拟 Ctrl+C 的
    KeyboardInterrupt；_run_plain 必须 set 它传给 agent 的 cancel_event，命令才会被终止。
    """
    trust_workspace(cmd_env.workspace)
    sentinel = cmd_env.tmp / "ticks_plain_interrupt.txt"
    pid_file = cmd_env.tmp / "pids_plain_interrupt.txt"
    command = _writer_command(writer_scripts, sentinel, pid_file)
    captured: dict = {}
    outcome: dict = {}
    saved: dict = {}

    def interrupting_agent(messages, summary="", **kwargs):
        cancel_event = kwargs["cancel_event"]
        gate = kwargs["tool_gate"]
        captured["cancel_event"] = cancel_event
        decision = gate("run_command", {"command": command, "timeout_seconds": 25.0})
        assert decision.action == PolicyAction.ALLOW and decision.allow_local_command is True

        def run_real_tool() -> None:
            try:
                with run_command_authorization(True):
                    run_tool(
                        "run_command",
                        {"command": command, "timeout_seconds": 25.0},
                        cancel_event=cancel_event,
                    )
            except BaseException as exc:
                outcome["error"] = exc

        worker = threading.Thread(target=run_real_tool, daemon=True)
        captured["worker"] = worker
        worker.start()
        writer_pid_file = Path(str(sentinel) + ".writer")
        end = time.monotonic() + 15
        while time.monotonic() < end and not (
            pid_file.exists() and sentinel.exists() and writer_pid_file.exists()
        ):
            time.sleep(0.05)
        assert pid_file.exists() and sentinel.exists() and writer_pid_file.exists(), (
            "writer 进程树未能在 15s 内启动"
        )
        raise KeyboardInterrupt

    def fake_save(*args, **kwargs):
        saved["set_at_save"] = captured["cancel_event"].is_set()

    monkeypatch.setattr(cli, "run_agent", interrupting_agent)
    monkeypatch.setattr(cli, "SteeringInbox", lambda: _FakeInbox(["hello", "exit"]))
    monkeypatch.setattr(cli, "_start_stdin_reader", lambda inbox: None)
    monkeypatch.setattr(cli, "EpisodeRecorder", _FakeRecorder)
    monkeypatch.setattr(cli, "ConsoleRenderer", _FakeRenderer)
    monkeypatch.setattr(cli, "build_system_prompt", lambda user="": "system")
    monkeypatch.setattr(cli, "load_session", lambda sid: {"messages": [], "summary": ""})
    monkeypatch.setattr(cli, "save_session", fake_save)
    args = SimpleNamespace(
        new=None, hide_thinking=True, no_smooth=True, no_memory_worker=True
    )

    cli._run_plain(args, "run-command-interrupt-test")

    assert captured["cancel_event"].is_set()
    assert saved.get("set_at_save") is True, "应先 set cancel_event，再保存会话"

    captured["worker"].join(timeout=20)
    assert not captured["worker"].is_alive(), "中断后 run_tool 迟迟不返回"
    assert isinstance(outcome.get("error"), FatalToolError), outcome.get("error")
    assert "已取消" in str(outcome["error"])

    parent_pid, child_pid = _read_pids(pid_file)
    writer_pid = int(Path(str(sentinel) + ".writer").read_text(encoding="utf-8"))
    assert _wait_dead([parent_pid, child_pid, writer_pid]), (
        f"中断后仍有存活进程：parent={_pid_alive(parent_pid)}, child={_pid_alive(child_pid)}, "
        f"writer={_pid_alive(writer_pid)}"
    )
    assert sentinel.exists() and sentinel.stat().st_size > 0
    size = sentinel.stat().st_size
    time.sleep(0.6)
    assert sentinel.stat().st_size == size, "中断后仍有孤儿进程在写文件"


def test_chat_worker_passes_interactive_gate_and_trust_commands_work(cmd_env, monkeypatch):
    trust_workspace(cmd_env.workspace)
    seen: dict = {}

    def fake_agent(messages, summary="", **kwargs):
        seen.update(kwargs)
        return RunResult(reply="好的", steps=1, reason="final_answer", summary=summary)

    monkeypatch.setattr(chat, "run_agent", fake_agent)
    monkeypatch.setattr(chat, "build_system_prompt", lambda user="": "system")
    fake_self = SimpleNamespace(
        messages=[{"role": "system", "content": ""}, {"role": "user", "content": "hi"}],
        summary="",
        inbox=_FakeInbox([]),
    )
    MuseChat._run_agent_worker(fake_self, "hi", _FakeRenderer(), threading.Event())
    gate = seen.get("tool_gate")
    assert isinstance(gate, InteractiveToolGate)
    assert gate("run_command", {"command": "echo hi"}).action == PolicyAction.ALLOW

    # /trust /untrust 的处理器：用真实方法 + 捕获输出的 note 对象。
    buf = StringIO()
    console = Console(
        file=buf, width=120, highlight=False, markup=False, no_color=True, force_terminal=False, color_system=None
    )
    notes: list[str] = []

    class _Box:
        def _note(self, text: str) -> None:
            notes.append(text)

    box = _Box()
    MuseChat._cmd_trust(box, "")  # 状态
    assert any("这不是沙箱" in note and "已信任" in note for note in notes)
    notes.clear()
    MuseChat._cmd_untrust(box)
    assert any("已撤销" in note for note in notes)
    assert is_workspace_trusted(cmd_env.workspace) is False
    notes.clear()
    MuseChat._cmd_untrust(box)
    assert any("本来就没有被信任" in note for note in notes)
    notes.clear()
    MuseChat._cmd_trust(box, "bogus")
    assert any("用法：" in note for note in notes)

    # 关闭总开关时 /trust yes 不会写入信任。
    notes.clear()
    monkeypatch.setattr(cmd_env.cfg, "enabled", False)
    MuseChat._cmd_trust(box, "yes")
    assert any("总开关未开启" in note for note in notes)
    assert is_workspace_trusted(cmd_env.workspace) is False
    notes.clear()
    monkeypatch.setattr(cmd_env.cfg, "enabled", True)
    MuseChat._cmd_trust(box, "yes")
    assert any("已显式信任该工作区" in note and "这不是沙箱" in note for note in notes)
    assert is_workspace_trusted(cmd_env.workspace) is True
    notes.clear()
    MuseChat._cmd_trust(box, "list")
    assert any("已显式信任的工作区" in note for note in notes)

    # 帮助/补全里能看到这两个命令
    assert "/trust" in chat.HELP_TEXT and "/untrust" in chat.HELP_TEXT
    assert "/trust" in chat.PARAMETERIZED_COMMANDS


# ---------------------------------------------------------------------------
# 10. run_command(mode="detach")：只用于用户明确要求打开窗口 / 终端 / 独立常驻程序
# ---------------------------------------------------------------------------


needs_windows = pytest.mark.skipif(
    os.name != "nt", reason='run_command(mode="detach") 的进程启动只在 Windows 提供'
)
_DETACH_UNCONFIRMED_PREFIX = "[状态] 启动请求已发出（mode=detach，未确认持续运行）："


def _fake_detach_env(
    monkeypatch,
    *,
    exit_code: int | None = None,
    poll_error: OSError | None = None,
    spawn_error: OSError | None = None,
    program: str | None = "C:/fake/console.exe",
    subsystem: int | None = 3,
    shell: tuple[str, str] | None = ("C:/fake/pwsh.exe", "pwsh"),
):
    """替换 detach 用到的 Popen / 程序解析，记录启动参数（不真的启动进程）。"""
    calls: list[dict] = []
    state = {"polls": 0}

    class _Proc:
        pid = 515150

        def poll(self) -> int | None:
            state["polls"] += 1
            if poll_error is not None:
                raise poll_error
            return exit_code

    def fake_popen(command, **kwargs):
        if spawn_error is not None:
            raise spawn_error
        calls.append({"command": command, **kwargs})
        return _Proc()

    monkeypatch.setattr(detach_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(detach_module, "_resolve_windows_program", lambda token: program)
    monkeypatch.setattr(detach_module, "_windows_pe_subsystem", lambda path: subsystem)
    monkeypatch.setattr(detach_module, "_find_windows_shell", lambda: shell)
    monkeypatch.setattr(detach_module, "_DETACH_OBSERVE_SECONDS", 0.01)
    return SimpleNamespace(calls=calls, state=state)


def _detach_args(command: str = "notepad.exe", **extra) -> dict:
    return {"command": command, "mode": "detach", **extra}


def test_detach_mode_spec_stays_small_and_no_second_terminal_tool():
    spec = next(
        s["function"] for s, _ in tool_module._tools.values() if s["function"]["name"] == "run_command"
    )
    props = spec["parameters"]["properties"]
    assert set(props) == {"command", "cwd", "timeout_seconds", "mode"}
    assert spec["parameters"]["required"] == ["command"]
    assert props["mode"]["type"] == "string"
    assert props["mode"]["enum"] == ["wait", "detach"]
    description = spec["description"]
    assert 'mode="detach"' in description
    assert "不受 Muse 管理" in description
    assert "不是沙箱" in description
    assert "工作区外" in description
    parameters = inspect.signature(command_module.run_command).parameters
    assert set(parameters) == {"command", "cwd", "timeout_seconds", "mode"}
    assert parameters["mode"].default == "wait"
    # 只有一个内置命令工具，没有第二个终端工具 / 通用启动工具。
    assert "launch_terminal" not in tool_module._tools
    assert not hasattr(tool_module, "_strict_args")
    assert command_module.LOCAL_COMMAND_TOOLS == (command_module.BUILTIN_RUN_COMMAND,)
    assert tool_module._retry_safe["run_command"] is False
    assert tool_module._timeout_managed["run_command"] is True
    assert get_tool_capabilities("run_command") == frozenset({Capability.EXECUTE})


def test_detach_rejects_bad_mode_and_timeout_without_spawning(cmd_env, monkeypatch):
    trust_workspace(cmd_env.workspace)
    fake = _fake_detach_env(monkeypatch)
    with run_command_authorization(True):
        with pytest.raises(InvalidArgumentError) as excinfo:
            run_tool("run_command", {"command": "cmd", "mode": "later"})
        assert "detach" in str(excinfo.value)
        with pytest.raises(InvalidArgumentError, match="timeout_seconds"):
            run_tool("run_command", {"command": "cmd", "mode": "detach", "timeout_seconds": 3})
    with run_command_authorization(True):
        with pytest.raises(InvalidArgumentError):
            run_command("cmd", mode="later")
    assert fake.calls == []
    assert fake.state["polls"] == 0


def test_detach_needs_enabled_trust_and_interactive_context(cmd_env, monkeypatch):
    fake = _fake_detach_env(monkeypatch)
    args = _detach_args()
    params = {"command": "notepad.exe", "mode": "detach"}
    gate = interactive_tool_gate()

    # 总开关关闭：交互 gate 拒绝；即使有人传了授权上下文，工具自己也拒绝。
    monkeypatch.setattr(cmd_env.cfg, "enabled", False)
    assert gate("run_command", params).action == PolicyAction.DENY
    with run_command_authorization(True):
        with pytest.raises(FatalToolError, match="未启用"):
            run_tool("run_command", args)

    # 总开关打开但工作区未信任：拒绝。
    monkeypatch.setattr(cmd_env.cfg, "enabled", True)
    assert gate("run_command", params).action == PolicyAction.DENY
    with run_command_authorization(True):
        with pytest.raises(FatalToolError, match="未被显式信任"):
            run_tool("run_command", args)

    # 已信任，但没有交互式授权上下文 / 后台任务上下文（False）：拒绝。
    trust_workspace(cmd_env.workspace)
    with pytest.raises(FatalToolError, match="交互式 CLI"):
        run_tool("run_command", args)
    with run_command_authorization(False):
        with pytest.raises(FatalToolError, match="交互式 CLI"):
            run_tool("run_command", args)
    assert fake.calls == []

    # 交互 gate：策略先放行（默认配置），再由工作区信任放行；wait / detach 共用同一授权。
    allowed = gate("run_command", params)
    assert allowed.action == PolicyAction.ALLOW and allowed.allow_local_command is True
    assert gate("run_command", {"command": "echo hi"}).allow_local_command is True

    # 撤销信任后立即拒绝（同一进程内，不改任何文件）。
    revoke_workspace_trust(cmd_env.workspace)
    denied = gate("run_command", params)
    assert denied.action == PolicyAction.DENY and denied.allow_local_command is False
    with run_command_authorization(True):
        with pytest.raises(FatalToolError, match="未被显式信任"):
            run_tool("run_command", args)
    assert fake.calls == []


def test_detach_respects_policy_ask_deny_and_capability_rules(cmd_env):
    trust_workspace(cmd_env.workspace)
    params = {"command": "notepad.exe", "mode": "detach"}

    # 策略要求确认：工作区已信任也不能绕过，且不发放本机命令授权标志。
    ask_policy = PermissionPolicy.from_rules(default="allow", ask=("run_command",))
    asked = InteractiveToolGate(ask_policy)("run_command", params)
    assert asked.action == PolicyAction.ASK and asked.allow_local_command is False

    # 策略明确拒绝：拒绝。
    deny_policy = PermissionPolicy.from_rules(default="allow", deny=("run_command",))
    denied = InteractiveToolGate(deny_policy)("run_command", params)
    assert denied.action == PolicyAction.DENY and denied.allow_local_command is False

    # 只按能力（cap:execute）或工具名做 allow 的普通策略：不产生本机命令授权标志。
    for policy in (
        PermissionPolicy.from_rules(default="ask", allow=("cap:execute",)),
        PermissionPolicy.from_rules(default="deny", allow=("run_command",)),
    ):
        decision = policy.decide("run_command", params)
        assert decision.allow_local_command is False

    # 其它工具照旧：工作区被信任不会给它们发放本机命令授权。
    other = interactive_tool_gate()("write_file", {"path": "a.txt", "content": "x"})
    assert other.allow_local_command is False


@needs_windows
def test_detach_cwd_is_only_a_working_directory_not_a_boundary(cmd_env, monkeypatch):
    trust_workspace(cmd_env.workspace)
    fake = _fake_detach_env(monkeypatch)
    sub = cmd_env.workspace / "pkg"
    sub.mkdir()
    outside = cmd_env.tmp / "outside_dir"
    outside.mkdir()
    a_file = cmd_env.tmp / "not_a_dir.txt"
    a_file.write_text("x", encoding="utf-8")

    with run_command_authorization(True):
        # 默认 cwd = 当前工作区。
        run_tool("run_command", _detach_args())
        assert fake.calls[-1]["cwd"] == os.path.realpath(str(cmd_env.workspace))
        # 工作区内的相对路径。
        run_tool("run_command", _detach_args(cwd="pkg"))
        assert fake.calls[-1]["cwd"] == os.path.realpath(str(sub))
        # 工作区外已存在的目录：允许（cwd 只是工作目录，不是权限边界）。
        run_tool("run_command", _detach_args(cwd=str(outside)))
        assert fake.calls[-1]["cwd"] == os.path.realpath(str(outside))
        assert len(fake.calls) == 3
        # 不存在 / 不是目录：参数错误，不启动进程。
        with pytest.raises(InvalidArgumentError, match="不存在"):
            run_tool("run_command", _detach_args(cwd="missing-dir"))
        with pytest.raises(InvalidArgumentError, match="不是目录"):
            run_tool("run_command", _detach_args(cwd=str(a_file)))
    assert len(fake.calls) == 3


@needs_windows
def test_detach_console_program_is_spawned_directly_without_capturing_output(cmd_env, monkeypatch):
    trust_workspace(cmd_env.workspace)
    (cmd_env.workspace / "sub").mkdir()
    fake = _fake_detach_env(monkeypatch, exit_code=None, program="C:/fake/pwsh.exe", subsystem=3)
    with run_command_authorization(True):
        report = run_tool(
            "run_command",
            _detach_args(command='"C:/fake/pwsh.exe" -NoExit', cwd="sub"),
        )
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["command"] == '"C:/fake/pwsh.exe" -NoExit'
    assert call["shell"] is False
    assert call["executable"] == "C:/fake/pwsh.exe"
    flags = call["creationflags"]
    assert flags & 0x00000010  # CREATE_NEW_CONSOLE
    assert flags & 0x00000200  # CREATE_NEW_PROCESS_GROUP
    assert flags & 0x01000000  # CREATE_BREAKAWAY_FROM_JOB
    # 不捕获 stdout/stderr、不接 stdin（独立控制台），也不额外塞 env。
    assert "stdin" not in call and "stdout" not in call and "stderr" not in call
    assert "env" not in call
    assert call["cwd"] == os.path.realpath(str(cmd_env.workspace / "sub"))
    status_line = report.splitlines()[0]
    assert status_line.startswith(_DETACH_UNCONFIRMED_PREFIX)
    assert "进程仍存活；无法确认它会持续运行，也无法确认窗口已经出现" in status_line
    assert "已确认启动" not in report and "已启动（mode=detach）" not in report
    assert "PID 515150 是本次直接启动的可执行文件" in report
    assert "不是 shell 包装进程" in report
    assert "控制台子系统程序" in report and "已创建独立控制台窗口" in report
    assert "不受 Muse 管理" in report and "不是沙箱" in report and "工作区外" in report
    assert report.count("\n") >= 3


@needs_windows
def test_detach_gui_program_gets_no_console_and_no_muse_stdio(cmd_env, monkeypatch):
    trust_workspace(cmd_env.workspace)
    fake = _fake_detach_env(monkeypatch, exit_code=None, program="C:/fake/explorer.exe", subsystem=2)
    with run_command_authorization(True):
        report = run_tool("run_command", _detach_args(command="explorer.exe C:/some/folder"))
    assert len(fake.calls) == 1
    call = fake.calls[0]
    flags = call["creationflags"]
    assert not flags & 0x00000010  # GUI 程序不建空控制台
    assert flags & 0x01000000 and flags & 0x00000200
    assert call["shell"] is False
    assert call["executable"] == "C:/fake/explorer.exe"
    assert call["stdin"] == subprocess.DEVNULL
    assert call["stdout"] == subprocess.DEVNULL
    assert call["stderr"] == subprocess.DEVNULL
    assert "env" not in call
    assert "GUI 子系统程序" in report
    assert report.splitlines()[0].startswith(_DETACH_UNCONFIRMED_PREFIX)
    assert "无法确认它会持续运行，也无法确认窗口已经出现" in report
    assert "已确认启动" not in report and "已启动（mode=detach）" not in report


@needs_windows
def test_detach_shell_wrapper_uses_powershell_and_reports_shell_layer_pid(cmd_env, monkeypatch):
    trust_workspace(cmd_env.workspace)
    fake = _fake_detach_env(monkeypatch, exit_code=None, program=None)
    with run_command_authorization(True):
        report = run_tool("run_command", _detach_args(command="code.cmd --new-window"))
    assert len(fake.calls) == 1
    call = fake.calls[0]
    # 包装分支与 wait 用同一套 PowerShell 选择与参数（不经过 cmd 的 shell=True）。
    assert call["shell"] is False
    assert isinstance(call["command"], list)
    assert call["command"][:5] == [
        "C:/fake/pwsh.exe",
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
    ]
    assert call["command"][5].startswith("code.cmd --new-window")
    assert len(call["command"]) == 6
    assert call["creationflags"] & 0x00000010
    assert call["creationflags"] & 0x01000000
    assert "PID 515150 是 shell 包装层（pwsh -Command）的 PID" in report
    assert "不是命令实际启动的程序或窗口的 PID" in report
    assert report.splitlines()[0].startswith(_DETACH_UNCONFIRMED_PREFIX)
    assert "无法确认它会持续运行，也无法确认窗口已经出现" in report
    assert "已确认启动" not in report and "已启动（mode=detach）" not in report

    # 回退到 Windows PowerShell 5.1 时同样用 -NoLogo -NoProfile -NonInteractive -Command。
    fake2 = _fake_detach_env(
        monkeypatch,
        exit_code=None,
        program=None,
        shell=("C:/fake/powershell.exe", "powershell"),
    )
    with run_command_authorization(True):
        report2 = run_tool("run_command", _detach_args(command="code.cmd --new-window"))
    call2 = fake2.calls[0]
    assert call2["shell"] is False
    assert call2["command"][:5] == [
        "C:/fake/powershell.exe",
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
    ]
    assert "PID 515150 是 shell 包装层（powershell.exe -Command）的 PID" in report2


@needs_windows
def test_detach_shell_wrapper_refuses_when_no_powershell_is_found(cmd_env, monkeypatch):
    trust_workspace(cmd_env.workspace)
    fake = _fake_detach_env(monkeypatch, exit_code=None, program=None, shell=None)
    with run_command_authorization(True):
        with pytest.raises(FatalToolError, match="找不到 PowerShell"):
            run_tool("run_command", _detach_args(command="code.cmd --new-window"))
    assert fake.calls == []
    assert fake.state["polls"] == 0


@needs_windows
def test_detach_fast_exit_and_errors_are_not_reported_as_success(cmd_env, monkeypatch):
    trust_workspace(cmd_env.workspace)

    # 立即非零退出 → 明确失败。
    _fake_detach_env(monkeypatch, exit_code=3)
    with run_command_authorization(True):
        with pytest.raises(FatalToolError) as excinfo:
            run_tool("run_command", _detach_args())
    message = str(excinfo.value)
    assert "启动失败" in message and "退出码 3" in message
    assert "已启动（mode=detach）" not in message

    # 立即退出 0：按失败返回，只报“无法确认持续运行”，不能声称窗口已打开。
    _fake_detach_env(monkeypatch, exit_code=0)
    with run_command_authorization(True):
        with pytest.raises(FatalToolError) as excinfo:
            run_tool("run_command", _detach_args())
    report = str(excinfo.value)
    assert report.splitlines()[0].startswith("[状态] 启动失败（无法确认持续运行）")
    assert "退出码 0" in report
    assert "已启动（mode=detach）" not in report
    assert "窗口或持续进程可能已经出现" in report

    # Popen 本身失败。
    _fake_detach_env(monkeypatch, spawn_error=OSError("boom"))
    with run_command_authorization(True):
        with pytest.raises(FatalToolError, match="无法启动独立进程"):
            run_tool("run_command", _detach_args())

    # poly 抛错：无法确认存活，不能报告成功。
    fake = _fake_detach_env(monkeypatch, poll_error=OSError("lost"))
    with run_command_authorization(True):
        with pytest.raises(FatalToolError) as excinfo:
            run_tool("run_command", _detach_args())
    message = str(excinfo.value)
    assert "无法确认它是否存活" in message
    assert "已启动（mode=detach）" not in message
    assert len(fake.calls) == 1


@pytest.mark.skipif(os.name == "nt", reason="只在非 Windows 上验证 detach 的拒绝分支")
def test_detach_is_windows_only(cmd_env, monkeypatch):
    trust_workspace(cmd_env.workspace)
    fake = _fake_detach_env(monkeypatch)
    with run_command_authorization(True):
        with pytest.raises(FatalToolError, match="只支持 Windows"):
            run_tool("run_command", _detach_args())
    assert fake.calls == []


def test_detach_not_available_to_proactive_or_open_loop(cmd_env, fake_llm, monkeypatch):
    trust_workspace(cmd_env.workspace)
    params = {"command": "notepad.exe", "mode": "detach"}
    fake = _fake_detach_env(monkeypatch, exit_code=None)

    # 默认主动策略 / Open Loop：ask，不带本机命令授权。
    proactive = default_proactive_policy()
    decision = proactive.decide("run_command", params)
    assert decision.action == PolicyAction.ASK
    assert decision.allow_local_command is False

    from muse.core.policy import policy_from_config

    loop_decision = policy_from_config(muse_config.CONFIG.proactive).decide("run_command", params)
    assert loop_decision.action == PolicyAction.ASK
    assert loop_decision.allow_local_command is False

    # 通过主动策略的闸门跑 loop：只挂起等审批，没有启动任何进程。
    fake_llm(
        [
            make_response(tool_calls=[make_tool_call("run_command", params)]),
            make_response(content="结束"),
        ]
    )
    events: list[dict] = []
    messages = [{"role": "user", "content": "打开终端"}]
    result = run_agent(messages, "", on_tool=events.append, tool_gate=proactive.authorize)
    assert result.reason == "awaiting_approval"
    assert result.pending_actions and result.pending_actions[0].tool_name == "run_command"
    assert fake.calls == []
    assert not [e for e in events if e.get("type") in ("tool_end", "tool_error") and e.get("ok")]

    # 即使后台策略显式 allow，run_agent 的调用路径也没有交互式信任上下文 → 工具拒绝。
    allow_all = PermissionPolicy.from_rules(default="allow")
    events2: list[dict] = []
    fake2 = fake_llm(
        [
            make_response(tool_calls=[make_tool_call("run_command", params)]),
            make_response(content="结束"),
        ]
    )
    result2 = run_agent(messages, "", on_tool=events2.append, tool_gate=allow_all.authorize)
    assert result2.reason == "final_answer"
    assert len(fake2.calls) == 2
    ends = _events(events2, "tool_end")
    assert ends and ends[0]["ok"] is False
    assert "只允许在交互式 CLI" in ends[0]["content"]
    assert fake.calls == []


# ---------------------------------------------------------------------------
# 11. Windows 真实进程：detach 进程独立存活；run_command(wait) 的清理不受影响
# ---------------------------------------------------------------------------


def _base_python() -> str:
    """真实解释器路径（venv 的 python.exe 是启动器，会再多一层子进程）。"""
    exe = getattr(sys, "_base_executable", None)
    return exe if exe and os.path.isfile(exe) else sys.executable


def _detach_py(code: str) -> str:
    assert '"' not in code
    return f'"{_base_python()}" -c "{code}"'


def _detach_writer_command(scripts_dir: Path, sentinel: Path) -> str:
    script = scripts_dir / "detach_writer.py"
    script.write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "target = Path(sys.argv[1])\n"
        "Path(str(target) + '.pid').write_text(str(os.getpid()), encoding='utf-8')\n"
        "while True:\n"
        "    with target.open('a', encoding='utf-8') as handle:\n"
        "        handle.write('tick\\n')\n"
        "    time.sleep(0.05)\n",
        encoding="utf-8",
    )
    return f'"{_base_python()}" "{script}" "{sentinel}"'


def _terminate_pid(pid: int) -> None:
    import ctypes
    import signal

    if os.name == "nt":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
        k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = k32.OpenProcess(0x0001, False, int(pid))  # PROCESS_TERMINATE
        if handle:
            try:
                k32.TerminateProcess(handle, 1)
            finally:
                k32.CloseHandle(handle)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


@needs_windows
def test_detach_real_process_survives_return_cancel_and_wait_job_cleanup(cmd_env, writer_scripts, monkeypatch):
    trust_workspace(cmd_env.workspace)
    sentinel = cmd_env.tmp / "detach_sentinel.txt"
    command = _detach_writer_command(cmd_env.tmp, sentinel)

    spawned: dict = {}
    real_popen = subprocess.Popen

    def capturing_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        if "stdin" not in kwargs:  # detach 的独立控制台启动不接 Muse 的 stdin；wait 一定会传
            spawned["proc"] = proc
        return proc

    monkeypatch.setattr(detach_module.subprocess, "Popen", capturing_popen)

    proc = None
    pid: int | None = None
    cancel = threading.Event()
    try:
        # detach 不能创建 / 关闭 / 终止 run_command 的 Job，也不能走 Job 启动路径。
        with monkeypatch.context() as m:
            def _forbidden(name):
                def boom(*args, **kwargs):
                    raise AssertionError(f"detach 不应调用 {name}")

                return boom

            for name in (
                "_create_windows_job",
                "_close_windows_job",
                "_terminate_windows_job",
                "_start_windows_job_process",
            ):
                m.setattr(process_module, name, _forbidden(name))
            with run_command_authorization(True):
                report = run_tool(
                    "run_command",
                    {"command": command, "mode": "detach"},
                    timeout=1.0,
                    cancel_event=cancel,
                )

        proc = spawned.get("proc")
        assert proc is not None
        assert report.splitlines()[0].startswith(_DETACH_UNCONFIRMED_PREFIX)
        assert "无法确认它会持续运行，也无法确认窗口已经出现" in report
        assert "已确认启动" not in report and "已启动（mode=detach）" not in report
        assert f"PID {proc.pid} 是本次直接启动的可执行文件" in report
        assert "不是 shell 包装进程" in report
        assert "不受 Muse 管理" in report
        assert "不是沙箱" in report
        assert proc.poll() is None
        pid = int(Path(str(sentinel) + ".pid").read_text(encoding="utf-8"))
        assert pid == proc.pid
        assert _pid_alive(pid)

        # 工具调用返回后触发取消（相当于调用方的 Ctrl+C / 退出路径）：独立进程不受影响。
        cancel.set()
        time.sleep(0.2)
        assert proc.poll() is None and _pid_alive(pid)

        # 再跑一个 run_command(wait) 并让它超时：它自己的整棵子进程树被杀掉并被验证死亡；
        # 但先前 detach 的进程仍在运行、仍在写文件（两次 Job 互不影响）。
        wait_sentinel = cmd_env.tmp / "wait_sentinel.txt"
        wait_pid_file = cmd_env.tmp / "wait_pids.txt"
        with run_command_authorization(True):
            with pytest.raises(FatalToolError, match="超时"):
                run_tool(
                    "run_command",
                    {
                        "command": _writer_command(writer_scripts, wait_sentinel, wait_pid_file),
                        # 超时判定的是 run_command 自身对子进程树的清理，不是辅助程序的启动速度：
                        # 这里要先起 PowerShell、再由 Python 父进程拉起子进程并写出 PID 文件；
                        # 给足启动余量（5 秒），避免机器一忙就在 PID 文件出现前超时，把测试前提
                        # 当成工具缺陷。后面仍验证 PowerShell、父进程、子进程、writer 全部死亡。
                        "timeout_seconds": 5.0,
                    },
                )
        wait_pids = _read_pids(wait_pid_file)
        assert wait_pids
        _wait_dead(wait_pids)
        assert proc.poll() is None and _pid_alive(pid)
        size_before = sentinel.stat().st_size
        time.sleep(0.4)
        assert sentinel.stat().st_size > size_before
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if pid is not None:
            _terminate_pid(pid)
            _wait_dead([pid])


@needs_windows
def test_detach_real_immediate_exit_is_never_reported_as_opened(cmd_env):
    trust_workspace(cmd_env.workspace)
    with run_command_authorization(True):
        with pytest.raises(FatalToolError, match="退出码 7"):
            run_tool(
                "run_command",
                {"command": _detach_py("import sys; sys.exit(7)"), "mode": "detach"},
            )
        with pytest.raises(FatalToolError) as excinfo:
            run_tool(
                "run_command",
                {"command": _detach_py("print('hi')"), "mode": "detach"},
            )
    report = str(excinfo.value)
    assert report.splitlines()[0].startswith("[状态] 启动失败（无法确认持续运行）")
    assert "退出码 0" in report
    assert "已启动（mode=detach）" not in report


@needs_windows
def test_windows_pe_subsystem_and_program_resolution_on_real_files(cmd_env):
    cmd = shutil.which("cmd.exe")
    assert cmd
    assert detach_module._windows_pe_subsystem(cmd) == 3
    notepad = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "system32" / "notepad.exe"
    if notepad.is_file():
        assert detach_module._windows_pe_subsystem(str(notepad)) == 2
    # 目录不是 PE → None（按控制台程序处理，仍会得到新控制台）。
    assert detach_module._windows_pe_subsystem(str(cmd_env.workspace)) is None
    resolved = detach_module._resolve_windows_program("cmd")
    assert resolved and resolved.lower().endswith("cmd.exe")
    assert detach_module._resolve_windows_program("definitely-not-a-real-program-muse-xyz") is None
    assert (
        detach_module._split_first_program('  "C:\\Program Files\\x\\tool.exe" --flag')
        == "C:\\Program Files\\x\\tool.exe"
    )
    assert detach_module._split_first_program("notepad.exe C:/tmp") == "notepad.exe"


# ---------------------------------------------------------------------------
# 12. Windows 默认 shell：PowerShell 7 (pwsh) 优先，找不到时回退 Windows PowerShell 5.1
# ---------------------------------------------------------------------------


def test_find_windows_shell_prefers_pwsh_then_powershell_and_never_cmd(tmp_path, monkeypatch):
    calls: list[str] = []

    def which_with_pwsh(name: str):
        calls.append(name)
        return {
            "pwsh": "C:/fake/pwsh.exe",
            "powershell.exe": "C:/fake/powershell.exe",
        }.get(name)

    monkeypatch.setattr(process_module.shutil, "which", which_with_pwsh)
    assert process_module._find_windows_shell() == ("C:/fake/pwsh.exe", "pwsh")
    assert calls == ["pwsh"]  # 找到 pwsh 后不再找别的解释器

    calls.clear()

    def which_without_pwsh(name: str):
        calls.append(name)
        return {"powershell.exe": "C:/fake/powershell.exe"}.get(name)

    monkeypatch.setattr(process_module.shutil, "which", which_without_pwsh)
    assert process_module._find_windows_shell() == ("C:/fake/powershell.exe", "powershell")
    assert calls == ["pwsh", "powershell.exe"]
    assert all("cmd" not in name.lower() and "comspec" not in name.lower() for name in calls)

    # 连 SYSTEMROOT 里的 5.1 也找不到时返回 None；调用方必须拒绝执行，不能回退 cmd。
    calls.clear()
    monkeypatch.setattr(process_module.shutil, "which", lambda name: calls.append(name) or None)
    monkeypatch.setenv("SystemRoot", str(tmp_path / "missing-system-root"))
    monkeypatch.setenv("WINDIR", str(tmp_path / "missing-system-root"))
    assert process_module._find_windows_shell() is None

    # PATH 里没有 powershell.exe 时仍按回退顺序找到 System32 下的 Windows PowerShell 5.1。
    system_root = tmp_path / "fake-system-root"
    candidate = system_root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    candidate.parent.mkdir(parents=True)
    candidate.write_text("fake", encoding="utf-8")
    monkeypatch.setenv("SystemRoot", str(system_root))
    monkeypatch.setenv("WINDIR", str(system_root))
    assert process_module._find_windows_shell() == (str(candidate), "powershell")
    assert all("cmd" not in name.lower() and "comspec" not in name.lower() for name in calls)


def test_windows_shell_argv_uses_ps7_flags_and_keeps_command_as_one_argument():
    command = "$x = 'a b'; Write-Output \"q\"; 1..2 | ForEach-Object { $_ }; cmd.exe /c dir"
    argv = process_module._windows_shell_argv(command, "C:/fake/pwsh.exe")
    assert len(argv) == 6
    assert argv[:5] == [
        "C:/fake/pwsh.exe",
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
    ]
    # 用户命令作为一个完整的 argv 元素传入（不拆分/不转义/不重新拼接），只在后面追加
    # 读取 $? / $LASTEXITCODE 的退出码传播语句，以带回原生程序的真实退出码。
    assert argv[5].startswith(command + "\n")
    assert "$LASTEXITCODE" in argv[5][len(command):]
    assert "$?" in argv[5][len(command):] and "exit" in argv[5][len(command):]


@needs_windows
def test_pwsh_execution_alias_resolves_to_the_real_executable():
    alias = shutil.which("pwsh")
    if not alias:
        pytest.skip("本机没有 pwsh")
    selected = process_module._find_windows_shell()
    assert selected == (process_module._resolve_pwsh_execution_alias(alias), "pwsh")
    assert Path(selected[0]).is_file()
    # Windows Store 版 pwsh 在 PATH 上看到的是应用执行别名（%LOCALAPPDATA%\Microsoft\
    # WindowsApps\...\pwsh.EXE）；直接启动别名会让真实 pwsh 逃出 run_command 的 Job，
    # 所以必须解析成真实 exe（WindowsApps 包目录）来启动。
    if "windowsapps" in os.path.dirname(alias).lower() and os.environ.get("LOCALAPPDATA", "") and (
        os.path.normcase(alias).startswith(os.path.normcase(os.environ["LOCALAPPDATA"]))
    ):
        assert os.path.normcase(selected[0]) != os.path.normcase(alias)
        assert Path(selected[0]).name.lower() == "pwsh.exe"


@needs_windows
def test_windows_default_shell_is_powershell_with_real_quoting_pipes_and_utf8(cmd_env):
    trust_workspace(cmd_env.workspace)
    script = "\n".join(
        [
            "$name = '世界 中文'",
            "Write-Output ('VAR=' + $name)",
            "1..3 | ForEach-Object { $_ * 2 }",
            "$t = @'",
            'line one "quoted"',
            "'@",
            "Write-Output $t",
            "Write-Output \"QUOTE='single' and 'double'\"",
            "Write-Output 'SEMI;COLON | PIPE'",
        ]
    )
    with run_command_authorization(True):
        report = run_tool("run_command", {"command": script})
    assert "[状态] 成功（退出码 0）" in report
    assert "VAR=世界 中文" in report
    assert "2\n4\n6" in report
    assert 'line one "quoted"' in report
    assert "QUOTE='single' and 'double'" in report
    assert "SEMI;COLON | PIPE" in report

    # 默认解释器按优先级选择：本机有 pwsh 就用它（版本 7+），没有时才轮到 5.1。
    selected = process_module._find_windows_shell()
    assert selected is not None
    if shutil.which("pwsh"):
        assert selected[1] == "pwsh"
    with run_command_authorization(True):
        version = run_tool("run_command", {"command": "$PSVersionTable.PSVersion.Major"})
    major = "7" if selected[1] == "pwsh" else "5"
    assert f"[stdout]\n{major}" in version
    assert "[状态] 成功（退出码 0）" in version

    # 带空格的工作目录、带空格的路径参数与中文参数都按原样传递。
    spaced = cmd_env.workspace / "dir with spaces"
    spaced.mkdir()
    (spaced / "a file.txt").write_text("SPACED-FILE-OK", encoding="utf-8")
    arg = "带 空格 的 中文 参数"
    arg_code = "import sys;print('ARG=' + sys.argv[1])"
    path_script = "\n".join(
        [
            "Write-Output ('PWD=' + $PWD.Path)",
            "Write-Output ('FILE=' + (Get-Content -LiteralPath 'a file.txt' -Raw))",
            f"& {_ps_quote(sys.executable)} -c {_ps_quote(arg_code)} {_ps_quote(arg)}",
        ]
    )
    with run_command_authorization(True):
        spaced_report = run_tool("run_command", {"command": path_script, "cwd": "dir with spaces"})
    assert "[状态] 成功（退出码 0）" in spaced_report
    assert "FILE=SPACED-FILE-OK" in spaced_report
    assert f"ARG={arg}" in spaced_report
    assert ("PWD=" + os.path.realpath(str(spaced))).lower() in spaced_report.lower()

    # 非零退出码是原样返回的（不是一律 1）；stderr 保留，整体不误报成功。
    with pytest.raises(FatalToolError) as info:
        with run_command_authorization(True):
            run_tool(
                "run_command",
                {
                    "command": _py(
                        "import sys;print('stdout-ps');print('stderr-ps', file=sys.stderr);sys.exit(3)"
                    )
                },
            )
    failure = str(info.value)
    assert "[状态] 失败（退出码 3）" in failure and "[退出码] 3" in failure
    assert "[状态] 成功" not in failure
    assert "stdout-ps" in failure and "stderr-ps" in failure
    assert "[stdout]" in failure and "[stderr]" in failure

    # PowerShell 自身报错（非终止错误 / 命令不存在）也不是成功。
    with pytest.raises(FatalToolError) as ps_error:
        with run_command_authorization(True):
            run_tool("run_command", {"command": "Write-Error 'ps-write-error-marker'"})
    err_text = str(ps_error.value)
    assert "失败（退出码 1）" in err_text and "ps-write-error-marker" in err_text

    with pytest.raises(FatalToolError) as missing_cmdlet:
        with run_command_authorization(True):
            run_tool("run_command", {"command": "muse_no_such_command_xyz"})
    assert "失败（退出码 1）" in str(missing_cmdlet.value)
    assert "muse_no_such_command_xyz" in str(missing_cmdlet.value)


@needs_windows
def test_windows_explicit_cmd_still_works_and_carries_real_exit_code(cmd_env):
    trust_workspace(cmd_env.workspace)
    with run_command_authorization(True):
        ok = run_tool(
            "run_command",
            {"command": 'cmd.exe /c "echo CMD-ONLY-MARKER & echo SECOND-LINE"'},
        )
    assert "[状态] 成功（退出码 0）" in ok and "CMD-ONLY-MARKER" in ok and "SECOND-LINE" in ok
    with pytest.raises(FatalToolError) as info:
        with run_command_authorization(True):
            run_tool("run_command", {"command": "cmd.exe /c exit 5"})
    assert "[状态] 失败（退出码 5）" in str(info.value)


@needs_windows
def test_windows_stale_last_exit_code_boundary_is_reported_as_is(cmd_env):
    """边界：先失败的原生命令残留的非零 $LASTEXITCODE 不会被后续 cmdlet 失败覆盖。

    工具不承诺“cmdlet 报错固定返回 1”：这里实际返回的是先前原生命令留下的 5。
    这是文档（README / docs/USAGE.md）与工具说明如实写明的行为，不是成功或误报。
    """
    trust_workspace(cmd_env.workspace)
    with run_command_authorization(True):
        with pytest.raises(FatalToolError) as info:
            run_tool(
                "run_command",
                {"command": 'cmd.exe /c exit 5; Write-Error "later-cmdlet-failure"'},
            )
    report = str(info.value)
    first = report.splitlines()[0]
    assert first.startswith("[状态] 失败（退出码 5）")
    assert "[退出码] 5" in report
    assert "later-cmdlet-failure" in report
    assert "退出码 1" not in report

    # 对照：没有先前非零 $LASTEXITCODE 可沿用的单独 cmdlet 失败仍返回 1。
    with run_command_authorization(True):
        with pytest.raises(FatalToolError) as alone:
            run_tool("run_command", {"command": 'Write-Error "alone-cmdlet-failure"'})
    assert "[状态] 失败（退出码 1）" in str(alone.value)


@needs_windows
def test_windows_falls_back_to_windows_powershell_51_only_when_pwsh_missing(cmd_env, monkeypatch):
    real_which = shutil.which
    powershell = real_which("powershell.exe")
    if not powershell:
        pytest.skip("本机没有 Windows PowerShell 5.1，无法真实验证回退分支")

    def which_without_pwsh(name: str):
        if name == "pwsh":
            return None
        return real_which(name)

    monkeypatch.setattr(process_module.shutil, "which", which_without_pwsh)
    selected = process_module._find_windows_shell()
    assert selected == (powershell, "powershell")
    trust_workspace(cmd_env.workspace)

    with run_command_authorization(True):
        report = run_tool(
            "run_command",
            {"command": "$PSVersionTable.PSVersion.Major; Write-Output '中文回退 OK'"},
        )
    assert "[状态] 成功（退出码 0）" in report
    assert "[stdout]\n5" in report
    assert "中文回退 OK" in report

    # 原生程序直接写 UTF-8 字节（含 GBK 表示不了的 ✓）也按 UTF-8 正确解码。
    with run_command_authorization(True):
        utf8 = run_tool(
            "run_command",
            {
                "command": _py(
                    "import sys;sys.stdout.buffer.write('UTF8-中文-✓\\n'.encode('utf-8'))"
                )
            },
        )
    assert "[状态] 成功（退出码 0）" in utf8
    assert "UTF8-中文-✓" in utf8

    with pytest.raises(FatalToolError) as info:
        with run_command_authorization(True):
            run_tool(
                "run_command",
                {
                    "command": _py(
                        "import sys;print('stdout-ps5');print('stderr-ps5', file=sys.stderr);sys.exit(4)"
                    )
                },
            )
    failure = str(info.value)
    assert "失败（退出码 4）" in failure and "[退出码] 4" in failure
    assert "stdout-ps5" in failure and "stderr-ps5" in failure


@needs_windows
def test_windows_without_powershell_refuses_and_never_falls_back_to_cmd(
    cmd_env, tmp_path, monkeypatch
):
    monkeypatch.setattr(process_module.shutil, "which", lambda name: None)
    missing_root = tmp_path / "missing-system-root"
    monkeypatch.setenv("SystemRoot", str(missing_root))
    monkeypatch.setenv("WINDIR", str(missing_root))
    assert process_module._find_windows_shell() is None
    trust_workspace(cmd_env.workspace)
    sentinel = cmd_env.tmp / "no-shell-sentinel.txt"
    with pytest.raises(FatalToolError) as info:
        with run_command_authorization(True):
            run_tool("run_command", {"command": _sentinel_cmd(sentinel)})
    message = str(info.value)
    assert "找不到 PowerShell" in message
    assert "优先 pwsh" in message and "powershell.exe" in message
    assert "不会静默回退到 cmd" in message
    assert "没有执行任何命令" in message
    assert not sentinel.exists()


@needs_windows
def test_windows_default_shell_does_not_load_user_profiles(cmd_env, monkeypatch):
    selected = process_module._find_windows_shell()
    assert selected is not None
    trust_workspace(cmd_env.workspace)
    fake_home = cmd_env.tmp / "fake-home"
    for sub in ("PowerShell", "WindowsPowerShell"):
        profile = fake_home / "Documents" / sub / "profile.ps1"
        profile.parent.mkdir(parents=True)
        profile.write_text(
            f"$global:MUSE_TEST_PROFILE_LOADED = '{sub}-profile-MARKER'\n", encoding="utf-8"
        )
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("HOME", str(fake_home))
    drive, rest = os.path.splitdrive(str(fake_home))
    monkeypatch.setenv("HOMEDRIVE", drive)
    monkeypatch.setenv("HOMEPATH", rest)

    probe = "Write-Output ('MARK=' + $global:MUSE_TEST_PROFILE_LOADED)"
    expected_marker = (
        "PowerShell-profile-MARKER" if selected[1] == "pwsh" else "WindowsPowerShell-profile-MARKER"
    )
    # 对照：不带 -NoProfile 时会加载临时 HOME 里的 profile（证明上面的设置确实生效）。
    control = subprocess.run(
        [selected[0], "-NonInteractive", "-Command", probe],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=os.environ.copy(),
    )
    if expected_marker not in control.stdout:
        pytest.skip("此环境无法把 PowerShell profile 重定向到临时 HOME，跳过 profile 对比")

    with run_command_authorization(True):
        report = run_tool("run_command", {"command": probe})
    assert "[状态] 成功（退出码 0）" in report
    assert "[stdout]\nMARK=\n" in report
    assert "profile-MARKER" not in report


@needs_windows
def test_wait_timeout_kills_powershell_wrapper_and_descendant_tree(
    cmd_env, writer_scripts, monkeypatch
):
    trust_workspace(cmd_env.workspace)
    sentinel = cmd_env.tmp / "ticks_ps_timeout.txt"
    pid_file = cmd_env.tmp / "pids_ps_timeout.txt"
    command = _writer_command(writer_scripts, sentinel, pid_file)
    spawned: list = []
    real_popen = subprocess.Popen

    def capturing_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(process_module.subprocess, "Popen", capturing_popen)
    with pytest.raises(FatalToolError, match="超时"):
        with run_command_authorization(True):
            # 同 test_timeout_kills_process_tree_and_leaves_no_orphans：先留足辅助进程启动余量，
            # 再验证 PowerShell 包装层及其后代被整棵清理。
            run_tool("run_command", {"command": command, "timeout_seconds": 5.0})
    assert spawned, "run_command 应该启动了 PowerShell 子进程"
    shell = spawned[0]
    assert shell.poll() is not None, "超时后 PowerShell 包装进程必须已退出"
    assert _wait_dead([shell.pid]), "超时后 PowerShell 包装进程仍然存活"
    parent_pid, child_pid = _read_pids(pid_file)
    writer_pid = int(Path(str(sentinel) + ".writer").read_text(encoding="utf-8"))
    assert _wait_dead([parent_pid, child_pid, writer_pid]), "超时后仍有后代进程存活"
    size = sentinel.stat().st_size
    time.sleep(0.5)
    assert sentinel.stat().st_size == size, "超时后仍有孤儿进程在写文件"


@needs_windows
def test_detach_powershell_wrapper_real_one_shot_exit_is_reported_truthfully(cmd_env, monkeypatch):
    """PowerShell 包装的一次性命令：报告不能比事实更确定。

    机器空闲时它在观察窗内退出 → 失败分支，带真实退出码；
    机器慢时它跨过观察窗 → 返回“启动请求已发出、仍存活、无法确认持续运行或窗口已出现”，
    不能出现“已启动/已确认启动”。随后在有限时间内等它退出：退出了就核对退出码仍是 0 / 1；
    若 Windows 控制台宿主在负载下迟迟不回收，也不再要求它必须及时退出——那属于运行环境的时序，
    不能倒推成“已确认启动”。（跨窗后确实退出并带退出码的严格断言由下面直接用 Python 的慢一次性
    命令用例负责。）
    """
    trust_workspace(cmd_env.workspace)
    spawned: list = []
    real_popen = subprocess.Popen

    def capturing_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        if "stdin" not in kwargs:  # detach 的独立控制台启动不接 Muse 的 stdin；wait 一定会传
            spawned.append(proc)
        return proc

    monkeypatch.setattr(detach_module.subprocess, "Popen", capturing_popen)

    def run_and_check(command: str, expected_code: int) -> None:
        before = len(spawned)
        with run_command_authorization(True):
            try:
                report = run_tool("run_command", {"command": command, "mode": "detach"})
            except FatalToolError as exc:
                report = str(exc)
                assert report.splitlines()[0].startswith("[状态] 启动失败")
                assert "启动请求已发出" not in report
                if expected_code:
                    assert f"退出码 {expected_code}" in report
                else:
                    assert report.splitlines()[0].startswith("[状态] 启动失败（无法确认持续运行）")
                    assert "退出码 0" in report
                    assert "窗口或持续进程可能已经出现" in report
                assert "shell 包装层（" in report and "-Command）的 PID" in report
                assert "已确认启动" not in report and "已启动（mode=detach）" not in report
                assert len(spawned) == before + 1
            else:
                # 观察窗结束时进程仍活着：只允许“未确认”报告，不能声称已启动。
                assert report.splitlines()[0].startswith(_DETACH_UNCONFIRMED_PREFIX)
                assert "进程仍存活" in report
                assert "无法确认它会持续运行，也无法确认窗口已经出现" in report
                assert "shell 包装层（" in report and "-Command）的 PID" in report
                assert "已确认启动" not in report and "已启动（mode=detach）" not in report
                assert len(spawned) == before + 1
                proc = spawned[-1]
                # 跨过观察窗的一次性命令事后应自行退出；工具不会补报它的退出码。
                # 控制台宿主在负载下可能回收很慢，只在有限时间内核实，超时则清理进程树，不判“已启动”。
                try:
                    try:
                        exited_code = proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        exited_code = None
                    if exited_code is not None:
                        assert exited_code == expected_code
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=10)

    run_and_check("Write-Output 'detached-wrapper-one-shot'", 0)
    run_and_check("throw 'detached-wrapper-boom'", 1)


@needs_windows
def test_detach_slow_one_shot_crossing_observation_window_is_not_reported_as_started(
    cmd_env, monkeypatch
):
    """慢一点的一次性命令即使跨过观察窗，也只能得到“无法确认”，不能得到“已启动”。"""
    trust_workspace(cmd_env.workspace)
    done = cmd_env.tmp / "slow_one_shot_done.txt"
    code = (
        "import pathlib,time; time.sleep(1.3); "
        f"pathlib.Path({str(done)!r}).write_text('finished', encoding='utf-8'); "
        "raise SystemExit(9)"
    )
    assert detach_module._DETACH_OBSERVE_SECONDS >= 1.0  # 睡眠(1.3s)必定跨过观察窗
    spawned: list = []
    real_popen = subprocess.Popen

    def capturing_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(detach_module.subprocess, "Popen", capturing_popen)
    with run_command_authorization(True):
        try:
            report = run_tool(
                "run_command", {"command": _detach_py(code), "mode": "detach"}
            )
        except FatalToolError as exc:
            raise AssertionError(
                f"睡眠 1.3s 的一次性命令不应在观察窗内退出（若确实因观察窗被改短则说明前提失效）：{exc}"
            ) from exc
        assert len(spawned) == 1
        proc = spawned[0]
        first = report.splitlines()[0]
        assert first.startswith(_DETACH_UNCONFIRMED_PREFIX)
        assert "进程仍存活" in first
        assert "无法确认它会持续运行，也无法确认窗口已经出现" in first
        for claim in ("已启动（mode=detach）", "已确认启动", "启动成功"):
            assert claim not in report
        try:
            assert proc.wait(timeout=30) == 9
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    deadline = time.monotonic() + 10
    while not done.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert done.read_text(encoding="utf-8") == "finished"


@needs_windows
def test_detach_powershell_wrapper_real_long_running_process_survives_return(cmd_env, monkeypatch):
    trust_workspace(cmd_env.workspace)
    spawned: list = []
    real_popen = subprocess.Popen

    def capturing_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(detach_module.subprocess, "Popen", capturing_popen)
    try:
        with run_command_authorization(True):
            report = run_tool(
                "run_command", {"command": "Start-Sleep -Seconds 30", "mode": "detach"}
            )
        assert spawned, "detach 包装层没有启动 PowerShell 进程"
        proc = spawned[0]
        assert proc.poll() is None
        assert report.splitlines()[0].startswith(_DETACH_UNCONFIRMED_PREFIX)
        assert "无法确认它会持续运行，也无法确认窗口已经出现" in report
        assert "已确认启动" not in report and "已启动（mode=detach）" not in report
        assert f"PID {proc.pid} 是 shell 包装层（" in report
        assert "-Command）的 PID" in report
        assert "不受 Muse 管理" in report
        time.sleep(0.3)
        assert proc.poll() is None, "detach 返回后包装层进程不应被清理"
    finally:
        for proc in spawned:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
