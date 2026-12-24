"""内置本机命令工具 ``run_command`` 与交互式工作区信任。

安全边界（也写在 docs/USAGE.md 与 README.md 里）：
- 默认关闭；只有 ``run_command.enabled=true`` 且用户**在交互式 CLI 里**对当前
  工作区路径执行过 ``/trust yes`` 之后，内置 ``run_command`` 才会执行。
- 这不是沙箱：命令以当前用户的权限在本机直接运行，可以读写工作区外的文件、
  访问网络、读取当前用户能读到的环境变量和配置，没有密钥隔离。
- 信任绑定到规范化后的工作区绝对路径；换工作区、路径改变或 ``/untrust``
  之后，新发起的调用立即被拒绝（已经在运行的那条命令需要 ``/stop`` 终止）。
- ``cwd`` 只是默认工作目录与基本参数校验，不是权限边界。
- ``run_command(mode="wait")``（默认）等待命令结束，超时 / 取消时终止整个子进程树。
- ``run_command(mode="detach")``（仅 Windows）用于用户明确要求打开交互式程序、窗口、
  文件夹、终端或交给用户接管的常驻进程：脱离 run_command 的 Job Object、不捕获输出、
  不等待结束、不设超时，进程独立于 Muse 运行，也不会因 Muse 退出被结束；它不是沙箱，
  里面可以运行用户权限内的任何命令。启动后只观察约 1 秒：窗口内退出按失败返回（非零
  带退出码，退出码 0 只报“无法确认持续运行”）；观察结束时仍存活也只报告“启动请求
  已发出、当时仍存活”，不能确认它会持续运行，也不能确认窗口已经出现。该进程不受
  Muse 管理，Muse 不提供它的退出码。
- 主动任务 / Open Loop 没有交互式授权上下文（``run_command_authorization``
  只在 loop 中由交互式 gate 的窄授权打开，并且只对内建的 ``run_command`` 生效，
  wait / detach 两种模式共用这一个授权入口），因此不会自动执行本机命令或打开窗口。
"""

from __future__ import annotations

import contextvars
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Literal

from muse import config as muse_config
from muse.core.capabilities import Capability
from muse.core.errors import FatalToolError, InvalidArgumentError
from muse.core.policy import (
    PermissionPolicy,
    PolicyAction,
    ToolAuthorization,
    policy_from_config,
)
from muse.core.tool import current_tool_cancel_events, current_tool_deadline, tool
from muse.tools import files as files_tool
from muse.tools.command.detach import _run_detached_command
from muse.tools.command.format import (
    _display_path,
    _format_command_result,
)
from muse.tools.command.process import execute_shell_command
from muse.tools.command.trust import (
    current_workspace,
    is_workspace_trusted,
)

BUILTIN_RUN_COMMAND = "run_command"
# 只有这一个内置工具会消费交互式 gate 的 allow_local_command 窄授权（wait / detach
# 两个模式共用）；其它工具（插件、MCP、文件工具等）即使声明了 execute 能力也不会获得它。
LOCAL_COMMAND_TOOLS = (BUILTIN_RUN_COMMAND,)

# loop 在 FatalToolError 内容外还会包一层 "工具无法使用：{report}。换个办法。"，
# 并且 context.truncate_message 会在 MAX_TOOL_CHARS 处从头截断。这里预留包装
# 所需的字符，保证工具自己产出的内容不会被上下文层截掉结尾。
_WRAPPER_RESERVE = 80

_RUN_COMMAND_AUTHORIZED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "muse_run_command_authorized", default=False
)

# ---------------------------------------------------------------------------
# 授权上下文（只有交互式 CLI 的 gate 能对内置 run_command 打开）
# ---------------------------------------------------------------------------


@contextmanager
def run_command_authorization(allowed: bool) -> Iterator[None]:
    """标记当前执行上下文是否持有交互式本机命令的窄授权。

    loop 只在 tool_gate 返回 ``ToolAuthorization(allow_local_command=True)``
    且工具名是内置 ``run_command`` 时传 True（wait / detach 两种模式相同）；后台任务、
    Open Loop、直接 ``run_tool(...)`` 和插件调用都不会进入这个上下文。
    """
    token = _RUN_COMMAND_AUTHORIZED.set(bool(allowed))
    try:
        yield
    finally:
        _RUN_COMMAND_AUTHORIZED.reset(token)


# ---------------------------------------------------------------------------
# 交互式 CLI 的权限闸门
# ---------------------------------------------------------------------------


def authorize_run_command(capabilities: tuple[str, ...] = ()) -> ToolAuthorization:
    """对内置 run_command 的窄范围授权：默认关闭 + 当前工作区显式信任。

    这里只决定“能不能执行 run_command”，不涉及其它工具，也不是能力通配。
    """
    cfg = muse_config.CONFIG.run_command
    workspace = current_workspace()
    if not cfg.enabled:
        return ToolAuthorization(
            action=PolicyAction.DENY,
            reason=(
                "run_command 默认关闭（config run_command.enabled=false）。需要用户本人在 "
                "config/muse.yaml 启用，并在交互式 CLI 里用 /trust 显式信任当前工作区；"
                "模型不能替用户开启。"
            ),
            capabilities=capabilities,
        )
    if not is_workspace_trusted(workspace):
        return ToolAuthorization(
            action=PolicyAction.DENY,
            reason=(
                f"当前工作区未被显式信任：{workspace}。run_command 只能在交互式 CLI 中"
                "由用户通过 /trust 确认信任后执行；信任只绑定该路径，换工作区或 /untrust 后失效。"
            ),
            capabilities=capabilities,
        )
    return ToolAuthorization(
        action=PolicyAction.ALLOW,
        reason=(
            f"用户已在交互式 CLI 中显式信任本机工作区：{workspace}。这不是沙箱："
            "命令以当前用户权限直接在本机执行，可访问工作区外文件、网络和环境。"
        ),
        capabilities=capabilities,
        allow_local_command=True,
    )


class InteractiveToolGate:
    """交互式 CLI 的工具闸门。

    先按交互策略（config ``interactive``）做 allow/ask/deny；对内置 run_command
    （wait / detach 两种模式相同）仅在策略允许时，再要求总开关与当前工作区显式信任。
    其它工具原样返回策略结果，不会因为工作区被信任而绕过策略。
    """

    def __init__(self, policy: PermissionPolicy | None = None) -> None:
        self.policy = (
            policy
            if policy is not None
            else policy_from_config(muse_config.CONFIG.interactive)
        )

    def __call__(
        self, tool_name: str, arguments: dict[str, Any], call_id: str = ""
    ) -> ToolAuthorization:
        decision = self.policy.decide(tool_name, arguments)
        if tool_name not in LOCAL_COMMAND_TOOLS:
            return decision
        if decision.action != PolicyAction.ALLOW:
            # 策略要求确认或拒绝时，工作区信任不能绕过它。
            return decision
        return authorize_run_command(decision.capabilities)


def interactive_tool_gate() -> InteractiveToolGate:
    """按当前配置创建交互式 gate（每轮运行时取最新配置）。"""
    return InteractiveToolGate()


# ---------------------------------------------------------------------------
# 工具入口
# ---------------------------------------------------------------------------


@tool(
    retry_safe=False,
    timeout_managed=True,
    capabilities=(Capability.EXECUTE,),
)
def run_command(
    command: str,
    cwd: str | None = None,
    timeout_seconds: float | None = None,
    mode: Literal["wait", "detach"] = "wait",
) -> str:
    """在已显式信任的本机工作区执行命令（默认关闭；不是沙箱；命令拥有当前用户权限，可访问工作区外文件、网络和环境；cwd 只是工作目录；超时与输出有上限；Windows 默认 shell 是 PowerShell：优先 PowerShell 7 的 pwsh，找不到才回退 Windows PowerShell 5.1 的 powershell.exe，不会静默回退 cmd，cmd 内建命令需显式 cmd.exe /c；mode="wait" 默认等待并返回输出/退出码；mode="detach" 只用于用户明确要求打开交互式程序、窗口、文件夹、终端或交给用户接管的常驻进程，进程不受 Muse 管理）

    仅在交互式 CLI 中、配置 run_command.enabled=true 且用户通过 /trust 显式信任
    当前工作区后可用；主动任务 / Open Loop 不会自动获得授权。wait 与 detach 共用
    这一个授权入口，不为任一模式单独审批，也不按程序名分类。

    mode="wait"（默认）：等待命令结束，沿用当前用户环境、关闭 stdin；超时会终止
    整个子进程树；失败（非零退出 / 超时 / 取消）抛 FatalToolError，不自动重试。
    需要输出、退出码或构建/测试结果时必须用 wait。

    Windows 默认 shell 是 PowerShell：优先 PowerShell 7 的 pwsh，找不到 pwsh 时
    才回退 Windows PowerShell 5.1 的 powershell.exe，参数为
    -NoLogo -NoProfile -NonInteractive（不加载用户/系统 profile）；不会静默回退到
    cmd。命令文本按 PowerShell 语法解释并原样作为 -Command 的单个参数传入（引号、
    管道、分号、多行、变量按 PowerShell 语义）。退出码：原生程序正常结束时返回其
    自身退出码；命令以 PowerShell 的 ``$?`` 为假结束时，若 ``$LASTEXITCODE`` 是非零
    整数就返回它，否则返回 1，显式 ``exit N`` 直接返回 N。``$LASTEXITCODE`` 会保留
    更早的原生命令留下的值，所以 cmdlet 报错并不总返回 1：例如
    ``cmd.exe /c exit 5; Write-Error 'x'`` 返回 5（先前原生命令的旧值）；单独一个
    报错的 cmdlet 或命令不存在（没有非零 ``$LASTEXITCODE``）才返回 1。
    需要 cmd 内建命令时显式调用 cmd，例如 cmd.exe /c dir；.cmd/.bat 可直接写，也可
    显式 cmd.exe /c build.bat。非 Windows 上使用系统默认 shell（/bin/sh）。

    mode="detach"（仅 Windows）：只用于用户明确要求打开交互式程序、窗口、文件夹、
    终端，或明确要求交给用户接管的常驻进程。它不加入 run_command 的 Job、不等待
    结束、不捕获 stdout/stderr、不接受 timeout_seconds，进程独立于 Muse 运行，不会
    因调用返回 / 工具超时 / 任务截止 / Ctrl+C / Muse 退出而被结束，也不提供退出码。
    启动后只观察约 1 秒：观察窗口内以非零退出码退出 → 明确失败并报告退出码；以退出
    码 0 退出（例如请求交给了已有实例）→ 只报告“无法确认持续运行”，按失败返回，不能
    声称已打开窗口；观察结束时仍存活 → 成功返回，但只报告“启动请求已发出；观察约 1
    秒内进程仍存活；无法确认它会持续运行，也无法确认窗口已经出现”，这不是已确认
    启动，不保证窗口已打开或进程之后仍会运行。返回里会说明 PID 对应哪一层进程。
    需要结果、退出码或构建/测试必须用 wait。
    需要可确认的交互式终端时，直接启动会保持运行的程序（例如
    powershell.exe -NoLogo -NoExit 或 cmd.exe /k）；wt.exe / start 这类启动器通常
    把请求交给已有实例后立即以退出码 0 退出，只会得到“无法确认持续运行”的失败，
    不代表窗口没打开，也不能当作成功。detach 同样以当前用户权限运行，可访问
    工作区外文件与网络，不是沙箱。
    """
    if not _RUN_COMMAND_AUTHORIZED.get():
        raise FatalToolError(
            "run_command 只允许在交互式 CLI 中对已显式信任的工作区使用；"
            "当前调用没有交互式本机命令授权（主动任务 / Open Loop 不会自动获得）。"
            "如用户想启用：由用户在 config/muse.yaml 设置 run_command.enabled=true，"
            "再在交互式 CLI 中用 /trust 明确信任当前工作区。"
        )

    cfg = muse_config.CONFIG.run_command
    workspace = current_workspace()
    if not cfg.enabled:
        raise FatalToolError(
            "run_command 未启用（config/muse.yaml 的 run_command.enabled 为 false，"
            "且需要在交互式 CLI 用 /trust 信任当前工作区）。本次没有执行任何命令。"
        )
    if not is_workspace_trusted(workspace):
        raise FatalToolError(
            f"当前工作区未被显式信任：{workspace}。本次没有执行任何命令。"
            "请在交互式 CLI 用 /trust 查看风险说明并确认；换工作区或撤销信任后不会沿用。"
        )

    if not command or not command.strip():
        raise InvalidArgumentError("command 不能为空")
    if "\x00" in command:
        raise InvalidArgumentError("command 不能包含 NUL 字符")

    if mode not in ("wait", "detach"):
        raise InvalidArgumentError("mode 只能是 \"wait\" 或 \"detach\"")
    if mode == "detach" and timeout_seconds is not None:
        raise InvalidArgumentError(
            "mode=\"detach\" 不接受 timeout_seconds（启动后不等待、不设超时）；"
            "需要输出、退出码或超时请用 mode=\"wait\""
        )
    if timeout_seconds is not None:
        if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise InvalidArgumentError("timeout_seconds 必须是大于 0 的有限秒数")

    requested = (
        float(timeout_seconds)
        if timeout_seconds is not None
        else float(cfg.default_timeout_seconds)
    )
    hard_limit = float(cfg.max_timeout_seconds)
    effective = min(requested, hard_limit)
    clamped = effective < requested

    target_cwd: Path
    if cwd is not None and cwd.strip():
        if "\x00" in cwd:
            raise InvalidArgumentError("cwd 不能包含 NUL 字符")
        try:
            raw_cwd = Path(cwd).expanduser()
        except (OSError, ValueError) as exc:
            raise InvalidArgumentError(f"cwd 不合法：{cwd}") from exc
        if not raw_cwd.is_absolute():
            raw_cwd = workspace / raw_cwd
        try:
            target_cwd = Path(os.path.realpath(str(raw_cwd)))
        except OSError as exc:
            raise InvalidArgumentError(f"cwd 不合法：{cwd}") from exc
        if not target_cwd.exists():
            raise InvalidArgumentError(f"cwd 不存在：{cwd}")
        if not target_cwd.is_dir():
            raise InvalidArgumentError(f"cwd 不是目录：{cwd}")
    else:
        target_cwd = workspace
        if not target_cwd.is_dir():
            raise FatalToolError(f"当前工作区目录不存在：{target_cwd}")

    if mode == "detach":
        return _run_detached_command(command, target_cwd)

    cancel_events = current_tool_cancel_events()
    deadline = current_tool_deadline()
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0.01:
            raise FatalToolError("任务剩余时间不足，run_command 没有执行。")
        effective = min(effective, remaining)

    # 实际返回给模型的文本还要经过 context.truncate_message 的 MAX_TOOL_CHARS
    # 上限；留出 FatalToolError 包装所需的余量，保证截断提示与结尾不被上下文层吃掉。
    try:
        from muse.core import context as context_module

        context_cap = int(getattr(context_module, "MAX_TOOL_CHARS", 0) or 0)
    except Exception:
        context_cap = 0
    char_budget = int(cfg.max_output_chars)
    if context_cap > 0:
        char_budget = min(char_budget, max(120, context_cap - _WRAPPER_RESERVE))
    char_budget = max(120, char_budget)

    # 每个流最多保留 (预算 + 400) 字符对应的 UTF-8 字节（按最坏 4 字节/字符估算）。
    capture_bytes = max(4096, (char_budget + 400) * 4)

    # run_tool 传入的事件顺序是 (调用方 cancel_event, internal_cancel)，或只有
    # internal_cancel（任务级超时兜底）：只有前一种情况的第一个才是外部取消信号。
    external_cancel = cancel_events[0] if len(cancel_events) >= 2 else None

    try:
        result = execute_shell_command(
            command,
            target_cwd,
            effective,
            deadline=deadline,
            cancel_event=external_cancel,
            capture_bytes=capture_bytes,
        )
    except OSError as exc:
        raise FatalToolError(
            f"无法启动命令（cwd={_display_path(target_cwd)}）：{type(exc).__name__}: {exc}"
        ) from exc

    report = _format_command_result(
        result,
        char_budget,
        requested_timeout=requested,
        effective_timeout=effective,
        clamped=clamped,
    )
    if result.cancelled or result.timed_out or result.exit_code != 0:
        raise FatalToolError(report)
    return report
