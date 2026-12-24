"""内置本机命令工具 ``run_command`` 及其稳定公共导出。

子模块：
- ``tool``：``run_command`` 定义、参数校验、``InteractiveToolGate`` 与 mode 分发；
- ``process``：wait 模式的 PowerShell 选择、Windows Job、超时/取消与输出捕获；
- ``detach``：detach 模式的程序解析、独立进程启动、观察窗口与结果说明；
- ``trust``：交互式工作区信任与持久化；
- ``format``：命令结果与显示格式化。
"""

from muse.tools.command.format import CommandResult
from muse.tools.command.process import execute_shell_command
from muse.tools.command.tool import (
    BUILTIN_RUN_COMMAND,
    LOCAL_COMMAND_TOOLS,
    InteractiveToolGate,
    authorize_run_command,
    interactive_tool_gate,
    run_command,
    run_command_authorization,
)
from muse.tools.command.trust import (
    current_workspace,
    is_workspace_trusted,
    revoke_workspace_trust,
    trust_risk_notice,
    trust_status_text,
    trust_workspace,
    trusted_workspace_paths,
)

__all__ = [
    "BUILTIN_RUN_COMMAND",
    "CommandResult",
    "InteractiveToolGate",
    "LOCAL_COMMAND_TOOLS",
    "authorize_run_command",
    "current_workspace",
    "execute_shell_command",
    "interactive_tool_gate",
    "is_workspace_trusted",
    "revoke_workspace_trust",
    "run_command",
    "run_command_authorization",
    "trust_risk_notice",
    "trust_status_text",
    "trust_workspace",
    "trusted_workspace_paths",
]
