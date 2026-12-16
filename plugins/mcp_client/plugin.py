"""MCP 客户端插件：把外部 stdio MCP server 的工具桥接进 Agent。

插件只做「接入与生命周期」：读 settings.servers、启动子进程、握手、发现工具、
把连接登记到 ctx.on_close 以便卸载时关闭。协议细节在 muse.mcp.client，
schema → 本地工具的转换在 muse.tools.mcp_bridge。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from muse.config import PROJECT_ROOT
from muse.core.tool import unregister_tool
from muse.mcp.client import MCPClient
from muse.tools.mcp_bridge import register_mcp_tools

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,40}$")

# 子进程只继承运行所需的最小系统环境。
# 不能把整个 os.environ 交给第三方 MCP server：根 .env 里的 LLM_API_KEY 等会一起泄漏。
_ENV_ALLOWLIST = {
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TZ", "TMPDIR", "VIRTUAL_ENV",
    "PYTHONPATH", "PYTHONIOENCODING", "PYTHONUTF8",
    "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "WINDIR", "OS",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "COMMONPROGRAMFILES",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    "TEMP", "TMP", "USERPROFILE", "USERNAME", "HOMEDRIVE", "HOMEPATH",
    "APPDATA", "LOCALAPPDATA",
}


def _plugin_env(directory: Path) -> dict[str, str]:
    """读取插件目录自己的 .env，不写进全局 os.environ（不影响其他插件/主进程）。"""
    path = Path(directory) / ".env"
    if not path.is_file():
        return {}
    return {
        str(k): str(v)
        for k, v in dotenv_values(path, interpolate=False).items()
        if v is not None
    }


def _expand_env(value: str, sources: dict[str, str] | None = None, warn=None) -> str:
    """把 "${HOST_VAR}" 展开成变量值；未设置展开为空串，并可选地通过 warn 提示。"""
    env = os.environ if sources is None else sources

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        val = env.get(key, "") or ""
        if not val and warn is not None:
            warn(f"环境变量 {key} 未设置或为空")
        return val

    return _ENV_REF.sub(_replace, value)


def _server_env(
    extra: dict[str, Any] | None,
    *,
    sources: dict[str, str] | None = None,
    warn=None,
) -> dict[str, str]:
    """构造 MCP 子进程环境：系统白名单变量 + server 配置里显式声明的变量。"""
    env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_ALLOWLIST}
    env.update({
        str(k): _expand_env(str(v), sources, warn)
        for k, v in (extra or {}).items()
    })
    return env


def _resolve_cwd(cwd: str | None) -> Path | None:
    if not cwd:
        return None
    p = Path(cwd)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _server_spec(raw: Any, default_timeout: float) -> dict[str, Any]:
    """校验 settings.servers 里的一项，缺省值和类型错误在这里就报出来。"""
    if not isinstance(raw, dict):
        raise ValueError("server 配置必须是对象")
    name = str(raw.get("name") or "").strip()
    if not _NAME_RE.match(name):
        raise ValueError(f"name 不合法：{name!r}（只允许字母/数字/下划线/连字符，最长 40）")
    command = raw.get("command")
    if isinstance(command, str):
        command = [command]
    if not command or not all(isinstance(c, str) and c.strip() for c in command):
        raise ValueError("command 必须是非空字符串数组（或单个字符串）")
    timeout = raw.get("timeout_seconds", default_timeout)
    try:
        timeout = float(timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError("timeout_seconds 必须是数字") from exc
    if timeout <= 0:
        raise ValueError("timeout_seconds 必须大于 0")
    env = raw.get("env") or {}
    if not isinstance(env, dict):
        raise ValueError("env 必须是键值对象")
    cwd = raw.get("cwd")
    if cwd is not None and not isinstance(cwd, str):
        raise ValueError("cwd 必须是字符串")
    return {
        "name": name,
        "command": list(command),
        "env": {str(k): str(v) for k, v in env.items()},
        "cwd": cwd,
        "timeout": timeout,
        "enabled": bool(raw.get("enabled", True)),
    }


class _TrackingContext:
    """把工具注册转发给插件 ctx，同时记下已注册的工具名，供单个 server 失败时回滚。"""

    def __init__(self, ctx) -> None:
        self._ctx = ctx
        self.registered: list[str] = []

    def warn(self, message: str) -> None:
        self._ctx.warn(message)

    def register_schema(self, **kwargs: Any) -> None:
        self._ctx.register_schema(**kwargs)
        self.registered.append(kwargs["name"])


def register(ctx) -> None:
    # 密钥可放 plugins/mcp_client/.env（不进版本库）或部署平台的环境变量。
    # 插件目录的 .env 优先于进程环境（含根 .env）：插件应自包含，根 .env 的变量
    # 只是被 config.py 加载进了 os.environ，不代表是这个 server 的配置。
    sources = {**os.environ, **_plugin_env(ctx.directory)}
    servers = ctx.settings.get("servers") or []
    if not isinstance(servers, list):
        ctx.warn("servers 必须是列表，已忽略")
        return
    default_timeout = float(ctx.settings.get("timeout_seconds", 9))
    seen: set[str] = set()
    for index, raw in enumerate(servers):
        label = f"servers[{index}]"
        try:
            spec = _server_spec(raw, default_timeout)
        except ValueError as exc:
            ctx.warn(f"{label} 配置无效：{exc}")
            continue
        name = spec["name"]
        if name in seen:
            ctx.warn(f"{label}（{name}）name 重复，已跳过")
            continue
        seen.add(name)
        if not spec["enabled"]:
            continue

        client: MCPClient | None = None
        tracker = _TrackingContext(ctx)
        try:
            client = MCPClient(
                spec["command"],
                env=_server_env(spec["env"], sources=sources, warn=ctx.warn),
                cwd=_resolve_cwd(spec["cwd"]),
                timeout=spec["timeout"],
            )
            client.initialize()
            register_mcp_tools(tracker, client, prefix=name)
        except Exception as exc:  # noqa: BLE001 - 单个 server 失败只警告，不影响其他 server
            ctx.warn(f"{label}（{name}）未启用：{type(exc).__name__}: {exc}")
            for tool_name in tracker.registered:
                unregister_tool(tool_name)
            if client is not None:
                client.close()
            continue

        # 心跳失败时兜底：子进程随插件卸载/进程退出一起清理
        ctx.on_close(client.close)
