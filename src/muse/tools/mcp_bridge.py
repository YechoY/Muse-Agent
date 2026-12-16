"""把 MCP server 暴露的工具注册进本地注册表

和本地工具的区别：schema 由 server 提供，不走函数签名反射；
插件 ``plugins/mcp_client`` 负责连接、握手、发现工具，这里只负责把工具包装注册进注册表。

用法（MCP 客户端插件内）::

    register_mcp_tools(ctx, client, prefix=server_name)

- 工具名加命名空间 ``<server>__<tool_name>``，多个 MCP server 之间不会撞名；
- 注册走 ``ctx.register_schema``，加载器记录已注册工具，某个 server 中途失败时回滚；
- 外部工具可能有副作用，超时/失败按 FatalToolError 处理，不让模型盲目重试。
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, create_model

from muse.core.errors import FatalToolError
from muse.mcp.client import (
    MCPClient,
    MCPConnectionError,
    MCPError,
    MCPTimeoutError,
    MCPToolError,
)

_JSON_TYPES: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}

# OpenAI function calling 对工具名的约束：a-z A-Z 0-9 _ -，最长 64。
# MCP 自己的名字允许 '.' 等字符（如 'weather.get'），只是不能原样给 function calling，
# 所以替换成下划线（替换后撞名会在注册时被发现并跳过）。
_VALID_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def qualify_name(plugin_id: str, tool_name: str) -> str:
    return _sanitize_name(f"{plugin_id}__{tool_name}")[:64]


def _build_mcp_model(name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """把 MCP 的 inputSchema（顶层 properties）转成 Pydantic 模型，让 run_tool 统一校验入参

    嵌套类型不展开：顶层参数只按类型做粗校验，内部结构交给 server 自己校验（它才是权威）。
    extra=allow：schema 里没声明的字段不丢，原样透传给 server。
    """
    properties = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    fields: dict[str, Any] = {}
    for key, prop in properties.items():
        if not isinstance(key, str) or not key.isidentifier():
            raise ValueError(f"参数名不合法：{key!r}")
        raw_type = (prop or {}).get("type") if isinstance(prop, dict) else None
        py_type = _JSON_TYPES.get(raw_type, Any) if isinstance(raw_type, str) else Any
        fields[key] = (py_type, ... if key in required else None)
    return create_model(
        f"MCP_{name}_Args",
        __config__=ConfigDict(extra="allow"),
        **fields,
    )


def _description(server_label: str, item: dict[str, Any]) -> str:
    base = str(item.get("description") or "").strip()
    if not base:
        base = f"MCP 工具 {item['name']}（由 {server_label} 提供）"
    return base


def register_mcp_tools(ctx, client: MCPClient, *, prefix: str = "") -> list[str]:
    """列一次工具，逐个包成本地可调用的函数；返回注册后的工具名。

    单个工具 schema 不合法就跳过并 warn，不拖垮整个 server。
    """
    names: list[str] = []
    items = client.list_tools()
    for item in items:
        original = str(item.get("name") or "")
        name = qualify_name(prefix, original) if prefix else original
        if not _VALID_NAME.match(name):
            ctx.warn(f"跳过工具 {original!r}：名字不符合 function calling 约束")
            continue
        schema = item.get("inputSchema")
        if not isinstance(schema, dict) or schema.get("type", "object") != "object":
            ctx.warn(f"跳过工具 {original!r}：inputSchema 不是 object")
            continue
        try:
            model = _build_mcp_model(name, schema)
        except Exception as exc:  # noqa: BLE001 - 一个坏 schema 不影响其他工具
            ctx.warn(f"跳过工具 {original!r}：schema 无法转换（{exc}）")
            continue

        def _invoke(_name: str = original, **arguments: Any) -> str:
            try:
                return client.call_tool(_name, arguments)
            except MCPToolError as exc:
                # isError=true：工具执行本身失败（不是协议错），把 server 的话交给模型
                raise FatalToolError(f"MCP 工具 {_name} 执行失败：{exc}") from exc
            except MCPTimeoutError as exc:
                raise FatalToolError(
                    f"MCP 工具 {_name} 超时了，它可能有副作用，不要直接重试"
                ) from exc
            except MCPConnectionError as exc:
                raise FatalToolError(f"MCP 工具 {_name} 不可用（连接已断开）：{exc}") from exc
            except MCPError as exc:
                raise FatalToolError(f"MCP 工具 {_name} 调用失败：{exc}") from exc

        try:
            ctx.register_schema(
                name=name,
                description=_description(prefix or "MCP server", item),
                parameters=schema,
                handler=_invoke,
                model=model,
                retry_safe=False,
            )
        except ValueError as exc:
            ctx.warn(f"跳过工具 {original!r}：{exc}")
            continue
        names.append(name)
    return names
