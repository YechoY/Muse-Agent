"""工具权限策略与审批请求的数据结构。

这个模块不依赖主动调度器；对话循环、主动任务、未来接入的其它入口都可以
复用同一套策略。核心原则：

- 规则由配置或调用方声明，策略只做 allow / ask / deny 判断；
- 显式工具规则的优先级高于能力规则，能力规则优先级高于 default；
- 未声明能力的未知工具是 ``unknown``，在默认主动策略下需要用户批准；
- 真正有副作用的执行发生在审批通过之后，不在授权判断里偷偷执行。
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Iterable

from muse.core.capabilities import CAPABILITY_ATTR, Capability, normalize_capabilities


class PolicyAction(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class PolicyRule:
    pattern: str
    action: PolicyAction
    capability_rule: bool = False


@dataclass(frozen=True)
class ToolAuthorization:
    action: PolicyAction
    reason: str
    capabilities: tuple[str, ...] = ()
    # 仅内置 run_command 使用的窄授权：交互式入口已确认“已启用且当前工作区受信任”。
    # 它不是能力通配，不允许放行其它工具；后台任务/Open Loop 永远不会置 True。
    allow_local_command: bool = False


@dataclass(frozen=True)
class PendingToolAction:
    """一次被审批闸门拦下的工具调用；由上层持久化并等待用户决定。"""

    tool_name: str
    arguments: dict[str, Any]
    call_id: str
    capabilities: tuple[str, ...]
    reason: str
    approval_id: str = ""


def get_tool_capabilities(tool_name: str) -> frozenset[Capability]:
    """读取工具声明；未注册/未声明都按 unknown 处理。"""
    from muse.core.tool import _tools

    entry = _tools.get(tool_name)
    if entry is None:
        return frozenset({Capability.UNKNOWN})
    raw = getattr(entry[1], CAPABILITY_ATTR, None)
    return normalize_capabilities(raw)


@dataclass(frozen=True)
class PermissionPolicy:
    default: PolicyAction = PolicyAction.ASK
    rules: tuple[PolicyRule, ...] = ()

    @classmethod
    def permissive(cls) -> "PermissionPolicy":
        """交互/兼容入口：不改变旧行为，默认放行。"""
        return cls(default=PolicyAction.ALLOW)

    @classmethod
    def from_rules(
        cls,
        *,
        default: str | PolicyAction = PolicyAction.ASK,
        allow: Iterable[str] = (),
        ask: Iterable[str] = (),
        deny: Iterable[str] = (),
    ) -> "PermissionPolicy":
        """从配置构造策略。

        pattern 支持 ``工具名/通配符``（如 ``write_*``）或 ``cap:write``。
        显式工具规则整体先于能力规则；同一层级按 deny > ask > allow 匹配。
        """

        def make(patterns: Iterable[str], action: PolicyAction) -> list[PolicyRule]:
            result: list[PolicyRule] = []
            for raw in patterns:
                pattern = raw.strip()
                if not pattern:
                    continue
                is_capability = pattern.startswith("cap:")
                if is_capability:
                    pattern = pattern[4:].strip()
                    try:
                        pattern = Capability(pattern).value
                    except ValueError as exc:
                        choices = ", ".join(item.value for item in Capability)
                        raise ValueError(f"未知能力规则 {raw!r}（可用：{choices}）") from exc
                result.append(PolicyRule(pattern, action, is_capability))
            return result

        tool_rules: list[PolicyRule] = []
        capability_rules: list[PolicyRule] = []
        for patterns, action in (
            (deny, PolicyAction.DENY),
            (ask, PolicyAction.ASK),
            (allow, PolicyAction.ALLOW),
        ):
            for rule in make(patterns, action):
                (capability_rules if rule.capability_rule else tool_rules).append(rule)
        try:
            default_action = PolicyAction(default)
        except ValueError as exc:
            raise ValueError(f"未知默认策略 {default!r}（allow/ask/deny）") from exc
        return cls(default=default_action, rules=tuple(tool_rules + capability_rules))

    def decide(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> ToolAuthorization:
        """只做判断，不执行工具；arguments 目前用于接口扩展，不参与规则匹配。"""
        capabilities = get_tool_capabilities(tool_name)
        cap_names = tuple(cap.value for cap in sorted(capabilities, key=lambda c: c.value))
        for rule in self.rules:
            if rule.capability_rule:
                matched = rule.pattern in cap_names
            else:
                matched = fnmatch.fnmatch(tool_name, rule.pattern)
            if matched:
                return ToolAuthorization(
                    action=rule.action,
                    reason=f"命中策略 {rule.action.value}：{rule.pattern}",
                    capabilities=cap_names,
                )
        return ToolAuthorization(
            action=self.default,
            reason=f"未命中规则，使用默认策略：{self.default.value}",
            capabilities=cap_names,
        )

    def authorize(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        call_id: str,
    ) -> ToolAuthorization:
        """作为 run_agent(tool_gate=...) 的回调使用。"""
        return self.decide(tool_name, arguments)


def default_proactive_policy() -> PermissionPolicy:
    """主动任务的默认边界：只读和用户长期记忆自动，其余先问。

    写入文件、联网发送、删除、执行外部命令等需要审批；未声明能力的插件/MCP
    工具是 unknown，同样先问。这样新增工具不会因为忘记配置就被默默放行。
    """
    return PermissionPolicy.from_rules(
        default="ask",
        allow=("cap:read", "cap:memory_write"),
        deny=(),
        ask=(),
    )


def policy_from_config(section: Any) -> PermissionPolicy:
    """把 config.ProactivePolicyConfig 转成纯策略对象（避免 core 依赖配置层）。"""
    return PermissionPolicy.from_rules(
        default=getattr(
            section, "default", getattr(section, "default_action", "ask")
        ),
        allow=getattr(section, "allow", ()),
        ask=getattr(section, "ask", ()),
        deny=getattr(section, "deny", ()),
    )
