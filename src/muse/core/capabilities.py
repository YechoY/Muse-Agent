"""工具能力标签。

能力是权限策略的输入，不等同于工具名。插件可以给自定义工具声明能力，
调度器不需要知道任何具体工具的实现，也能按 ``READ / WRITE / SEND...``
做统一的 allow / ask / deny 判断。
"""

from __future__ import annotations

from enum import StrEnum
from typing import Iterable

CAPABILITY_ATTR = "__muse_capabilities__"


class Capability(StrEnum):
    READ = "read"
    WRITE = "write"
    MEMORY_WRITE = "memory_write"
    NETWORK = "network"
    SEND = "send"
    DELETE = "delete"
    SPEND = "spend"
    EXECUTE = "execute"
    UNKNOWN = "unknown"


def normalize_capabilities(
    values: Iterable[Capability | str] | Capability | str | None,
) -> frozenset[Capability]:
    """把声明转成规范集合；未声明的工具一律是 UNKNOWN（最保守）。"""
    if values is None:
        return frozenset({Capability.UNKNOWN})
    if isinstance(values, (str, Capability)):
        values = [values]
    result: set[Capability] = set()
    for value in values:
        try:
            result.add(Capability(str(value).strip().lower()))
        except ValueError as exc:
            allowed = ", ".join(item.value for item in Capability)
            raise ValueError(f"未知的工具能力 {value!r}（可用：{allowed}）") from exc
    return frozenset(result) if result else frozenset({Capability.UNKNOWN})
