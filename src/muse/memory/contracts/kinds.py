"""记忆种类与来源策略。

新增语义记忆种类只改这里。存储和召回只依赖种类描述，因此新增种类不需要
改表结构（它们仍共用 memory_items），旧的 category 也仍可读取。
"""

from __future__ import annotations

from dataclasses import dataclass

from muse.memory.contracts.models import MemoryItem


@dataclass(frozen=True)
class MemoryKindSpec:
    name: str
    category: str
    evidence_required: bool = True
    description: str = ""


MEMORY_KINDS: dict[str, MemoryKindSpec] = {
    "identity": MemoryKindSpec("identity", "profile", description="用户身份与稳定属性"),
    "preference": MemoryKindSpec("preference", "preference", description="偏好、习惯、厌恶"),
    "fact": MemoryKindSpec("fact", "fact", description="有证据支持的事实"),
    "insight": MemoryKindSpec(
        "insight", "reflection", description="跨经历归纳的派生理解，证据可追溯"
    ),
    "appraisal": MemoryKindSpec(
        "appraisal", "reflection", evidence_required=False, description="Agent 自己的评价、感受与立场"
    ),
}

SOURCE_KINDS = (
    "user_statement",
    "user_correction",
    "assistant_inference",
    "tool_result",
    "document",
    "import",
    "manual",
)
AUTHORITATIVE_SOURCE_KINDS = frozenset({"user_statement", "user_correction"})
EVIDENCE_RELATIONS = frozenset({"supports", "contradicts"})
LINK_RELATIONS = frozenset(
    {
        "derived_from",
        "supersedes",
        "contradicts",
        "supports",
        "same_entity",
        "same_event",
        "same_day",
        "related_to",
        "about",
    }
)
SENSITIVITIES = frozenset({"normal", "private", "local_only"})
CONFLICTABLE_KINDS = frozenset({"identity", "preference", "fact"})


def validate_kind(kind: str) -> str:
    if not isinstance(kind, str):
        raise ValueError("记忆 kind 必须是字符串")
    k = kind.strip().lower()
    if k not in MEMORY_KINDS:
        raise ValueError(f"不支持的记忆 kind：{kind}，可选：{sorted(MEMORY_KINDS)}")
    return k


def validate_sensitivity(sensitivity: str) -> str:
    if sensitivity not in SENSITIVITIES:
        raise ValueError(
            f"不支持的 sensitivity：{sensitivity}，可选：{sorted(SENSITIVITIES)}"
        )
    return str(sensitivity)


def validate_source_kind(source_kind: str) -> str:
    if source_kind not in SOURCE_KINDS:
        raise ValueError(f"不支持的 source_kind：{source_kind}，可选：{list(SOURCE_KINDS)}")
    return str(source_kind)


def kind_of(item: MemoryItem) -> str:
    """返回新 kind；旧数据没有 kind 时按 category 回退映射。"""
    if item.kind:
        return item.kind
    if item.category == "profile":
        return "identity"
    if item.category == "preference":
        return "preference"
    if item.category == "reflection":
        return "insight"
    return "fact"


def default_source_for_role(role: str) -> str:
    if role == "user":
        return "user_statement"
    if role == "assistant":
        return "assistant_inference"
    if role == "tool":
        return "tool_result"
    return "manual"
