"""记忆契约：数据形状 / 常量 / 存储接口。

字段是长期契约，后续换存储、加检索策略都不需要改调用方：

- id            稳定唯一标识（`mem_<12hex>`，创建后不变）
- scope         作用域（默认 default）；多用户/多工作区隔离维度
- category      记忆类别（开放字符串，内置别名见 CATEGORY_ALIASES）
- content       记忆正文，一句完整的话（如「用户住在上海」）
- subject       主题键（可空）；同一 scope + subject 的新值会取代旧 active 值
- importance    重要度 1~5
- confidence    置信度 0~1
- evidence      来源证据：支撑这条记忆的用户原话/上下文摘录（可空）
- expires_at    过期时间（ISO-8601 UTC）；为空表示不过期，到期后不再召回
- access_count  被召回次数（冷热分析/整理用）
- status        active / superseded（被新值取代）/ expired（遗忘或到期）/ invalidated（证据失效）
- superseded_by 被哪条记忆取代（仅 superseded 时有值）
- source        来源：tool:remember / import / user ...
- created_at    首次写入时间（ISO-8601 UTC）
- updated_at    最近一次更新时间
- last_used_at  最近一次被召回的时间（预留给衰减/冷热排序）
- keywords      写入管线维护的检索文本（空格分隔的词项，供 FTS5 索引）
- meta          预留扩展字段（JSON dict，不改表结构即可扩展）
"""

from __future__ import annotations

import json
import secrets
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol


CATEGORY_ALIASES: dict[str, str] = {
    "profile": "画像 个人信息 身份 用户",
    "preference": "偏好 喜好 习惯",
    "fact": "事实 信息",
    "event": "事件 经历",
    "task": "任务 目标 计划",
    "procedure": "做法 方法 流程 技能",
    "reflection": "反思 总结 洞察",
}

PROFILE_CATEGORIES = ("profile", "preference")

STATUS_ACTIVE = "active"
STATUS_SUPERSEDED = "superseded"
STATUS_EXPIRED = "expired"
STATUS_INVALIDATED = "invalidated"
STATUS_DISPUTED = "disputed"

# 程序记忆（SOP）使用自己的生命周期，不与语义记忆的 active/disputed 混用。
PROCEDURE_DRAFT = "draft"
PROCEDURE_ACTIVE = "active"
PROCEDURE_RETIRED = "retired"
PROCEDURE_STATUSES = (PROCEDURE_DRAFT, PROCEDURE_ACTIVE, PROCEDURE_RETIRED)


def now_iso() -> str:
    """当前 UTC 时间的 ISO-8601 字符串（秒级）"""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_id() -> str:
    """生成一个短而稳定的记忆 id（无需外部依赖）"""
    return "mem_" + secrets.token_hex(6)


@dataclass
class MemoryItem:
    id: str
    scope: str = "default"
    category: str = "fact"
    content: str = ""
    subject: str | None = None
    importance: int = 3
    confidence: float = 0.8
    evidence: str = ""
    expires_at: str | None = None
    access_count: int = 0
    status: str = STATUS_ACTIVE
    superseded_by: str | None = None
    source: str = "chat"
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    last_used_at: str | None = None
    keywords: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    # 后置字段，保持旧调用方按位置构造 MemoryItem 的兼容性
    kind: str = ""
    subject_key: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    sensitivity: str = "normal"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryItem":
        known = set(cls.__dataclass_fields__)
        payload = {k: v for k, v in dict(data).items() if k in known}
        if not payload.get("id"):
            payload["id"] = new_id()
        meta = payload.get("meta")
        if isinstance(meta, str):
            try:
                payload["meta"] = json.loads(meta) if meta else {}
            except json.JSONDecodeError:
                payload["meta"] = {}
        elif meta is None:
            payload["meta"] = {}
        return cls(**payload)


@dataclass
class Procedure:
    """一条程序记忆（SOP 草稿/生效流程）。

    正文是“怎么做”的建议性步骤，不是可自动执行的技能；是否执行仍归工具策略/
    审批层。证据与语义记忆共用 ``memory_evidence``（target_kind='procedure'）。
    """

    id: str
    scope: str = "default"
    name: str = ""
    when_to_use: str = ""
    body_md: str = ""
    version: int = 1
    status: str = PROCEDURE_DRAFT
    supersedes_id: str | None = None
    success_count: int = 0
    failure_count: int = 0
    last_used_at: str | None = None
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    keywords: str = ""
    sensitivity: str = "normal"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MemoryStore(Protocol):
    """存储接口：SQLite 实现见 SqliteMemoryStore；可替换为远端实现。"""

    def transaction(self): ...

    def get(self, memory_id: str) -> MemoryItem | None: ...

    def list(
        self,
        *,
        include_inactive: bool = False,
        scope: str | None = None,
        category: str | None = None,
        kind: str | None = None,
    ) -> list[MemoryItem]: ...

    def add(self, item: MemoryItem) -> None: ...

    def replace(self, item: MemoryItem) -> None: ...

    def find_duplicate(self, content: str, scope: str) -> MemoryItem | None: ...

    def find_active_by_subject(self, subject: str, scope: str) -> list[MemoryItem]: ...

    def add_history(
        self,
        memory_id: str,
        action: str,
        *,
        field: str | None = None,
        before: str | None = None,
        after: str | None = None,
        reason: str | None = None,
    ) -> None: ...

    def history(self, memory_id: str | None = None) -> list[dict[str, Any]]: ...

    def put_embedding(self, memory_id: str, model: str, vector: list[float]) -> None: ...

    def get_embedding(self, memory_id: str, model: str) -> list[float] | None: ...

    def delete_embeddings(self, memory_id: str) -> None: ...

    def active_embeddings(self, *, model: str, scope: str) -> list[tuple[str, list[float]]]: ...

    def fts_search(self, match_query: str, *, scope: str, limit: int) -> list[MemoryItem]: ...

    def touch(self, ids: list[str], when: str) -> None: ...
