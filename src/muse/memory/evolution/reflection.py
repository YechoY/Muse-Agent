"""反思与整理：只允许写“有证据依据”的反思，并负责记忆体检/结算。

这里不调用 LLM：模型在对话中调用 `memory_reflect` 提出一条归纳，必须给出
它依据的记忆 id；管线校验这些 id 当前都生效，并把来源写入 evidence 与
meta.derived_from。以后任一依据被遗忘/过期，这条反思会被递归 invalidated。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from muse.memory.contracts.models import (
    STATUS_ACTIVE,
    STATUS_INVALIDATED,
    MemoryItem,
    MemoryStore,
    now_iso,
)
from muse.memory.ingest.pipeline import (
    WriteResult,
    expire_due,
    invalidate_dependents,
    normalize_text,
    write_memory,
)
from muse.memory.storage.store import get_store

REVIEW_CONFIDENCE = 0.5
REVIEW_COLD_DAYS = 30
EXPIRING_SOON_DAYS = 7


def parse_id_list(value: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """接受逗号/空白分隔字符串或字符串列表，去重且保持首次出现顺序。"""
    if value is None:
        return []
    if isinstance(value, str):
        raw = value.replace("，", ",").replace(";", ",").replace("；", ",")
        parts = []
        for chunk in raw.split(","):
            parts.extend(chunk.split())
    else:
        parts = []
        for chunk in value:
            parts.extend(str(chunk).replace("，", ",").replace(";", ",").split(","))
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        text = part.strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _get_scoped(store: MemoryStore, memory_id: str, scope: str) -> MemoryItem | None:
    if hasattr(store, "get_scoped"):
        return store.get_scoped(memory_id, scope)
    item = store.get(memory_id)
    return item if item is not None and item.scope == scope else None


def create_reflection(
    content: str,
    evidence_ids: str | list[str] | tuple[str, ...],
    *,
    importance: int = 4,
    confidence: float = 0.75,
    subject: str | None = None,
    scope: str = "default",
    source: str = "tool:memory_reflect",
    store: MemoryStore | None = None,
) -> WriteResult:
    """基于当前生效的记忆写一条反思/归纳；任何依据无效都拒绝。

    反思与普通记忆一样可被召回，但额外带 meta.derived_from；依据失效时会
    自动 invalidated（不是悄悄变成无依据的结论）。
    """
    store = store or get_store()
    expire_due(store=store, scope=scope)
    ids = parse_id_list(evidence_ids)
    if not ids:
        raise ValueError("写反思必须给出至少一个依据记忆 id（evidence_ids）")
    sources: list[MemoryItem] = []
    invalid: list[str] = []
    for memory_id in ids:
        item = _get_scoped(store, memory_id, scope)
        if item is None or item.status != STATUS_ACTIVE:
            invalid.append(memory_id)
        else:
            sources.append(item)
    if invalid:
        raise ValueError(
            "以下依据不存在、已遗忘或已过期，不能基于它们写反思：" + "、".join(invalid)
        )
    text = normalize_text(content)
    if not text:
        raise ValueError("反思内容不能为空")
    evidence = "；".join(f"[{item.id}] {item.content}" for item in sources)
    return write_memory(
        text,
        category="reflection",
        subject=subject,
        importance=importance,
        confidence=confidence,
        evidence=evidence,
        meta={"derived_from": ids, "reflection": True},
        source=source,
        scope=scope,
        store=store,
    )


def _stats(store: MemoryStore, scope: str) -> dict[str, Any]:
    all_items = store.list(include_inactive=True, scope=scope)
    active = [item for item in all_items if item.status == STATUS_ACTIVE]
    status_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    for item in all_items:
        status_counts[item.status] = status_counts.get(item.status, 0) + 1
    for item in active:
        category_counts[item.category] = category_counts.get(item.category, 0) + 1
    now = datetime.now(timezone.utc)
    soon: list[str] = []
    review: list[str] = []
    for item in active:
        if item.expires_at:
            try:
                if datetime.fromisoformat(item.expires_at.replace("Z", "+00:00")) <= now + timedelta(days=EXPIRING_SOON_DAYS):
                    soon.append(item.id)
            except ValueError:
                pass
        if item.confidence < REVIEW_CONFIDENCE or not item.evidence:
            review.append(item.id)
    return {
        "scope": scope,
        "active": len(active),
        "total": len(all_items),
        "status": status_counts,
        "categories": category_counts,
        "with_evidence": sum(1 for item in active if item.evidence),
        "evidence_coverage": round(sum(1 for item in active if item.evidence) / len(active), 3) if active else 0.0,
        "expiring_soon": soon,
        "need_review": review,
    }


def memory_stats(*, scope: str = "default", store: MemoryStore | None = None) -> dict[str, Any]:
    """记忆体检：生效/各类状态数量、证据覆盖率、即将过期/需复核条目。"""
    store = store or get_store()
    expire_due(store=store, scope=scope)
    return _stats(store, scope)


def consolidate_memories(
    *, scope: str = "default", store: MemoryStore | None = None
) -> dict[str, Any]:
    """整理：结算到期 → 清理任一依据缺失或已失效的反思 → 返回体检结果。"""
    store = store or get_store()
    now = now_iso()
    expired = expire_due(store=store, scope=scope, now=now)
    # 正常情况下 forget/expire 已递归传播。这里兜底处理外部导入、手工修改
    # 数据，或任一依据已经不可用的反思。规则与写时校验一致：所有依据都
    # 必须当前生效；不能因为还剩一部分有效依据就保留不完整的反思。
    reason = "evidence_missing_or_inactive"
    orphans: list[MemoryItem] = []
    for item in store.list(include_inactive=False, scope=scope):
        refs = item.meta.get("derived_from") if isinstance(item.meta, dict) else None
        if not isinstance(refs, list) or not refs:
            continue
        unusable = [
            str(ref) for ref in refs
            if (source := _get_scoped(store, str(ref), scope)) is None
            or source.status != STATUS_ACTIVE
        ]
        if unusable:
            orphans.append(item)
    if orphans:
        with store.transaction():
            root_ids: list[str] = []
            for item in orphans:
                item.status = STATUS_INVALIDATED
                item.updated_at = now
                item.meta = {**item.meta, "invalidated_reason": reason}
                store.replace(item)
                if hasattr(store, "add_history"):
                    store.add_history(
                        item.id, "invalidated", before=item.content,
                        reason=reason,
                    )
                if hasattr(store, "delete_embeddings"):
                    store.delete_embeddings(item.id)
                root_ids.append(item.id)
            # 下游反思可能依赖这里刚清理的反思，一并递归传播。
            orphans.extend(
                invalidate_dependents(
                    store, root_ids, scope=scope, reason=reason, now=now,
                )
            )
    return {
        "expired": [item.id for item in expired],
        "invalidated_orphans": [item.id for item in orphans],
        "stats": _stats(store, scope),
    }


__all__ = [
    "create_reflection",
    "parse_id_list",
    "memory_stats",
    "consolidate_memories",
]
