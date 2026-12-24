"""记忆写入管线：校验 → 归一化 → 去重/冲突 → 证据与有效期 → 落库（含历史）。

规则（v3，与 docs/MEMORY_DESIGN.md 一致）：
- 完全相同 content（同 scope、active）→ unchanged。
- 同 scope + subject 已有 active 条目且内容不同 → 旧条目置 superseded，
  新条目 active；旧值不删，历史可追溯。subject 是“单值主题键”，只该用于
  当前住址/姓名这类同一时间只有一个答案的事实。
- 其它新增 → active + created 历史。
- evidence 是写入时必须尽量提供的一等字段：用户原话 / 对话摘录 / 文档位置。
- ttl_days 或 expires_at 控制过期；到期后自动置 expired 并写历史。
- memory_update 只改指定字段；若换了 subject，旧主题上的 active 条会被取代。
- memory_forget 置 expired 并做遗忘传播：任何 meta.derived_from 依赖它的
  反思/派生记忆置 invalidated，递归处理。
- 所有写入在一个事务里完成（store.transaction()）。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from muse.memory.contracts.models import (
    CATEGORY_ALIASES,
    PROFILE_CATEGORIES,
    STATUS_ACTIVE,
    STATUS_DISPUTED,
    STATUS_EXPIRED,
    STATUS_INVALIDATED,
    STATUS_SUPERSEDED,
    MemoryItem,
    MemoryStore,
    new_id,
    now_iso,
)
from muse.memory.storage.store import get_store
from muse.memory.storage.tokenize import index_keywords

VALID_CATEGORIES = set(CATEGORY_ALIASES)
DEFAULT_SCOPE = "default"
PROFILE_HINTS = PROFILE_CATEGORIES


@dataclass
class WriteResult:
    action: str  # added | updated | unchanged
    item: MemoryItem
    message: str


def normalize_text(value: str, limit: int = 1000) -> str:
    """压缩空白、去首尾、截断（中文按字符计）"""
    return " ".join(str(value).split())[:limit]


def normalize_subject(subject: str | None) -> str | None:
    if subject is None:
        return None
    if not isinstance(subject, str):
        raise ValueError("subject 必须是字符串")
    s = " ".join(str(subject).split())[:100]
    return s or None


def normalize_evidence(evidence: str | None) -> str:
    if not evidence:
        return ""
    if not isinstance(evidence, str):
        raise ValueError("evidence 必须是字符串")
    return normalize_text(evidence, limit=2000)


def validate_category(category: str) -> str:
    if not isinstance(category, str):
        raise ValueError("记忆类别必须是字符串")
    c = category.strip().lower()
    allowed = set(CATEGORY_ALIASES) | VALID_CATEGORIES
    if c not in allowed:
        raise ValueError(f"不支持的记忆类别：{category}，可选：{sorted(allowed)}")
    return c


def build_keywords(item: MemoryItem) -> str:
    """检索文本 = content + subject + 类别别名"""
    parts = [item.content]
    if item.subject:
        parts.append(item.subject)
    alias = CATEGORY_ALIASES.get(item.category)
    if alias:
        parts.append(alias)
    return index_keywords(" ".join(parts))


def _parse_iso(value: str, *, field: str = "expires_at") -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 必须是 ISO-8601 时间字符串")
    raw = value.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"{field} 不是合法 ISO-8601 时间：{value}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _compute_expiry(
    ttl_days: int | None,
    expires_at: str | None,
    now: datetime,
) -> str | None:
    if ttl_days is not None:
        if isinstance(ttl_days, bool) or not isinstance(ttl_days, int):
            raise ValueError("ttl_days 必须是整数")
        if ttl_days <= 0:
            raise ValueError("ttl_days 必须大于 0；不想过期请不要传")
    if ttl_days is not None and expires_at is not None:
        raise ValueError("ttl_days 与 expires_at 只能传一个")
    if ttl_days is not None:
        return (now + timedelta(days=ttl_days)).replace(microsecond=0).isoformat()
    if expires_at is not None:
        return _parse_iso(expires_at).replace(microsecond=0).isoformat()
    return None


def _history_action(store: MemoryStore, item: MemoryItem, action: str, **kwargs) -> None:
    if hasattr(store, "add_history"):
        store.add_history(item.id, action, **kwargs)


def invalidate_dependents(
    store: MemoryStore,
    source_ids: list[str] | set[str],
    *,
    scope: str,
    reason: str,
    now: str,
) -> list[MemoryItem]:
    """把依赖 source_ids 的派生记忆递归置 invalidated（遗忘传播）。

    meta.derived_from 是记忆 id 列表；由 reflection.py 写入。
    返回被连带失效的条目。
    """
    cascade: set[str] = set(source_ids)
    invalidated: list[MemoryItem] = []
    while True:
        active = store.list(include_inactive=False, scope=scope)
        found: list[MemoryItem] = []
        for item in active:
            refs = item.meta.get("derived_from") if isinstance(item.meta, dict) else None
            if isinstance(refs, list) and any(ref in cascade for ref in refs):
                found.append(item)
        if not found:
            break
        for item in found:
            cause = next(
                (ref for ref in (item.meta.get("derived_from") or []) if ref in cascade),
                None,
            )
            item.status = STATUS_INVALIDATED
            item.updated_at = now
            detail = f"{reason}（依赖 {cause}）"
            item.meta = {**item.meta, "invalidated_reason": detail}
            store.replace(item)
            _history_action(
                store,
                item,
                "invalidated",
                before=item.content,
                reason=detail,
            )
            if hasattr(store, "delete_embeddings"):
                store.delete_embeddings(item.id)
            cascade.add(item.id)
            invalidated.append(item)
    return invalidated


def expire_due(
    *,
    scope: str | None = None,
    store: MemoryStore | None = None,
    now: str | None = None,
) -> list[MemoryItem]:
    """把 expires_at 已到的 active 记忆置 expired，并触发遗忘传播。

    返回本次到期的条目（不含被连带 invalidated 的派生条目）。
    """
    store = store or get_store()
    now_s = now or now_iso()
    now_dt = _parse_iso(now_s, field="now")
    expired: list[MemoryItem] = []
    with store.transaction():
        candidates = [
            item
            for item in store.list(include_inactive=True, scope=scope)
            if item.status in {STATUS_ACTIVE, STATUS_DISPUTED}
        ]
        for item in candidates:
            if not item.expires_at:
                continue
            try:
                due = _parse_iso(item.expires_at)
            except ValueError:
                continue
            if due <= now_dt:
                item.status = STATUS_EXPIRED
                item.updated_at = now_s
                store.replace(item)
                _history_action(store, item, "expired", before=item.content, reason="ttl_expired")
                if hasattr(store, "delete_embeddings"):
                    store.delete_embeddings(item.id)
                expired.append(item)
        for expired_scope in {item.scope for item in expired}:
            invalidate_dependents(
                store,
                [item.id for item in expired if item.scope == expired_scope],
                scope=expired_scope,
                reason="ttl_expired",
                now=now_s,
            )
    return expired


def write_memory(
    content: str,
    *,
    category: str = "fact",
    subject: str | None = None,
    importance: int = 3,
    confidence: float = 0.8,
    evidence: str = "",
    ttl_days: int | None = None,
    expires_at: str | None = None,
    meta: dict[str, Any] | None = None,
    source: str = "chat",
    scope: str = DEFAULT_SCOPE,
    store: MemoryStore | None = None,
) -> WriteResult:
    """写入一条记忆；同 subject 的旧 active 条目标记为 superseded。"""
    text = normalize_text(content) if isinstance(content, str) else ""
    if not text:
        raise ValueError("记忆内容不能为空")
    category = validate_category(category)
    subj = normalize_subject(subject)
    if isinstance(importance, bool) or not isinstance(importance, int) or not 1 <= importance <= 5:
        raise ValueError("importance 必须在 1~5 之间")
    if isinstance(confidence, bool) or not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence 必须在 0~1 之间")
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("scope 不能为空")
    scope = scope.strip()
    ev = normalize_evidence(evidence)
    now_dt = datetime.now(timezone.utc)
    expires = _compute_expiry(ttl_days, expires_at, now_dt)
    now = now_dt.replace(microsecond=0).isoformat()
    store = store or get_store()
    expire_due(store=store, scope=scope, now=now)

    with store.transaction():
        duplicate = store.find_duplicate(text, scope)
        if duplicate is not None:
            return WriteResult(
                "unchanged",
                duplicate,
                f"已经有这条记忆：{duplicate.content}（id={duplicate.id}）",
            )

        old_items = store.find_active_by_subject(subj, scope) if subj else []
        item = MemoryItem(
            id=new_id(),
            scope=scope,
            category=category,
            content=text,
            subject=subj,
            importance=importance,
            confidence=confidence,
            evidence=ev,
            expires_at=expires,
            access_count=0,
            status=STATUS_ACTIVE,
            source=source,
            created_at=now,
            updated_at=now,
            meta=dict(meta or {}),
        )
        item.keywords = build_keywords(item)

        for old in old_items:
            if old.id == item.id:
                continue
            old.status = STATUS_SUPERSEDED
            old.superseded_by = item.id
            old.updated_at = now
            store.replace(old)
            _history_action(
                store,
                old,
                "superseded",
                before=old.content,
                reason=f"superseded_by={item.id}",
            )
            if hasattr(store, "delete_embeddings"):
                store.delete_embeddings(old.id)

        store.add(item)
        _history_action(store, item, "created", after=item.content, reason=f"source={source}")

    suffix = f"，取代了 {len(old_items)} 条旧记忆" if old_items else ""
    return WriteResult("added", item, f"已记住：{item.content}（id={item.id}{suffix}）")


def update_memory(
    memory_id: str,
    *,
    content: str | None = None,
    category: str | None = None,
    subject: str | None = None,
    importance: int | None = None,
    confidence: float | None = None,
    evidence: str | None = None,
    ttl_days: int | None = None,
    source: str = "tool:memory_update",
    scope: str = DEFAULT_SCOPE,
    store: MemoryStore | None = None,
) -> WriteResult:
    """修正一条 active 记忆的字段；写 updated 历史，keywords 同步刷新。

    ttl_days: None 不变；>0 延长/设置；-1 表示永不过期。
    evidence: None 不变；"" 清空；其它字符串覆盖。
    """
    store = store or get_store()
    now_dt = datetime.now(timezone.utc)
    now = now_dt.replace(microsecond=0).isoformat()
    expire_due(store=store, scope=scope, now=now)
    with store.transaction():
        item = store.get_scoped(memory_id, scope) if hasattr(store, "get_scoped") else store.get(memory_id)
        if item is None or item.scope != scope:
            return WriteResult("unchanged", MemoryItem(id=memory_id), f"没有找到这条记忆：{memory_id}")
        if item.status != STATUS_ACTIVE:
            return WriteResult("unchanged", item, f"记忆 {memory_id} 当前状态为 {item.status}，无法更新")

        changes: dict[str, object] = {}
        if content is not None:
            text = normalize_text(content)
            if not text:
                raise ValueError("记忆内容不能为空")
            other = store.find_duplicate(text, scope)
            if other is not None and other.id != item.id:
                raise ValueError(f"新内容与已有记忆重复：{other.id}")
            changes["content"] = text
        if category is not None:
            changes["category"] = validate_category(category)
        if subject is not None:
            changes["subject"] = normalize_subject(subject)
        if importance is not None:
            if isinstance(importance, bool) or not isinstance(importance, int) or not 1 <= importance <= 5:
                raise ValueError("importance 必须在 1~5 之间")
            changes["importance"] = importance
        if confidence is not None:
            if isinstance(confidence, bool) or not 0.0 <= confidence <= 1.0:
                raise ValueError("confidence 必须在 0~1 之间")
            changes["confidence"] = confidence
        if evidence is not None:
            changes["evidence"] = normalize_evidence(evidence)
        if ttl_days is not None:
            if isinstance(ttl_days, bool) or not isinstance(ttl_days, int):
                raise ValueError("ttl_days 必须是整数")
            if ttl_days == -1:
                changes["expires_at"] = None
            elif ttl_days <= 0:
                raise ValueError("ttl_days 必须大于 0；-1 表示永不过期")
            else:
                changes["expires_at"] = (now_dt + timedelta(days=ttl_days)).replace(microsecond=0).isoformat()
        if not changes:
            return WriteResult("unchanged", item, "没有提供需要更新的字段")

        effective = {
            field: value
            for field, value in changes.items()
            if getattr(item, field, None) != value
        }
        if not effective:
            return WriteResult("unchanged", item, "提供的字段与当前值相同，无需更新")

        # 如果改了 subject，把该主题上已生效的其它条目取代，防止双 active。
        new_subject = effective.get("subject", item.subject)
        if new_subject and new_subject != item.subject:
            for old in store.find_active_by_subject(str(new_subject), scope):
                if old.id == item.id:
                    continue
                old.status = STATUS_SUPERSEDED
                old.superseded_by = item.id
                old.updated_at = now
                store.replace(old)
                if hasattr(store, "delete_embeddings"):
                    store.delete_embeddings(old.id)
                _history_action(
                    store, old, "superseded", before=old.content,
                    reason=f"superseded_by={item.id}",
                )

        for field, value in effective.items():
            before = getattr(item, field, None)
            setattr(item, field, value)
            _history_action(
                store, item, "updated", field=field, before=str(before),
                after=str(value), reason=source,
            )
            if field in {"content", "subject", "category"} and hasattr(store, "delete_embeddings"):
                # 检索文本变了，旧向量作废；开启向量时下次索引会重建
                store.delete_embeddings(item.id)
        item.updated_at = now
        item.keywords = build_keywords(item)
        store.replace(item)
    return WriteResult("updated", item, f"已更新记忆：{item.content}（id={item.id}）")


def forget_memory(
    memory_id: str,
    *,
    reason: str = "user_requested",
    scope: str = DEFAULT_SCOPE,
    store: MemoryStore | None = None,
) -> str:
    """软删除一条记忆（置 expired）并传播：依赖它的反思/派生记忆置 invalidated。"""
    store = store or get_store()
    now = now_iso()
    expire_due(store=store, scope=scope, now=now)
    target = store.get_scoped(memory_id, scope) if hasattr(store, "get_scoped") else store.get(memory_id)
    if target is None or target.scope != scope:
        candidate = store.find_duplicate(normalize_text(memory_id), scope)
        if candidate is None:
            return f"没有找到这条记忆：{memory_id}"
        target = candidate
    if target.status == STATUS_EXPIRED:
        return f"这条记忆已经忘记了：{target.id}"
    if target.status not in {STATUS_ACTIVE, STATUS_DISPUTED}:
        return f"这条记忆当前状态为 {target.status}，已经不在生效记忆里：{target.id}"
    with store.transaction():
        target.status = STATUS_EXPIRED
        target.updated_at = now
        store.replace(target)
        _history_action(store, target, "expired", before=target.content, reason=reason)
        if hasattr(store, "delete_embeddings"):
            store.delete_embeddings(target.id)
        invalidated = invalidate_dependents(
            store, [target.id], scope=scope, reason=f"evidence_forgotten:{reason}", now=now
        )
    extra = f"；连带失效 {len(invalidated)} 条依赖它的记忆" if invalidated else ""
    return f"已忘记：{target.content}（id={target.id}{extra}）"


def list_memories(
    *,
    include_inactive: bool = False,
    scope: str = DEFAULT_SCOPE,
    category: str | None = None,
    store: MemoryStore | None = None,
) -> list[MemoryItem]:
    store = store or get_store()
    expire_due(store=store, scope=scope)
    return store.list(include_inactive=include_inactive, scope=scope, category=category)


def memory_history(
    memory_id: str | None = None, *, store: MemoryStore | None = None
) -> list[dict]:
    store = store or get_store()
    return store.history(memory_id)
