"""记忆写入管线：校验 → 归一化 → 去重/冲突处理 → 落库（含历史）。

规则（v2，与 docs/MEMORY_DESIGN.md 一致）：
- 完全相同 content（同 scope）→ unchanged，不写历史。
- 同 scope + subject 已有 active 条目，且内容不同 → 旧条目置 superseded
  （superseded_by = 新 id），新条目 active；两条历史记录：superseded + created。
  旧值不删、不覆盖，可追溯。
- subject 为空但内容相同 → unchanged。
- 其余 → 新增 active 条目，历史记录 created。
- 更新字段（memory_update）走 update_memory：只改指定字段，写 updated 历史。
- 删除（memory_forget）走 forget_memory：置 expired（软删除），写 expired 历史。
- 所有写入在一个事务里完成（store.transaction()）。
"""

from __future__ import annotations

from dataclasses import dataclass

from muse.memory.models import (
    CATEGORY_ALIASES,
    PROFILE_CATEGORIES,
    STATUS_ACTIVE,
    STATUS_EXPIRED,
    STATUS_SUPERSEDED,
    MemoryItem,
    MemoryStore,
    new_id,
    now_iso,
)
from muse.memory.store import get_store
from muse.memory.tokenize import index_keywords

VALID_CATEGORIES = {"fact", "preference", "event", "profile", "task", "procedure"}
DEFAULT_SCOPE = "default"
# 摘要里会展示的核心画像类别（不是硬性上限，只是常用分类）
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
    s = " ".join(str(subject).split())[:100]
    return s or None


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


def write_memory(
    content: str,
    *,
    category: str = "fact",
    subject: str | None = None,
    importance: int = 3,
    confidence: float = 0.8,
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
    if not isinstance(importance, int) or not 1 <= importance <= 5:
        raise ValueError("importance 必须在 1~5 之间")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence 必须在 0~1 之间")
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("scope 不能为空")
    scope = scope.strip()

    store = store or get_store()
    with store.transaction():
        duplicate = store.find_duplicate(text, scope)
        if duplicate is not None:
            return WriteResult("unchanged", duplicate, f"已经有这条记忆：{duplicate.content}（id={duplicate.id}）")

        old_items = store.find_active_by_subject(subj, scope) if subj else []
        now = now_iso()
        item = MemoryItem(
            id=new_id(),
            scope=scope,
            category=category,
            content=text,
            subject=subj,
            importance=importance,
            confidence=confidence,
            status=STATUS_ACTIVE,
            source=source,
            created_at=now,
            updated_at=now,
        )
        item.keywords = build_keywords(item)

        for old in old_items:
            old.status = STATUS_SUPERSEDED
            old.superseded_by = item.id
            old.updated_at = now
            store.replace(old)
            store.add_history(
                old.id, "superseded", before=old.content, reason=f"superseded_by={item.id}"
            )

        store.add(item)
        store.add_history(item.id, "created", after=item.content, reason=f"source={source}")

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
    source: str = "tool:memory_update",
    scope: str = DEFAULT_SCOPE,
    store: MemoryStore | None = None,
) -> WriteResult:
    """修正一条 active 记忆的字段；写 updated 历史，keywords 同步刷新。"""
    store = store or get_store()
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
            changes["content"] = text
        if category is not None:
            changes["category"] = validate_category(category)
        if subject is not None:
            changes["subject"] = normalize_subject(subject)
        if importance is not None:
            if not isinstance(importance, int) or not 1 <= importance <= 5:
                raise ValueError("importance 必须在 1~5 之间")
            changes["importance"] = importance
        if confidence is not None:
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("confidence 必须在 0~1 之间")
            changes["confidence"] = confidence
        if not changes:
            return WriteResult("unchanged", item, "没有提供需要更新的字段")

        for field, value in changes.items():
            before = getattr(item, field)
            if before == value:
                continue
            setattr(item, field, value)
            store.add_history(
                item.id, "updated", field=field, before=str(before), after=str(value), reason=source
            )
            if field == "content" and hasattr(store, "delete_embeddings"):
                # 正文变了，旧向量作废；开启向量时下次索引会重建
                store.delete_embeddings(item.id)
        item.updated_at = now_iso()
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
    """软删除一条记忆（置 expired）；可被 include_inactive 查到。支持按 id。"""
    store = store or get_store()
    target = store.get_scoped(memory_id, scope) if hasattr(store, "get_scoped") else store.get(memory_id)
    if target is None or target.scope != scope:
        # 兼容：允许按 content 精确匹配
        candidate = store.find_duplicate(normalize_text(memory_id), scope)
        if candidate is None:
            return f"没有找到这条记忆：{memory_id}"
        target = candidate
    if target.status == STATUS_EXPIRED:
        return f"这条记忆已经忘记了：{target.id}"
    with store.transaction():
        target.status = STATUS_EXPIRED
        target.updated_at = now_iso()
        store.replace(target)
        store.add_history(target.id, "expired", before=target.content, reason=reason)
    return f"已忘记：{target.content}（id={target.id}）"


def list_memories(
    *,
    include_inactive: bool = False,
    scope: str = DEFAULT_SCOPE,
    category: str | None = None,
    store: MemoryStore | None = None,
) -> list[MemoryItem]:
    store = store or get_store()
    return store.list(include_inactive=include_inactive, scope=scope, category=category)


def memory_history(
    memory_id: str | None = None, *, store: MemoryStore | None = None
) -> list[dict]:
    store = store or get_store()
    return store.history(memory_id)
