"""记忆数据访问层：集中 SQLite 读写，让 MemoryService 只负责业务规则。

这里不判断证据是否权威、不决定取代或争议，只做查询和单行写入。
事务边界仍由 service 控制：同一个 ``conn`` 传进来，所有步骤一起提交或回滚。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from muse.memory.ingest.episodes import MemoryEvidence, _row_to_evidence


def supporting_quotes(conn: Any, memory_id: str) -> list[str]:
    """按写入顺序返回某记忆的 supports 原文，去重后供旧字段摘要使用。"""
    rows = conn.execute(
        """SELECT quote FROM memory_evidence
           WHERE target_kind = 'memory' AND target_id = ? AND relation = 'supports'
           ORDER BY created_at ASC, rowid ASC""",
        (memory_id,),
    ).fetchall()
    quotes: list[str] = []
    for row in rows:
        quote = row["quote"]
        if quote and quote not in quotes:
            quotes.append(quote)
    return quotes


def direct_derived_children(
    conn: Any, scope: str, source_ids: Iterable[str]
) -> list[str]:
    """返回沿 ``derived_from`` 直接依赖这些记忆的条目 id。"""
    ids = sorted(set(source_ids))
    if not ids:
        return []
    marks = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"""SELECT from_id FROM memory_links
            WHERE scope = ? AND relation = 'derived_from'
              AND to_kind = 'memory' AND to_id IN ({marks})""",
        [scope, *ids],
    ).fetchall()
    return [row["from_id"] for row in rows]


def find_episode_message(
    conn: Any, message_id: str, scope: str
) -> dict[str, Any] | None:
    """取当前 scope 下的一条原始消息，附带 episode id 供证据校验。"""
    row = conn.execute(
        """SELECT m.*, e.scope AS episode_scope
           FROM episode_messages m
           JOIN episodes e ON e.id = m.episode_id
           WHERE m.message_id = ? AND e.scope = ?""",
        (message_id, scope),
    ).fetchone()
    return dict(row) if row is not None else None


def insert_evidence(
    conn: Any,
    *,
    evidence_id: str,
    target_kind: str,
    target_id: str,
    episode_id: str,
    message_id: str,
    quote: str,
    source_kind: str,
    relation: str,
    observed_at: str | None,
    created_at: str,
    meta: Mapping[str, Any] | None = None,
) -> MemoryEvidence:
    """幂等写入一条证据，并返回数据库里的规范化记录。"""
    conn.execute(
        """INSERT OR IGNORE INTO memory_evidence
           (id, target_kind, target_id, episode_id, message_id, quote,
            source_kind, relation, observed_at, created_at, meta)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            evidence_id,
            target_kind,
            target_id,
            episode_id,
            message_id,
            quote,
            source_kind,
            relation,
            observed_at,
            created_at,
            json.dumps(dict(meta or {}), ensure_ascii=False),
        ),
    )
    row = conn.execute(
        "SELECT * FROM memory_evidence WHERE id = ?", (evidence_id,)
    ).fetchone()
    if row is None:  # pragma: no cover - 约束保护，不应出现
        raise RuntimeError(f"证据写入后无法回读：{evidence_id}")
    return _row_to_evidence(row)


def insert_link(
    conn: Any,
    *,
    link_id: str,
    scope: str,
    from_kind: str,
    from_id: str,
    to_kind: str,
    to_id: str,
    relation: str,
    now: str,
    relation_confidence: float,
    activation_weight: float,
    meta: Mapping[str, Any] | None = None,
) -> None:
    """幂等写入一条类型化记忆链接；语义校验由调用方完成。"""
    conn.execute(
        """INSERT OR IGNORE INTO memory_links
           (id, scope, from_kind, from_id, to_kind, to_id, relation,
            relation_confidence, activation_weight, created_at, updated_at, meta)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            link_id,
            scope,
            from_kind,
            from_id,
            to_kind,
            to_id,
            relation,
            relation_confidence,
            activation_weight,
            now,
            now,
            json.dumps(dict(meta or {}), ensure_ascii=False),
        ),
    )


def authoritative_observations(
    conn: Any, slot_ids: Iterable[str], source_kinds: Iterable[str]
) -> list[str]:
    """返回槽位内来自权威来源的 supports 证据的 observed_at 原字符串。"""
    ids = sorted(set(slot_ids))
    sources = sorted(set(source_kinds))
    if not ids or not sources:
        return []
    source_marks = ",".join("?" for _ in sources)
    id_marks = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"""
        SELECT observed_at
          FROM memory_evidence
         WHERE target_kind = 'memory'
           AND relation = 'supports'
           AND source_kind IN ({source_marks})
           AND observed_at IS NOT NULL
           AND target_id IN ({id_marks})
        """,
        [*sources, *ids],
    ).fetchall()
    return [row["observed_at"] for row in rows]


def entity_keys_for_memory(
    conn: Any, scope: str, memory_id: str
) -> list[str]:
    """返回某条记忆通过 ``about`` 边关联的实体键（按写入顺序）。"""
    rows = conn.execute(
        """SELECT to_id FROM memory_links
            WHERE scope = ? AND from_kind = 'memory' AND from_id = ?
              AND to_kind = 'entity' AND relation = 'about'
            ORDER BY created_at ASC, rowid ASC""",
        (scope, memory_id),
    ).fetchall()
    return [row["to_id"] for row in rows]


def memory_ids_for_entity(
    conn: Any, scope: str, entity_key: str
) -> list[str]:
    """返回当前通过 ``about`` 边关联到某实体的记忆 id（按写入顺序）。"""
    rows = conn.execute(
        """SELECT from_id FROM memory_links
            WHERE scope = ? AND from_kind = 'memory' AND to_kind = 'entity'
              AND to_id = ? AND relation = 'about'
            ORDER BY created_at ASC, rowid ASC""",
        (scope, entity_key),
    ).fetchall()
    return [row["from_id"] for row in rows]
