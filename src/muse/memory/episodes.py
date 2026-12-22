"""Append-only episodic memory (v4): episodes, messages, evidence and links."""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass, field
from typing import Any, Iterable

from muse.memory.models import STATUS_EXPIRED, STATUS_INVALIDATED, MemoryItem, now_iso

VALID_ROLES = frozenset({"user", "assistant", "tool"})
VALID_EPISODE_STATUSES = frozenset({"open", "sealed", "redacted"})


def new_episode_id() -> str:
    return "ep_" + secrets.token_hex(6)


def new_message_id() -> str:
    return "msg_" + secrets.token_hex(6)


def _decode_meta(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


@dataclass
class Episode:
    id: str
    scope: str
    session_id: str
    started_at: str
    ended_at: str | None = None
    summary: str = ""
    status: str = "open"
    content_hash: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def is_open(self) -> bool:
        return self.status == "open"


@dataclass
class EpisodeMessage:
    message_id: str
    episode_id: str
    seq: int
    role: str
    actor_id: str | None = None
    content: str = ""
    occurred_at: str | None = None
    recorded_at: str = ""
    tool_name: str | None = None
    sensitivity: str = "normal"
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_time(self) -> str:
        """Sort/answer by when the event happened, not when we inserted it."""
        return self.occurred_at or self.recorded_at


@dataclass
class MemoryEvidence:
    id: str
    target_kind: str
    target_id: str
    episode_id: str
    message_id: str
    quote: str
    source_kind: str
    relation: str = "supports"
    observed_at: str | None = None
    created_at: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryLink:
    id: str
    scope: str
    from_kind: str
    from_id: str
    to_kind: str
    to_id: str
    relation: str
    relation_confidence: float = 1.0
    activation_weight: float = 1.0
    created_at: str = ""
    updated_at: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


def _episode_from_row(row: Any) -> Episode:
    return Episode(
        id=row["id"],
        scope=row["scope"],
        session_id=row["session_id"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        summary=row["summary"] or "",
        status=row["status"],
        content_hash=row["content_hash"],
        meta=_decode_meta(row["meta"]),
    )


def _message_from_row(row: Any) -> EpisodeMessage:
    return EpisodeMessage(
        message_id=row["message_id"],
        episode_id=row["episode_id"],
        seq=int(row["seq"]),
        role=row["role"],
        actor_id=row["actor_id"],
        content=row["content"] or "",
        occurred_at=row["occurred_at"],
        recorded_at=row["recorded_at"],
        tool_name=row["tool_name"],
        sensitivity=row["sensitivity"] or "normal",
        meta=_decode_meta(row["meta"]),
    )


def episode_content_hash(messages: Iterable[EpisodeMessage]) -> str:
    """Stable digest of the *immutable payload* of an episode for offline reuse."""
    payload = [
        {
            "seq": m.seq,
            "message_id": m.message_id,
            "role": m.role,
            "actor_id": m.actor_id,
            "content": m.content,
            "occurred_at": m.occurred_at,
            "recorded_at": m.recorded_at,
            "tool_name": m.tool_name,
        }
        for m in messages
    ]
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class EpisodeRecorder:
    """The only entry point for appending experience.

    Important invariants:
    - raw messages are append-only while an episode is open; sealing freezes them;
    - time-sensitive ordering uses occurred_at (falling back to recorded_at);
    - sealing is idempotent and enqueues one durable ``extract_episode`` job;
    - message_id is an idempotency key supplied by the caller or generated here.
    """

    def __init__(self, store: Any | None = None, *, scope: str = "default", now=now_iso) -> None:
        if store is None:
            from muse.memory.store import get_store

            store = get_store()
        self.store = store
        self.scope = scope
        self._now = now

    def _clock(self) -> str:
        return self._now()

    def get_episode(self, episode_id: str, *, scope: str | None = None) -> Episode | None:
        scope = scope or self.scope
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM episodes WHERE id = ? AND scope = ?", (episode_id, scope)
            ).fetchone()
        return _episode_from_row(row) if row else None

    def get_open_episode(
        self, session_id: str, *, scope: str | None = None
    ) -> Episode | None:
        scope = scope or self.scope
        with self.store.transaction() as conn:
            row = conn.execute(
                """SELECT * FROM episodes
                   WHERE scope = ? AND session_id = ? AND status = 'open'
                   ORDER BY started_at DESC, rowid DESC LIMIT 1""",
                (scope, session_id),
            ).fetchone()
        return _episode_from_row(row) if row else None

    def ensure_open_episode(
        self,
        session_id: str,
        *,
        scope: str | None = None,
        started_at: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Episode:
        scope = scope or self.scope
        with self.store.transaction() as conn:
            existing = conn.execute(
                """SELECT * FROM episodes
                   WHERE scope = ? AND session_id = ? AND status = 'open'
                   ORDER BY started_at DESC, rowid DESC LIMIT 1""",
                (scope, session_id),
            ).fetchone()
            if existing:
                return _episode_from_row(existing)
            now = started_at or self._clock()
            episode = Episode(
                id=new_episode_id(),
                scope=scope,
                session_id=session_id,
                started_at=now,
                meta=dict(meta or {}),
            )
            conn.execute(
                """INSERT INTO episodes
                   (id, scope, session_id, started_at, ended_at, summary, status, content_hash, meta)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    episode.id,
                    episode.scope,
                    episode.session_id,
                    episode.started_at,
                    episode.ended_at,
                    episode.summary,
                    episode.status,
                    episode.content_hash,
                    json.dumps(episode.meta, ensure_ascii=False),
                ),
            )
        return episode

    def append_message(
        self,
        episode_id: str,
        role: str,
        content: str,
        *,
        message_id: str | None = None,
        actor_id: str | None = None,
        occurred_at: str | None = None,
        recorded_at: str | None = None,
        tool_name: str | None = None,
        sensitivity: str = "normal",
        meta: dict[str, Any] | None = None,
    ) -> EpisodeMessage:
        if role not in VALID_ROLES:
            raise ValueError(f"不支持的 message role：{role}；不会保存 system/隐藏推理")
        if not isinstance(content, str):
            raise ValueError("message content 必须是字符串")
        if sensitivity not in {"normal", "private", "local_only"}:
            raise ValueError(f"不支持的 sensitivity：{sensitivity}")
        if role == "user" and not content.strip():
            raise ValueError("user message 不能为空")
        recorded = recorded_at or self._clock()
        message_id = message_id or new_message_id()
        if actor_id is None:
            actor_id = (
                "user"
                if role == "user"
                else "assistant"
                if role == "assistant"
                else (tool_name or "tool")
            )
        meta_dict = dict(meta or {})
        with self.store.transaction() as conn:
            episode = conn.execute(
                "SELECT * FROM episodes WHERE id = ? AND scope = ?", (episode_id, self.scope)
            ).fetchone()
            if episode is None:
                raise KeyError(f"Episode 不存在：{episode_id}")
            if episode["status"] != "open":
                raise ValueError(f"Episode 已封存，不能追加消息：{episode_id}")
            existing = conn.execute(
                "SELECT * FROM episode_messages WHERE message_id = ?", (message_id,)
            ).fetchone()
            if existing is not None:
                row_msg = _message_from_row(existing)
                if (
                    row_msg.episode_id != episode_id
                    or row_msg.role != role
                    or row_msg.content != content
                ):
                    raise ValueError("message_id 已被不同的消息占用")
                return row_msg
            row_seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM episode_messages WHERE episode_id = ?",
                (episode_id,),
            ).fetchone()
            seq = int(row_seq["next_seq"])
            conn.execute(
                """INSERT INTO episode_messages
                   (message_id, episode_id, seq, role, actor_id, content,
                    occurred_at, recorded_at, tool_name, sensitivity, meta)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    message_id,
                    episode_id,
                    seq,
                    role,
                    actor_id,
                    content,
                    occurred_at,
                    recorded,
                    tool_name,
                    sensitivity,
                    json.dumps(meta_dict, ensure_ascii=False),
                ),
            )
        return EpisodeMessage(
            message_id=message_id,
            episode_id=episode_id,
            seq=seq,
            role=role,
            actor_id=actor_id,
            content=content,
            occurred_at=occurred_at,
            recorded_at=recorded,
            tool_name=tool_name,
            sensitivity=sensitivity,
            meta=meta_dict,
        )

    def messages(self, episode_id: str) -> list[EpisodeMessage]:
        with self.store.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM episode_messages WHERE episode_id = ? ORDER BY seq ASC",
                (episode_id,),
            ).fetchall()
        return [_message_from_row(row) for row in rows]

    def list_episodes(
        self, *, scope: str | None = None, status: str | None = None, limit: int = 50
    ) -> list[Episode]:
        scope = scope or self.scope
        sql = "SELECT * FROM episodes WHERE scope = ?"
        params: list[Any] = [scope]
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY started_at DESC, rowid DESC LIMIT ?"
        params.append(limit)
        with self.store.transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_episode_from_row(row) for row in rows]

    def seal_episode(
        self,
        episode_id: str | None = None,
        *,
        session_id: str | None = None,
        summary: str | None = None,
    ) -> Episode | None:
        """Seal an episode, freeze its digest, and enqueue extraction idempotently."""
        with self.store.transaction() as conn:
            if episode_id is None:
                if not session_id:
                    raise ValueError("封存 Episode 需要 episode_id 或 session_id")
                row = conn.execute(
                    """SELECT * FROM episodes WHERE scope = ? AND session_id = ? AND status = 'open'
                       ORDER BY started_at DESC, rowid DESC LIMIT 1""",
                    (self.scope, session_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM episodes WHERE id = ? AND scope = ?",
                    (episode_id, self.scope),
                ).fetchone()
            if row is None:
                return None
            episode = _episode_from_row(row)
            if episode.status != "open":
                return episode
            msg_rows = conn.execute(
                "SELECT * FROM episode_messages WHERE episode_id = ? ORDER BY seq ASC",
                (episode.id,),
            ).fetchall()
            messages = [_message_from_row(m) for m in msg_rows]
            now = self._clock()
            digest = episode_content_hash(messages)
            final_summary = episode.summary if summary is None else summary
            conn.execute(
                """UPDATE episodes
                   SET ended_at = ?, summary = ?, status = 'sealed', content_hash = ?
                   WHERE id = ? AND scope = ?""",
                (now, final_summary, digest, episode.id, self.scope),
            )
            from muse.memory.jobs import enqueue_job

            enqueue_job(
                self.store,
                "extract_episode",
                self.scope,
                target_id=episode.id,
                dedupe_key=f"extract_episode:{episode.id}",
                meta={"content_hash": digest},
                now=now,
            )
            episode.ended_at = now
            episode.summary = final_summary
            episode.status = "sealed"
            episode.content_hash = digest
        return episode

    def record_messages(
        self,
        episode_id: str,
        messages: Iterable[dict[str, Any]],
        *,
        sensitivity: str = "normal",
    ) -> list[EpisodeMessage]:
        """Append a batch while skipping system/private-reasoning fields."""
        batch = list(messages)
        tool_names: dict[str, str] = {}
        for raw in batch:
            for call in raw.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                call_id = call.get("id")
                fn = call.get("function") or {}
                name = fn.get("name") if isinstance(fn, dict) else None
                if call_id and name:
                    tool_names[str(call_id)] = str(name)
        out: list[EpisodeMessage] = []
        for raw in batch:
            role = raw.get("role")
            if role not in VALID_ROLES:
                continue
            content = raw.get("content") or ""
            meta = dict(raw.get("meta") or {})
            if raw.get("name"):
                meta.setdefault("name", raw["name"])
            if raw.get("tool_calls"):
                meta["tool_calls"] = raw["tool_calls"]
            if raw.get("tool_call_id"):
                meta["tool_call_id"] = raw["tool_call_id"]
            tool_name = raw.get("tool_name") or raw.get("name")
            if role == "tool" and not tool_name and raw.get("tool_call_id"):
                tool_name = tool_names.get(str(raw["tool_call_id"]))
            out.append(
                self.append_message(
                    episode_id,
                    role,
                    content,
                    message_id=raw.get("message_id"),
                    occurred_at=raw.get("occurred_at"),
                    tool_name=tool_name,
                    sensitivity=raw.get("sensitivity", sensitivity),
                    meta=meta,
                )
            )
        return out


def _row_to_evidence(row: Any) -> MemoryEvidence:
    return MemoryEvidence(
        id=row["id"],
        target_kind=row["target_kind"],
        target_id=row["target_id"],
        episode_id=row["episode_id"],
        message_id=row["message_id"],
        quote=row["quote"],
        source_kind=row["source_kind"],
        relation=row["relation"],
        observed_at=row["observed_at"],
        created_at=row["created_at"],
        meta=_decode_meta(row["meta"]),
    )


def list_evidence(store: Any, target_id: str, *, target_kind: str = "memory") -> list[MemoryEvidence]:
    with store.transaction() as conn:
        rows = conn.execute(
            """SELECT * FROM memory_evidence
               WHERE target_kind = ? AND target_id = ? ORDER BY created_at ASC, rowid ASC""",
            (target_kind, target_id),
        ).fetchall()
    return [_row_to_evidence(row) for row in rows]


def _row_to_link(row: Any) -> MemoryLink:
    return MemoryLink(
        id=row["id"],
        scope=row["scope"],
        from_kind=row["from_kind"],
        from_id=row["from_id"],
        to_kind=row["to_kind"],
        to_id=row["to_id"],
        relation=row["relation"],
        relation_confidence=float(row["relation_confidence"]),
        activation_weight=float(row["activation_weight"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        meta=_decode_meta(row["meta"]),
    )


def list_links(store: Any, memory_id: str, *, scope: str) -> list[MemoryLink]:
    with store.transaction() as conn:
        rows = conn.execute(
            """SELECT * FROM memory_links
               WHERE scope = ? AND
                     ((from_kind = 'memory' AND from_id = ?) OR (to_kind = 'memory' AND to_id = ?))
               ORDER BY created_at ASC, rowid ASC""",
            (scope, memory_id, memory_id),
        ).fetchall()
    return [_row_to_link(row) for row in rows]
