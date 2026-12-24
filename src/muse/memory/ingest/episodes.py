"""只追加的情节记忆：Episode、原始消息、证据与链接。"""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass, field
from typing import Any, Iterable

from muse.memory.contracts.models import STATUS_EXPIRED, STATUS_INVALIDATED, MemoryItem, now_iso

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
        """按事件实际发生的时间排序和作答，而不是按入库时间。"""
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


@dataclass(frozen=True)
class EpisodeSearchHit:
    """原始 Episode 的一条检索命中；返回的是待核对的原文，不是事实结论。"""

    episode: Episode
    message: EpisodeMessage
    score: float = 0.0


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
    """情节不可变载荷的稳定摘要，用于离线复用和完整性校验。"""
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
    """追加原始经历的唯一入口。

    关键不变量：
    - Episode 打开期间原始消息只追加；封存后冻结；
    - 对时间敏感的处理使用 occurred_at（缺失时回退到 recorded_at）；
    - 封存是幂等的，只持久化入队一个 ``extract_episode`` 任务；
    - message_id 是调用方提供或这里生成的幂等键。
    """

    def __init__(self, store: Any | None = None, *, scope: str = "default", now=now_iso) -> None:
        if store is None:
            from muse.memory.storage.store import get_store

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
        """封存情节、冻结内容摘要，并幂等入队抽取任务。"""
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
            from muse.memory.storage.jobs import enqueue_job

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
        """批量追加消息，跳过 system 和私有推理字段。"""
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


def list_links(
    store: Any,
    memory_id: str,
    *,
    scope: str,
    target_kind: str = "memory",
) -> list[MemoryLink]:
    """列出以 target 为任一端点的链接；默认 memory，procedure 用 target_kind。"""
    with store.transaction() as conn:
        rows = conn.execute(
            """SELECT * FROM memory_links
               WHERE scope = ? AND
                     ((from_kind = ? AND from_id = ?) OR (to_kind = ? AND to_id = ?))
               ORDER BY created_at ASC, rowid ASC""",
            (scope, target_kind, memory_id, target_kind, memory_id),
        ).fetchall()
    return [_row_to_link(row) for row in rows]


def _epoch(value: str | None) -> float | None:
    """把 ISO 时间转成可排序的 epoch；坏时间只影响排序，不让检索崩掉。"""
    if not value:
        return None
    from muse.memory.ingest.pipeline import _parse_iso

    try:
        return _parse_iso(value, field="time").timestamp()
    except (TypeError, ValueError):
        return None


def search_episodes(
    store: Any,
    query: str = "",
    *,
    scope: str = "default",
    start: str | None = None,
    end: str | None = None,
    limit: int = 8,
    allowed_sensitivities: Iterable[str] = ("normal",),
) -> list[EpisodeSearchHit]:
    """按原文检索 Episode，返回每个 Episode 最匹配的一条消息。

    这是原文找回通道，不依赖抽取器、语义事实或向量索引。因此即使
    ``extract_episode`` 尚未运行，也能找到「上次说过什么」。
    默认只看 normal 敏感级；不返回 system/推理文本（它们从未入 Episode）。
    """
    from muse.memory.ingest.pipeline import _parse_iso
    from muse.memory.storage.tokenize import query_tokens

    start_ts = _parse_iso(start, field="start").timestamp() if start else None
    end_ts = _parse_iso(end, field="end").timestamp() if end else None
    if start_ts is not None and end_ts is not None and start_ts > end_ts:
        raise ValueError("检索时间范围起点晚于终点")
    allowed = frozenset(allowed_sensitivities)
    q = (query or "").strip()
    q_norm = " ".join(q.lower().split())
    # 单字（如“的”）会把几乎所有句子都变成命中，优先只比较有判别力的词。
    q_tokens = query_tokens(q) if q else []
    terms = {t for t in q_tokens if len(t) > 1} or set(q_tokens)

    recorder = EpisodeRecorder(store, scope=scope)
    hits: list[EpisodeSearchHit] = []
    for episode in recorder.list_episodes(scope=scope, limit=100_000):
        best: tuple[float, float, EpisodeMessage] | None = None
        for message in recorder.messages(episode.id):
            if message.sensitivity not in allowed:
                continue
            ts = _epoch(message.effective_time)
            if start_ts is not None and (ts is None or ts < start_ts):
                continue
            if end_ts is not None and (ts is None or ts > end_ts):
                continue
            score = 0.0
            if q:
                content_norm = " ".join((message.content or "").lower().split())
                exact = bool(q_norm and q_norm in content_norm)
                matched = terms & set(query_tokens(message.content))
                if not exact and not matched:
                    continue
                score = (2.0 if exact else 0.0) + sum(
                    1.0 if len(token) > 1 else 0.25 for token in matched
                )
            key = (score, ts if ts is not None else float("-inf"))
            if best is None or key > best[:2]:
                best = (key[0], key[1], message)
        if best is not None:
            hits.append(EpisodeSearchHit(episode, best[2], best[0]))

    hits.sort(
        key=lambda hit: (
            hit.score,
            _epoch(hit.message.effective_time) or float("-inf"),
        ),
        reverse=True,
    )
    return hits[: max(0, int(limit))]


__all__ = [
    "Episode",
    "EpisodeMessage",
    "EpisodeSearchHit",
    "EpisodeRecorder",
    "MemoryEvidence",
    "MemoryLink",
    "episode_content_hash",
    "list_evidence",
    "list_links",
    "search_episodes",
]
