"""关系与自我模型的按需投影。

投影不是新的事实源，也不建第二套记忆表：它从当前 scope 的
``memory_items + memory_links(about) + memory_evidence + episodes`` 重建。
事实保留引文与来源；Agent 自己的评价始终单列，标作者与时间。
"""

from __future__ import annotations

from typing import Any

from muse.memory.contracts.entities import SELF_ENTITY_KEY, normalize_entity_key
from muse.memory.ingest.episodes import EpisodeRecorder, MemoryEvidence, list_evidence
from muse.memory.contracts.kinds import kind_of
from muse.memory.contracts.models import (
    STATUS_ACTIVE,
    STATUS_DISPUTED,
    MemoryItem,
)
from muse.memory.ingest.service import MemoryService
from muse.memory.storage import repository


_VISIBLE = {STATUS_ACTIVE, STATUS_DISPUTED}
_LIVE_FOR_PROJECTION = ("normal",)
_LIVE_WITH_PRIVATE = ("normal", "private")


def _normalize_query(query: str) -> str:
    return " ".join(str(query or "").split()).casefold()


def _evidence_dict(evidence: MemoryEvidence) -> dict[str, Any]:
    return {
        "episode_id": evidence.episode_id,
        "message_id": evidence.message_id,
        "quote": evidence.quote,
        "source_kind": evidence.source_kind,
        "relation": evidence.relation,
        "observed_at": evidence.observed_at,
    }


def _item_dict(item: MemoryItem, evidence: list[MemoryEvidence]) -> dict[str, Any]:
    kind = kind_of(item)
    payload: dict[str, Any] = {
        "id": item.id,
        "kind": kind,
        "content": item.content,
        "status": item.status,
        "importance": item.importance,
        "confidence": item.confidence,
        "valid_from": item.valid_from,
        "valid_to": item.valid_to,
        "updated_at": item.updated_at,
        "source": item.source,
        "evidence": [_evidence_dict(ev) for ev in evidence],
    }
    if kind == "insight":
        payload["derived_from"] = list(item.meta.get("derived_from") or [])
    if kind == "appraisal":
        # 与事实分开：主观解释可以自主形成，可修订，不能当作客观测量。
        payload["author"] = str(item.meta.get("author") or "agent")
        payload["authored_at"] = str(item.meta.get("authored_at") or item.created_at)
        payload["revised_at"] = item.updated_at
        payload["revisable"] = True
    return payload


class MemoryProjectionService:
    """读取时重建 relationship / self_model；不写事实源。"""

    def __init__(self, store: Any | None = None, *, scope: str = "default") -> None:
        if store is None:
            from muse.memory.storage.store import get_store

            store = get_store()
        self.store = store
        self.scope = scope

    def _project(
        self,
        entity_key: str,
        *,
        view: str,
        query: str = "",
        limit: int = 8,
        include_private: bool = False,
    ) -> dict[str, Any]:
        normalized = normalize_entity_key(entity_key)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
            raise ValueError("limit 必须是 1~20 的整数")
        if not isinstance(query, str):
            raise ValueError("query 必须是字符串")

        MemoryService(self.store, scope=self.scope).expire_due()
        with self.store.transaction() as conn:
            linked_ids = repository.memory_ids_for_entity(
                conn, self.scope, normalized
            )

        allowed = set(_LIVE_WITH_PRIVATE if include_private else _LIVE_FOR_PROJECTION)
        linked: list[MemoryItem] = []
        for memory_id in dict.fromkeys(linked_ids):
            item = self.store.get_scoped(memory_id, self.scope)
            if item is not None:
                linked.append(item)

        visible = [item for item in linked if item.sensitivity in allowed]
        hidden_count = len(linked) - len(visible)
        live = [item for item in visible if item.status in _VISIBLE]

        evidence_by_id: dict[str, list[MemoryEvidence]] = {
            item.id: list_evidence(self.store, item.id) for item in live
        }
        q = _normalize_query(query)
        if q:
            eligible = []
            for item in live:
                haystack = " ".join(
                    [
                        item.content,
                        *(ev.quote for ev in evidence_by_id[item.id]),
                    ]
                ).casefold()
                if q in haystack:
                    eligible.append(item)
        else:
            eligible = list(live)
        eligible.sort(
            key=lambda item: (item.importance, item.updated_at, item.created_at),
            reverse=True,
        )
        truncated = len(eligible) > limit
        selected = eligible[:limit]
        selected_ids = {item.id for item in selected}
        facts = [
            _item_dict(item, evidence_by_id[item.id])
            for item in selected
            if kind_of(item) != "appraisal"
        ]
        appraisals = [
            _item_dict(item, evidence_by_id[item.id])
            for item in selected
            if kind_of(item) == "appraisal"
        ]

        # 共享经历只取实际支持某条选中事实/评价的 Episode，不凭相似度臆测。
        episode_recorder = EpisodeRecorder(self.store, scope=self.scope)
        episode_ids = {
            ev.episode_id
            for item in selected
            for ev in evidence_by_id[item.id]
            if ev.relation == "supports"
        }
        episodes_by_id = {
            episode_id: episode
            for episode_id in episode_ids
            if (episode := episode_recorder.get_episode(episode_id)) is not None
        }
        shared_episodes: list[dict[str, Any]] = []
        for episode in sorted(
            episodes_by_id.values(),
            key=lambda item: item.started_at,
            reverse=True,
        )[:limit]:
            shared_episodes.append(
                {
                    "id": episode.id,
                    "started_at": episode.started_at,
                    "ended_at": episode.ended_at,
                    "summary": episode.summary,
                    "status": episode.status,
                }
            )

        history: list[dict[str, Any]] = []
        for item in visible:
            if item.status in _VISIBLE:
                continue
            history.append(
                {
                    "id": item.id,
                    "kind": kind_of(item),
                    "content": item.content,
                    "status": item.status,
                    "valid_to": item.valid_to,
                    "updated_at": item.updated_at,
                    "superseded_by": item.superseded_by,
                }
            )
            if len(history) >= limit:
                break

        return {
            "view": view,
            "entity_key": normalized,
            "scope": self.scope,
            "query": query,
            "limit": limit,
            "facts": facts,
            "appraisals": appraisals,
            "shared_episodes": shared_episodes,
            "history": history,
            "hidden_count": hidden_count,
            "truncated": truncated,
            "disclosure": (
                "facts/insight 均可回查 evidence；appraisals 是 Agent 自己的"
                "可修订解释，不是用户事实或客观测量。"
            ),
        }

    def relationship(
        self,
        entity_key: str,
        *,
        query: str = "",
        limit: int = 8,
        include_private: bool = False,
    ) -> dict[str, Any]:
        return self._project(
            entity_key,
            view="relationship",
            query=query,
            limit=limit,
            include_private=include_private,
        )

    def self_model(
        self,
        *,
        query: str = "",
        limit: int = 8,
        include_private: bool = False,
    ) -> dict[str, Any]:
        return self._project(
            SELF_ENTITY_KEY,
            view="self_model",
            query=query,
            limit=limit,
            include_private=include_private,
        )
