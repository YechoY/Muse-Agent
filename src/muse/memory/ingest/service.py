"""MemoryService：所有语义记忆写入共用的一个事务边界。

它刻意不依赖当前 CLI 或 LLM 实现：抽取器、工具和导入器都能调用同一契约。
当前支持带证据的事实/偏好、用户权威纠正、争议并存、幂等证据、显式遗忘
与只追加的历史记录。
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from muse import config as muse_config
from muse.memory.ingest.episodes import (
    MemoryEvidence,
    list_evidence,
    list_links,
)
from muse.memory.contracts.entities import normalize_entity_key
from muse.memory.contracts.kinds import (
    AUTHORITATIVE_SOURCE_KINDS,
    CONFLICTABLE_KINDS,
    EVIDENCE_RELATIONS,
    LINK_RELATIONS,
    MEMORY_KINDS,
    SOURCE_KINDS,
    SENSITIVITIES,
    default_source_for_role,
    kind_of,
    validate_kind,
    validate_sensitivity,
    validate_source_kind,
)
from muse.memory.contracts.models import (
    STATUS_ACTIVE,
    STATUS_DISPUTED,
    STATUS_EXPIRED,
    STATUS_INVALIDATED,
    STATUS_SUPERSEDED,
    MemoryItem,
    new_id,
    now_iso,
)
from muse.memory.ingest.pipeline import (
    _compute_expiry,
    _parse_iso,
    build_keywords,
    expire_due,
    forget_memory,
    normalize_evidence,
    normalize_subject,
    normalize_text,
)
from muse.memory.storage import repository
from muse.memory.storage.tokenize import build_match_query


def _ws(text: Any) -> str:
    return " ".join(str(text or "").split())


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


@dataclass(frozen=True)
class EvidenceRef:
    """调用方提供的原始情节消息引用，指向可核对的一段原文。"""

    message_id: str
    quote: str
    relation: str = "supports"
    source_kind: str | None = None
    observed_at: str | None = None
    episode_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryWriteResult:
    action: str
    item: MemoryItem
    message: str
    evidence: list[MemoryEvidence] = field(default_factory=list)
    old_item: MemoryItem | None = None


@dataclass
class _ResolvedEvidence:
    episode_id: str
    message_id: str
    quote: str
    source_kind: str
    relation: str
    observed_at: str | None
    meta: dict[str, Any]


class MemoryService:
    def __init__(self, store: Any | None = None, *, scope: str = "default", now=now_iso) -> None:
        if store is None:
            from muse.memory.storage.store import get_store

            store = get_store()
        self.store = store
        self.scope = scope
        self._now = now

    def _clock(self) -> str:
        return self._now()

    # ------------------------------------------------------------------ helpers

    def _scope(self, scope: str | None) -> str:
        return scope or self.scope

    def _schedule_semantic_review(
        self,
        item: MemoryItem,
        *,
        scope: str,
        now: str,
        trigger: str,
    ) -> None:
        """给可冲突的事实/偏好排一次后台语义复查；模型不阻塞当前写入。"""
        cfg = muse_config.CONFIG.memory.conflict
        if not cfg.enabled:
            return
        if kind_of(item) not in CONFLICTABLE_KINDS:
            return
        if (item.sensitivity or "normal") not in set(cfg.allowed_sensitivities):
            return
        if item.status != STATUS_ACTIVE:
            return
        from muse.memory.storage.jobs import enqueue_job

        enqueue_job(
            self.store,
            "resolve_scope",
            scope,
            target_id=item.id,
            dedupe_key=f"resolve_scope:{item.id}",
            meta={"memory_id": item.id, "trigger": trigger},
            now=now,
        )

    def _build_keywords(self, item: MemoryItem) -> str:
        return build_keywords(item)

    def _legacy_evidence_text(self, conn: Any, memory_id: str) -> str:
        quotes = repository.supporting_quotes(conn, memory_id)
        if not quotes:
            return ""
        return normalize_evidence("；".join(quotes))

    def _cascade_links(
        self, conn: Any, scope: str, source_ids: Iterable[str], *, reason: str, now: str
    ) -> list[MemoryItem]:
        """沿 derived_from 边递归失效所有可达的派生记忆。"""
        frontier = set(source_ids)
        seen = set(frontier)
        invalidated: list[MemoryItem] = []
        while frontier:
            next_frontier: set[str] = set()
            for item_id in repository.direct_derived_children(conn, scope, frontier):
                if item_id in seen:
                    continue
                seen.add(item_id)
                next_frontier.add(item_id)
                item = self.store.get_scoped(item_id, scope)
                if item is None or item.status != STATUS_ACTIVE:
                    continue
                item.status = STATUS_INVALIDATED
                item.updated_at = now
                item.meta = dict(item.meta or {})
                item.meta["invalidated_reason"] = f"{reason} (linked derived_from)"
                self.store.replace(item)
                self.store.add_history(
                    item_id,
                    "invalidated",
                    field="status",
                    before=STATUS_ACTIVE,
                    after=STATUS_INVALIDATED,
                    reason=f"{reason}; dependency link",
                )
                if hasattr(self.store, "delete_embeddings"):
                    self.store.delete_embeddings(item_id)
                invalidated.append(item)
            frontier = next_frontier
        return invalidated

    def expire_due(self, *, scope: str | None = None, now: str | None = None) -> list[MemoryItem]:
        scope = self._scope(scope)
        now = now or self._clock()
        expired = expire_due(scope=scope, store=self.store, now=now)
        if not expired:
            return []
        with self.store.transaction() as conn:
            invalidated = self._cascade_links(
                conn, scope, [m.id for m in expired], reason="ttl_expired", now=now
            )
        return [*expired, *invalidated]

    # ------------------------------------------------------------------ evidence

    @staticmethod
    def _coerce_evidence(
        evidence: EvidenceRef | Mapping[str, Any] | Iterable[Any] | str | None,
        evidence_message_id: str | None,
        evidence_quote: str | None,
    ) -> list[EvidenceRef]:
        refs: list[EvidenceRef] = []
        if evidence is not None:
            if isinstance(evidence, EvidenceRef):
                refs.append(evidence)
            elif isinstance(evidence, Mapping):
                known = set(EvidenceRef.__dataclass_fields__)
                refs.append(EvidenceRef(**{k: v for k, v in evidence.items() if k in known}))
            elif isinstance(evidence, str):
                if not evidence_message_id:
                    raise ValueError("字符串 evidence 必须配合 evidence_message_id 使用")
            elif isinstance(evidence, Iterable):
                for raw in evidence:
                    if isinstance(raw, EvidenceRef):
                        refs.append(raw)
                    elif isinstance(raw, Mapping):
                        known = set(EvidenceRef.__dataclass_fields__)
                        refs.append(
                            EvidenceRef(**{k: v for k, v in raw.items() if k in known})
                        )
                    else:
                        raise ValueError("evidence 必须是 EvidenceRef / dict / 它们的列表")
            else:
                raise ValueError("evidence 必须是 EvidenceRef / dict / 它们的列表")
        if evidence_message_id is not None:
            if evidence_quote is None:
                evidence_quote = evidence if isinstance(evidence, str) else ""
            refs.append(EvidenceRef(evidence_message_id, str(evidence_quote)))
        return refs

    def _resolve_evidence(
        self,
        conn: Any,
        scope: str,
        refs: Iterable[EvidenceRef],
        *,
        default_source_kind: str | None = None,
    ) -> list[_ResolvedEvidence]:
        resolved: list[_ResolvedEvidence] = []
        for ref in refs:
            if not ref.message_id:
                raise ValueError("证据缺少 message_id")
            row = repository.find_episode_message(conn, ref.message_id, scope)
            if row is None:
                raise ValueError(f"证据消息不存在或不属于当前 scope：{ref.message_id}")
            if ref.episode_id is not None and ref.episode_id != row["episode_id"]:
                raise ValueError(
                    f"message_id {ref.message_id} 不属于 episode {ref.episode_id}"
                )
            quote = _ws(ref.quote)
            original = _ws(row["content"])
            if not quote:
                raise ValueError("证据 quote 不能为空")
            if quote not in original:
                raise ValueError(
                    f"证据 quote 不是原消息中的可核对原文片段（message_id={ref.message_id}）"
                )
            source_kind = (
                ref.source_kind
                or default_source_kind
                or default_source_for_role(row["role"])
            )
            validate_source_kind(source_kind)
            # 权威性跟原文角色绑定，不信任调用方贴的标签。抽取器或被注入的
            # 工具文本，都不能把 assistant/tool 消息冒充成用户权威来源。
            if source_kind in AUTHORITATIVE_SOURCE_KINDS and row["role"] != "user":
                raise ValueError(
                    "只有 user 消息才能作为权威来源"
                    f"（source_kind={source_kind}, role={row['role']}）"
                )
            relation = ref.relation or "supports"
            if relation not in EVIDENCE_RELATIONS:
                raise ValueError(f"不支持的 evidence relation：{relation}")
            resolved.append(
                _ResolvedEvidence(
                    episode_id=row["episode_id"],
                    message_id=ref.message_id,
                    quote=quote,
                    source_kind=source_kind,
                    relation=relation,
                    observed_at=ref.observed_at or row["occurred_at"] or row["recorded_at"],
                    meta=dict(ref.meta or {}),
                )
            )
        return resolved

    def _insert_evidence(
        self,
        conn: Any,
        target_kind: str,
        target_id: str,
        ref: _ResolvedEvidence,
        *,
        now: str,
    ) -> MemoryEvidence:
        eid = _stable_id(
            "ev", target_kind, target_id, ref.message_id, ref.quote, ref.relation
        )
        return repository.insert_evidence(
            conn,
            evidence_id=eid,
            target_kind=target_kind,
            target_id=target_id,
            episode_id=ref.episode_id,
            message_id=ref.message_id,
            quote=ref.quote,
            source_kind=ref.source_kind,
            relation=ref.relation,
            observed_at=ref.observed_at,
            created_at=now,
            meta=ref.meta,
        )

    def _add_link(
        self,
        conn: Any,
        scope: str,
        *,
        from_kind: str,
        from_id: str,
        to_kind: str,
        to_id: str,
        relation: str,
        now: str,
        relation_confidence: float = 1.0,
        activation_weight: float = 1.0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if relation not in LINK_RELATIONS:
            raise ValueError(f"不支持的 memory link relation：{relation}")
        lid = _stable_id(
            "lnk", scope, from_kind, from_id, to_kind, to_id, relation
        )
        repository.insert_link(
            conn,
            link_id=lid,
            scope=scope,
            from_kind=from_kind,
            from_id=from_id,
            to_kind=to_kind,
            to_id=to_id,
            relation=relation,
            now=now,
            relation_confidence=relation_confidence,
            activation_weight=activation_weight,
            meta=meta,
        )

    def _link_entities(
        self,
        conn: Any,
        scope: str,
        memory_id: str,
        entity_keys: Iterable[str],
        *,
        now: str,
        confidence: float = 1.0,
    ) -> None:
        """把记忆接到实体键；重述同一事实时天然幂等，不生成新的记忆。"""
        for entity_key in sorted(set(entity_keys)):
            self._add_link(
                conn,
                scope,
                from_kind="memory",
                from_id=memory_id,
                to_kind="entity",
                to_id=entity_key,
                relation="about",
                now=now,
                relation_confidence=max(0.0, min(1.0, float(confidence))),
            )

    # ------------------------------------------------------------------ public writes

    def _reject_stale_candidate(
        self,
        conn: Any,
        current: list[MemoryItem],
        *,
        kind: str,
        subject_key: str | None,
        supports: list[_ResolvedEvidence],
    ) -> None:
        """别让晚到的抽取器把某个主题回退成旧值。

        ``created_at``/``updated_at`` 只表示 Muse 何时写入该行，不代表用户
        何时说过。抽取任务可能乱序完成，所以新旧判定必须看原始证据的
        ``observed_at``。当候选比同一版本槽位中已有权威支持还旧时，整条
        拒绝：既不能取代新值，也不能反过来把两边都变成争议。
        """
        if not subject_key or kind == "appraisal":
            return
        observed = [
            _parse_iso(ref.observed_at, field="observed_at")
            for ref in supports
            if ref.observed_at
        ]
        if not observed:
            return
        candidate_observed = max(observed)
        slot_ids = [
            item.id
            for item in current
            if kind_of(item) == kind and item.subject_key == subject_key
        ]
        if not slot_ids:
            return
        latest_existing: tuple[str, Any] | None = None
        for observed_at in repository.authoritative_observations(
            conn, slot_ids, AUTHORITATIVE_SOURCE_KINDS
        ):
            try:
                when = _parse_iso(observed_at, field="observed_at")
            except ValueError:
                continue
            if latest_existing is None or when > latest_existing[1]:
                latest_existing = (observed_at, when)
        if latest_existing is not None and candidate_observed < latest_existing[1]:
            raise ValueError(
                "迟到的旧记忆候选：observed_at="
                f"{candidate_observed.isoformat()} 早于同槽位最新权威证据 "
                f"{latest_existing[0]}，不能覆盖或争议化现有值"
            )

    def remember(
        self,
        content: str,
        *,
        kind: str = "fact",
        scope: str | None = None,
        subject_key: str | None = None,
        subject: str | None = None,
        entity_key: str | None = None,
        importance: int = 3,
        confidence: float = 0.8,
        evidence: EvidenceRef | Mapping[str, Any] | Iterable[Any] | str | None = None,
        evidence_message_id: str | None = None,
        evidence_quote: str | None = None,
        source_kind: str | None = None,
        sensitivity: str = "normal",
        ttl_days: int | None = None,
        expires_at: str | None = None,
        source: str = "memory_service",
        meta: dict[str, Any] | None = None,
    ) -> MemoryWriteResult:
        scope = self._scope(scope)
        now = self._clock()
        kind = validate_kind(kind)
        content = normalize_text(content, limit=1000)
        if not content:
            raise ValueError("记忆内容不能为空")
        if not isinstance(importance, int) or isinstance(importance, bool) or not 1 <= importance <= 5:
            raise ValueError("importance 必须是 1~5 的整数")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
            raise ValueError("confidence 必须在 0~1 之间")
        sensitivity = validate_sensitivity(sensitivity)
        subject_key = normalize_subject(subject_key)
        subject = normalize_subject(subject) or subject_key
        normalized_entity = (
            normalize_entity_key(entity_key) if entity_key is not None else None
        )
        if source_kind is not None:
            validate_source_kind(source_kind)
        if meta is not None and not isinstance(meta, dict):
            raise ValueError("meta 必须是 dict")
        expiry = _compute_expiry(ttl_days, expires_at, _parse_iso(now, field="now"))

        refs = self._coerce_evidence(evidence, evidence_message_id, evidence_quote)
        self.expire_due(scope=scope, now=now)
        with self.store.transaction() as conn:
            resolved = self._resolve_evidence(
                conn, scope, refs, default_source_kind=source_kind or None
            )
            supports = [r for r in resolved if r.relation == "supports"]
            if kind != "appraisal" and not supports:
                raise ValueError(f"{kind} 记忆需要至少一条 supports 证据（原文可核对）")
            meta_dict = dict(meta or {})
            if kind == "appraisal":
                meta_dict["author"] = "agent"
            derived_from: list[str] = []
            if kind == "insight":
                # insight 必须从至少一条原始记忆/经历派生
                refs_meta = meta_dict.get("derived_from")
                if not isinstance(refs_meta, list) or not refs_meta:
                    raise ValueError("insight 需要 meta.derived_from 指向原始证据/记忆")
                for raw_id in refs_meta:
                    source_id = str(raw_id)
                    source_item = self.store.get_scoped(source_id, scope) if source_id else None
                    if source_item is None:
                        raise ValueError(f"insight 的 derived_from 记忆不存在或不在当前 scope：{raw_id}")
                    if source_item.status != STATUS_ACTIVE:
                        raise ValueError(
                            "insight 的 derived_from 必须是当前 active 记忆："
                            f"{raw_id}（当前状态：{source_item.status}）"
                        )
                    if source_id not in derived_from:
                        derived_from.append(source_id)

            # 争议值仍是当前候选。新的权威确认应能解决它，而不是在同一
            # 主题槽位上再制造一个无关的第三值。
            current = [
                m
                for m in self.store.list(include_inactive=True, scope=scope)
                if m.status in {STATUS_ACTIVE, STATUS_DISPUTED}
            ]
            entity_keys: set[str] = set()
            if normalized_entity is not None:
                entity_keys.add(normalized_entity)
            if subject_key is not None:
                # 新值要继承旧值关于“谁/什么”的归属，避免只换了内容就丢掉关系史。
                for prior in current:
                    if kind_of(prior) == kind and prior.subject_key == subject_key:
                        entity_keys.update(
                            repository.entity_keys_for_memory(conn, scope, prior.id)
                        )
            duplicate = next(
                (
                    m
                    for m in current
                    if kind_of(m) == kind and normalize_text(m.content) == content
                    and (
                        subject_key is None
                        or m.subject_key == subject_key
                        or m.subject_key is None
                    )
                ),
                None,
            )
            self._reject_stale_candidate(
                conn,
                current,
                kind=kind,
                subject_key=subject_key or (duplicate.subject_key if duplicate else None),
                supports=supports,
            )
            if duplicate is not None:
                entity_keys.update(
                    repository.entity_keys_for_memory(conn, scope, duplicate.id)
                )
                added: list[MemoryEvidence] = []
                for ref in resolved:
                    added.append(self._insert_evidence(conn, "memory", duplicate.id, ref, now=now))
                was_disputed = duplicate.status == STATUS_DISPUTED
                authoritative = any(
                    r.source_kind in AUTHORITATIVE_SOURCE_KINDS for r in supports
                )
                bound_subject = False
                if subject_key is not None and duplicate.subject_key is None:
                    # 再次写入原来没有槽位的内容，并显式给出主题时，必须
                    # 进入该主题槽位，不能让它悄悄变成重复项而另一个值仍有效。
                    duplicate.subject_key = subject_key
                    if subject:
                        duplicate.subject = subject
                    bound_subject = True
                peers = (
                    [
                        m
                        for m in current
                        if m.id != duplicate.id
                        and kind_of(m) == kind
                        and m.subject_key == duplicate.subject_key
                        and m.status in {STATUS_ACTIVE, STATUS_DISPUTED}
                    ]
                    if duplicate.subject_key is not None
                    else []
                )
                confirmed = was_disputed and authoritative
                confirmed_slot = (
                    duplicate.status == STATUS_ACTIVE and bool(peers) and authoritative
                )
                if confirmed or confirmed_slot:
                    duplicate.status = STATUS_ACTIVE
                    duplicate.updated_at = now
                duplicate.evidence = self._legacy_evidence_text(conn, duplicate.id)
                duplicate.updated_at = now
                self.store.replace(duplicate)
                if bound_subject:
                    self.store.add_history(
                        duplicate.id,
                        "subject_bound",
                        field="subject_key",
                        before="",
                        after=subject_key or "",
                        reason="explicit subject_key attached to an existing memory",
                    )
                self.store.add_history(
                    duplicate.id,
                    "evidence_added",
                    field="evidence",
                    before="",
                    after=duplicate.evidence,
                    reason=f"deduplicated write; +{len(added)} evidence",
                )
                if confirmed or confirmed_slot:
                    if confirmed:
                        self.store.add_history(
                            duplicate.id,
                            "reinstated",
                            field="status",
                            before=STATUS_DISPUTED,
                            after=STATUS_ACTIVE,
                            reason="authoritative evidence confirmed one disputed value",
                        )
                    if confirmed_slot:
                        self.store.add_history(
                            duplicate.id,
                            "slot_confirmed",
                            field="status",
                            before=STATUS_ACTIVE,
                            after=STATUS_ACTIVE,
                            reason="authoritative evidence confirmed this subject value",
                        )
                    for other in peers:
                        previous = other.status
                        other.status = STATUS_SUPERSEDED
                        other.superseded_by = duplicate.id
                        other.updated_at = now
                        other.valid_to = now
                        self.store.replace(other)
                        self.store.add_history(
                            other.id,
                            "superseded",
                            field="content",
                            before=other.content,
                            after=duplicate.content,
                            reason=f"superseded_by:{duplicate.id}; authoritative clarification",
                        )
                        self._add_link(
                            conn,
                            scope,
                            from_kind="memory",
                            from_id=duplicate.id,
                            to_kind="memory",
                            to_id=other.id,
                            relation="supersedes",
                            now=now,
                        )
                        if hasattr(self.store, "delete_embeddings"):
                            self.store.delete_embeddings(other.id)
                elif duplicate.status == STATUS_ACTIVE and peers:
                    # 原有的无槽位重复项现在暴露出同一槽位冲突，而本次写入
                    # 不是用户权威来源。
                    duplicate.status = STATUS_DISPUTED
                    duplicate.updated_at = now
                    self.store.replace(duplicate)
                    self.store.add_history(
                        duplicate.id,
                        "disputed",
                        field="status",
                        before=STATUS_ACTIVE,
                        after=STATUS_DISPUTED,
                        reason=f"conflicting evidence for {kind} subject_key={duplicate.subject_key}",
                    )
                    for other in peers:
                        if other.status == STATUS_ACTIVE:
                            other.status = STATUS_DISPUTED
                            other.updated_at = now
                            self.store.replace(other)
                            self.store.add_history(
                                other.id,
                                "disputed",
                                field="status",
                                before=STATUS_ACTIVE,
                                after=STATUS_DISPUTED,
                                reason=f"conflicting evidence for {kind} subject_key={duplicate.subject_key}",
                            )
                        self._add_link(
                            conn,
                            scope,
                            from_kind="memory",
                            from_id=duplicate.id,
                            to_kind="memory",
                            to_id=other.id,
                            relation="contradicts",
                            now=now,
                        )
                        if hasattr(self.store, "delete_embeddings"):
                            self.store.delete_embeddings(other.id)
                if confirmed:
                    self.store.add_history(
                        duplicate.id,
                        "resolved_dispute",
                        field="status",
                        before=STATUS_DISPUTED,
                        after=STATUS_ACTIVE,
                        reason=f"authoritative clarification; {len(added)} evidence refs",
                    )
                message = (
                    "已有相同记忆；只补充证据，不新建重复条"
                    if duplicate.status != STATUS_DISPUTED
                    else "与同槽位现有记录冲突，双方标记为 disputed，等待澄清"
                )
                self._link_entities(
                    conn,
                    scope,
                    duplicate.id,
                    entity_keys,
                    now=now,
                    confidence=float(confidence),
                )
                self._schedule_semantic_review(
                    duplicate, scope=scope, now=now, trigger="remember"
                )
                return MemoryWriteResult(
                    "deduplicated", duplicate, message, added
                )

            item = MemoryItem(
                id=new_id(),
                scope=scope,
                category=MEMORY_KINDS[kind].category,
                content=content,
                subject=subject,
                importance=int(importance),
                confidence=float(confidence),
                expires_at=expiry,
                status=STATUS_ACTIVE,
                source=source,
                created_at=now,
                updated_at=now,
                meta=meta_dict,
                kind=kind,
                subject_key=subject_key,
                valid_from=now,
                sensitivity=sensitivity,
            )
            item.evidence = normalize_evidence("；".join(r.quote for r in supports if r.quote))
            item.keywords = self._build_keywords(item)
            for source_id in derived_from:
                self._add_link(
                    conn,
                    scope,
                    from_kind="memory",
                    from_id=item.id,
                    to_kind="memory",
                    to_id=source_id,
                    relation="derived_from",
                    now=now,
                )

            old_item: MemoryItem | None = None
            action = "added"
            if subject_key is not None:
                same_slot = [
                    m
                    for m in current
                    if kind_of(m) == kind and m.subject_key == subject_key
                ]
                if same_slot:
                    authoritative = any(
                        r.source_kind in AUTHORITATIVE_SOURCE_KINDS for r in supports
                    )
                    if authoritative:
                        old_item = same_slot[0]
                        self.store.add(item)
                        for old in same_slot:
                            old.status = STATUS_SUPERSEDED
                            old.superseded_by = item.id
                            old.updated_at = now
                            old.valid_to = now
                            self.store.replace(old)
                            self.store.add_history(
                                old.id,
                                "superseded",
                                field="content",
                                before=old.content,
                                after=item.content,
                                reason=f"superseded_by:{item.id}",
                            )
                            self._add_link(
                                conn,
                                scope,
                                from_kind="memory",
                                from_id=item.id,
                                to_kind="memory",
                                to_id=old.id,
                                relation="supersedes",
                                now=now,
                            )
                        action = "superseded"
                    else:
                        item.status = STATUS_DISPUTED
                        self.store.add(item)
                        old_item = same_slot[0]
                        for old in same_slot:
                            before_status = old.status
                            old.status = STATUS_DISPUTED
                            old.updated_at = now
                            self.store.replace(old)
                            self.store.add_history(
                                old.id,
                                "disputed",
                                field="status",
                                before=before_status,
                                after=STATUS_DISPUTED,
                                reason=f"conflicting evidence for {kind} subject_key={subject_key}",
                            )
                            self._add_link(
                                conn,
                                scope,
                                from_kind="memory",
                                from_id=item.id,
                                to_kind="memory",
                                to_id=old.id,
                                relation="contradicts",
                                now=now,
                            )
                        self.store.add_history(
                            item.id,
                            "disputed",
                            field="status",
                            before=STATUS_ACTIVE,
                            after=STATUS_DISPUTED,
                            reason="conflicting evidence; awaiting clarification",
                        )
                        action = "disputed"
                    for old in same_slot:
                        if hasattr(self.store, "delete_embeddings"):
                            self.store.delete_embeddings(old.id)
                else:
                    self.store.add(item)
            else:
                self.store.add(item)

            if action != "disputed":
                self.store.add_history(
                    item.id,
                    "created",
                    field="content",
                    after=item.content,
                    reason=f"{source}:{action}",
                )

            inserted_evidence: list[MemoryEvidence] = []
            for ref in resolved:
                inserted_evidence.append(
                    self._insert_evidence(conn, "memory", item.id, ref, now=now)
                )
            item.evidence = self._legacy_evidence_text(conn, item.id)
            item.keywords = self._build_keywords(item)
            self.store.replace(item)
            self._link_entities(
                conn, scope, item.id, entity_keys, now=now, confidence=float(confidence)
            )

        messages = {
            "added": "已记住（带可核对证据）",
            "deduplicated": "已有相同记忆；只补充证据，不新建重复条",
            "superseded": "已按用户新值更新；旧值保留为 superseded，可追溯",
            "disputed": "与已有记录冲突，保留双方证据并标记为 disputed，等待澄清",
        }
        self._schedule_semantic_review(item, scope=scope, now=now, trigger="remember")
        return MemoryWriteResult(
            action,
            item,
            f"{messages[action]}：{item.content}（id={item.id}）",
            inserted_evidence,
            old_item,
        )

    def correct(
        self,
        memory_id: str,
        new_content: str | None = None,
        *,
        evidence: EvidenceRef | Mapping[str, Any] | Iterable[Any] | str | None = None,
        evidence_message_id: str | None = None,
        evidence_quote: str | None = None,
        source_kind: str = "user_correction",
        reason: str = "user_corrected",
        confidence: float | None = None,
        importance: int | None = None,
        scope: str | None = None,
        entity_key: str | None = None,
    ) -> MemoryWriteResult:
        scope = self._scope(scope)
        now = self._clock()
        self.expire_due(scope=scope, now=now)
        normalized_entity = (
            normalize_entity_key(entity_key) if entity_key is not None else None
        )
        cleaned_new = normalize_text(new_content, limit=1000) if new_content is not None else None
        if new_content is not None and not cleaned_new:
            raise ValueError("纠正后的内容不能为空")
        if confidence is not None and (
            isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1
        ):
            raise ValueError("confidence 必须在 0~1 之间")
        if importance is not None and (
            isinstance(importance, bool) or not isinstance(importance, int) or not 1 <= importance <= 5
        ):
            raise ValueError("importance 必须是 1~5 的整数")
        validate_source_kind(source_kind)
        refs = self._coerce_evidence(evidence, evidence_message_id, evidence_quote)
        with self.store.transaction() as conn:
            old = self.store.get_scoped(memory_id, scope)
            if old is None:
                raise KeyError(f"记忆不存在或不在当前 scope：{memory_id}")
            if old.status not in {STATUS_ACTIVE, STATUS_DISPUTED}:
                raise ValueError(f"只能纠正 active/disputed 的记忆，当前状态：{old.status}")
            resolved = self._resolve_evidence(
                conn, scope, refs, default_source_kind=source_kind
            )
            if not any(r.relation == "supports" for r in resolved):
                raise ValueError("纠正必须提供至少一条 supports 证据")
            target_content = cleaned_new or normalize_text(old.content)
            if target_content == normalize_text(old.content):
                added = [
                    self._insert_evidence(conn, "memory", old.id, ref, now=now)
                    for ref in resolved
                ]
                old.evidence = self._legacy_evidence_text(conn, old.id)
                old.updated_at = now
                was_disputed = old.status == STATUS_DISPUTED
                authoritative = any(
                    r.source_kind in AUTHORITATIVE_SOURCE_KINDS for r in resolved
                )
                peers: list[MemoryItem] = []
                if was_disputed and authoritative and old.subject_key is not None:
                    peers = [
                        m
                        for m in self.store.list(include_inactive=True, scope=scope)
                        if m.id != old.id
                        and kind_of(m) == kind_of(old)
                        and m.subject_key == old.subject_key
                        and m.status in {STATUS_ACTIVE, STATUS_DISPUTED}
                    ]
                if was_disputed and authoritative:
                    old.status = STATUS_ACTIVE
                self.store.replace(old)
                self.store.add_history(
                    old.id,
                    "evidence_added",
                    field="evidence",
                    after=old.evidence,
                    reason=f"{reason}: same content, additional evidence",
                )
                if was_disputed and authoritative:
                    self.store.add_history(
                        old.id,
                        "reinstated",
                        field="status",
                        before=STATUS_DISPUTED,
                        after=STATUS_ACTIVE,
                        reason="authoritative correction confirmed this disputed value",
                    )
                    for other in peers:
                        other.status = STATUS_SUPERSEDED
                        other.superseded_by = old.id
                        other.updated_at = now
                        other.valid_to = now
                        self.store.replace(other)
                        self.store.add_history(
                            other.id,
                            "superseded",
                            field="content",
                            before=other.content,
                            after=old.content,
                            reason=f"superseded_by:{old.id}; authoritative correction",
                        )
                        self._add_link(
                            conn,
                            scope,
                            from_kind="memory",
                            from_id=old.id,
                            to_kind="memory",
                            to_id=other.id,
                            relation="supersedes",
                            now=now,
                        )
                        if hasattr(self.store, "delete_embeddings"):
                            self.store.delete_embeddings(other.id)
                    self.store.add_history(
                        old.id,
                        "resolved_dispute",
                        field="status",
                        before=STATUS_DISPUTED,
                        after=STATUS_ACTIVE,
                        reason=f"{reason}: same content; authoritative correction",
                    )
                entity_keys = set(
                    repository.entity_keys_for_memory(conn, scope, old.id)
                )
                if normalized_entity is not None:
                    entity_keys.add(normalized_entity)
                self._link_entities(
                    conn,
                    scope,
                    old.id,
                    entity_keys,
                    now=now,
                    confidence=float(old.confidence),
                )
                self._schedule_semantic_review(
                    old, scope=scope, now=now, trigger="correct"
                )
                return MemoryWriteResult(
                    "deduplicated",
                    old,
                    "内容与旧值相同；补充证据并解除争议"
                    if was_disputed and authoritative
                    else "内容与旧值相同；补充证据即可",
                    added,
                )

            kind = kind_of(old)
            item = MemoryItem(
                id=new_id(),
                scope=old.scope,
                category=MEMORY_KINDS.get(kind).category if kind in MEMORY_KINDS else old.category,
                content=target_content,
                subject=old.subject,
                importance=old.importance if importance is None else int(importance),
                confidence=old.confidence if confidence is None else float(confidence),
                evidence=normalize_evidence("；".join(r.quote for r in resolved if r.relation == "supports")),
                expires_at=old.expires_at,
                status=STATUS_ACTIVE,
                superseded_by=None,
                source="memory_service:correct",
                created_at=now,
                updated_at=now,
                meta=dict(old.meta or {}),
                kind=kind,
                subject_key=old.subject_key,
                valid_from=now,
                sensitivity=old.sensitivity,
            )
            item.keywords = self._build_keywords(item)
            self.store.add(item)
            old.status = STATUS_SUPERSEDED
            old.superseded_by = item.id
            old.updated_at = now
            old.valid_to = now
            self.store.replace(old)
            if hasattr(self.store, "delete_embeddings"):
                self.store.delete_embeddings(old.id)
            self.store.add_history(
                old.id,
                "superseded",
                field="content",
                before=old.content,
                after=item.content,
                reason=f"{reason}; superseded_by:{item.id}",
            )
            self.store.add_history(
                item.id,
                "created_from_correction",
                field="content",
                before=old.content,
                after=item.content,
                reason=reason,
            )
            self._add_link(
                conn,
                scope,
                from_kind="memory",
                from_id=item.id,
                to_kind="memory",
                to_id=old.id,
                relation="supersedes",
                now=now,
            )
            entity_keys = set(repository.entity_keys_for_memory(conn, scope, old.id))
            if normalized_entity is not None:
                entity_keys.add(normalized_entity)
            self._link_entities(
                conn,
                scope,
                item.id,
                entity_keys,
                now=now,
                confidence=float(item.confidence),
            )
            inserted = [
                self._insert_evidence(conn, "memory", item.id, ref, now=now)
                for ref in resolved
            ]
            item.evidence = self._legacy_evidence_text(conn, item.id)
            item.keywords = self._build_keywords(item)
            self.store.replace(item)
        self._schedule_semantic_review(item, scope=scope, now=now, trigger="correct")
        return MemoryWriteResult(
            "corrected",
            item,
            f"已纠正并保留旧值：{old.content} → {item.content}（旧 id={old.id}，新 id={item.id}）",
            inserted,
            old,
        )

    def mark_semantic_conflict(
        self,
        anchor_id: str,
        peer_id: str,
        *,
        reason: str,
        confidence: float,
        job_id: str | None = None,
        scope: str | None = None,
    ) -> bool:
        """把仍有依据的冲突双方标为 disputed；不选边、不删证据。

        返回 False 表示有一方已不再 active（或不是可冲突的事实/偏好），
        此时不改动任何记录。调用是幂等的：已 disputed 的记录不会被重复
        写 history 或 link。
        """
        if not anchor_id or not peer_id or anchor_id == peer_id:
            raise ValueError("语义冲突必须指向两条不同的记忆")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("confidence 必须是 0~1 的数字")
        if not 0 <= float(confidence) <= 1:
            raise ValueError("confidence 必须在 0~1 之间")
        cleaned_reason = _ws(reason)
        if not cleaned_reason:
            raise ValueError("语义冲突必须给简短原因")
        cleaned_reason = cleaned_reason[:500]
        scope = self._scope(scope)
        now = self._clock()
        self.expire_due(scope=scope, now=now)
        with self.store.transaction() as conn:
            anchor = self.store.get_scoped(anchor_id, scope)
            peer = self.store.get_scoped(peer_id, scope)
            if anchor is None:
                raise KeyError(f"记忆不存在或不在当前 scope：{anchor_id}")
            if peer is None:
                raise KeyError(f"记忆不存在或不在当前 scope：{peer_id}")
            for item in (anchor, peer):
                if item.status != STATUS_ACTIVE or kind_of(item) not in CONFLICTABLE_KINDS:
                    return False
            meta = {
                "reason": cleaned_reason,
                "confidence": float(confidence),
                "job_id": job_id or "",
                "detected_by": "semantic_conflict_detector",
            }
            for item in (anchor, peer):
                item.status = STATUS_DISPUTED
                item.updated_at = now
                self.store.replace(item)
                self.store.add_history(
                    item.id,
                    "semantic_conflict_disputed",
                    field="status",
                    before=STATUS_ACTIVE,
                    after=STATUS_DISPUTED,
                    reason=cleaned_reason,
                )
            for source, target in ((anchor, peer), (peer, anchor)):
                self._add_link(
                    conn,
                    scope,
                    from_kind="memory",
                    from_id=source.id,
                    to_kind="memory",
                    to_id=target.id,
                    relation="contradicts",
                    now=now,
                    relation_confidence=float(confidence),
                    meta=meta,
                )
            if hasattr(self.store, "delete_embeddings"):
                for item in (anchor, peer):
                    self.store.delete_embeddings(item.id)
        return True

    def forget(self, memory_id: str, *, reason: str = "user_requested", scope: str | None = None) -> str:
        scope = self._scope(scope)
        text = forget_memory(memory_id, reason=reason, scope=scope, store=self.store)
        target = self.store.get_scoped(memory_id, scope)
        if target is not None and target.status == STATUS_EXPIRED:
            with self.store.transaction() as conn:
                invalidated = self._cascade_links(
                    conn, scope, [target.id], reason=f"evidence_forgotten:{reason}", now=self._clock()
                )
            if invalidated:
                text += f"；沿链接连带失效 {len(invalidated)} 条派生记忆"
        return text

    # ------------------------------------------------------------------ reads

    def get(self, memory_id: str, *, scope: str | None = None) -> dict[str, Any] | None:
        scope = self._scope(scope)
        item = self.store.get_scoped(memory_id, scope)
        if item is None:
            return None
        return {
            "item": item,
            "evidence": list_evidence(self.store, item.id),
            "links": list_links(self.store, item.id, scope=scope),
            "history": self.store.history(item.id),
        }

    def search(
        self,
        query: str = "",
        *,
        kind: str | None = None,
        scope: str | None = None,
        limit: int = 8,
        include_disputed: bool = True,
    ) -> list[MemoryItem]:
        scope = self._scope(scope)
        if kind is not None:
            kind = validate_kind(kind)
        self.expire_due(scope=scope)
        q = (query or "").strip()
        if q:
            active = self.store.fts_search(
                build_match_query(q), scope=scope, limit=max(limit * 3, 20)
            )
            disputed: list[MemoryItem] = []
            if include_disputed:
                qn = _ws(q).lower()
                disputed = [
                    m
                    for m in self.store.list(include_inactive=True, scope=scope)
                    if m.status == STATUS_DISPUTED and qn in _ws(m.content).lower()
                ]
            items = [*active, *disputed]
        else:
            items = self.store.list(include_inactive=False, scope=scope)
            if include_disputed:
                items.extend(
                    m
                    for m in self.store.list(include_inactive=True, scope=scope)
                    if m.status == STATUS_DISPUTED
                )
        if kind is not None:
            items = [m for m in items if kind_of(m) == kind]
        seen: set[str] = set()
        out: list[MemoryItem] = []
        for item in items:
            if item.id in seen:
                continue
            seen.add(item.id)
            out.append(item)
            if len(out) >= limit:
                break
        return out

    def list(
        self,
        *,
        scope: str | None = None,
        kind: str | None = None,
        include_inactive: bool = False,
    ) -> list[MemoryItem]:
        scope = self._scope(scope)
        if kind is not None:
            kind = validate_kind(kind)
        self.expire_due(scope=scope)
        items = self.store.list(include_inactive=include_inactive, scope=scope)
        if kind is not None:
            items = [m for m in items if kind_of(m) == kind]
        return items
