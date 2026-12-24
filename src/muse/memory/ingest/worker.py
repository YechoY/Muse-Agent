"""事件驱动的记忆 worker。

worker 领取持久化任务，在租约保护下运行已注册的处理器，并用 claim_token
为完成/失败操作加栅栏。默认处理器把已封存的 Episode 变成候选，再逐条
送入 ``MemoryService``，让证据、校验、冲突规则都留在同一个入口。

队列不是调度器：调用方在会话封存、程序启动或手动运行
``muse-memory-worker`` 时触发 drain，不设每日定时任务。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from muse import config as muse_config
from muse.memory.ingest.episodes import EpisodeRecorder, episode_content_hash, list_evidence
from muse.memory.ingest.extractor import ExtractionBatch, MemoryExtractor
from muse.memory.storage.jobs import (
    JobLeaseLostError,
    MemoryJob,
    claim_due_job,
    enqueue_job,
    fail_job,
    finish_job,
    list_jobs,
)
from muse.memory.contracts.kinds import CONFLICTABLE_KINDS, kind_of
from muse.memory.contracts.models import STATUS_ACTIVE, MemoryItem, now_iso
from muse.memory.ingest.semantic_review import (
    ReflectionBatch,
    SemanticConflictDetector,
    SemanticReflectionProposer,
)
from muse.memory.ingest.service import EvidenceRef, MemoryService

HANDLER_VERSION = "muse.memory.worker.extract_episode.v1"
_UNSET = object()


class PermanentJobError(RuntimeError):
    """确定性输入错误：对同一份输入重试没有意义。"""


class JobHandler(Protocol):
    job_type: str

    def handle(self, store: Any, job: MemoryJob) -> dict[str, Any]:
        """处理一条已领取的任务并返回可 JSON 序列化的结果。"""


@dataclass
class WorkerOutcome:
    job_id: str
    job_type: str
    status: str  # done | retry | failed | lease_lost
    attempts: int = 0
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _candidate_id(job_id: str, index: int) -> str:
    digest = hashlib.sha256(f"{job_id}:{index}".encode("utf-8")).hexdigest()[:16]
    return f"cand_{digest}"


def _record_candidate(
    store: Any,
    *,
    job: MemoryJob,
    index: int,
    candidate: Any,
    batch: ExtractionBatch,
    status: str,
    memory_id: str | None,
    reason: str | None,
    now: str,
) -> str:
    """按（任务, 序号）写入或更新一条可审计的候选处理结果。"""
    evidence_json = json.dumps(
        [
            {"message_id": item.message_id, "quote": item.quote}
            for item in getattr(candidate, "evidence", ())
        ],
        ensure_ascii=False,
    )
    cid = _candidate_id(job.id, index)
    with store.transaction() as conn:
        conn.execute(
            """INSERT INTO memory_candidates
               (id, job_id, scope, episode_id, candidate_index, kind, content,
                subject_key, importance, confidence, evidence_json, status,
                memory_id, reason, model, prompt_version, schema_version,
                extractor_version, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(job_id, candidate_index) DO UPDATE SET
                   status = excluded.status,
                   memory_id = excluded.memory_id,
                   reason = excluded.reason,
                   updated_at = excluded.updated_at""",
            (
                cid,
                job.id,
                job.scope,
                job.target_id,
                index,
                str(getattr(candidate, "kind", "")),
                str(getattr(candidate, "content", "")),
                getattr(candidate, "subject_key", None),
                getattr(candidate, "importance", None),
                getattr(candidate, "confidence", None),
                evidence_json,
                status,
                memory_id,
                reason,
                str(batch.model or ""),
                str(batch.prompt_version or ""),
                str(batch.schema_version or ""),
                str(batch.extractor_version or ""),
                now,
                now,
            ),
        )
    return cid


def list_candidates(
    store: Any,
    *,
    job_id: str | None = None,
    scope: str | None = None,
    status: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """读取候选审计行（旧记录在前），供诊断与测试使用。"""
    sql = "SELECT * FROM memory_candidates WHERE 1=1"
    params: list[Any] = []
    if job_id is not None:
        sql += " AND job_id = ?"
        params.append(job_id)
    if scope is not None:
        sql += " AND scope = ?"
        params.append(scope)
    if status is not None:
        sql += " AND status = ?"
        params.append(status)
    sql += " ORDER BY created_at ASC, rowid ASC LIMIT ?"
    params.append(max(1, int(limit)))
    with store.transaction() as conn:
        rows = conn.execute(sql, params).fetchall()
    result: list[dict[str, Any]] = []
    for row in rows:
        record = dict(row)
        try:
            record["evidence"] = json.loads(record.pop("evidence_json") or "[]")
        except (TypeError, ValueError):
            record["evidence"] = []
        result.append(record)
    return result


class ExtractEpisodeHandler:
    """已封存 Episode → LLM 候选 → 经 MemoryService 校验后写入。"""

    job_type = "extract_episode"

    def __init__(self, extractor: Any | None = None, *, now=now_iso) -> None:
        self.extractor = MemoryExtractor() if extractor is None else extractor
        self.now = now

    def handle(self, store: Any, job: MemoryJob) -> dict[str, Any]:
        if not job.target_id:
            raise PermanentJobError("extract_episode 缺少 target_id")
        recorder = EpisodeRecorder(store, scope=job.scope, now=self.now)
        episode = recorder.get_episode(job.target_id, scope=job.scope)
        if episode is None:
            raise PermanentJobError(f"Episode 不存在或不在当前 scope：{job.target_id}")
        if episode.status != "sealed":
            raise PermanentJobError(f"Episode 尚未封存：{episode.id}（当前状态：{episode.status}）")
        messages = recorder.messages(episode.id)
        digest = episode_content_hash(messages)
        if episode.content_hash != digest:
            raise PermanentJobError("Episode 内容 hash 不匹配，拒绝抽取（原文可能被改动）")
        expected = str(job.meta.get("content_hash") or "")
        if expected and expected != digest:
            raise PermanentJobError("任务记录的 content_hash 与 Episode 不一致")

        batch = self.extractor.extract(episode, messages)
        if not isinstance(batch, ExtractionBatch):
            raise TypeError("extractor.extract() 必须返回 ExtractionBatch")

        service = MemoryService(store, scope=job.scope, now=self.now)
        outcomes: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        now = self.now()
        for index, candidate in enumerate(batch.candidates):
            refs = [
                EvidenceRef(message_id=item.message_id, quote=item.quote, relation="supports")
                for item in candidate.evidence
            ]
            meta = {
                "origin": "auto_extract",
                "job_id": job.id,
                "candidate_index": index,
                "model": batch.model,
                "prompt_version": batch.prompt_version,
                "schema_version": batch.schema_version,
                "extractor_version": batch.extractor_version,
                "handler_version": HANDLER_VERSION,
            }
            status: str
            memory_id: str | None = None
            reason: str | None = None
            try:
                written = service.remember(
                    candidate.content,
                    kind=candidate.kind,
                    scope=job.scope,
                    subject_key=candidate.subject_key,
                    importance=candidate.importance,
                    confidence=candidate.confidence,
                    evidence=refs,
                    source=f"extract_episode:{job.id}",
                    meta=meta,
                    entity_key=getattr(candidate, "entity_key", None),
                )
            except ValueError as exc:
                status = "rejected"
                reason = str(exc)
            else:
                status = written.action
                memory_id = written.item.id
            _record_candidate(
                store,
                job=job,
                index=index,
                candidate=candidate,
                batch=batch,
                status=status,
                memory_id=memory_id,
                reason=reason,
                now=now,
            )
            counts[status] = counts.get(status, 0) + 1
            outcomes.append(
                {
                    "index": index,
                    "kind": candidate.kind,
                    "entity_key": getattr(candidate, "entity_key", None),
                    "status": status,
                    "memory_id": memory_id,
                    "reason": reason,
                }
            )
        result = {
            "episode_id": episode.id,
            "content_hash": digest,
            "candidates": len(batch.candidates),
            "outcomes": outcomes,
            "rejected": list(batch.rejected),
            "counts": counts,
            "model": batch.model,
            "prompt_version": batch.prompt_version,
            "schema_version": batch.schema_version,
            "extractor_version": batch.extractor_version,
            "handler_version": HANDLER_VERSION,
        }
        reflection_job_id = _maybe_enqueue_reflection(
            store, job.scope, now=self.now()
        )
        if reflection_job_id:
            result["reflection_job_id"] = reflection_job_id
        return result


def _maybe_enqueue_reflection(
    store: Any, scope: str, *, now: str
) -> str | None:
    """每成功完成 N 个抽取任务排一次跨 Episode 反思，不覆盖未完成任务。"""
    cfg = muse_config.CONFIG.memory.reflection
    if not cfg.enabled:
        return None
    every = max(1, int(cfg.every_extractions))
    completed = len(
        list_jobs(store, scope=scope, type="extract_episode", status="done", limit=1_000_000)
    ) + 1  # 当前任务还在 running，尚未计入 done
    if completed % every != 0:
        return None
    for active_status in ("pending", "running"):
        if list_jobs(
            store, scope=scope, type="reflect_scope", status=active_status, limit=1
        ):
            return None
    generation = completed // every
    job = enqueue_job(
        store,
        "reflect_scope",
        scope,
        dedupe_key=f"reflect_scope:{generation}",
        meta={"generation": generation, "completed_extractions": completed},
        now=now,
    )
    return job.id


class ResolveScopeHandler:
    """对一条 active 事实/偏好做 LLM 语义复审，冲突只标 disputed。"""

    job_type = "resolve_scope"

    def __init__(self, detector: Any | None = None, *, now=now_iso) -> None:
        self.detector = SemanticConflictDetector() if detector is None else detector
        self.now = now

    @staticmethod
    def _eligible(
        item: MemoryItem,
        *,
        anchor_id: str,
        allowed_sensitivities: set[str],
    ) -> bool:
        return (
            item.id != anchor_id
            and item.status == STATUS_ACTIVE
            and kind_of(item) in CONFLICTABLE_KINDS
            and (item.sensitivity or "normal") in allowed_sensitivities
        )

    def _candidates(
        self, store: Any, service: MemoryService, anchor: MemoryItem, *, scope: str
    ) -> list[MemoryItem]:
        cfg = muse_config.CONFIG.memory.conflict
        allowed = set(cfg.allowed_sensitivities)
        found: dict[str, MemoryItem] = {}
        for item in service.search(
            anchor.content,
            scope=scope,
            include_disputed=False,
            limit=max(cfg.max_candidates * 2, 16),
        ):
            if self._eligible(item, anchor_id=anchor.id, allowed_sensitivities=allowed):
                found[item.id] = item
        if len(found) < cfg.max_candidates:
            rest = [
                item
                for item in store.list(include_inactive=False, scope=scope)
                if item.id not in found
                and self._eligible(
                    item, anchor_id=anchor.id, allowed_sensitivities=allowed
                )
            ]
            rest.sort(
                key=lambda item: (
                    int(item.importance or 0),
                    item.updated_at or item.created_at or "",
                ),
                reverse=True,
            )
            for item in rest:
                found[item.id] = item
                if len(found) >= cfg.max_candidates:
                    break
        return list(found.values())[: cfg.max_candidates]

    def handle(self, store: Any, job: MemoryJob) -> dict[str, Any]:
        if not job.target_id:
            raise PermanentJobError("resolve_scope 缺少 target_id")
        service = MemoryService(store, scope=job.scope, now=self.now)
        now = self.now()
        anchor = store.get_scoped(job.target_id, job.scope)
        if anchor is None:
            return {"anchor_id": job.target_id, "status": "missing", "marked": 0}
        service.expire_due(scope=job.scope, now=now)
        anchor = store.get_scoped(job.target_id, job.scope)
        cfg = muse_config.CONFIG.memory.conflict
        if (
            anchor is None
            or anchor.status != STATUS_ACTIVE
            or kind_of(anchor) not in CONFLICTABLE_KINDS
            or (anchor.sensitivity or "normal") not in set(cfg.allowed_sensitivities)
        ):
            return {"anchor_id": job.target_id, "status": "skipped", "marked": 0}
        candidates = self._candidates(store, service, anchor, scope=job.scope)
        if not candidates:
            return {
                "anchor_id": anchor.id,
                "status": "no_candidates",
                "candidates": 0,
                "detected": 0,
                "marked": 0,
                "outcomes": [],
                "rejected": [],
            }
        batch = self.detector.detect(anchor, candidates)
        allowed_ids = {item.id for item in candidates}
        outcomes: list[dict[str, Any]] = []
        marked = 0
        for finding in sorted(batch.conflicts, key=lambda item: item.confidence, reverse=True):
            if finding.confidence < cfg.min_confidence:
                outcomes.append(
                    {
                        "memory_id": finding.memory_id,
                        "status": "below_threshold",
                        "confidence": finding.confidence,
                    }
                )
                continue
            if finding.memory_id not in allowed_ids:
                outcomes.append(
                    {"memory_id": finding.memory_id, "status": "invalid_candidate"}
                )
                continue
            try:
                changed = service.mark_semantic_conflict(
                    anchor.id,
                    finding.memory_id,
                    reason=finding.reason,
                    confidence=finding.confidence,
                    job_id=job.id,
                    scope=job.scope,
                )
            except KeyError:
                changed = False
            outcomes.append(
                {
                    "memory_id": finding.memory_id,
                    "status": "marked_disputed" if changed else "not_active",
                    "confidence": finding.confidence,
                }
            )
            if changed:
                marked += 1
        return {
            "anchor_id": anchor.id,
            "status": "checked",
            "candidates": len(candidates),
            "detected": len(batch.conflicts),
            "marked": marked,
            "outcomes": outcomes,
            "rejected": list(batch.rejected),
            "model": batch.model,
            "prompt_version": batch.prompt_version,
            "schema_version": batch.schema_version,
        }


def _select_evidence(
    memories: list[MemoryItem],
    evidence_by_memory: Mapping[str, list[Any]],
    *,
    memory_ids: tuple[str, ...],
    limit: int,
) -> list[Any]:
    """每个 Episode 先取一条，再补齐；保证独立来源不会被同 Episode 挤掉。"""
    chosen: list[Any] = []
    seen_episodes: set[str] = set()
    for memory_id in memory_ids:
        for evidence in evidence_by_memory.get(memory_id, []):
            if evidence.relation != "supports" or not evidence.episode_id:
                continue
            if evidence.episode_id in seen_episodes:
                continue
            seen_episodes.add(evidence.episode_id)
            chosen.append(evidence)
            if len(chosen) >= limit:
                return chosen
    seen_ids = {(e.episode_id, e.message_id, e.quote) for e in chosen}
    for memory_id in memory_ids:
        for evidence in evidence_by_memory.get(memory_id, []):
            if evidence.relation != "supports" or not evidence.episode_id:
                continue
            key = (evidence.episode_id, evidence.message_id, evidence.quote)
            if key in seen_ids:
                continue
            seen_ids.add(key)
            chosen.append(evidence)
            if len(chosen) >= limit:
                return chosen
    return chosen


class ReflectScopeHandler:
    """在多个 Episode 上归纳 insight；不足两条独立依据就不写入。"""

    job_type = "reflect_scope"

    def __init__(self, proposer: Any | None = None, *, now=now_iso) -> None:
        self.proposer = SemanticReflectionProposer() if proposer is None else proposer
        self.now = now

    def handle(self, store: Any, job: MemoryJob) -> dict[str, Any]:
        cfg = muse_config.CONFIG.memory.reflection
        if not cfg.enabled:
            return {"status": "disabled", "written": 0}
        service = MemoryService(store, scope=job.scope, now=self.now)
        now = self.now()
        service.expire_due(scope=job.scope, now=now)
        allowed = set(cfg.allowed_sensitivities)
        candidates = [
            item
            for item in service.list(scope=job.scope)
            if item.status == STATUS_ACTIVE
            and kind_of(item) in CONFLICTABLE_KINDS
            and (item.sensitivity or "normal") in allowed
        ]
        candidates.sort(
            key=lambda item: (
                int(item.importance or 0),
                item.updated_at or item.created_at or "",
            ),
            reverse=True,
        )
        memories: list[MemoryItem] = []
        evidence_by_memory: dict[str, list[Any]] = {}
        for item in candidates:
            evidence = [
                e
                for e in list_evidence(store, item.id)
                if e.relation == "supports" and e.episode_id
            ]
            if not evidence:
                continue
            memories.append(item)
            evidence_by_memory[item.id] = evidence
            if len(memories) >= cfg.max_memories:
                break
        episodes = {
            e.episode_id
            for rows in evidence_by_memory.values()
            for e in rows
            if e.episode_id
        }
        # 门槛是独立 Episode 数，而不是记忆条数：同一条偏好被两个
        # Episode 分别支持，也是可用的稳定证据。
        if len(episodes) < cfg.min_independent_episodes:
            return {
                "status": "insufficient_evidence",
                "memories": len(memories),
                "episodes": len(episodes),
                "written": 0,
                "outcomes": [],
                "rejected": [],
            }
        batch = self.proposer.propose(memories, evidence_by_memory)
        if not isinstance(batch, ReflectionBatch):
            raise TypeError("reflection proposer.propose() 必须返回 ReflectionBatch")
        memory_by_id = {item.id: item for item in memories}
        outcomes: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = list(batch.rejected)
        written_count = 0
        for index, proposal in enumerate(batch.proposals):
            if proposal.confidence < cfg.min_confidence:
                rejected.append(
                    {"index": index, "proposal": proposal.content, "reason": "低于置信度阈值"}
                )
                continue
            if not all(mid in memory_by_id for mid in proposal.memory_ids):
                rejected.append(
                    {"index": index, "proposal": proposal.content, "reason": "依据记忆不在本轮输入"}
                )
                continue
            chosen = _select_evidence(
                memories,
                evidence_by_memory,
                memory_ids=proposal.memory_ids,
                limit=cfg.max_evidence,
            )
            independent = {e.episode_id for e in chosen if e.episode_id}
            if len(independent) < cfg.min_independent_episodes:
                rejected.append(
                    {
                        "index": index,
                        "proposal": proposal.content,
                        "reason": f"独立 Episode 仅 {len(independent)} 个，低于门槛",
                    }
                )
                continue
            refs = [
                EvidenceRef(
                    message_id=e.message_id,
                    quote=e.quote,
                    relation="supports",
                    source_kind=e.source_kind,
                    observed_at=e.observed_at,
                    episode_id=e.episode_id,
                )
                for e in chosen
            ]
            meta = {
                "origin": "auto_reflection",
                "job_id": job.id,
                "proposal_index": index,
                "derived_from": list(proposal.memory_ids),
                "model": getattr(batch, "model", ""),
                "prompt_version": getattr(batch, "prompt_version", ""),
                "schema_version": getattr(batch, "schema_version", ""),
                "handler_version": "muse.memory.worker.reflect_scope.v1",
                "independent_episodes": len(independent),
            }
            try:
                result = service.remember(
                    proposal.content,
                    kind="insight",
                    scope=job.scope,
                    importance=proposal.importance,
                    confidence=proposal.confidence,
                    evidence=refs,
                    source=f"reflect_scope:{job.id}",
                    meta=meta,
                )
            except ValueError as exc:
                rejected.append(
                    {"index": index, "proposal": proposal.content, "reason": str(exc)}
                )
                continue
            outcomes.append(
                {
                    "index": index,
                    "status": result.action,
                    "memory_id": result.item.id,
                    "memory_ids": list(proposal.memory_ids),
                    "independent_episodes": len(independent),
                }
            )
            written_count += 1
        return {
            "status": "checked",
            "memories": len(memories),
            "episodes": len(episodes),
            "proposals": len(batch.proposals),
            "written": written_count,
            "outcomes": outcomes,
            "rejected": rejected,
            "model": getattr(batch, "model", ""),
            "prompt_version": getattr(batch, "prompt_version", ""),
            "schema_version": getattr(batch, "schema_version", ""),
        }


class MemoryWorker:
    """带租约栅栏的任务执行器；处理器按任务类型注册。"""

    def __init__(
        self,
        store: Any | None = None,
        *,
        extractor: Any | None = None,
        handlers: Mapping[str, JobHandler] | None = None,
        now=now_iso,
        worker_id: str | None = None,
        lease_seconds: int | None = None,
        retry_after_seconds: int | None = None,
    ) -> None:
        if store is None:
            from muse.memory.storage.store import get_store

            store = get_store()
        self.store = store
        self.now = now
        self.worker_id = worker_id or f"muse-worker:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        worker_cfg = muse_config.CONFIG.memory.worker
        if lease_seconds is None:
            lease_seconds = worker_cfg.lease_seconds
        if retry_after_seconds is None:
            retry_after_seconds = worker_cfg.retry_after_seconds
        self.lease_seconds = max(1, int(lease_seconds))
        self.retry_after_seconds = max(0, int(retry_after_seconds))
        self.handlers: dict[str, JobHandler] = {}
        if handlers is None:
            self.register_handler(
                "extract_episode",
                ExtractEpisodeHandler(extractor, now=now),
            )
        else:
            for job_type, handler in handlers.items():
                self.register_handler(job_type, handler)

    def register_handler(self, job_type: str, handler: JobHandler) -> None:
        if not job_type:
            raise ValueError("job_type 不能为空")
        if not callable(getattr(handler, "handle", None)):
            raise TypeError("handler 必须提供 handle(store, job)")
        self.handlers[job_type] = handler

    def _claim(self, scope: str | None, now: str) -> MemoryJob | None:
        # 多类任务统一按到期时间竞选，避免高频的 extract 任务饿死反思/审校。
        return claim_due_job(
            self.store,
            self.worker_id,
            scope=scope,
            types=tuple(self.handlers),
            now=now,
            lease_seconds=self.lease_seconds,
        )

    def _record_failure(
        self, job: MemoryJob, error: str, *, permanent: bool
    ) -> WorkerOutcome:
        try:
            status = fail_job(
                self.store,
                job.id,
                error,
                retry_after_seconds=self.retry_after_seconds,
                now=self.now(),
                claim_token=job.claim_token,
                permanent=permanent,
            )
        except JobLeaseLostError as exc:
            return WorkerOutcome(
                job_id=job.id,
                job_type=job.type,
                status="lease_lost",
                attempts=job.attempts,
                error=str(exc),
            )
        return WorkerOutcome(
            job_id=job.id,
            job_type=job.type,
            status="retry" if status == "pending" else "failed",
            attempts=job.attempts,
            error=error,
        )

    def run_once(self, *, scope: str | None = None) -> WorkerOutcome | None:
        """最多领取并处理一条到期任务；空闲时返回 None。"""
        job = self._claim(scope, self.now())
        if job is None:
            return None
        handler = self.handlers[job.type]
        try:
            result = handler.handle(self.store, job)
        except JobLeaseLostError as exc:
            return WorkerOutcome(
                job_id=job.id,
                job_type=job.type,
                status="lease_lost",
                attempts=job.attempts,
                error=str(exc),
            )
        except PermanentJobError as exc:
            return self._record_failure(job, str(exc), permanent=True)
        except Exception as exc:
            return self._record_failure(
                job, f"{type(exc).__name__}: {exc}", permanent=False
            )
        try:
            finish_job(
                self.store,
                job.id,
                result=result,
                claim_token=job.claim_token,
                now=self.now(),
            )
        except JobLeaseLostError as exc:
            return WorkerOutcome(
                job_id=job.id,
                job_type=job.type,
                status="lease_lost",
                attempts=job.attempts,
                error=str(exc),
                result=result,
            )
        return WorkerOutcome(
            job_id=job.id,
            job_type=job.type,
            status="done",
            attempts=job.attempts,
            result=result,
        )

    def drain(
        self,
        *,
        scope: str | None = None,
        max_jobs: int | None | object = _UNSET,
    ) -> list[WorkerOutcome]:
        """持续处理到期任务，直到空闲、预算用尽或失去租约。"""
        if max_jobs is _UNSET:
            max_jobs = muse_config.CONFIG.memory.worker.max_jobs
        if max_jobs is not None and max_jobs < 0:
            raise ValueError("max_jobs 必须 >= 0 或 None")
        outcomes: list[WorkerOutcome] = []
        while max_jobs is None or len(outcomes) < max_jobs:
            outcome = self.run_once(scope=scope)
            if outcome is None:
                break
            outcomes.append(outcome)
            if outcome.status == "lease_lost":
                break
        return outcomes


def build_memory_worker(
    store: Any | None = None,
    *,
    extractor: Any | None = None,
    conflict_detector: Any | None = None,
    reflection_proposer: Any | None = None,
    handlers: Mapping[str, JobHandler] | None = None,
    now=now_iso,
    worker_id: str | None = None,
    lease_seconds: int | None = None,
    retry_after_seconds: int | None = None,
) -> MemoryWorker:
    """按配置装配 worker；测试仍可只传自定义 handlers 或直接实例化。"""
    if handlers is not None:
        return MemoryWorker(
            store,
            handlers=handlers,
            now=now,
            worker_id=worker_id,
            lease_seconds=lease_seconds,
            retry_after_seconds=retry_after_seconds,
        )
    worker = MemoryWorker(
        store,
        handlers={},
        now=now,
        worker_id=worker_id,
        lease_seconds=lease_seconds,
        retry_after_seconds=retry_after_seconds,
    )
    worker.register_handler("extract_episode", ExtractEpisodeHandler(extractor, now=now))
    memory_cfg = muse_config.CONFIG.memory
    if memory_cfg.conflict.enabled:
        worker.register_handler(
            "resolve_scope", ResolveScopeHandler(conflict_detector, now=now)
        )
    if memory_cfg.reflection.enabled:
        worker.register_handler(
            "reflect_scope", ReflectScopeHandler(reflection_proposer, now=now)
        )
    return worker


def _build_parser() -> argparse.ArgumentParser:
    worker_cfg = muse_config.CONFIG.memory.worker
    parser = argparse.ArgumentParser(
        prog="muse-memory-worker",
        description="推进 Muse 持久化记忆任务（默认处理一轮到期任务后退出）",
    )
    parser.add_argument("--db", help="记忆库路径（默认使用配置的 data/memory/memory.db）")
    parser.add_argument("--scope", help="只处理一个 scope")
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=worker_cfg.max_jobs,
        help=f"本次最多处理几个任务（默认 {worker_cfg.max_jobs}）",
    )
    parser.add_argument("--lease-seconds", type=int, default=worker_cfg.lease_seconds)
    parser.add_argument(
        "--retry-after-seconds", type=int, default=worker_cfg.retry_after_seconds
    )
    parser.add_argument("--json", action="store_true", help="输出结构化 JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    from muse.memory.storage.store import SqliteMemoryStore, get_store

    supplied_db = bool(args.db)
    store = SqliteMemoryStore(Path(args.db)) if supplied_db else get_store()
    try:
        worker = build_memory_worker(
            store,
            lease_seconds=args.lease_seconds,
            retry_after_seconds=args.retry_after_seconds,
        )
        outcomes = worker.drain(scope=args.scope, max_jobs=args.max_jobs)
        if args.json:
            print(json.dumps([item.to_dict() for item in outcomes], ensure_ascii=False))
        elif not outcomes:
            print("没有到期的记忆任务。")
        else:
            for item in outcomes:
                if item.status == "done":
                    result = item.result or {}
                    print(
                        f"[done] {item.job_id} {item.job_type} "
                        f"候选={result.get('candidates', 0)} 结果={result.get('counts', {})}"
                    )
                else:
                    print(f"[{item.status}] {item.job_id} {item.job_type} {item.error or ''}".rstrip())
        return 1 if any(item.status in {"failed", "lease_lost"} for item in outcomes) else 0
    finally:
        if supplied_db:
            store.close()


if __name__ == "__main__":
    raise SystemExit(main())
