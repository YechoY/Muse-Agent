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
from muse.memory.episodes import EpisodeRecorder, episode_content_hash
from muse.memory.extractor import ExtractionBatch, MemoryExtractor
from muse.memory.jobs import (
    JobLeaseLostError,
    MemoryJob,
    claim_due_job,
    fail_job,
    finish_job,
)
from muse.memory.models import now_iso
from muse.memory.service import EvidenceRef, MemoryService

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
                    "status": status,
                    "memory_id": memory_id,
                    "reason": reason,
                }
            )
        return {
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
            from muse.memory.store import get_store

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
        for job_type in self.handlers:
            job = claim_due_job(
                self.store,
                self.worker_id,
                scope=scope,
                type=job_type,
                now=now,
                lease_seconds=self.lease_seconds,
            )
            if job is not None:
                return job
        return None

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
    from muse.memory.store import SqliteMemoryStore, get_store

    supplied_db = bool(args.db)
    store = SqliteMemoryStore(Path(args.db)) if supplied_db else get_store()
    try:
        worker = MemoryWorker(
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
