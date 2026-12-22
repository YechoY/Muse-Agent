"""Durable, idempotent memory jobs (v4).

The queue is intentionally tiny and storage-backed: it is enough for episode
extraction/reflection to survive restarts, while a worker can be added without
changing the service boundary.
"""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from muse.memory.models import now_iso

JOB_TYPES = frozenset(
    {"extract_episode", "resolve_scope", "reflect_scope", "reindex", "expire_due", "purge"}
)
JOB_STATUSES = frozenset({"pending", "running", "done", "failed"})
DEFAULT_LEASE_SECONDS = 300


class JobLeaseLostError(RuntimeError):
    """The caller no longer owns the current running lease for this job."""


def new_job_id() -> str:
    return "job_" + secrets.token_hex(6)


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


def _parse_time(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _plus_seconds(value: str, seconds: int) -> str:
    return (_parse_time(value) + timedelta(seconds=seconds)).replace(
        microsecond=0
    ).isoformat()


@dataclass
class MemoryJob:
    id: str
    type: str
    scope: str
    target_id: str | None = None
    dedupe_key: str | None = None
    status: str = "pending"
    attempts: int = 0
    max_attempts: int = 3
    run_after: str = ""
    locked_at: str | None = None
    worker_id: str | None = None
    lease_until: str | None = None
    claim_token: str | None = None
    last_error: str | None = None
    created_at: str = ""
    updated_at: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


def _job_from_row(row: Any) -> MemoryJob:
    return MemoryJob(
        id=row["id"],
        type=row["type"],
        scope=row["scope"],
        target_id=row["target_id"],
        dedupe_key=row["dedupe_key"],
        status=row["status"],
        attempts=int(row["attempts"]),
        max_attempts=int(row["max_attempts"]),
        run_after=row["run_after"],
        locked_at=row["locked_at"],
        worker_id=row["worker_id"],
        lease_until=row["lease_until"],
        claim_token=row["claim_token"],
        last_error=row["last_error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        meta=_decode_meta(row["meta"]),
    )


def enqueue_job(
    store: Any,
    type: str,
    scope: str,
    *,
    target_id: str | None = None,
    dedupe_key: str | None = None,
    run_after: str | None = None,
    max_attempts: int = 3,
    meta: dict[str, Any] | None = None,
    now: str | None = None,
) -> MemoryJob:
    """Enqueue once per dedupe key; retries/replays return the existing job."""
    if type not in JOB_TYPES:
        raise ValueError(f"不支持的任务类型：{type}，可选：{sorted(JOB_TYPES)}")
    if type == "" or scope == "":
        raise ValueError("job 的 type 与 scope 不能为空")
    if max_attempts < 1:
        raise ValueError("max_attempts 必须 >= 1")
    if dedupe_key is None and target_id is not None:
        dedupe_key = f"{type}:{target_id}"
    now = now or now_iso()
    run_after = run_after or now
    with store.transaction() as conn:
        if dedupe_key is not None:
            existing = conn.execute(
                "SELECT * FROM memory_jobs WHERE scope = ? AND dedupe_key = ?",
                (scope, dedupe_key),
            ).fetchone()
            if existing is not None:
                return _job_from_row(existing)
        job = MemoryJob(
            id=new_job_id(),
            type=type,
            scope=scope,
            target_id=target_id,
            dedupe_key=dedupe_key,
            max_attempts=max_attempts,
            run_after=run_after,
            created_at=now,
            updated_at=now,
            meta=dict(meta or {}),
        )
        conn.execute(
            """INSERT INTO memory_jobs
               (id, type, scope, target_id, dedupe_key, status, attempts, max_attempts,
                run_after, locked_at, worker_id, lease_until, claim_token, last_error,
                created_at, updated_at, meta)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                job.id,
                job.type,
                job.scope,
                job.target_id,
                job.dedupe_key,
                job.status,
                job.attempts,
                job.max_attempts,
                job.run_after,
                job.locked_at,
                job.worker_id,
                job.lease_until,
                job.claim_token,
                job.last_error,
                job.created_at,
                job.updated_at,
                json.dumps(job.meta, ensure_ascii=False),
            ),
        )
    return job


def get_job(store: Any, job_id: str) -> MemoryJob | None:
    with store.transaction() as conn:
        row = conn.execute("SELECT * FROM memory_jobs WHERE id = ?", (job_id,)).fetchone()
    return _job_from_row(row) if row else None


def list_jobs(
    store: Any,
    *,
    scope: str | None = None,
    status: str | None = None,
    type: str | None = None,
    limit: int = 100,
) -> list[MemoryJob]:
    sql = "SELECT * FROM memory_jobs WHERE 1=1"
    params: list[Any] = []
    if scope is not None:
        sql += " AND scope = ?"
        params.append(scope)
    if status is not None:
        sql += " AND status = ?"
        params.append(status)
    if type is not None:
        sql += " AND type = ?"
        params.append(type)
    sql += " ORDER BY created_at ASC, rowid ASC LIMIT ?"
    params.append(limit)
    with store.transaction() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_job_from_row(row) for row in rows]


def claim_due_job(
    store: Any,
    worker_id: str,
    *,
    scope: str | None = None,
    type: str | None = None,
    now: str | None = None,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
) -> MemoryJob | None:
    """Atomically claim one due job with a recoverable, fenced lease.

    ``BEGIN IMMEDIATE`` serializes the read-modify-write across connections;
    expired running leases are returned to pending (or failed after their last
    attempt).  Only the holder of the returned ``claim_token`` may complete or
    fail that lease.
    """
    now = now or now_iso()
    if not worker_id:
        raise ValueError("worker_id 不能为空")
    if lease_seconds < 1:
        raise ValueError("lease_seconds 必须 >= 1")
    lease_until = _plus_seconds(now, int(lease_seconds))
    with store.transaction(immediate=True) as conn:
        # Recover jobs whose previous owner died or exceeded its lease.
        stale_sql = (
            "SELECT * FROM memory_jobs WHERE status = 'running' "
            "AND (lease_until IS NULL OR lease_until <= ?)"
        )
        stale_params: list[Any] = [now]
        if scope is not None:
            stale_sql += " AND scope = ?"
            stale_params.append(scope)
        if type is not None:
            stale_sql += " AND type = ?"
            stale_params.append(type)
        for stale in conn.execute(stale_sql, stale_params).fetchall():
            next_status = (
                "failed"
                if int(stale["attempts"]) >= int(stale["max_attempts"])
                else "pending"
            )
            conn.execute(
                """UPDATE memory_jobs
                   SET status = ?, run_after = ?, locked_at = NULL, worker_id = NULL,
                       lease_until = NULL, claim_token = NULL, last_error = ?,
                       updated_at = ?
                   WHERE id = ? AND status = 'running'""",
                (next_status, now, "lease_expired", now, stale["id"]),
            )

        sql = "SELECT * FROM memory_jobs WHERE status = 'pending' AND run_after <= ?"
        params: list[Any] = [now]
        if scope is not None:
            sql += " AND scope = ?"
            params.append(scope)
        if type is not None:
            sql += " AND type = ?"
            params.append(type)
        sql += " ORDER BY run_after ASC, created_at ASC, rowid ASC LIMIT 1"
        row = conn.execute(sql, params).fetchone()
        if row is None:
            return None
        claim_token = secrets.token_urlsafe(16)
        cursor = conn.execute(
            """UPDATE memory_jobs
               SET status = 'running', attempts = attempts + 1, locked_at = ?,
                   worker_id = ?, lease_until = ?, claim_token = ?, updated_at = ?
               WHERE id = ? AND status = 'pending'""",
            (now, worker_id, lease_until, claim_token, now, row["id"]),
        )
        if cursor.rowcount != 1:
            return None
        row = conn.execute("SELECT * FROM memory_jobs WHERE id = ?", (row["id"],)).fetchone()
    return _job_from_row(row) if row else None


def _assert_lease_owner(row: Any, claim_token: str | None, now: str) -> None:
    if row["status"] != "running":
        raise JobLeaseLostError(f"任务不在 running 状态：{row['status']}")
    expected = row["claim_token"] or ""
    if not claim_token or not secrets.compare_digest(expected, claim_token):
        raise JobLeaseLostError("任务租约已失效或 claim_token 不匹配")
    lease_until = row["lease_until"]
    if not lease_until or _parse_time(lease_until) <= _parse_time(now):
        raise JobLeaseLostError("任务租约已过期，不能由旧 worker 完成")


def finish_job(
    store: Any,
    job_id: str,
    *,
    result: dict[str, Any] | None = None,
    claim_token: str | None = None,
    now: str | None = None,
) -> None:
    now_s = now or now_iso()
    with store.transaction() as conn:
        row = conn.execute("SELECT * FROM memory_jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"任务不存在：{job_id}")
        _assert_lease_owner(row, claim_token, now_s)
        meta = _decode_meta(row["meta"])
        if result:
            meta["result"] = result
        conn.execute(
            """UPDATE memory_jobs
               SET status = 'done', last_error = NULL, updated_at = ?, meta = ?,
                   locked_at = NULL, lease_until = NULL, claim_token = NULL
               WHERE id = ?""",
            (now_s, json.dumps(meta, ensure_ascii=False), job_id),
        )


def fail_job(
    store: Any,
    job_id: str,
    error: str,
    *,
    retry_after_seconds: int = 60,
    now: str | None = None,
    claim_token: str | None = None,
) -> str:
    """Record a failure; return the resulting status ('pending' or 'failed')."""
    now_s = now or now_iso()
    now_dt = _parse_time(now_s)
    with store.transaction() as conn:
        row = conn.execute("SELECT * FROM memory_jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"任务不存在：{job_id}")
        _assert_lease_owner(row, claim_token, now_s)
        attempts = int(row["attempts"])
        status = "failed" if attempts >= int(row["max_attempts"]) else "pending"
        next_run = (
            now_dt + timedelta(seconds=max(0, retry_after_seconds) * max(1, attempts))
        ).replace(microsecond=0).isoformat()
        conn.execute(
            """UPDATE memory_jobs
               SET status = ?, run_after = ?, last_error = ?, locked_at = NULL,
                   worker_id = NULL, lease_until = NULL, claim_token = NULL,
                   updated_at = ?
               WHERE id = ?""",
            (status, next_run, str(error)[:4000], now_s, job_id),
        )
    return status
