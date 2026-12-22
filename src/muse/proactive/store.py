"""主动任务层的 SQLite 持久化。

表结构刻意保持可迁移：PRAGMA user_version 记录 schema 版本，后续扩展
Skills/通知/更多 trigger 类型时加表，不破坏已有字段。所有调用通过进程内
RLock 串行化；主动调度器按单进程单 tick 的语义设计。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from muse.proactive.models import (
    Approval,
    ApprovalStatus,
    Goal,
    GoalStatus,
    Task,
    TaskStatus,
    iso_time,
    new_id,
)

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS goals (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL REFERENCES goals(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    instructions TEXT NOT NULL,
    trigger_json TEXT NOT NULL,
    handler TEXT NOT NULL DEFAULT 'agent',
    status TEXT NOT NULL,
    approval_policy TEXT NOT NULL DEFAULT 'default',
    max_runs INTEGER,
    runs INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_run_at TEXT,
    next_run_at TEXT,
    completed_at TEXT,
    checkpoint_json TEXT NOT NULL DEFAULT '{}',
    last_result TEXT NOT NULL DEFAULT '',
    last_error TEXT NOT NULL DEFAULT '',
    idempotency_key TEXT UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_tasks_status_due ON tasks(status, next_run_at);
CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    capabilities_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    call_id TEXT NOT NULL,
    status TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    result TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    decided_at TEXT,
    executed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_approvals_task_status ON approvals(task_id, status);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    task_id TEXT,
    kind TEXT NOT NULL,
    data_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_task ON audit_log(task_id, id);
"""


class ProactiveStore:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._migrate()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _migrate(self) -> None:
        with self._lock:
            version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"主动任务库版本 {version} 高于当前代码支持的 {SCHEMA_VERSION}，请升级 Muse"
                )
            if version == 0:
                self._conn.executescript(_SCHEMA)
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                self._conn.commit()

    # ---------------------------------------------------------------- goals
    @staticmethod
    def _goal(row: sqlite3.Row) -> Goal:
        return Goal(
            id=row["id"],
            title=row["title"],
            description=row["description"],
            status=GoalStatus(row["status"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_goal(
        self,
        title: str,
        description: str = "",
        *,
        goal_id: str | None = None,
        status: GoalStatus | str = GoalStatus.ACTIVE,
        now: datetime | None = None,
    ) -> Goal:
        if not title.strip():
            raise ValueError("Goal title 不能为空")
        ts = iso_time(now)
        gid = goal_id or new_id("goal")
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO goals (id,title,description,status,created_at,updated_at)"
                " VALUES (?,?,?,?,?,?)",
                (gid, title.strip(), description, GoalStatus(status).value, ts, ts),
            )
        return Goal(gid, title.strip(), description, GoalStatus(status), ts, ts)

    def get_goal(self, goal_id: str) -> Goal | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM goals WHERE id=?", (goal_id,)).fetchone()
        return self._goal(row) if row else None

    def list_goals(self, status: GoalStatus | str | None = None) -> list[Goal]:
        sql, args = "SELECT * FROM goals", []
        if status is not None:
            sql += " WHERE status=?"
            args.append(GoalStatus(status).value)
        sql += " ORDER BY created_at, rowid"
        with self._lock:
            return [self._goal(row) for row in self._conn.execute(sql, args)]

    def update_goal(
        self, goal_id: str, *, now: datetime | None = None, **fields: Any
    ) -> Goal | None:
        allowed = {"title", "description", "status"}
        updates: dict[str, Any] = {}
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"不能更新 Goal 字段：{key}")
            updates[key] = GoalStatus(value).value if key == "status" else value
        with self._lock, self._conn:
            if updates:
                updates["updated_at"] = iso_time(now)
                columns = ", ".join(f"{key}=?" for key in updates)
                self._conn.execute(
                    f"UPDATE goals SET {columns} WHERE id=?",
                    [*updates.values(), goal_id],
                )
        return self.get_goal(goal_id)

    # ---------------------------------------------------------------- tasks
    @staticmethod
    def _task(row: sqlite3.Row) -> Task:
        return Task(
            id=row["id"],
            goal_id=row["goal_id"],
            title=row["title"],
            instructions=row["instructions"],
            trigger=json.loads(row["trigger_json"] or '{"type":"once"}'),
            handler=row["handler"],
            status=TaskStatus(row["status"]),
            approval_policy=row["approval_policy"],
            max_runs=row["max_runs"],
            runs=row["runs"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_run_at=row["last_run_at"],
            next_run_at=row["next_run_at"],
            completed_at=row["completed_at"],
            checkpoint=json.loads(row["checkpoint_json"] or "{}"),
            last_result=row["last_result"],
            last_error=row["last_error"],
            idempotency_key=row["idempotency_key"],
        )

    @staticmethod
    def _time_value(value: datetime | str | None) -> str | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            return iso_time(value)
        return value

    def create_task(
        self,
        goal_id: str,
        title: str,
        instructions: str,
        *,
        trigger: dict[str, Any] | None = None,
        handler: str = "agent",
        status: TaskStatus | str = TaskStatus.PENDING,
        approval_policy: str = "default",
        max_runs: int | None = None,
        runs: int = 0,
        next_run_at: datetime | str | None = None,
        checkpoint: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        task_id: str | None = None,
        now: datetime | None = None,
    ) -> Task:
        if not title.strip():
            raise ValueError("Task title 不能为空")
        ts = iso_time(now)
        tid = task_id or new_id("task")
        trigger_json = json.dumps(trigger or {"type": "once"}, ensure_ascii=False)
        checkpoint_json = json.dumps(checkpoint or {}, ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO tasks (id,goal_id,title,instructions,trigger_json,handler,"
                "status,approval_policy,max_runs,runs,created_at,updated_at,next_run_at,"
                "checkpoint_json,idempotency_key) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    tid, goal_id, title.strip(), instructions, trigger_json, handler,
                    TaskStatus(status).value, approval_policy, max_runs, runs, ts, ts,
                    self._time_value(next_run_at), checkpoint_json, idempotency_key,
                ),
            )
        return self.get_task(tid)  # type: ignore[return-value]

    def get_task(self, task_id: str) -> Task | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        return self._task(row) if row else None

    def get_task_by_idempotency(self, key: str) -> Task | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM tasks WHERE idempotency_key=?", (key,)
            ).fetchone()
        return self._task(row) if row else None

    def list_tasks(
        self,
        *,
        status: TaskStatus | str | None = None,
        goal_id: str | None = None,
    ) -> list[Task]:
        conditions, args = [], []
        if status is not None:
            conditions.append("status=?")
            args.append(TaskStatus(status).value)
        if goal_id is not None:
            conditions.append("goal_id=?")
            args.append(goal_id)
        sql = "SELECT * FROM tasks"
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY created_at, rowid"
        with self._lock:
            return [self._task(row) for row in self._conn.execute(sql, args)]

    def update_task(
        self, task_id: str, *, now: datetime | None = None, **fields: Any
    ) -> Task | None:
        allowed = {
            "title", "instructions", "trigger", "handler", "status", "approval_policy",
            "max_runs", "runs", "last_run_at", "next_run_at", "completed_at",
            "checkpoint", "last_result", "last_error", "idempotency_key",
        }
        updates: dict[str, Any] = {}
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"不能更新 Task 字段：{key}")
            if key == "trigger":
                updates["trigger_json"] = json.dumps(value, ensure_ascii=False)
            elif key == "checkpoint":
                updates["checkpoint_json"] = json.dumps(value, ensure_ascii=False)
            elif key == "status":
                updates["status"] = TaskStatus(value).value
            elif key in {"last_run_at", "next_run_at", "completed_at"}:
                updates[key] = self._time_value(value)
            else:
                updates[key] = value
        with self._lock, self._conn:
            if updates:
                updates["updated_at"] = iso_time(now)
                columns = ", ".join(f"{key}=?" for key in updates)
                self._conn.execute(
                    f"UPDATE tasks SET {columns} WHERE id=?",
                    [*updates.values(), task_id],
                )
        return self.get_task(task_id)

    def delete_task(self, task_id: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM tasks WHERE id=?", (task_id,))
            return cursor.rowcount > 0

    # ------------------------------------------------------------ approvals
    @staticmethod
    def _approval(row: sqlite3.Row) -> Approval:
        return Approval(
            id=row["id"],
            task_id=row["task_id"],
            run_id=row["run_id"],
            tool_name=row["tool_name"],
            arguments=json.loads(row["arguments_json"] or "{}"),
            capabilities=tuple(json.loads(row["capabilities_json"] or "[]")),
            reason=row["reason"],
            call_id=row["call_id"],
            status=ApprovalStatus(row["status"]),
            note=row["note"],
            result=row["result"],
            created_at=row["created_at"],
            decided_at=row["decided_at"],
            executed_at=row["executed_at"],
        )

    def create_approval(
        self,
        *,
        task_id: str,
        run_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        capabilities: tuple[str, ...] | list[str],
        reason: str,
        call_id: str,
        approval_id: str | None = None,
        status: ApprovalStatus | str = ApprovalStatus.PENDING,
        now: datetime | None = None,
    ) -> Approval:
        aid = approval_id or new_id("appr")
        ts = iso_time(now)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO approvals (id,task_id,run_id,tool_name,arguments_json,"
                "capabilities_json,reason,call_id,status,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    aid, task_id, run_id, tool_name,
                    json.dumps(arguments, ensure_ascii=False),
                    json.dumps(list(capabilities), ensure_ascii=False),
                    reason, call_id, ApprovalStatus(status).value, ts,
                ),
            )
        return self.get_approval(aid)  # type: ignore[return-value]

    def get_approval(self, approval_id: str) -> Approval | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE id=?", (approval_id,)
            ).fetchone()
        return self._approval(row) if row else None

    def list_approvals(
        self,
        *,
        task_id: str | None = None,
        status: ApprovalStatus | str | None = None,
    ) -> list[Approval]:
        conditions, args = [], []
        if task_id is not None:
            conditions.append("task_id=?")
            args.append(task_id)
        if status is not None:
            conditions.append("status=?")
            args.append(ApprovalStatus(status).value)
        sql = "SELECT * FROM approvals"
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY created_at, rowid"
        with self._lock:
            return [self._approval(row) for row in self._conn.execute(sql, args)]

    def update_approval(
        self, approval_id: str, *, now: datetime | None = None, **fields: Any
    ) -> Approval | None:
        allowed = {"status", "note", "result", "decided_at", "executed_at"}
        updates: dict[str, Any] = {}
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"不能更新 Approval 字段：{key}")
            if key == "status":
                updates[key] = ApprovalStatus(value).value
            elif key in {"decided_at", "executed_at"}:
                updates[key] = self._time_value(value)
            else:
                updates[key] = value
        with self._lock, self._conn:
            if updates:
                columns = ", ".join(f"{key}=?" for key in updates)
                self._conn.execute(
                    f"UPDATE approvals SET {columns} WHERE id=?",
                    [*updates.values(), approval_id],
                )
        return self.get_approval(approval_id)

    # --------------------------------------------------------------- audit
    def add_event(
        self,
        task_id: str | None,
        kind: str,
        data: dict[str, Any] | None = None,
        *,
        now: datetime | None = None,
    ) -> int:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO audit_log (at,task_id,kind,data_json) VALUES (?,?,?,?)",
                (iso_time(now), task_id, kind, json.dumps(data or {}, ensure_ascii=False)),
            )
            return int(cursor.lastrowid)

    def list_events(self, task_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        sql = "SELECT * FROM audit_log"
        args: list[Any] = []
        if task_id is not None:
            sql += " WHERE task_id=?"
            args.append(task_id)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(max(1, limit))
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [
            {
                "id": row["id"],
                "at": row["at"],
                "task_id": row["task_id"],
                "kind": row["kind"],
                "data": json.loads(row["data_json"] or "{}"),
            }
            for row in reversed(rows)
        ]
