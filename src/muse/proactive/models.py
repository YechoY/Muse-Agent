"""主动任务层的数据模型（纯数据，不依赖存储与模型客户端）。"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def iso_time(value: datetime | None = None) -> str:
    moment = value or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat()


def parse_time(value: str | datetime | None) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        moment = value
    else:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


class GoalStatus(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    ARCHIVED = "archived"


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    DONE = "done"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXECUTING = "executing"
    EXECUTED = "executed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"
    CANCELLED = "cancelled"


@dataclass
class Goal:
    id: str
    title: str
    description: str = ""
    status: GoalStatus = GoalStatus.ACTIVE
    created_at: str = ""
    updated_at: str = ""


@dataclass
class Task:
    id: str
    goal_id: str
    title: str
    instructions: str
    trigger: dict[str, Any] = field(default_factory=lambda: {"type": "once"})
    handler: str = "agent"
    status: TaskStatus = TaskStatus.PENDING
    approval_policy: str = "default"
    max_runs: int | None = None
    runs: int = 0
    created_at: str = ""
    updated_at: str = ""
    last_run_at: str | None = None
    next_run_at: str | None = None
    completed_at: str | None = None
    checkpoint: dict[str, Any] = field(default_factory=dict)
    last_result: str = ""
    last_error: str = ""
    idempotency_key: str | None = None


@dataclass
class Approval:
    id: str
    task_id: str
    run_id: str
    tool_name: str
    arguments: dict[str, Any]
    capabilities: tuple[str, ...]
    reason: str
    call_id: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    note: str = ""
    result: str = ""
    created_at: str = ""
    decided_at: str | None = None
    executed_at: str | None = None


@dataclass
class TaskOutcome:
    """一次 runner.run() 的结论。

    DONE 表示“本次运行完成”（周期任务由引擎换算为下一次 PENDING）；
    WAITING_APPROVAL 必须在 checkpoint 里带 ``pending_approval_id``；
    BLOCKED 表示需要人工处理，不会自动重试烧预算。
    """

    status: TaskStatus
    summary: str = ""
    checkpoint: dict[str, Any] = field(default_factory=dict)
    last_error: str = ""
