"""Muse 主动任务层。

这一层的边界刻意很窄：``Goal / Task / Approval / Audit`` 是持久化状态，
``Trigger`` 决定何时检查，``TaskRunner`` 决定怎么执行，``PermissionPolicy``
决定什么工具需要批准。CLI、对话循环、未来的渠道通知都只依赖这些协议，
不需要直接读数据库或硬编码具体工具。
"""

from muse.proactive.models import (
    Approval,
    ApprovalStatus,
    Goal,
    GoalStatus,
    Task,
    TaskOutcome,
    TaskStatus,
)

__all__ = [
    "Approval",
    "ApprovalStatus",
    "Goal",
    "GoalStatus",
    "Task",
    "TaskOutcome",
    "TaskStatus",
]
