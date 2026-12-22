"""muse-proactive：持久化主动任务引擎的命令行入口。

典型流程：
  muse-proactive goal add "..." --description "..."
  muse-proactive task add GOAL --title "..." --instructions "..."
  muse-proactive tick
  muse-proactive inbox
  muse-proactive approve APPR_ID
  muse-proactive tick

命令只读写 SQLite 与 JSONL，不在参数里直接执行工具。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Sequence

from muse.proactive.engine import ProactiveEngine
from muse.proactive.models import (
    ApprovalStatus,
    GoalStatus,
    TaskStatus,
    parse_time,
)
from muse.proactive.runtime import build_engine


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _goal_dict(goal: Any) -> dict[str, Any]:
    return asdict(goal)


def _task_dict(task: Any) -> dict[str, Any]:
    return asdict(task)


def _approval_dict(approval: Any) -> dict[str, Any]:
    return asdict(approval)


def _parse_now(raw: str | None) -> datetime | None:
    return parse_time(raw) if raw else None


def _print(value: Any, as_json: bool) -> None:
    if as_json:
        print(_dump(value))
    else:
        print(value)


def _print_task_line(task: Any) -> None:
    due = task.next_run_at or "-"
    print(
        f"{task.id}  [{task.status.value}]  runs={task.runs}  "
        f"next={due}  {task.title}"
    )
    if task.last_error:
        print(f"  error: {task.last_error}")
    if task.last_result:
        print(f"  last: {' '.join(task.last_result.split())[:180]}")


def _print_approval_line(approval: Any) -> None:
    caps = ",".join(approval.capabilities) or "-"
    print(
        f"{approval.id}  [{approval.status.value}]  task={approval.task_id}  "
        f"tool={approval.tool_name}  caps={caps}"
    )
    print(f"  reason: {approval.reason}")
    print(f"  args: {json.dumps(approval.arguments, ensure_ascii=False)[:600]}")


def _make_subparsers(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    sub = parser.add_subparsers(dest="command", required=True)

    goal = sub.add_parser("goal", help="长期目标")
    goal_sub = goal.add_subparsers(dest="goal_command", required=True)
    g_add = goal_sub.add_parser("add")
    g_add.add_argument("title")
    g_add.add_argument("--description", default="")
    g_list = goal_sub.add_parser("list")
    g_list.add_argument("--status", choices=[s.value for s in GoalStatus])
    for name in ("pause", "resume", "complete", "archive"):
        cmd = goal_sub.add_parser(name)
        cmd.add_argument("goal_id")

    task = sub.add_parser("task", help="任务")
    task_sub = task.add_subparsers(dest="task_command", required=True)
    t_add = task_sub.add_parser("add")
    t_add.add_argument("goal_id")
    t_add.add_argument("--title", required=True)
    t_add.add_argument("--instructions", required=True)
    t_add.add_argument(
        "--trigger",
        default='{"type": "once"}',
        help='JSON 触发条件，例如 {"type":"interval","every_seconds":3600}',
    )
    t_add.add_argument("--handler", default="agent")
    t_add.add_argument("--approval-policy", default="default")
    t_add.add_argument("--max-runs", type=int)
    t_add.add_argument("--idempotency-key")
    t_list = task_sub.add_parser("list")
    t_list.add_argument("--status", choices=[s.value for s in TaskStatus])
    t_list.add_argument("--goal")
    t_retry = task_sub.add_parser("retry")
    t_retry.add_argument("task_id")

    tick = sub.add_parser("tick", help="运行一轮到期任务")
    tick.add_argument("--now", help="测试/补跑用的 ISO 时间；默认当前 UTC")

    inbox = sub.add_parser("inbox", help="待审批工具调用")
    inbox.add_argument("--all", action="store_true", help="显示已处理的审批")

    for name in ("approve", "deny"):
        decision = sub.add_parser(name)
        decision.add_argument("approval_id")
        decision.add_argument("--note", default="")

    show = sub.add_parser("show", help="查看任务、审批和审计事件")
    show.add_argument("task_id")
    show.add_argument("--events", type=int, default=30)

    events = sub.add_parser("events", help="查看审计事件")
    events.add_argument("task_id", nargs="?")
    events.add_argument("--limit", type=int, default=30)
    return sub


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="muse-proactive")
    parser.add_argument("--config", help="Muse YAML 配置路径")
    parser.add_argument("--db", help="覆盖 proactive SQLite 路径")
    parser.add_argument(
        "--notify",
        help="覆盖 JSONL 通知路径；传空字符串可关闭通知文件",
    )
    parser.add_argument("--json", action="store_true", help="JSON 输出")
    parser.add_argument("--now", dest="global_now", help="覆盖本次命令的 UTC 时间")
    _make_subparsers(parser)
    return parser


def run(argv: Sequence[str] | None = None, *, engine: ProactiveEngine | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    as_json = bool(args.json)
    own_engine = engine is None
    if own_engine:
        from muse.config import load_config

        cfg = load_config(args.config)
        if not cfg.proactive.enabled:
            print("proactive.enabled=false；请先在配置中启用。", file=sys.stderr)
            return 2
        notify_path = args.notify if args.notify is not None else None
        if notify_path == "":
            from muse.proactive.notify import NullNotifier

            engine = build_engine(
                cfg, db_path=args.db, notify_path=None, notifier=NullNotifier()
            )
        else:
            engine = build_engine(
                cfg,
                db_path=args.db,
                notify_path=notify_path,
            )
    assert engine is not None
    now = _parse_now(getattr(args, "now", None) or args.global_now)
    try:
        return _dispatch(engine, args, now, as_json)
    finally:
        if own_engine:
            engine.store.close()


def _dispatch(
    engine: ProactiveEngine,
    args: argparse.Namespace,
    now: datetime | None,
    as_json: bool,
) -> int:
    store = engine.store
    command = args.command

    if command == "goal":
        sub = args.goal_command
        if sub == "add":
            goal = engine.create_goal(args.title, args.description, now=now)
            _print(_goal_dict(goal) if as_json else f"已创建 Goal：{goal.id}  {goal.title}", as_json)
            return 0
        if sub == "list":
            goals = store.list_goals(status=args.status)
            if as_json:
                print(_dump([_goal_dict(g) for g in goals]))
            else:
                for goal in goals:
                    print(f"{goal.id}  [{goal.status.value}]  {goal.title}")
            return 0
        status = {
            "pause": GoalStatus.PAUSED,
            "resume": GoalStatus.ACTIVE,
            "complete": GoalStatus.COMPLETED,
            "archive": GoalStatus.ARCHIVED,
        }[sub]
        goal = store.update_goal(args.goal_id, status=status, now=now)
        if goal is None:
            print(f"找不到 Goal：{args.goal_id}", file=sys.stderr)
            return 1
        _print(_goal_dict(goal) if as_json else f"{goal.id} → {goal.status.value}", as_json)
        return 0

    if command == "task":
        sub = args.task_command
        if sub == "add":
            try:
                trigger = json.loads(args.trigger)
            except json.JSONDecodeError as exc:
                print(f"--trigger 不是合法 JSON：{exc}", file=sys.stderr)
                return 2
            try:
                task = engine.create_task(
                    args.goal_id,
                    args.title,
                    args.instructions,
                    trigger=trigger,
                    handler=args.handler,
                    approval_policy=args.approval_policy,
                    max_runs=args.max_runs,
                    idempotency_key=args.idempotency_key,
                    now=now,
                )
            except Exception as exc:
                print(f"创建任务失败：{exc}", file=sys.stderr)
                return 1
            _print(_task_dict(task) if as_json else f"已创建 Task：{task.id}  next={task.next_run_at}", as_json)
            return 0
        if sub == "list":
            tasks = store.list_tasks(status=args.status, goal_id=args.goal)
            if as_json:
                print(_dump([_task_dict(t) for t in tasks]))
            else:
                for task in tasks:
                    _print_task_line(task)
            return 0
        try:
            task = engine.retry_task(args.task_id, now=now)
        except Exception as exc:
            print(f"重试失败：{exc}", file=sys.stderr)
            return 1
        _print(_task_dict(task) if as_json else f"已重排 Task：{task.id}", as_json)
        return 0

    if command == "tick":
        report = engine.tick(now=now)
        if as_json:
            print(_dump(report.to_dict()))
        else:
            print(
                f"tick {report.now}: completed={len(report.completed)} "
                f"paused={len(report.paused)} blocked={len(report.blocked)} "
                f"skipped={len(report.skipped)}"
            )
            for error in report.errors:
                print(f"  error: {error}")
            for task_id in report.paused:
                print(f"  待审批: {task_id}")
            for task_id in report.blocked:
                print(f"  阻塞: {task_id}")
        return 0 if not report.errors else 1

    if command == "inbox":
        approvals = store.list_approvals(
            status=None if args.all else ApprovalStatus.PENDING
        )
        if as_json:
            print(_dump([_approval_dict(a) for a in approvals]))
        else:
            if not approvals:
                print("没有待审批的工具调用。")
            for approval in approvals:
                _print_approval_line(approval)
        return 0

    if command in ("approve", "deny"):
        try:
            approval = engine.decide_approval(
                args.approval_id,
                approve=command == "approve",
                note=args.note,
                now=now,
            )
        except Exception as exc:
            print(f"审批失败：{exc}", file=sys.stderr)
            return 1
        _print(
            _approval_dict(approval)
            if as_json
            else f"{approval.id} → {approval.status.value}（运行 muse-proactive tick 恢复任务）",
            as_json,
        )
        return 0

    if command == "show":
        task = store.get_task(args.task_id)
        if task is None:
            print(f"找不到 Task：{args.task_id}", file=sys.stderr)
            return 1
        goal = store.get_goal(task.goal_id)
        approvals = store.list_approvals(task_id=task.id)
        events = store.list_events(task_id=task.id, limit=args.events)
        data = {
            "task": _task_dict(task),
            "goal": _goal_dict(goal) if goal else None,
            "approvals": [_approval_dict(a) for a in approvals],
            "events": events,
        }
        if as_json:
            print(_dump(data))
        else:
            _print_task_line(task)
            print(f"trigger: {json.dumps(task.trigger, ensure_ascii=False)}")
            if goal:
                print(f"goal: {goal.id} [{goal.status.value}] {goal.title}")
            if approvals:
                print("approvals:")
                for approval in approvals:
                    _print_approval_line(approval)
            if task.last_result:
                print("last_result:\n" + task.last_result)
            print("recent events:")
            for event in events:
                print(f"  {event['at']}  {event['kind']}  {json.dumps(event['data'], ensure_ascii=False)}")
        return 0

    if command == "events":
        rows = store.list_events(task_id=args.task_id, limit=args.limit)
        if as_json:
            print(_dump(rows))
        else:
            for event in rows:
                print(f"{event['at']}  {event['task_id'] or '-'}  {event['kind']}  {json.dumps(event['data'], ensure_ascii=False)}")
        return 0

    parser_error = f"未知命令：{command}"
    raise SystemExit(parser_error)


def main(argv: Sequence[str] | None = None) -> None:
    raise SystemExit(run(argv))


if __name__ == "__main__":
    main()
