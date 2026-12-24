"""open loop 的运行层：把 Episode、tick、可见动作、用户反馈和 procedure 接起来。

这里不新增记忆 kind，也不引入新的调度器。后台 tick 只是定期推进已有的
``OpenLoopService``；消息出口和审批规则仍由现有 service / policy 决定。
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from muse.config import CONFIG
from muse.memory.open_loops import (
    DECISION_ACT,
    DECISION_RECORD,
    DECISION_WAIT,
    LOOP_ACTIVE,
    OpenLoopAction,
    OpenLoopDecision,
    OpenLoopService,
    feedback_needs_confirmation,
    infer_feedback_kind,
    parse_due_text,
    title_correction_needs_confirmation,
)
from muse.proactive.notify import FileNotifier

_KIND_LABELS = {"reminder": "提醒", "question": "询问", "draft": "草稿"}
_ACTION_KIND_ALIASES = {
    "提醒": "reminder",
    "询问": "question",
    "提问": "question",
    "草稿": "draft",
    "reminder": "reminder",
    "question": "question",
    "draft": "draft",
}
_FEEDBACK_LABELS = {
    "completed": "已完成",
    "ignored": "先忽略",
    "rescheduled": "已改期",
    "dropped": "不做了",
    "cancelled": "已取消",
    "corrected": "已纠正",
}


@dataclass(frozen=True)
class OpenLoopRuntimeResult:
    """一次运行层操作向 CLI 返回的可见结果；审计事实已经写入数据库。"""

    decisions: tuple[OpenLoopDecision, ...] = ()
    actions: tuple[OpenLoopAction, ...] = ()
    lines: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


class OpenLoopRuntime:
    """可被 CLI 调用、也可独立确定性测试的持续在线适配层。"""

    def __init__(
        self,
        store: Any,
        *,
        scope: str = "default",
        service: OpenLoopService | None = None,
        notifier: Any | None = None,
        policy: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store
        self.scope = scope
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.RLock()
        self._announced_pending: set[str] = set()
        self._announced_failed: set[str] = set()

        # 通知只由 service 的 outbox 投递器在事务外调用，运行层不直接写文件。
        target_notifier = (
            notifier
            if notifier is not None
            else FileNotifier(CONFIG.proactive.notify_path)
        )
        self.service = service or OpenLoopService(
            store,
            scope=scope,
            notifier=target_notifier,
            policy=policy,
            now=self._now,
        )

    # ------------------------------------------------------------------ time
    def _now(self) -> datetime:
        value: Any = self._clock()
        if isinstance(value, str):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _tz(self) -> Any:
        return self.service._tz()

    def _local_time(self, raw: str | None) -> str:
        if not raw:
            return "无"
        parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(self._tz()).strftime("%Y-%m-%d %H:%M")

    # --------------------------------------------------------------- delivery
    def _delivery_lines(self, attempted: list[OpenLoopAction]) -> list[str]:
        lines: list[str] = []
        for action in attempted:
            loop = self.service.get_loop(action.loop_id)
            title = loop.title if loop is not None else "未命名事项"
            label = _KIND_LABELS.get(action.kind, action.kind)
            if action.status == "delivered":
                lines.extend(
                    [
                        f"【持续跟进 · 已发出{label}】{title}",
                        action.content,
                        (
                            "动作已发出，不代表这件事已完成。"
                            "可直接回复「完成了 / 先不管 / 改到明天下午3点」；"
                            f"也可输入 /loops done {action.loop_id}。"
                        ),
                    ]
                )
            elif action.status == "failed" and action.id not in self._announced_failed:
                self._announced_failed.add(action.id)
                lines.append(
                    f"【持续跟进 · 发送失败】{label}未能发出：{action.note or '未知原因'}。"
                    "这次失败已记录为待重试，不视为已完成。"
                )
        return lines

    # ------------------------------------------------------------------- tick
    def tick(self) -> OpenLoopRuntimeResult:
        with self._lock:
            decisions = self.service.tick(now=self._now())
            lines: list[str] = []
            actions: list[OpenLoopAction] = []
            for action in self.service.list_actions():
                if action.status == "pending_approval" and action.id not in self._announced_pending:
                    loop = self.service.get_loop(action.loop_id)
                    if loop is None or loop.status != LOOP_ACTIVE:
                        continue
                    self._announced_pending.add(action.id)
                    label = _KIND_LABELS.get(action.kind, action.kind)
                    lines.extend(
                        [
                            f"【持续跟进 · 等待批准】{loop.title}",
                            f"拟发送{label}：{action.content}",
                            (
                                "该动作尚未发出，需你批准。批准：/loops approve "
                                f"{action.id}；拒绝：/loops deny {action.id}。"
                            ),
                        ]
                    )
                    actions.append(action)
            attempted = self.service.deliver_outbox(now=self._now())
            lines.extend(self._delivery_lines(attempted))
            return OpenLoopRuntimeResult(
                decisions=tuple(decisions), actions=tuple(actions), lines=tuple(lines)
            )

    # ----------------------------------------------------------- conversation
    def _format_candidate(self, candidate: Any) -> str:
        due = self._local_time(candidate.due_at) if candidate.due_at else "未识别"
        basis = candidate.due_basis or "仅识别到承诺，无明确时间"
        return (
            f"【持续跟进 · 待确认承诺】{candidate.title}\n"
            f"你刚才说：「{candidate.quote}」\n"
            f"来源：Episode {candidate.episode_id} · 消息 {candidate.message_id} · 期限 {due}（依据：{basis}）\n"
            f"确认后才会成为 active open loop：/loops confirm {candidate.id}　拒绝：/loops reject {candidate.id}"
        )

    def _looks_like_short_reply(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped or len(stripped) > 80:
            return False
        # 问句通常是在询问情况，不应吃掉“完成 / 取消”等词作为反馈。
        if "？" in stripped or "?" in stripped:
            return False
        return True

    def _format_ambiguous_feedback(self, loop_ids: tuple[str, ...]) -> str:
        labels: list[str] = []
        for loop_id in loop_ids:
            loop = self.service.get_loop(loop_id)
            labels.append(f"{loop_id}（{loop.title}）" if loop is not None else loop_id)
        return (
            "【持续跟进 · 需要确认是哪件事】目前有多个进行中事项："
            + "；".join(labels)
            + "。这条反馈没有写回任何状态；请用 /loops done <loop_id>、"
            "/loops ignore <loop_id> 等命令明确指定。"
        )

    def observe_user_message(self, message: Any) -> OpenLoopRuntimeResult:
        """一条真实用户消息到达后：抽取候选；若在回应最近动作则写 outcome。"""
        text = str(getattr(message, "content", "") or "").strip()
        if not text or text.startswith("/loops"):
            return OpenLoopRuntimeResult()
        lines: list[str] = []
        actions: list[OpenLoopAction] = []
        with self._lock:
            # 用「调用前已有候选」求差，避免每个新消息重复展示旧候选。
            before = {
                candidate.id
                for candidate in self.service.list_candidates(
                    episode_id=getattr(message, "episode_id", None), scope=self.scope
                )
            }
            try:
                candidates = self.service.extract_candidates(
                    getattr(message, "episode_id", None), now=self._now()
                )
            except Exception as exc:  # noqa: BLE001 - 候选抽取失败不能阻断当前对话
                candidates = []
                lines.append(f"持续跟进候选抽取失败：{type(exc).__name__}: {exc}")
            for candidate in candidates:
                if candidate.id not in before:
                    lines.append(self._format_candidate(candidate))

            kind = infer_feedback_kind(text)
            short = self._looks_like_short_reply(text)
            needs_confirmation = feedback_needs_confirmation(text) or title_correction_needs_confirmation(text)
            target = (
                self.service.resolve_feedback_target(now=self._now())
                if short and (kind is not None or needs_confirmation)
                else None
            )
            if target is not None and target.ambiguous_loop_ids:
                if kind is not None or needs_confirmation:
                    lines.append(self._format_ambiguous_feedback(target.ambiguous_loop_ids))
            elif kind is not None and target is not None and target.loop_id:
                loop_id = target.loop_id
                action_id = target.action_id
                try:
                    outcome = self.service.apply_reply(
                        loop_id,
                        message.message_id,
                        action_id=action_id,
                        kind=kind,
                        note=text,
                        now=self._now(),
                    )
                except ValueError as exc:
                    if kind in {"corrected", "rescheduled"}:
                        loop = self.service.get_loop(loop_id)
                        label = loop.title if loop is not None else loop_id
                        lines.append(
                            f"【持续跟进 · 需要确认】「{label}」这条纠正不够明确，"
                            f"我没有写回任何状态：{exc}。若改标题，请回复「标题改成 …」"
                            f"或 /loops correct {loop_id} <新标题>；若改期，请用 "
                            f"/loops reschedule {loop_id} <新期限> 明确说明。"
                        )
                    else:
                        lines.append(
                            f"未记录这条反馈：{exc}。可用 /loops history <loop_id> 查看，"
                            "或用 /loops reschedule <loop_id> <新期限> 显式改期。"
                        )
                else:
                    loop = self.service.get_loop(loop_id)
                    action = (
                        self.service.get_action(action_id)
                        if action_id is not None
                        else None
                    )
                    if action is not None:
                        actions.append(action)
                    label = _FEEDBACK_LABELS.get(outcome.kind, outcome.kind)
                    state_label = "已关闭" if loop is not None and loop.status != LOOP_ACTIVE else "仍 active"
                    action_label = action_id or "尚无已发出动作"
                    lines.append(
                        f"【持续跟进 · 结果已写回】{loop.title if loop else loop_id} → {label}"
                        f"（outcome {outcome.id}，动作 {action_label}，loop {state_label}）。"
                    )
                    if loop is not None and loop.pending_procedure_id:
                        lines.append(self._format_pending_proposal(loop.pending_procedure_id))
            elif needs_confirmation and target is not None and target.loop_id:
                loop = self.service.get_loop(target.loop_id)
                title = loop.title if loop is not None else target.loop_id
                lines.append(
                    f"【持续跟进 · 需要确认】「{title}」这句话含有否定、条件或转述，"
                    "我没有写回结果。若这件事已完成，请回复「确认完成了」或 "
                    f"/loops done {target.loop_id}；若要改期、取消或暂时不提醒，"
                    f"请用 /loops reschedule|ignore|cancel {target.loop_id} 明确说明。"
                )
        return OpenLoopRuntimeResult(actions=tuple(actions), lines=tuple(lines))

    # --------------------------------------------------------------- commands
    def _resolve_ref(self, ref: str, items: list[Any]) -> str:
        target = ref.strip()
        if not target:
            raise ValueError("缺少 ID")
        exact = [item for item in items if getattr(item, "id", None) == target]
        if exact:
            return target
        matches = [getattr(item, "id") for item in items if str(getattr(item, "id", "")).startswith(target)]
        if len(matches) == 1:
            return str(matches[0])
        if len(matches) > 1:
            raise ValueError(f"ID 前缀 {target} 不唯一，请多输入几位")
        raise ValueError(f"找不到 ID：{target}")

    def _resolve_candidate(self, ref: str) -> str:
        return self._resolve_ref(ref, self.service.list_candidates(scope=self.scope))

    def _resolve_loop(self, ref: str) -> str:
        return self._resolve_ref(ref, self.service.list_loops(scope=self.scope))

    def _resolve_action(self, ref: str) -> str:
        return self._resolve_ref(ref, self.service.list_actions())

    def _resolve_procedure(self, ref: str) -> str:
        return self._resolve_ref(ref, self.service.list_procedures(scope=self.scope))

    def _parse_due(self, text: str) -> str:
        source = text.strip()
        if not source:
            raise ValueError("缺少新的期限")
        due, _ = parse_due_text(source, self._now(), self._tz())
        if due is None:
            try:
                due = self.service._normalize_due(source)
            except (ValueError, TypeError):
                due = None
        if due is None:
            raise ValueError(f"无法解析期限「{source}」；请用「明天下午3点」或「2026-12-25 15:00」")
        return due

    def _format_list(self) -> tuple[str, ...]:
        candidates = self.service.list_candidates(status="candidate", scope=self.scope)
        loops = self.service.list_loops(status=LOOP_ACTIVE, scope=self.scope)
        if not candidates and not loops:
            return ("没有待确认的承诺或 active open loop。",)
        lines: list[str] = []
        if candidates:
            lines.append(f"待确认承诺（{len(candidates)}）：")
            for candidate in candidates:
                due = self._local_time(candidate.due_at) if candidate.due_at else "未识别"
                lines.append(
                    f"  {candidate.id} · {candidate.title} · 期限 {due} · 消息 {candidate.message_id}"
                )
        if loops:
            lines.append(f"进行中的 open loop（{len(loops)}）：")
            for loop in loops:
                due = self._local_time(loop.due_at) if loop.due_at else "无期限"
                lines.append(
                    f"  {loop.id} · {loop.title} · 期限 {due} · 动作 {_KIND_LABELS.get(loop.action_kind, loop.action_kind)}"
                    f" · 已提醒 {loop.reminder_count} 次 · 忽略 {loop.ignore_count} 次"
                )
                if loop.pending_procedure_id:
                    lines.append(f"    待审批 procedure 修订：{loop.pending_procedure_id}")
        pending = [a for a in self.service.list_actions() if a.status == "pending_approval"]
        if pending:
            lines.append(f"等待批准的动作（{len(pending)}）：")
            for action in pending:
                loop = self.service.get_loop(action.loop_id)
                lines.append(
                    f"  {action.id} · {_KIND_LABELS.get(action.kind, action.kind)} · "
                    f"{loop.title if loop else action.loop_id} · /loops approve {action.id} 或 /loops deny {action.id}"
                )
        return tuple(lines)

    def _format_pending_proposal(self, procedure_id: str) -> str:
        row = self.service.get_procedure(procedure_id)
        if row is None:
            return f"待审批 procedure 修订：{procedure_id}"
        procedure = row["procedure"]
        meta = procedure.meta or {}
        policy = meta.get("policy") or {}
        reason = meta.get("reason") or "user_correction"
        changes = []
        if "action_kind" in policy:
            changes.append(f"动作类型改为「{_KIND_LABELS.get(policy['action_kind'], policy['action_kind'])}」")
        if "min_interval_minutes" in policy:
            changes.append(f"最短间隔 {policy['min_interval_minutes']} 分钟")
        if "ignore_backoff_hours" in policy:
            changes.append(f"忽略后退避 {policy['ignore_backoff_hours']} 小时")
        if "max_actions_per_loop" in policy:
            changes.append(f"单事项上限 {policy['max_actions_per_loop']} 次")
        summary = "；".join(changes) or str(procedure.when_to_use or "")
        line = f"【持续跟进 · 待批准的 procedure 修订草案】{procedure.id}（尚未生效）"
        return (
            f"{line}\n原因：{reason}；{summary}\n"
            f"批准后才生效：/loops approve-procedure {procedure.id}；拒绝：/loops reject-procedure {procedure.id}。"
        )

    def _format_procedures(self) -> tuple[str, ...]:
        rows = self.service.list_procedures(scope=self.scope)
        if not rows:
            return ("还没有 open loop procedure。",)
        lines = ["open loop procedure："]
        for procedure in rows:
            lines.append(
                f"  {procedure.id} · v{procedure.version} · {procedure.status} · {procedure.name}"
                f" · 成功 {procedure.success_count} / 失败 {procedure.failure_count}"
            )
        return tuple(lines)

    def _format_history(self, ref: str) -> tuple[str, ...]:
        loop_id = self._resolve_loop(ref)
        info = self.service.history(loop_id)
        loop = info["loop"]
        due = self._local_time(loop.due_at) if loop.due_at else "无期限"
        lines = [
            f"open loop {loop.id} · {loop.status} · {loop.title}",
            (
                f"来源：Episode {loop.episode_id} / 消息 {loop.message_id}；原话：「{loop.quote}」；"
                f"期限 {due}（依据：{loop.due_basis or '无'}）"
            ),
            "决策依据：",
        ]
        if not info["decisions"]:
            lines.append("  （暂无决策）")
        for item in info["decisions"]:
            detail = f" — {item.detail}" if item.detail else ""
            lines.append(
                f"  {self._local_time(item.decided_at)} · {item.decision} · {item.reason}{detail}"
            )
        lines.append("动作与投递：")
        if not info["actions"]:
            lines.append("  （暂无动作）")
        for action in info["actions"]:
            note = f"（{action.note}）" if action.note else ""
            lines.append(
                f"  {action.id} · {self._local_time(action.created_at)} · "
                f"{_KIND_LABELS.get(action.kind, action.kind)} · {action.status}{note}：{action.content}"
            )
        lines.append("结果（outcome）：")
        if not info["outcomes"]:
            lines.append("  （暂无用户反馈）")
        for outcome in info["outcomes"]:
            lines.append(
                f"  {self._local_time(outcome.created_at)} · {_FEEDBACK_LABELS.get(outcome.kind, outcome.kind)} · "
                f"动作 {outcome.action_id or '无'} · 消息 {outcome.message_id or '无'} · {outcome.note or ''}"
            )
        lines.append("procedure 使用：")
        if not info["procedure_uses"]:
            lines.append("  （暂无）")
        for use in info["procedure_uses"]:
            lines.append(
                f"  {use.id} · procedure {use.procedure_id} · action {use.action_id} · "
                f"reused={'yes' if use.reused else 'no'} · result={use.result}"
            )
        pending_proc = info.get("pending_procedure")
        if pending_proc:
            procedure = pending_proc["procedure"]
            lines.append(self._format_pending_proposal(procedure.id))
        return tuple(lines)

    def _record_feedback_command(
        self, loop_ref: str, kind: str, *, note: str = "", due_at: Any = None, title: str | None = None
    ) -> tuple[str, ...]:
        loop_id = self._resolve_loop(loop_ref)
        kwargs: dict[str, Any] = {"note": note, "now": self._now()}
        if due_at is not None:
            kwargs["due_at"] = due_at
        if title is not None:
            kwargs["title"] = title
        outcome = self.service.feedback(loop_id, kind, **kwargs)
        loop = self.service.get_loop(loop_id)
        label = _FEEDBACK_LABELS.get(kind, kind)
        lines = [
            f"已记录反馈：{loop.title if loop else loop_id} → {label}（outcome {outcome.id}，状态 {outcome.status_after}）。"
        ]
        if loop is not None and loop.pending_procedure_id:
            lines.append(self._format_pending_proposal(loop.pending_procedure_id))
        return tuple(lines)

    def _command_inner(self, arg: str) -> OpenLoopRuntimeResult:
        parts = arg.strip().split(maxsplit=1)
        sub = parts[0].lower() if parts else "list"
        rest = parts[1].strip() if len(parts) > 1 else ""
        lines: list[str] = []
        actions: list[OpenLoopAction] = []

        if sub in {"list", "ls"}:
            lines.extend(self._format_list())
        elif sub == "tick":
            ticks = self.tick()
            counts = {
                name: sum(1 for item in ticks.decisions if item.decision == name)
                for name in (DECISION_ACT, DECISION_WAIT, DECISION_RECORD)
            }
            lines.append(
                f"本轮检查 {len(ticks.decisions)} 个 active loop：act {counts[DECISION_ACT]}，"
                f"wait {counts[DECISION_WAIT]}，record {counts[DECISION_RECORD]}。"
            )
            lines.extend(ticks.lines)
        elif sub == "confirm":
            bits = rest.split(maxsplit=1)
            if not bits:
                raise ValueError(
                    "用法：/loops confirm <candidate_id> [作为 提醒|询问|草稿] [改到 <新期限>]"
                )
            candidate_id = self._resolve_candidate(bits[0])
            kwargs: dict[str, Any] = {"now": self._now()}
            if len(bits) > 1:
                options = bits[1].strip()
                kind_match = re.match(r"^(?:作为|类型|--kind)\s*(\S+)\s*(.*)$", options)
                if kind_match:
                    action_kind = _ACTION_KIND_ALIASES.get(kind_match.group(1).lower())
                    if action_kind is None:
                        raise ValueError("动作类型只能是 提醒 / 询问 / 草稿（reminder / question / draft）")
                    kwargs["action_kind"] = action_kind
                    options = kind_match.group(2).strip()
                if options:
                    due_source = re.sub(r"^(?:改到|改成|改为)\s*", "", options).strip()
                    kwargs["due_at"] = self._parse_due(due_source)
            loop = self.service.confirm_candidate(candidate_id, **kwargs)
            lines.append(
                f"已确认并持久化为 active open loop：{loop.id} · {loop.title} · {self._local_time(loop.due_at)}。"
                f"之后由 tick 判断何时 action；回看：/loops history {loop.id}"
            )
        elif sub == "reject":
            bits = rest.split(maxsplit=1)
            if not bits:
                raise ValueError("用法：/loops reject <candidate_id> [原因]")
            candidate_id = self._resolve_candidate(bits[0])
            candidate = self.service.reject_candidate(
                candidate_id,
                reason=bits[1] if len(bits) > 1 else "user_rejected",
                now=self._now(),
            )
            lines.append(f"已拒绝候选承诺：{candidate.id} · {candidate.title}（不会进入主动循环）。")
        elif sub in {"done", "complete", "completed"}:
            if not rest:
                raise ValueError("用法：/loops done <loop_id>")
            loop_id = self._resolve_loop(rest.split()[0])
            lines.extend(self._record_feedback_command(loop_id, "completed", note="user_command"))
        elif sub in {"ignore", "ignored"}:
            if not rest:
                raise ValueError("用法：/loops ignore <loop_id>")
            loop_id = self._resolve_loop(rest.split()[0])
            lines.extend(self._record_feedback_command(loop_id, "ignored", note="user_command"))
        elif sub in {"drop", "dropped"}:
            if not rest:
                raise ValueError("用法：/loops drop <loop_id>")
            loop_id = self._resolve_loop(rest.split()[0])
            lines.extend(self._record_feedback_command(loop_id, "dropped", note="user_command"))
        elif sub in {"cancel", "cancelled"}:
            if not rest:
                raise ValueError("用法：/loops cancel <loop_id>")
            loop_id = self._resolve_loop(rest.split()[0])
            lines.extend(self._record_feedback_command(loop_id, "cancelled", note="user_command"))
        elif sub == "reschedule":
            bits = rest.split(maxsplit=1)
            if len(bits) < 2:
                raise ValueError("用法：/loops reschedule <loop_id> <新期限>")
            loop_id = self._resolve_loop(bits[0])
            due_at = self._parse_due(bits[1])
            lines.extend(
                self._record_feedback_command(
                    loop_id, "rescheduled", note=bits[1], due_at=due_at
                )
            )
        elif sub == "correct":
            bits = rest.split(maxsplit=1)
            if len(bits) < 2:
                raise ValueError("用法：/loops correct <loop_id> <修正后的标题>")
            loop_id = self._resolve_loop(bits[0])
            lines.extend(
                self._record_feedback_command(
                    loop_id, "corrected", note=bits[1], title=bits[1]
                )
            )
        elif sub in {"approve", "deny"}:
            if not rest:
                raise ValueError(f"用法：/loops {sub} <action_id>")
            action_id = self._resolve_action(rest.split()[0])
            action = self.service.approve_action(
                action_id,
                approve=sub == "approve",
                note="user_approved" if sub == "approve" else "user_denied",
                now=self._now(),
            )
            if sub == "approve":
                attempted = self.service.deliver_outbox(
                    action_id=action.id, now=self._now()
                )
                if attempted:
                    action = attempted[-1]
                actions.append(action)
                lines.append(f"已批准动作 {action.id}；当前状态：{action.status}。")
                lines.extend(self._delivery_lines(attempted))
            else:
                actions.append(action)
                lines.append(f"已拒绝待发动作 {action.id}；没有发出任何提醒，loop 保持 {self.service.get_loop(action.loop_id).status}。")
        elif sub == "procedures":
            lines.extend(self._format_procedures())
        elif sub in {"approve-procedure", "reject-procedure"}:
            if not rest:
                raise ValueError(f"用法：/loops {sub} <procedure_id>")
            procedure_id = self._resolve_procedure(rest.split()[0])
            if sub == "approve-procedure":
                procedure = self.service.approve_procedure(procedure_id, now=self._now())
                lines.append(
                    f"已批准 procedure 修订：{procedure.id} · v{procedure.version} · {procedure.status}。下一次 tick 才可使用。"
                )
            else:
                procedure = self.service.reject_procedure(
                    procedure_id, reason="user_rejected", now=self._now()
                )
                lines.append(f"已拒绝 procedure 修订草案：{procedure.id}（状态 {procedure.status}，未生效）。")
        elif sub in {"history", "show"}:
            if not rest:
                raise ValueError("用法：/loops history <loop_id>")
            lines.extend(self._format_history(rest.split()[0]))
        elif sub in {"help", "?"}:
            lines.extend(self._help())
        else:
            raise ValueError(f"未知子命令：{sub}")
        return OpenLoopRuntimeResult(actions=tuple(actions), lines=tuple(lines))

    def _help(self) -> tuple[str, ...]:
        return (
            "持续跟进 /loops 命令：",
            "  /loops list · 查看待确认承诺、active loop 和待审批动作",
            "  /loops confirm <candidate_id> [作为 提醒|询问|草稿] [改到 <期限>] · 确认候选为 active loop",
            "  /loops reject <candidate_id> [原因] · 拒绝候选",
            "  /loops done <loop_id> · 标记完成（动作发出不算完成）",
            "  /loops ignore <loop_id> · 忽略并进入退避；/loops drop <loop_id> · 不做了；/loops cancel <loop_id> · 取消",
            "  /loops reschedule <loop_id> <新期限> · 改期（如 明天下午3点 / 2026-12-25 15:00）",
            "  /loops correct <loop_id> <新标题> · 纠正事项",
            "  /loops approve <action_id> · 批准低风险动作（批准后才会发出）",
            "  /loops deny <action_id> · 拒绝待发动作",
            "  /loops history <loop_id> · 回看每次决策、动作、outcome 和 procedure 使用",
            "  /loops procedures · 查看 procedure；/loops approve-procedure <id> · 批准修订草案",
            "  /loops reject-procedure <id> · 拒绝修订草案",
            "  /loops tick · 手动触发一次判断；/loops help · 显示本帮助",
        )

    def handle_command(self, arg: str) -> OpenLoopRuntimeResult:
        with self._lock:
            try:
                return self._command_inner(arg)
            except (ValueError, KeyError) as exc:
                return OpenLoopRuntimeResult(lines=(f"操作失败：{exc}",))
