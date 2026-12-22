"""TaskRunner 协议与基于 Agent Loop 的默认实现。

Runner 负责“怎么把一次任务变成模型调用、工具调用和持久化会话”；
引擎只负责何时运行、状态机与审批记录，二者通过 TaskOutcome 解耦。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Mapping, Protocol

from muse.core.capabilities import normalize_capabilities
from muse.core.policy import (
    PendingToolAction,
    PermissionPolicy,
    PolicyAction,
    get_tool_capabilities,
)
from muse.proactive.models import (
    Approval,
    ApprovalStatus,
    Goal,
    Task,
    TaskOutcome,
    TaskStatus,
    iso_time,
)
from muse.proactive.store import ProactiveStore


class TaskRunner(Protocol):
    def run(
        self,
        task: Task,
        goal: Goal,
        *,
        run_id: str,
        now: datetime,
        resume_approval: Approval | None = None,
    ) -> TaskOutcome: ...


def _replace_tool_message(
    messages: list[dict[str, Any]], call_id: str, content: str
) -> bool:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") == "tool" and message.get("tool_call_id") == call_id:
            messages[index] = {**message, "content": content}
            return True
    return False


class AgentTaskRunner:
    """把任务交给现有的 Muse Agent Loop；审批通过的调用只执行一次。"""

    def __init__(
        self,
        store: ProactiveStore,
        *,
        policies: Mapping[str, PermissionPolicy] | None = None,
        run_agent_fn: Callable[..., Any] | None = None,
        run_tool_fn: Callable[..., Any] | None = None,
        load_session_fn: Callable[[str], dict[str, Any]] | None = None,
        save_session_fn: Callable[..., None] | None = None,
        system_prompt_factory: Callable[[Task, Goal], str] | None = None,
    ) -> None:
        if run_agent_fn is None:
            from muse.core.loop import run_agent

            run_agent_fn = run_agent
        if run_tool_fn is None:
            from muse.core.tool import run_tool

            run_tool_fn = run_tool
        if load_session_fn is None or save_session_fn is None:
            from muse.core.session import load_session, save_session

            load_session_fn = load_session_fn or load_session
            save_session_fn = save_session_fn or save_session
        if policies is None:
            from muse.core.policy import default_proactive_policy

            policies = {"default": default_proactive_policy()}
        self.store = store
        self.policies = dict(policies)
        self._run_agent = run_agent_fn
        self._run_tool = run_tool_fn
        self._load_session = load_session_fn
        self._save_session = save_session_fn
        self._system_prompt_factory = system_prompt_factory

    def _policy_for(self, task: Task) -> PermissionPolicy:
        if task.approval_policy in self.policies:
            return self.policies[task.approval_policy]
        if task.approval_policy == "default" and "default" in self.policies:
            return self.policies["default"]
        raise ValueError(f"未知 approval_policy：{task.approval_policy}")

    def _system_prompt(self, task: Task, goal: Goal) -> str:
        if self._system_prompt_factory is not None:
            return self._system_prompt_factory(task, goal)
        from muse.persona.muse import build_system_prompt

        return build_system_prompt()

    @staticmethod
    def _task_prompt(task: Task, goal: Goal) -> str:
        return (
            "（Muse 主动任务调度器发起）\n"
            f"长期目标：{goal.title}\n{goal.description}\n\n"
            f"本次任务：{task.title}\n{task.instructions}\n\n"
            "请直接推进这个任务，不要把计划当成完成；有工具就调用，"
            "需要用户授权的工具会被系统暂停等待批准。"
            "得出最终结果后用简洁中文汇报。"
        )

    def _gate(
        self, task: Task, run_id: str, policy: PermissionPolicy, now: datetime
    ) -> Callable[[str, dict[str, Any], str], Any]:
        def gate(
            tool_name: str, arguments: dict[str, Any], call_id: str
        ) -> Any:
            decision = policy.decide(tool_name, arguments)
            if decision.action != PolicyAction.ASK:
                return decision
            capabilities = tuple(decision.capabilities) or tuple(
                sorted(cap.value for cap in get_tool_capabilities(tool_name))
            )
            approval = self.store.create_approval(
                task_id=task.id,
                run_id=run_id,
                tool_name=tool_name,
                arguments=arguments,
                capabilities=capabilities,
                reason=decision.reason,
                call_id=call_id,
                now=now,
            )
            self.store.add_event(
                task.id,
                "approval_requested",
                {
                    "approval_id": approval.id,
                    "tool_name": tool_name,
                    "capabilities": list(capabilities),
                    "reason": decision.reason,
                },
                now=now,
            )
            return PendingToolAction(
                tool_name=tool_name,
                arguments=arguments,
                call_id=call_id,
                capabilities=capabilities,
                reason=decision.reason,
                approval_id=approval.id,
            )

        return gate

    def _resolve_approval(
        self,
        approval: Approval,
        messages: list[dict[str, Any]],
        now: datetime,
    ) -> None:
        if approval.status == ApprovalStatus.APPROVED:
            self.store.update_approval(
                approval.id, status=ApprovalStatus.EXECUTING, executed_at=now
            )
            self.store.add_event(
                approval.task_id,
                "approval_executing",
                {"approval_id": approval.id, "tool_name": approval.tool_name},
                now=now,
            )
            try:
                result = str(self._run_tool(approval.tool_name, approval.arguments))
            except Exception as exc:
                content = (
                    f"用户已批准 {approval.tool_name}，但执行失败："
                    f"{type(exc).__name__}: {exc}。不要假装成功，请调整方案。"
                )
                self.store.update_approval(
                    approval.id,
                    status=ApprovalStatus.FAILED,
                    result=content,
                    executed_at=now,
                )
                self.store.add_event(
                    approval.task_id,
                    "approval_execution_failed",
                    {"approval_id": approval.id, "error": f"{type(exc).__name__}: {exc}"},
                    now=now,
                )
            else:
                content = result
                self.store.update_approval(
                    approval.id,
                    status=ApprovalStatus.EXECUTED,
                    result=result,
                    executed_at=now,
                )
                self.store.add_event(
                    approval.task_id,
                    "approval_executed",
                    {"approval_id": approval.id, "tool_name": approval.tool_name},
                    now=now,
                )
            if not _replace_tool_message(messages, approval.call_id, content):
                raise RuntimeError(
                    f"找不到待审批工具调用的会话占位消息：{approval.call_id}"
                )
        elif approval.status == ApprovalStatus.DENIED:
            content = (
                f"用户拒绝了 {approval.tool_name} 的执行请求。不要再次请求同一操作；"
                "请换一种不需要该权限的做法，或用一句话说明需要什么帮助。"
            )
            if not _replace_tool_message(messages, approval.call_id, content):
                raise RuntimeError(
                    f"找不到被拒绝工具调用的会话占位消息：{approval.call_id}"
                )
        else:
            raise RuntimeError(
                f"审批 {approval.id} 的状态是 {approval.status}，无法直接恢复"
            )

    def run(
        self,
        task: Task,
        goal: Goal,
        *,
        run_id: str,
        now: datetime,
        resume_approval: Approval | None = None,
    ) -> TaskOutcome:
        policy = self._policy_for(task)
        session_id = f"proactive-{task.id}"
        saved = self._load_session(session_id)
        messages = list(saved.get("messages") or [])
        summary = saved.get("summary") or ""
        if not messages:
            messages = [
                {"role": "system", "content": self._system_prompt(task, goal)}
            ]
        if resume_approval is not None:
            self._resolve_approval(resume_approval, messages, now)
        else:
            messages.append(
                {"role": "user", "content": self._task_prompt(task, goal)}
            )

        gate = self._gate(task, run_id, policy, now)
        try:
            result = self._run_agent(
                messages,
                summary=summary,
                tool_gate=gate,
            )
        finally:
            # 即使 loop 抛异常也尽量把已经发生的对话落盘，便于排查。
            self._save_session(messages, summary, session_id)

        summary = getattr(result, "summary", summary) or summary
        self._save_session(messages, summary, session_id)
        reason = getattr(result, "reason", "error")
        reply = getattr(result, "reply", "") or ""
        if reason == "awaiting_approval":
            pending = list(getattr(result, "pending_actions", []) or [])
            if not pending or not pending[-1].approval_id:
                raise RuntimeError("Agent 返回了等待审批，但没有持久化的审批记录")
            action = pending[-1]
            return TaskOutcome(
                status=TaskStatus.WAITING_APPROVAL,
                summary=reply,
                checkpoint={
                    "session_id": session_id,
                    "pending_approval_id": action.approval_id,
                    "run_id": run_id,
                },
            )
        checkpoint = {"session_id": session_id}
        if reason == "final_answer":
            return TaskOutcome(TaskStatus.DONE, reply, checkpoint)
        return TaskOutcome(
            TaskStatus.BLOCKED,
            summary=reply,
            checkpoint=checkpoint,
            last_error=f"agent run ended with {reason}",
        )
