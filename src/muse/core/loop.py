"""Agent Loop：ReAct模式"""

import json
from threading import Event
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import muse.tools # 不能删，要注册工具
from muse.core.plugins import load_plugins

# 进程启动即发现并加载插件：内置工具 + 插件工具合进同一张注册表。
# 插件内部失败只记录 error，不会在这里抛异常。
load_plugins()
from openai import APIConnectionError, APITimeoutError, RateLimitError

from muse.config import (
    LLM_MODEL, LLM_TIMEOUT, MAX_RETRIES, MAX_STEPS, MAX_RUN_SECONDS, MAX_TOKENS, TOOL_TIMEOUT
)
from muse.core.context import split_history, truncate_message
from muse.core.compress import compress
from muse.core.stream import collect_stream
from muse.core.errors import InvalidArgumentError, RetryableToolError, FatalToolError
from muse.core.policy import PendingToolAction, PolicyAction, ToolAuthorization
from muse.core.tool import get_specs, run_tool
from muse.core.trace import log_event
from muse.llm import client
from muse.tools.command import LOCAL_COMMAND_TOOLS, run_command_authorization


RunReason = Literal[
    "final_answer", "max_steps", "budget_exceeded", "timeout", "error", "awaiting_approval",
    "cancelled",
]


class _RunCancelled(Exception):
    """由用户停止（/stop、Ctrl+C）触发的内部控制流异常。"""


def _should_retry(exc: Exception) -> bool:
    """只有网络类错误值得重试；参数错、鉴权错重试多少次都一样"""
    return isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError))

@dataclass
class RunResult:
    """一次 agent 运行的完整结果，用于评测和调试"""
    reply: str
    steps: int
    reason: RunReason
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    summary: str = ""   # 本次运行结束时的对话摘要，调用方要接住并存盘
    run_id: str = ""    # 对应 trace 里的 run_id，评测报告可以据此回放
    retrievals: list[dict[str, Any]] = field(default_factory=list)  # 本次运行内的 RAG 检索诊断
    steered: int = 0    # 本次运行中途注入的用户补充消息数
    pending_actions: list[PendingToolAction] = field(default_factory=list)


def _payload(messages: list[dict[str, Any]], summary: str) -> list[dict[str, Any]]:
    """把摘要挂到 system prompt 后面再发给模型，不改动 messages 本身

    摘要只在"发给模型的那一份"里出现，messages 里始终没有它，
    所以不存在"摘要被当成对话又压一遍"的问题。
    单条过长的消息（工具结果）在所有分支都先截断，无论本轮是否触发压缩。
    """
    base = [truncate_message(m) for m in messages]
    if not summary:
        return base

    block = "（此前对话摘要，供你回忆上下文）\n" + summary
    if base and base[0]["role"] == "system":
        head = {**base[0], "content": (base[0].get("content") or "") + "\n\n" + block}
        return [head] + base[1:]
    # 没有 system 消息的时候（评测里就不带），补一条在最前面
    return [{"role": "system", "content": block}] + base


def run_agent(
    messages: list[dict[str, Any]],
    summary: str = "",
    on_token: Callable[[str], None] | None = None,
    on_reasoning: Callable[[str], None] | None = None,
    on_tool: Callable[[dict[str, Any]], None] | None = None,
    steering_inbox: Any = None,
    on_steer: Callable[[str], None] | None = None,
    tool_gate: Callable[[str, dict[str, Any], str], ToolAuthorization | PendingToolAction | None] | None = None,
    cancel_event: Event | None = None,
) -> RunResult:
    """跑一轮 agent；返回的 RunResult 带 run_id、检索诊断和注入的补充消息数。

    ``steering_inbox`` 是一个可选的线程安全队列（有 ``drain()`` 方法）。Agent 只
    在安全边界取走消息：每步模型调用前、以及最终回答后是否有新输入决定是否继续。
    不会在工具调用中途打断正在执行的一批工具。
    """
    run_id = uuid.uuid4().hex[:8]
    retrievals: list[dict[str, Any]] = []
    steered_counter = [0]
    result = _run_agent(
        messages,
        summary=summary,
        on_token=on_token,
        on_reasoning=on_reasoning,
        on_tool=on_tool,
        steering_inbox=steering_inbox,
        on_steer=on_steer,
        tool_gate=tool_gate,
        cancel_event=cancel_event,
        run_id=run_id,
        retrievals=retrievals,
        steered_counter=steered_counter,
    )
    result.run_id = run_id
    result.retrievals = retrievals
    result.steered = steered_counter[0]
    return result


def _run_agent(
    messages: list[dict[str, Any]],
    summary: str = "",
    on_token: Callable[[str], None] | None = None,
    on_reasoning: Callable[[str], None] | None = None,
    on_tool: Callable[[dict[str, Any]], None] | None = None,
    steering_inbox: Any = None,
    on_steer: Callable[[str], None] | None = None,
    tool_gate: Callable[[str, dict[str, Any], str], ToolAuthorization | PendingToolAction | None] | None = None,
    run_id: str = "",
    retrievals: list[dict[str, Any]] | None = None,
    steered_counter: list[int] | None = None,
    cancel_event: Event | None = None,
) -> RunResult:
    """跑完一轮 agent 对话，返回结果，messages 会被就地追加

    summary 是上一轮传下来的摘要。进来是字符串，出不去——
    字符串不可变，只能靠 RunResult.summary 交还给调用方存盘。
    on_token 非空时启用流式：模型每吐出一段文本就回调一次；不传则走非流式请求。
    on_reasoning 收流式思考增量；on_tool 收工具事件：
      {"event": "tool_start", "step", "name", "arguments": str}
      {"event": "tool_end", "step", "name", "ok", "error", "content", "latency_ms"}
    回调只用于展示，不影响循环本身的预算、重试和容错逻辑。
    """
    run_id = run_id or uuid.uuid4().hex[:8]
    if retrievals is None:
        retrievals = []
    if steered_counter is None:
        steered_counter = [0]
    def _drain_steering(step: int) -> int:
        """在安全边界把用户补充消息排进对话；返回本次注入条数。"""
        if steering_inbox is None:
            return 0
        try:
            incoming = steering_inbox.drain() if hasattr(steering_inbox, "drain") else steering_inbox()
        except Exception as exc:  # 队列异常不能把当前任务带崩
            log_event({"event": "steer_error", "run_id": run_id, "step": step,
                       "error": f"{type(exc).__name__}: {exc}"})
            return 0
        if isinstance(incoming, str):
            incoming = [incoming]
        injected = 0
        for item in incoming or []:
            text = str(item).strip()
            if not text:
                continue
            messages.append({
                "role": "user",
                "content": "（用户在你执行任务途中补充的新消息；它不是新开一局，请把它和当前任务合并处理，不要丢掉之前已完成的工作）\n" + text,
            })
            injected += 1
            steered_counter[0] += 1
            log_event({"event": "steer_injected", "run_id": run_id, "step": step,
                       "chars": len(text)})
            if on_steer is not None:
                try:
                    on_steer(text)
                except Exception:
                    pass
        return injected

    deadline = time.monotonic() + MAX_RUN_SECONDS
    total_prompt, total_completion, total_latency = 0, 0, 0.0
    log_event({"event": "run_start", "run_id": run_id, "history_len": len(messages)})
    last_signature: tuple | None = None
    repeat_count = 0
    for step in range(1,MAX_STEPS+1):
        # 先检查取消，再取补充消息：用户停止后，排队中的消息仍留在 inbox，
        # 下一次运行还能接着用，不能因为提前 drain 而凭空消失。
        if cancel_event is not None and cancel_event.is_set():
            log_event({"event": "run_end", "run_id": run_id, "steps": step - 1, "reason": "cancelled"})
            return RunResult(
                reply="", steps=step - 1, reason="cancelled",
                prompt_tokens=total_prompt, completion_tokens=total_completion,
                latency_ms=round(total_latency, 1), summary=summary,
            )
        # 安全边界之一：新的模型调用前。工具调用批次不会在这里被打断。
        _drain_steering(step)
        if total_prompt + total_completion >= MAX_TOKENS:
            log_event({"event": "run_end", "run_id": run_id, "steps": step - 1, "reason": "budget_exceeded"})
            return RunResult(
                reply="这次任务的 token 预算用完了，先停一下。",
                steps=step - 1,
                reason="budget_exceeded",
                prompt_tokens=total_prompt,
                completion_tokens=total_completion,
                latency_ms=round(total_latency, 1),
                summary=summary,
            )
        if time.monotonic() > deadline:
            log_event({"event": "run_end", "run_id": run_id, "steps": step, "reason":"timeout"})
            return RunResult(
                reply=f"这次任务超过 {MAX_RUN_SECONDS} 秒了，先停一下。",
                steps=step,
                reason="timeout",
                prompt_tokens=total_prompt,
                completion_tokens=total_completion,
                latency_ms=round(total_latency, 1),
                summary=summary,
            )
        # 上一行的 messages[:] = kept 已经把裁掉的消息删出去了，
        # 所以这里的 dropped 永远只是"这次刚被挤出去的那几条"，是增量，不需要计数器
        kept, dropped = split_history(messages)
        if dropped:
            # 旧摘要要一起喂进去，否则这次压缩会把上一轮记住的东西覆盖掉
            source = (
                [{"role": "user", "content": "（此前的对话摘要）\n" + summary}]
                if summary else []
            ) + dropped
            got = compress(source)
            if got:
                summary = got
                messages[:] = kept
                log_event({"event": "compressed", "run_id": run_id,
                           "step": step, "dropped": len(dropped),
                           "summary_chars": len(summary)})
            else:
                # 压不出来就先不裁。宁可这一轮上下文长一点，也别把消息静默丢了
                log_event({"event": "compress_skipped", "run_id": run_id,
                           "step": step, "dropped": len(dropped)})
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            log_event({"event": "run_end", "run_id": run_id, "steps": step, "reason": "timeout"})
            return RunResult(
                reply=f"这次任务超过 {MAX_RUN_SECONDS} 秒了，先停一下。",
                steps=step,
                reason="timeout",
                prompt_tokens=total_prompt,
                completion_tokens=total_completion,
                latency_ms=round(total_latency, 1),
                summary=summary,
            )
        start = time.perf_counter()
        attempt = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                log_event({"event": "run_end", "run_id": run_id, "steps": step, "reason": "cancelled"})
                return RunResult(
                    reply="", steps=step, reason="cancelled",
                    prompt_tokens=total_prompt, completion_tokens=total_completion,
                    latency_ms=round(total_latency, 1), summary=summary,
                )
            emitted = False
            stream_done = False

            def _emit(text: str) -> None:
                if on_token is None:
                    return
                nonlocal emitted
                emitted = True
                if cancel_event is not None and cancel_event.is_set():
                    raise _RunCancelled()
                on_token(text)

            def _emit_reasoning(text: str) -> None:
                # 思考已经开始展示，断线重试会重复打印，因此同样视为已输出
                nonlocal emitted
                if on_reasoning is None:
                    return
                emitted = True
                if cancel_event is not None and cancel_event.is_set():
                    raise _RunCancelled()
                on_reasoning(text)

            try:
                request_kwargs: dict[str, Any] = {
                    "model": LLM_MODEL,
                    "messages": _payload(messages, summary),
                    "tools": get_specs(),
                    # 单次请求超时受全局剩余时间约束，避免最后一步拖过 120s
                    "timeout": max(0.1, min(LLM_TIMEOUT, deadline - time.monotonic())),
                }
                if on_token is None and on_reasoning is None:
                    resp = client.chat.completions.create(**request_kwargs)
                    msg = resp.choices[0].message
                    usage = resp.usage
                else:
                    request_kwargs["stream"] = True
                    # 让网关在流末尾带 usage；部分 OpenAI 兼容网关不接受这个参数，
                    # 遇到 400/422 且还没输出任何 token 时，去掉它再试一次。
                    stream = None
                    try:
                        stream = client.chat.completions.create(
                            **request_kwargs, stream_options={"include_usage": True}
                        )
                    except Exception as opt_exc:
                        status = getattr(opt_exc, "status_code", None)
                        if status not in (400, 422) or emitted:
                            raise
                    if stream is None:
                        stream = client.chat.completions.create(**request_kwargs)
                    msg, usage = collect_stream(stream, _emit, _emit_reasoning)
                    stream_done = True
                break
            except _RunCancelled:
                log_event({"event": "run_end", "run_id": run_id, "steps": step, "reason": "cancelled"})
                return RunResult(
                    reply="", steps=step, reason="cancelled",
                    prompt_tokens=total_prompt, completion_tokens=total_completion,
                    latency_ms=round(total_latency, 1), summary=summary,
                )
            except Exception as exc:
                # 流式请求中途断开：只要已经输出过 token（或整条流已经读完只是后处理失败），
                # 就别重试重放，否则用户会看到半截回答被重复拼接一遍。
                if not _should_retry(exc) or attempt >= MAX_RETRIES or emitted or stream_done:
                    log_event({
                        "event": "llm_error",
                        "run_id": run_id,
                        "step": step,
                        "error": f"{type(exc).__name__}: {exc}",
                        "attempts": attempt + 1,
                    })
                    return RunResult(
                        reply=f"模型调用失败：{type(exc).__name__}，先停一下。",
                        steps=step,
                        reason="error",
                        prompt_tokens=total_prompt,
                        completion_tokens=total_completion,
                        latency_ms=round(total_latency, 1),
                        summary=summary,
                    )
                attempt += 1
                backoff = 2 ** (attempt - 1)
                if time.monotonic() + backoff >= deadline:
                    log_event({"event": "run_end", "run_id": run_id, "steps": step, "reason": "timeout"})
                    return RunResult(
                        reply=f"这次任务超过 {MAX_RUN_SECONDS} 秒了，先停一下。",
                        steps=step,
                        reason="timeout",
                        prompt_tokens=total_prompt,
                        completion_tokens=total_completion,
                        latency_ms=round(total_latency, 1),
                        summary=summary,
                    )
                if cancel_event is not None:
                    if cancel_event.wait(backoff):
                        continue
                else:
                    time.sleep(backoff)
        latency_ms = round((time.perf_counter()-start)*1000, 1)

        total_latency += latency_ms
        if usage:
            total_prompt += usage.prompt_tokens
            total_completion += usage.completion_tokens
        # 完整回答已经拿到时，取消不应吞掉它（下面的最终回答分支会先落历史）。
        # 只有模型还想调用工具时，才在这里按取消处理，阻止继续执行。
        if msg.tool_calls and cancel_event is not None and cancel_event.is_set():
            log_event({"event": "run_end", "run_id": run_id, "steps": step, "reason": "cancelled"})
            return RunResult(
                reply="", steps=step, reason="cancelled",
                prompt_tokens=total_prompt, completion_tokens=total_completion,
                latency_ms=round(total_latency, 1), summary=summary,
            )
        # 预算只作为「还能不能发起下一次模型调用」的门槛：
        # 已经拿到的最终答案照常返回，不因为最后一次调用超出预算就丢掉
        if not msg.tool_calls and total_prompt + total_completion > MAX_TOKENS:
            log_event({"event": "budget_overrun_on_final", "run_id": run_id, "step": step})
        elif msg.tool_calls and total_prompt + total_completion > MAX_TOKENS:
            log_event({"event": "run_end", "run_id": run_id, "steps": step, "reason": "budget_exceeded"})
            return RunResult(
                reply="这次任务的 token 预算用完了，先停一下。",
                steps=step,
                reason="budget_exceeded",
                prompt_tokens=total_prompt,
                completion_tokens=total_completion,
                latency_ms=round(total_latency, 1),
                summary=summary,
            )

        log_event({
            "event": "llm_call",
            "run_id": run_id,
            "step": step,
            "latency_ms": latency_ms,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "reasoning_chars": len(getattr(msg, "reasoning_content", None) or ""),
            "tools_requested": [tc.function.name for tc in msg.tool_calls] if msg.tool_calls else [],
        })


        if not msg.tool_calls:
            messages.append({
                "role": "assistant",
                "content": msg.content
            })
            # 安全边界之二：最终回答刚结束。如果用户在这期间又补充了消息，
            # 视为同一任务继续；还有步数预算就继续跑，而不是把它丢到下一轮。
            # 已经完整回答后到达的取消不再吞结果，也不取补充消息，留给下一次运行。
            if (
                (cancel_event is None or not cancel_event.is_set())
                and step < MAX_STEPS
            ):
                if _drain_steering(step):
                    continue
            log_event({"event": "run_end", "run_id": run_id, "steps": step, "reason": "final_answer"})
            return RunResult(
                reply=msg.content or "",
                steps=step,
                reason="final_answer",
                prompt_tokens=total_prompt,
                completion_tokens=total_completion,
                latency_ms=round(total_latency,1),
                summary=summary,
            )

        signature = tuple((tc.function.name, tc.function.arguments) for tc in msg.tool_calls)
        repeat_count = repeat_count + 1 if signature == last_signature else 0
        last_signature = signature

        if repeat_count >= 2:
            log_event({"event": "loop_detected", "run_id": run_id, "step": step})
            messages.append({
                "role": "user",
                "content": "（系统提示）你已连续多次用相同参数调用相同工具，结果不会改变。请基于现有信息直接回答，或换一种方法。"
            })
            last_signature, repeat_count = None, 0
            continue

        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in msg.tool_calls
            ]
        })

        for tc_index, tc in enumerate(msg.tool_calls):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # assistant 消息已经带上了整批 tool_calls；超时退出前必须给
                # 当前和剩余的每个调用补 tool 结果，否则会话无法继续请求。
                for rest in msg.tool_calls[tc_index:]:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": rest.id,
                        "content": "（任务超过运行时间上限，这个工具调用已取消，未执行）",
                    })
                log_event({"event": "run_end", "run_id": run_id, "steps": step, "reason": "timeout"})
                return RunResult(
                    reply=f"这次任务超过 {MAX_RUN_SECONDS} 秒了，先停一下。",
                    steps=step,
                    reason="timeout",
                    prompt_tokens=total_prompt,
                    completion_tokens=total_completion,
                    latency_ms=round(total_latency, 1),
                    summary=summary,
                )
            start = time.perf_counter()
            ok, error = True, None
            pending: PendingToolAction | None = None
            if on_tool is not None:
                on_tool({
                    "event": "tool_start",
                    "step": step,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                })
            try:
                raw = tc.function.arguments or "{}"
                arguments = json.loads(raw)
                if not isinstance(arguments, dict):
                    raise InvalidArgumentError(
                        f"arguments 必须是一个 JSON 对象，你给的是 {type(arguments).__name__}"
                    )
                denied: ToolAuthorization | None = None
                allow_local_command = False
                if tool_gate is not None:
                    try:
                        decision = tool_gate(tc.function.name, arguments, tc.id)
                    except Exception as exc:
                        raise FatalToolError(
                            f"权限检查失败，未执行工具：{type(exc).__name__}: {exc}"
                        ) from exc
                    if isinstance(decision, PendingToolAction):
                        pending = decision
                    elif isinstance(decision, ToolAuthorization):
                        if decision.action == PolicyAction.ASK:
                            pending = PendingToolAction(
                                tool_name=tc.function.name,
                                arguments=arguments,
                                call_id=tc.id,
                                capabilities=decision.capabilities,
                                reason=decision.reason,
                            )
                        elif decision.action == PolicyAction.DENY:
                            denied = decision
                        elif decision.action != PolicyAction.ALLOW:
                            raise FatalToolError(f"未知权限动作：{decision.action!r}")
                        else:
                            # 只有交互式 gate 对内置 run_command 明确给出的窄授权才生效
                            # （wait / detach 两种模式共用）；能力级 allow（如 cap:execute）
                            # 或其它工具都不会走到本机执行。
                            allow_local_command = bool(decision.allow_local_command)
                    elif decision is not None:
                        raise TypeError(
                            "tool_gate 必须返回 ToolAuthorization、PendingToolAction 或 None"
                        )
                if pending is not None:
                    ok, error = False, "AwaitingApproval"
                    content = (
                        f"工具 {pending.tool_name} 需要用户批准后才能执行（尚未执行）："
                        f"{pending.reason}"
                    )
                elif denied is not None:
                    ok, error = False, f"PermissionDenied: {denied.reason}"
                    content = (
                        f"权限策略拒绝调用 {tc.function.name}：{denied.reason}。"
                        "请换一种不需要被禁止能力的办法，或向用户说明需要什么权限。"
                    )
                else:
                    if tc.function.name == "rag_search":
                        # 先清掉之前失败调用可能留下的残留诊断，避免张冠李戴
                        from muse.tools.rag import take_retrieval_diagnostics

                        take_retrieval_diagnostics()
                    with run_command_authorization(
                        allow_local_command and tc.function.name in LOCAL_COMMAND_TOOLS
                    ):
                        content = str(run_tool(
                            tc.function.name,
                            arguments,
                            timeout=remaining,
                            cancel_event=cancel_event,
                        ))
            except json.JSONDecodeError as exc:
                ok, error = False, f"JSONDecodeError: {exc}"
                content = (
                    f"你的 arguments 不是合法 JSON：{exc.msg} (第 {exc.pos} 个字符处)"
                    "请重新生成完整的 JSON 对象：所有键和字符串用双引号，不要写注释"
                    "不要用单引号，不要有尾部逗号"
                )
            except InvalidArgumentError as exc:
                ok, error = False, f"InvalidArgumentError: {exc}"
                content = f"参数错误：{exc}。请修正参数后重新调用。"
            except RetryableToolError as exc:
                ok, error = False, f"RetryableToolError: {exc}"
                content = f"工具暂时不可用：{exc}。可以重试。"
            except FatalToolError as exc:
                ok, error = False, f"FatalToolError: {exc}"
                content = f"工具无法使用：{exc}。换个办法。"
            except Exception as exc:
                ok, error = False, f"{type(exc).__name__}: {exc}"
                content = f"工具内部错误：{error}"

            tool_latency_ms = round((time.perf_counter() - start) * 1000, 1)
            log_event({
                "event": "tool_call",
                "run_id": run_id,
                "step": step,
                "call_id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,
                "ok": ok,
                "error": error,
                "latency_ms": tool_latency_ms,
            })
            if tc.function.name == "rag_search":
                from muse.tools.rag import take_retrieval_diagnostics

                diagnostics = take_retrieval_diagnostics() if ok else []
                for diag in diagnostics:
                    diag = {**diag, "call_id": tc.id, "step": step}
                    retrievals.append(diag)
                    log_event({
                        "event": "rag_retrieval",
                        "run_id": run_id,
                        "step": step,
                        "call_id": tc.id,
                        **diag,
                    })
            if on_tool is not None:
                on_tool({
                    "event": "tool_end",
                    "step": step,
                    "name": tc.function.name,
                    "ok": ok,
                    "error": error,
                    "content": content,
                    "latency_ms": tool_latency_ms,
                })

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": content
            })
            if pending is not None:
                # assistant 消息里可能有多个 tool_calls。暂停时必须给未执行的
                # 每个调用都补一条 tool 消息，否则恢复后的对话不满足 API 约束。
                for rest in msg.tool_calls[tc_index + 1:]:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": rest.id,
                        "content": "（任务正在等待用户审批，这个工具调用尚未执行）",
                    })
                log_event({
                    "event": "awaiting_approval",
                    "run_id": run_id,
                    "step": step,
                    "call_id": tc.id,
                    "name": pending.tool_name,
                    "reason": pending.reason,
                })
                return RunResult(
                    reply=f"工具 {pending.tool_name} 需要你的批准后才能继续。",
                    steps=step,
                    reason="awaiting_approval",
                    prompt_tokens=total_prompt,
                    completion_tokens=total_completion,
                    latency_ms=round(total_latency, 1),
                    summary=summary,
                    pending_actions=[pending],
                )

    log_event({"event": "run_end", "run_id": run_id, "steps": MAX_STEPS, "reason": "max_steps"})
    return RunResult(
        reply=f"没能在{MAX_STEPS}步内完成任务",
        steps=MAX_STEPS,
        reason="max_steps",
        prompt_tokens=total_prompt,
        completion_tokens=total_completion,
        latency_ms=round(total_latency,1),
        summary=summary,
    )
