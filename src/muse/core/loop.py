"""Agent Loop：ReAct模式"""

import json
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
from muse.core.tool import get_specs, run_tool
from muse.core.trace import log_event
from muse.llm import client


RunReason = Literal["final_answer", "max_steps", "budget_exceeded", "timeout", "error"]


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
) -> RunResult:
    """跑一轮 agent；返回的 RunResult 带 run_id 和本次所有 RAG 检索诊断。"""
    run_id = uuid.uuid4().hex[:8]
    retrievals: list[dict[str, Any]] = []
    result = _run_agent(
        messages,
        summary=summary,
        on_token=on_token,
        on_reasoning=on_reasoning,
        on_tool=on_tool,
        run_id=run_id,
        retrievals=retrievals,
    )
    result.run_id = run_id
    result.retrievals = retrievals
    return result


def _run_agent(
    messages: list[dict[str, Any]],
    summary: str = "",
    on_token: Callable[[str], None] | None = None,
    on_reasoning: Callable[[str], None] | None = None,
    on_tool: Callable[[dict[str, Any]], None] | None = None,
    run_id: str = "",
    retrievals: list[dict[str, Any]] | None = None,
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
    deadline = time.monotonic() + MAX_RUN_SECONDS
    total_prompt, total_completion, total_latency = 0, 0, 0.0
    log_event({"event": "run_start", "run_id": run_id, "history_len": len(messages)})
    last_signature: tuple | None = None
    repeat_count = 0
    for step in range(1,MAX_STEPS+1):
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
            emitted = False
            stream_done = False

            def _emit(text: str) -> None:
                if on_token is None:
                    return
                nonlocal emitted
                emitted = True
                on_token(text)

            def _emit_reasoning(text: str) -> None:
                # 思考已经开始展示，断线重试会重复打印，因此同样视为已输出
                nonlocal emitted
                if on_reasoning is None:
                    return
                emitted = True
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
                time.sleep(backoff)
        latency_ms = round((time.perf_counter()-start)*1000, 1)

        total_latency += latency_ms
        if usage:
            total_prompt += usage.prompt_tokens
            total_completion += usage.completion_tokens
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

        for tc in msg.tool_calls:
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
            ok, error = True, None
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
                if tc.function.name == "rag_search":
                    # 先清掉之前失败调用可能留下的残留诊断，避免张冠李戴
                    from muse.tools.rag import take_retrieval_diagnostics

                    take_retrieval_diagnostics()
                content = str(run_tool(
                    tc.function.name, arguments, timeout=min(TOOL_TIMEOUT, remaining)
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
