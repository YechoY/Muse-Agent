"""流式响应解析：把 OpenAI 兼容接口的 SSE chunk 拼成与非流式响应同形的对象。

只做「协议解析」，不碰重试、预算、日志——那些仍在 loop.py 里，保持流式/非流式
两条路径共用同一套护栏。流式模式只在调用方提供了 on_token 回调时启用。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable


class _ToolCallBuilder:
    def __init__(self, index: int) -> None:
        self.index = index
        self.id: str = ""
        self.name: str = ""
        self.arguments: str = ""


def collect_stream(
    stream: Any,
    on_token: Callable[[str], None] | None = None,
    on_reasoning: Callable[[str], None] | None = None,
):
    """消费流式响应，返回 (message, usage)。

    message 与非流式响应里的 choices[0].message 同形：
    - content: 拼接后的完整文本（没有文本时为 None）
    - reasoning_content: 拼接后的思考文本（没有思考时为 None）
    - tool_calls: [{id, type, function: {name, arguments}}]，按 index 累加增量
    每个文本增量会立刻交给 on_token；思考增量（reasoning_content）交给 on_reasoning；
    tool_calls 的 arguments 增量不回调。
    """
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    builders: dict[int, _ToolCallBuilder] = {}
    usage: Any = None

    try:
        for chunk in stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage = chunk_usage
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                # 像 OpenAI 那样 usage 单独放在一个 choices=[] 的尾包里
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue
            text = getattr(delta, "content", None)
            if text:
                content_parts.append(text)
                if on_token is not None:
                    on_token(text)
            # 思考内容：Qwen/DeepSeek 等走 reasoning_content；有的网关叫 reasoning。
            # 只用于展示和观测，不进 messages，也不回传给模型。
            reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if reasoning:
                reasoning_parts.append(reasoning)
                if on_reasoning is not None:
                    on_reasoning(reasoning)
            for tc in getattr(delta, "tool_calls", None) or []:
                index = getattr(tc, "index", 0) or 0
                builder = builders.setdefault(index, _ToolCallBuilder(index))
                tc_id = getattr(tc, "id", None)
                if tc_id and not builder.id:
                    builder.id = tc_id
                fn = getattr(tc, "function", None)
                if fn is not None:
                    name = getattr(fn, "name", None)
                    if name and not builder.name:
                        builder.name = name
                    args = getattr(fn, "arguments", None)
                    if args:
                        builder.arguments += args
    finally:
        # 流可能被取消/异常中断而没有消费完；显式关闭底层连接。
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    tool_calls = [
        SimpleNamespace(
            id=b.id,
            type="function",
            function=SimpleNamespace(name=b.name, arguments=b.arguments),
        )
        for _, b in sorted(builders.items())
    ] or None
    message = SimpleNamespace(
        content="".join(content_parts) if content_parts else None,
        reasoning_content="".join(reasoning_parts) if reasoning_parts else None,
        tool_calls=tool_calls,
    )
    return message, usage
