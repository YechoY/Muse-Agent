"""对话压缩：把被裁掉的历史变成一段要点

单独成文件：这里要调模型（有 IO），而 context.py 是纯函数。
混在一起，context 的所有测试都得 mock 网络。
"""

from typing import Any

from muse.config import COMPRESS_INPUT_CHARS, LLM_MODEL
from muse.core.trace import log_event
from muse.llm import client

_SYSTEM_PROMPT = """你是一个对话压缩器。把用户给你的历史对话压成要点。

必须保留：
- 用户提出的目标和约束（包括具体的路径、数字、格式要求）
- 已经执行过的动作和结果（调了哪个工具、拿到了什么关键信息）
- 还没有完成的事

必须丢弃：
- 寒暄和客套
- 失败尝试的具体过程（只保留"这条路不通"这个结论）
- 重复出现的内容

输出纯文本，不要 Markdown，不要标题，不超过 300 字。"""

def render(messages: list[dict[str, Any]]) -> str:
    """把消息列表拍平成纯文本，喂给压缩模型"""
    lines: list[str] = []
    for m in messages:
        role = m["role"]
        content = m.get("content") or ""
        if role == "user":
            lines.append(f"用户：{content}")
        elif role == "assistant":
            calls = m.get("tool_calls") or []
            if calls:
                names = "、".join(c["function"]["name"] for c in calls)
                lines.append(f"助手调用了工具：{names}")
            elif content:
                lines.append(f"助手：{content}")
        elif role == "tool":
            lines.append(f"工具返回：{content}")

    return "\n".join(lines)


def compress(messages: list[dict[str, Any]]) -> str | None:
    """把历史压成要点。失败返回 None，调用方负责降级"""
    if not messages:
        return None

    text = render(messages)
    if len(text) > COMPRESS_INPUT_CHARS:
        text = text[-COMPRESS_INPUT_CHARS:]

    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": text}
            ]
        )
        summary = (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        log_event({"event": "compress_error", "error": f"{type(exc).__name__}: {exc}"})
        return None

    return summary or None

