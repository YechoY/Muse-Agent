"""测试脚手架：假模型

loop.py 里的 client 是模块级变量，把它换掉，整个循环就能在毫秒内、不联网、可断言地跑完。
"""

import json
from types import SimpleNamespace
from typing import Any

import pytest


def make_tool_call(
    name: str,
    arguments: dict[str, Any] | None = None,
    call_id: str = "call_1",
    raw_arguments: str | None = None,
) -> SimpleNamespace:
    """造一个和 OpenAI 返回结构一致的 tool_call

    raw_arguments 用来直接塞原始字符串，模拟模型吐出坏 JSON 或空串
    """
    raw = raw_arguments if raw_arguments is not None else json.dumps(arguments or {})
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=raw),
    )


def make_response(
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> SimpleNamespace:
    """造一个和 OpenAI 返回结构一致的响应"""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class FakeClient:
    """按顺序吐出预设响应；元素是 Exception 时直接抛，用来测错误路径

    响应列表只剩一个时会一直重复最后一个，方便模拟"模型卡住不动"。
    """

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    @property
    def chat(self) -> SimpleNamespace:
        return SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch):
    """用法：fake = fake_llm([make_response(...), make_response(...)])"""
    def _install(responses: list[Any]) -> FakeClient:
        fake = FakeClient(responses)
        monkeypatch.setattr("muse.core.loop.client", fake)
        return fake

    return _install