"""工具注册与 schema 自动生成"""

import time

import pytest
from conftest import make_response  # noqa: F401  保证 conftest 被加载

from muse.core.errors import FatalToolError, RetryableToolError
from muse.core.tool import get_func, get_specs, run_tool, tool


def test_spec_generated_from_signature_and_docstring():
    """类型注解推 type，默认值推 required，docstring 首行推 description"""

    @tool
    def demo_add(a: int, b: int = 1) -> int:
        """把两个数相加"""
        return a + b

    specs = {s["function"]["name"]: s["function"] for s in get_specs()}
    spec = specs["demo_add"]

    assert spec["description"] == "把两个数相加"
    assert spec["parameters"]["properties"]["a"]["type"] == "integer"
    assert spec["parameters"]["properties"]["b"]["type"] == "integer"
    assert spec["parameters"]["required"] == ["a"]


def test_registered_func_is_callable():
    """注册之后能按名字取回原函数"""

    @tool
    def demo_echo(text: str) -> str:
        """原样返回"""
        return text

    assert get_func("demo_echo")("hi") == "hi"


def test_unknown_tool_raises_key_error():
    """调不存在的工具要抛 KeyError，由循环层兜住"""
    with pytest.raises(KeyError):
        get_func("这个工具不存在")


def test_read_tool_timeout_is_retryable(monkeypatch: pytest.MonkeyPatch):
    """读工具超时：抛 RetryableToolError，模型可以换个办法再试"""

    @tool
    def demo_slow_read() -> str:
        """一个很慢的读工具"""
        time.sleep(0.3)
        return "ok"

    monkeypatch.setattr("muse.core.tool.TOOL_TIMEOUT", 0.05)

    with pytest.raises(RetryableToolError):
        run_tool("demo_slow_read", {})


def test_write_tool_timeout_is_fatal(monkeypatch: pytest.MonkeyPatch):
    """写工具超时：抛 FatalToolError，因为状态未知，禁止重试"""

    @tool(retry_safe=False)
    def demo_slow_write() -> str:
        """一个很慢的写工具"""
        time.sleep(0.3)
        return "ok"

    monkeypatch.setattr("muse.core.tool.TOOL_TIMEOUT", 0.05)

    with pytest.raises(FatalToolError):
        run_tool("demo_slow_write", {})