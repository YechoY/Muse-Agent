"""MCP 客户端插件：stdio 握手、工具发现、命名空间注册、失败隔离与卸载清理。"""

from __future__ import annotations

import os
import shutil
import sys
import uuid
from pathlib import Path

import pytest

import muse.core.loop  # noqa: F401  确保内置工具已注册
from muse.core import tool as tool_mod
from muse.core.errors import InvalidArgumentError
from muse.core.plugins import PluginLoader, PluginManifest
from muse.mcp.client import (
    MCPClient,
    MCPConnectionError,
    MCPError,
    MCPTimeoutError,
)
from muse.tools.mcp_bridge import qualify_name

REPO = Path(__file__).resolve().parents[1]
PLUGIN_MCP = REPO / "plugins" / "mcp_client"
SERVER = [sys.executable, "-m", "muse.mcp.server"]


@pytest.fixture
def workdir():
    """和 test_config_and_provider 一样：临时目录建在 tests/ 下，不用系统 temp"""
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    tmp = base / uuid.uuid4().hex
    tmp.mkdir()
    try:
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


@pytest.fixture
def load_mcp(workdir):
    """用真实插件目录 + 临时 settings 加载 mcp_client，测试结束卸载并清掉残留工具。"""
    loaders: list[PluginLoader] = []

    def _load(servers: list[dict], **settings) -> PluginLoader:
        manifest = PluginManifest.load(PLUGIN_MCP / "plugin.yaml")
        manifest.settings = {**manifest.settings, "servers": servers, **settings}
        loader = PluginLoader([workdir], {"mcp_client": manifest.settings})
        loaders.append(loader)
        loader.load(manifest)
        return loader

    yield _load
    for loader in loaders:
        loader.unload_all()
        for name in [n for n in list(tool_mod._tools) if n.startswith("t_")]:
            tool_mod.unregister_tool(name)


def _server(name: str, **kw) -> dict:
    return {"name": name, "command": SERVER, **kw}


# ---------- 协议客户端 ----------


def test_client_handshake_list_and_call():
    with MCPClient(SERVER, timeout=10) as client:
        tools = client.list_tools()
        names = {t["name"] for t in tools}
        assert "count_text" in names
        result = client.call_tool("count_text", {"text": "hello world"})
        assert "11" in result  # 字符数


def test_client_error_on_unknown_tool():
    with MCPClient(SERVER, timeout=10) as client:
        # 协议层错误（server 返回 JSON-RPC error）与「工具执行失败」（isError=true）区分开
        with pytest.raises(MCPError):
            client.call_tool("nope_not_a_tool", {})


def test_client_connection_error_has_stderr():
    client = MCPClient(
        [sys.executable, "-c", "import sys; print('boom-detail', file=sys.stderr); sys.exit(3)"],
        timeout=10,
    )
    try:
        with pytest.raises(MCPConnectionError) as exc:
            client.initialize()
        assert "boom-detail" in str(exc.value) or "意外退出" in str(exc.value)
    finally:
        client.close()


def test_client_timeout():
    client = MCPClient(
        [sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5
    )
    try:
        with pytest.raises(MCPTimeoutError):
            client.request("initialize", {})
    finally:
        client.close()


def test_client_request_matches_id_even_with_notifications():
    """server 先推一条通知/服务端请求，再回请求结果，客户端不能把前者当回包"""
    script = (
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if 'id' not in req: continue\n"
        "    print(json.dumps({'jsonrpc':'2.0','method':'notifications/progress','params':{}}), flush=True)\n"
        "    print(json.dumps({'jsonrpc':'2.0','id': 999, 'method':'sampling/createMessage','params':{}}), flush=True)\n"
        "    print(json.dumps({'jsonrpc':'2.0','id': req['id'], 'result': {'ok': True}}), flush=True)\n"
    )
    client = MCPClient([sys.executable, "-c", script], timeout=5)
    try:
        assert client.request("initialize", {}) == {"ok": True}
    finally:
        client.close()


# ---------- 插件接线：MCP 客户端就是一个普通插件 ----------


def test_plugin_registers_namespaced_tools(load_mcp):
    loader = load_mcp([_server("t_srv", timeout_seconds=10)])
    row = loader.summary()[0]
    assert row["error"] == ""
    assert row["warnings"] == []
    assert row["tools"] == ["t_srv__count_text"]
    assert tool_mod.has_tool("t_srv__count_text")
    assert tool_mod.run_tool("t_srv__count_text", {"text": "abc def"})  # 不抛
    # 参数缺失走正常的 InvalidArgumentError
    with pytest.raises(InvalidArgumentError):
        tool_mod.run_tool("t_srv__count_text", {})


def test_plugin_bad_server_is_isolated(load_mcp):
    loader = load_mcp(
        [
            _server("t_srv", timeout_seconds=10),
            {"name": "t_bad", "command": [sys.executable, "-m", "nope.nope"]},
        ]
    )
    row = loader.summary()[0]
    # 坏 server 只记 warning，不影响同一个插件里其他 server 的工具
    assert row["error"] == ""
    assert row["tools"] == ["t_srv__count_text"]
    assert any("t_bad" in w for w in row["warnings"])
    assert not any(n.startswith("t_bad__") for n in tool_mod._tools)
    assert tool_mod.has_tool("t_srv__count_text")


def test_plugin_good_server_survives_bad_entry(load_mcp):
    """配置校验阶段坏一项不会中断整个插件：坏项只记 warning，好 server 正常注册。"""
    loader = load_mcp(
        [
            {"name": "bad name", "command": ["x"]},
            _server("t_srv", timeout_seconds=10),
        ]
    )
    row = loader.summary()[0]
    assert row["error"] == ""
    assert row["tools"] == ["t_srv__count_text"]
    assert any("servers[0]" in w for w in row["warnings"])


def test_plugin_duplicate_name_skipped(load_mcp):
    loader = load_mcp([_server("t_srv", timeout_seconds=10), _server("t_srv", timeout_seconds=10)])
    row = loader.summary()[0]
    assert row["error"] == ""
    assert row["tools"] == ["t_srv__count_text"]
    assert any("重复" in w for w in row["warnings"])


def test_plugin_disabled_server_does_nothing(load_mcp):
    loader = load_mcp([_server("t_off", enabled=False)])
    row = loader.summary()[0]
    assert row["error"] == ""  # 空工具插件：allow_empty_tools 让它正常加载
    assert row["tools"] == []
    assert not any(n.startswith("t_off__") for n in tool_mod._tools)


def test_plugin_unload_removes_tools(load_mcp):
    loader = load_mcp([_server("t_srv", timeout_seconds=10)])
    assert tool_mod.has_tool("t_srv__count_text")
    assert loader.unload("mcp_client") is True
    assert not tool_mod.has_tool("t_srv__count_text")
    assert loader.unload("mcp_client") is False


def test_plugin_timeout_is_isolated(load_mcp):
    script = "import sys, time; time.sleep(30)"
    loader = load_mcp(
        [
            _server("t_srv", timeout_seconds=10),
            {"name": "t_slow", "command": [sys.executable, "-c", script], "timeout_seconds": 1},
        ]
    )
    row = loader.summary()[0]
    assert row["error"] == ""
    assert row["tools"] == ["t_srv__count_text"]
    assert any("t_slow" in w for w in row["warnings"])
    assert not any(n.startswith("t_slow__") for n in tool_mod._tools)
    assert tool_mod.has_tool("t_srv__count_text")


def test_qualify_name_sanitizes():
    assert qualify_name("weather", "get.forecast") == "weather__get_forecast"
    assert qualify_name("t_srv", "count_text") == "t_srv__count_text"


def test_env_expansion(load_mcp, monkeypatch):
    monkeypatch.setenv("MUSE_TEST_MCP_TOKEN", "secret-token")
    load_mcp([])
    module = sys.modules["muse_plugin_mcp_client_plugin"]
    assert module._expand_env("${MUSE_TEST_MCP_TOKEN}") == "secret-token"
    assert module._expand_env("literal") == "literal"
    assert module._expand_env("${NOT_SET_VAR_XYZ}") == ""
    env = module._server_env(
        {"MUSE_TEST_TOKEN": "${MUSE_TEST_MCP_TOKEN}", "MUSE_TEST_LITERAL": "plain"}
    )
    assert env["MUSE_TEST_TOKEN"] == "secret-token"
    assert env["MUSE_TEST_LITERAL"] == "plain"


def test_server_env_does_not_leak_host_secrets(load_mcp, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "rag-should-not-leak")
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    load_mcp([])
    module = sys.modules["muse_plugin_mcp_client_plugin"]
    env = module._server_env({})
    assert "LLM_API_KEY" not in env
    assert "RAG_EMBEDDING_API_KEY" not in env
    assert env.get("PATH") == os.environ.get("PATH", "")


def test_unset_env_var_triggers_warning():
    module = sys.modules.get("muse_plugin_mcp_client_plugin")
    if module is None:
        pytest.skip("plugin module not loaded yet")
    warnings: list[str] = []
    env = module._server_env(
        {"MUSE_TEST_TOKEN": "${NOT_SET_VAR_XYZ}"}, warn=warnings.append
    )
    assert env["MUSE_TEST_TOKEN"] == ""
    assert any("NOT_SET_VAR_XYZ" in w for w in warnings)


def test_plugin_env_reads_without_polluting(workdir, monkeypatch):
    (workdir / ".env").write_text("MUSE_PLUGIN_TEST=from-plugin\n", encoding="utf-8")
    module = sys.modules.get("muse_plugin_mcp_client_plugin")
    if module is None:
        pytest.skip("plugin module not loaded yet")
    monkeypatch.delenv("MUSE_PLUGIN_TEST", raising=False)
    values = module._plugin_env(workdir)
    assert values["MUSE_PLUGIN_TEST"] == "from-plugin"
    assert "MUSE_PLUGIN_TEST" not in os.environ
    sources = {"MUSE_PLUGIN_TEST": "from-host", **values}
    env = module._server_env({"X": "${MUSE_PLUGIN_TEST}"}, sources=sources)
    assert env["X"] == "from-plugin"
