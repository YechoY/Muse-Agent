"""MCP client（stdio transport）：拉起子进程，用换行分隔的 JSON-RPC 2.0 对话。

只实现做 agent 工具调用需要的最小面：initialize / tools/list / tools/call。

可靠性约定：
- 每个请求带自增 id，由后台读取线程按 id 分发到等待者，所以可以并发请求、
  也不会出现「A 的请求把 B 的回包吃掉」的问题；
- 读 stdout / 收 stderr 各有一个后台线程，所以请求可以设超时；
- 进程意外退出时，所有等待者立刻失败并带上 stderr 末尾几行，而不是永久阻塞；
- close() 幂等：关 stdin → 等退出 → terminate → kill。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

SERVER_SCRIPT = Path(__file__).with_name("server.py")

PROTOCOL_VERSION = "2024-11-05"


class MCPError(RuntimeError):
    """MCP 协议层错误（server 返回了 error）"""


class MCPConnectionError(MCPError):
    """连不上 / 连接中断（进程退出、管道断开）"""


class MCPTimeoutError(MCPError):
    """请求在 timeout 内没有回包"""


class MCPToolError(MCPError):
    """tools/call 正常回包，但 isError=true（工具执行失败）"""


class MCPClient:
    def __init__(
        self,
        command: list[str] | None = None,
        *,
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout: float = 15.0,
        stderr_lines: int = 20,
    ) -> None:
        self.timeout = timeout
        child_env = dict(os.environ if env is None else env)
        child_env.setdefault("PYTHONIOENCODING", "utf-8")
        self._proc = subprocess.Popen(
            command or [sys.executable, "-m", "muse.mcp.server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=child_env,
            cwd=str(cwd) if cwd else None,
        )
        self._next_id = 0
        self._write_lock = threading.Lock()
        self._cond = threading.Condition()
        self._pending: dict[int, dict[str, Any] | None] = {}
        self._closed = False
        self._eof = False
        self._stderr: deque[str] = deque(maxlen=stderr_lines)
        self._reader = threading.Thread(target=self._pump_stdout, name="mcp-stdout", daemon=True)
        self._err_reader = threading.Thread(target=self._pump_stderr, name="mcp-stderr", daemon=True)
        self._reader.start()
        self._err_reader.start()

    # ---------- 后台读取 ----------
    def _pump_stdout(self) -> None:
        assert self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    # server 往 stdout 打了非协议内容：不能当成回包，记下来便于排查
                    self._stderr.append(f"[非 JSON 输出] {line[:200]}")
                    continue
                if not isinstance(message, dict):
                    continue
                if self._is_response(message):
                    req_id = message.get("id")
                    with self._cond:
                        if req_id in self._pending:
                            self._pending[req_id] = message
                            self._cond.notify_all()
                    continue
                if "method" in message and message.get("id") is not None:
                    # 服务端主动发来的请求：本客户端不提供任何能力，按协议回错误
                    self._reply_method_not_found(message)
                # 通知（没有 id）和未知消息直接忽略
        except Exception:  # noqa: BLE001 - 管道被关闭等，按 EOF 处理
            pass
        finally:
            with self._cond:
                self._eof = True
                self._pending.clear()
                self._cond.notify_all()

    @staticmethod
    def _is_response(message: dict[str, Any]) -> bool:
        """有 id 且没有 method 的是响应（result 或 error）"""
        return "id" in message and "method" not in message

    def _pump_stderr(self) -> None:
        assert self._proc.stderr is not None
        try:
            for line in self._proc.stderr:
                line = line.rstrip()
                if line:
                    self._stderr.append(line[:500])
        except Exception:  # noqa: BLE001
            pass

    def stderr_tail(self, n: int = 5) -> str:
        lines = list(self._stderr)[-n:]
        return "\n".join(lines)

    # ---------- 生命周期 ----------
    def __enter__(self) -> "MCPClient":
        self.initialize()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._closed and self._proc.poll() is not None:
            return
        proc = self._proc
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
        self._closed = True
        with self._cond:
            self._eof = True
            self._pending.clear()
            self._cond.notify_all()

    # ---------- JSON-RPC ----------
    def _send(self, payload: dict[str, Any]) -> None:
        if self._closed:
            raise MCPConnectionError("MCP 连接已关闭")
        assert self._proc.stdin is not None
        with self._write_lock:
            try:
                self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
            except (OSError, ValueError) as exc:
                raise MCPConnectionError(f"MCP server 已退出：{self._exit_detail()}") from exc

    def _exit_detail(self) -> str:
        code = self._proc.poll()
        tail = self.stderr_tail()
        detail = f"退出码 {code}" if code is not None else "管道已断开"
        return f"{detail}；stderr：{tail}" if tail else detail

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """通知没有 id，也不等回包"""
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._send(payload)

    def request(
        self, method: str, params: dict[str, Any] | None = None, *, timeout: float | None = None
    ) -> Any:
        """发一个请求并等它对应的回包（结果按 id 分发，可并发调用）"""
        limit = self.timeout if timeout is None else timeout
        deadline = time.monotonic() + max(0.0, limit)

        with self._cond:
            if self._eof:
                raise MCPConnectionError(f"MCP server 已退出：{self._exit_detail()}")
            self._next_id += 1
            req_id = self._next_id
            self._pending[req_id] = None
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        try:
            self._send(payload)
        except Exception:
            with self._cond:
                self._pending.pop(req_id, None)
            raise

        with self._cond:
            while True:
                message = self._pending.get(req_id)
                if message is not None:
                    break
                if self._eof or req_id not in self._pending:
                    raise MCPConnectionError(f"MCP server 意外退出：{self._exit_detail()}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._pending.pop(req_id, None)
                    raise MCPTimeoutError(f"MCP 请求 {method} 超过 {limit:.1f}s 没有回包")
                self._cond.wait(timeout=remaining)
            self._pending.pop(req_id, None)
        if "error" in message:
            err = message["error"] or {}
            raise MCPError(f"MCP 错误（{method}）：{err.get('code')} {err.get('message')}")
        return message.get("result")

    def _reply_method_not_found(self, msg: dict[str, Any]) -> None:
        try:
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": msg.get("id"),
                    "error": {"code": -32601, "message": f"客户端不支持：{msg.get('method')}"},
                }
            )
        except MCPError:
            pass

    # ---------- MCP 方法 ----------
    def initialize(self) -> dict[str, Any]:
        result = self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "muse", "version": "0.1.0"},
            },
        )
        self.notify("notifications/initialized")
        return result or {}

    def list_tools(self) -> list[dict[str, Any]]:
        """tools/list，跟随 nextCursor 翻页"""
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(50):
            params = {"cursor": cursor} if cursor else None
            result = self.request("tools/list", params) or {}
            tools.extend(t for t in result.get("tools", []) if isinstance(t, dict) and t.get("name"))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = self.request("tools/call", {"name": name, "arguments": arguments}) or {}
        blocks = result.get("content", [])
        parts: list[str] = []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                parts.append(str(block.get("text", "")))
            elif kind == "resource":
                resource = block.get("resource") or {}
                text = resource.get("text")
                parts.append(
                    str(text)
                    if text is not None
                    else f"[资源 {resource.get('uri', '?')} 未内联文本]"
                )
            else:
                # 图片/音频等二进制内容不塞进文本上下文，只告诉模型「有但没展开」
                size = len(str(block.get("data", "")))
                parts.append(f"[{kind} 内容 {block.get('mimeType', '?')}，{size} 字符未展开]")
        text = "\n".join(parts)
        if result.get("isError"):
            raise MCPToolError(text or f"MCP 工具 {name} 返回 isError")
        if not text and result.get("structuredContent") is not None:
            text = json.dumps(result["structuredContent"], ensure_ascii=False)
        return text
