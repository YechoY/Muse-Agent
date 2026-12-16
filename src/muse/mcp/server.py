"""最小 MCP server：stdio + JSON-RPC 2.0

协议三段式：
  1) initialize            握手，告诉客户端我支持哪些能力
  2) tools/list            列出我提供的工具，每个带 inputSchema
  3) tools/call            调用某个工具，返回 content 数组

本文件可以独立运行：python server.py
"""

import json
import sys
from typing import Any

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "count_text",
        "description": "统计一段文本的字符数、单词数和行数",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "要统计的文本"}
            },
            "required": ["text"],
        },
    }
]


def count_text(text: str) -> str:
    chars = len(text)
    words = len(text.split())
    lines = len(text.splitlines())
    return f"字符 {chars}，单词 {words}，行 {lines}"


def _ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle(req: dict[str, Any]) -> dict[str, Any] | None:
    method = req.get("method")
    req_id = req.get("id")

    if method == "initialize":
        return _ok(req_id, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "muse-count", "version": "0.1.0"},
        })

    # 通知类消息没有 id，按协议不回包
    if method == "notifications/initialized":
        return None

    if method == "tools/list":
        return _ok(req_id, {"tools": TOOLS})

    if method == "tools/call":
        params = req.get("params") or {}
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name != "count_text":
            return _err(req_id, -32602, f"未知工具：{name}")
        try:
            text = str(arguments.get("text", ""))
            return _ok(req_id, {"content": [{"type": "text", "text": count_text(text)}]})
        except Exception as exc:
            return _ok(req_id, {
                "content": [{"type": "text", "text": f"工具执行失败：{exc}"}],
                "isError": True,
            })

    return _err(req_id, -32601, f"不支持的方法：{method}")


def main() -> None:
    # Windows 子进程默认可能是 cp936；协议要求 UTF-8，显式固定编码
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        resp = handle(req)
        if resp is None:
            continue

        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
