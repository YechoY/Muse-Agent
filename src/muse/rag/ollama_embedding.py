"""可选的本地 Ollama embedding 兼容实现（默认不启用，由 RAG_EMBEDDING_PROVIDER=ollama 切换）"""

import json
import urllib.request

from muse.config import RAG_HTTP_TIMEOUT, RAG_OLLAMA_MODEL, RAG_OLLAMA_URL


def embed_texts(texts: list[str]) -> list[list[float]]:
    """调用本机 Ollama /api/embed 接口"""
    url = RAG_OLLAMA_URL.rstrip("/") + "/api/embed"
    body = json.dumps({"model": RAG_OLLAMA_MODEL, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=RAG_HTTP_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [list(map(float, vec)) for vec in data["embeddings"]]
