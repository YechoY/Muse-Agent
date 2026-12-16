"""云端 embedding / rerank 客户端封装

- embedding 走 OpenAI 兼容的 /embeddings（配置项来自 .env）
- rerank 走 DashScope 风格 /api/v1/services/rerank/text-rerank/text-rerank
- 两个函数都不捕获异常：由上层决定降级还是报错
"""

import json
import urllib.error
import urllib.request

from openai import OpenAI

from muse.config import (
    RAG_EMBEDDING_API_KEY,
    RAG_EMBEDDING_BASE_URL,
    RAG_EMBEDDING_MODEL,
    RAG_HTTP_TIMEOUT,
    RAG_RERANK_API_KEY,
    RAG_RERANK_BASE_URL,
    RAG_RERANK_MODEL,
)


class RAGConfigError(RuntimeError):
    """缺少必要配置"""


def embed_texts(texts: list[str]) -> list[list[float]]:
    """调用云端 OpenAI 兼容 embedding 接口"""
    if not RAG_EMBEDDING_BASE_URL or not RAG_EMBEDDING_API_KEY:
        raise RAGConfigError("缺少 RAG_EMBEDDING_BASE_URL / RAG_EMBEDDING_API_KEY")
    client = OpenAI(
        api_key=RAG_EMBEDDING_API_KEY,
        base_url=RAG_EMBEDDING_BASE_URL,
        timeout=RAG_HTTP_TIMEOUT,
    )
    resp = client.embeddings.create(model=RAG_EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in resp.data]


def rerank_cloud(query: str, documents: list[str], top_n: int) -> list[tuple[float, int]]:
    """云端 rerank，返回 [(分数, 原下标)] 降序。

    使用 DashScope 的 text-rerank 协议（与 OpenAI embedding 接口不共享路径）。
    """
    if not RAG_RERANK_BASE_URL or not RAG_RERANK_API_KEY:
        raise RAGConfigError("缺少 RAG_RERANK_BASE_URL / RAG_RERANK_API_KEY")
    body = json.dumps({
        "model": RAG_RERANK_MODEL,
        "input": {"query": query, "documents": documents},
        "parameters": {"top_n": top_n},
    }).encode("utf-8")
    req = urllib.request.Request(
        RAG_RERANK_BASE_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {RAG_RERANK_API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=RAG_HTTP_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    results = (data.get("output") or {}).get("results") or []
    return [
        (float(item["relevance_score"]), int(item["index"]))
        for item in results
        if "index" in item and "relevance_score" in item
    ]
