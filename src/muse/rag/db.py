"""ChromaDB 访问层：集合里存 chunks、向量和元数据，支持多知识库（collection）。"""

from typing import Any

import chromadb
from chromadb.errors import NotFoundError

from muse.config import RAG_CHROMA_DIR, RAG_COLLECTION

_client: Any = None
_collections: dict[str, Any] = {}


def _get_client():
    """懒加载 PersistentClient（一个进程一个）"""
    global _client
    if _client is None:
        RAG_CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(RAG_CHROMA_DIR))
    return _client


def resolve_collection(name: str | None = None) -> str:
    """collection 为空时回落到配置的默认知识库"""
    return (name or RAG_COLLECTION).strip()


def get_collection(name: str | None = None):
    """按名字取集合；不存在才创建（cosine 空间）。已有集合原样返回，不改它的元数据。"""
    resolved = resolve_collection(name)
    if resolved not in _collections:
        client = _get_client()
        try:
            _collections[resolved] = client.get_collection(resolved)
        except NotFoundError:
            _collections[resolved] = client.get_or_create_collection(
                name=resolved, metadata={"hnsw:space": "cosine"}
            )
    return _collections[resolved]


def list_collections() -> list[dict[str, Any]]:
    """列出所有知识库：名称 + chunks 数"""
    return [
        {"name": c.name, "count": c.count()}
        for c in _get_client().list_collections()
    ]


def delete_collection(name: str) -> bool:
    """删除一个知识库；不存在返回 False"""
    resolved = resolve_collection(name)
    try:
        _get_client().delete_collection(resolved)
    except NotFoundError:
        return False
    _collections.pop(resolved, None)
    return True


def reset_cache() -> None:
    """测试用：丢弃缓存的客户端（切换目录后重新连接）"""
    global _client
    _client = None
    _collections.clear()
