"""稀疏检索：jieba 分词 + BM25Okapi，从同一个 Chroma collection 取文档。

索引按「知识库名 + 条数」做进程级缓存：语料没变就不重复分词/建索引，
ingest 写入后条数变化会自动失效重建；多知识库各建各的。
"""

from __future__ import annotations

import jieba
from rank_bm25 import BM25Okapi

import muse.jieba_env  # noqa: F401  # 统一 jieba 缓存目录与日志
from muse.rag.db import get_collection, resolve_collection

_tokenize_cache: dict[str, tuple[str, ...]] = {}
# collection 名 -> (条数, BM25Okapi, docs)
_index_cache: dict[str, tuple[int, BM25Okapi, list[str]]] = {}


def tokenize(text: str) -> list[str]:
    """中文分词，结果按原文缓存：同一批文档只分一次（返回副本，避免调用方改坏缓存）"""
    cached = _tokenize_cache.get(text)
    if cached is None:
        cached = tuple(jieba.lcut(text))
        if len(_tokenize_cache) > 20000:
            _tokenize_cache.clear()
        _tokenize_cache[text] = cached
    return list(cached)


def clear_cache(collection: str | None = None) -> None:
    """清空指定知识库的索引缓存；不传则清全部（测试/入库后用）"""
    if collection is None:
        _index_cache.clear()
        _tokenize_cache.clear()
    else:
        _index_cache.pop(resolve_collection(collection), None)


def build_index(collection: str | None = None) -> tuple[BM25Okapi, list[str]]:
    """从 Chroma 取该知识库全部文档建索引；文档为空时抛 RuntimeError"""
    name = resolve_collection(collection)
    docs = get_collection(name).get(include=["documents"])["documents"]
    if not docs:
        raise RuntimeError(f"知识库为空：{name!r}，请先运行 ingest 入库")
    cached = _index_cache.get(name)
    if cached is None or cached[0] != len(docs):
        _index_cache[name] = (len(docs), BM25Okapi([tokenize(doc) for doc in docs]), list(docs))
    return _index_cache[name][1], _index_cache[name][2]


def search(question: str, top_k: int = 20, collection: str | None = None) -> list[tuple[float, str]]:
    """返回 [(分数, 文本)]，按分数降序"""
    bm25, docs = build_index(collection)
    scores = bm25.get_scores(tokenize(question))
    order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_k]
    return [(float(scores[i]), docs[i]) for i in order]
