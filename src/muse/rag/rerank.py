"""精排：云端 rerank（默认）或本地 bge-reranker-v2-m3（可选）"""

from typing import Any

from muse.config import (
    RAG_RERANK_LOCAL_MODEL,
    RAG_RERANK_PROVIDER,
)
from muse.rag.embedding import rerank_cloud

_local_reranker: Any = None


def _get_local_reranker():
    """延迟导入 + 进程级单例；只有切到 local provider 才会加载重型依赖"""
    global _local_reranker
    if _local_reranker is None:
        from FlagEmbedding import FlagReranker

        _local_reranker = FlagReranker(RAG_RERANK_LOCAL_MODEL, use_fp16=False, devices="cpu")
    return _local_reranker


def rerank(question: str, candidates: list[tuple[float, str]], top_n: int = 3) -> list[tuple[float, str]]:
    """对候选文本重排，返回 [(分数, 文本)] 降序取 top_n"""
    if not candidates:
        return []
    docs = [text for _, text in candidates]
    if RAG_RERANK_PROVIDER == "local":
        reranker = _get_local_reranker()
        scores = reranker.compute_score([[question, doc] for doc in docs])
        if not isinstance(scores, list):
            scores = [scores]
        ranked = sorted(
            ((float(score), doc) for score, doc in zip(scores, docs)), reverse=True
        )
    else:
        ranked = [
            (score, docs[index])
            for score, index in rerank_cloud(question, docs, top_n=len(docs))
        ]
        ranked.sort(reverse=True)
    return ranked[:top_n]
