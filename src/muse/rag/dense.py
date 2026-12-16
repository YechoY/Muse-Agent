"""稠密检索：问题向量化后在 Chroma 里按余弦距离取 TopK"""

import numpy as np

from muse.rag.db import get_collection
from muse.rag.embedding import embed_texts


def search(question: str, top_k: int = 20) -> list[tuple[float, str]]:
    """返回 [(余弦距离, 文本)]，距离越小越相关"""
    vec = np.array(embed_texts([question])[0], dtype=float).tolist()
    result = get_collection().query(
        query_embeddings=[vec],
        n_results=top_k,
        include=["documents", "distances"],
    )
    docs = (result.get("documents") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    return [(float(distance), doc) for distance, doc in zip(distances, docs)]
