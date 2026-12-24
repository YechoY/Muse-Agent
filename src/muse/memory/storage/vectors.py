"""记忆的可选向量索引（默认关闭，启用后与 FTS5 用 RRF 融合）。

复用 RAG 的 embedding 配置（base_url/model/key 都在 rag.embedding 下），
不引入新的客户端依赖；没有配密钥时直接抛错，由调用方降级到 FTS。

用法：
python -m muse.memory.storage.vectors index          # 为没有向量的 active 记忆补向量
python -m muse.memory.storage.vectors index --force  # 全部重建

开关在 config/muse.yaml 的 memory.use_vectors（默认 false）；
开启但还没建索引时，recall_memories 会查不到向量并自动退化为 FTS。
"""

from __future__ import annotations

import argparse
from typing import Callable

from muse.memory.ingest.pipeline import build_keywords
from muse.memory.storage.store import SqliteMemoryStore, get_store


class CloudEmbedder:
    """把 embedding 调用包装成 callable（带 model 属性供存储按模型隔离）"""

    def __init__(self, model: str, batch_size: int = 10) -> None:
        self.model = model
        self.batch_size = max(1, batch_size)

    def __call__(self, texts: list[str]) -> list[list[float]]:
        from muse.rag.embedding import embed_texts

        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(embed_texts(texts[i : i + self.batch_size]))
        return out


def current_embedder() -> CloudEmbedder:
    """按当前配置构造云端 embedding 客户端（与 RAG 共用配置）"""
    import muse.config as cfg

    return CloudEmbedder(
        model=getattr(cfg, "RAG_EMBEDDING_MODEL", "default"),
        batch_size=getattr(cfg, "RAG_EMBEDDING_BATCH_SIZE", 10),
    )


def index_memories(
    store: SqliteMemoryStore | None = None,
    *,
    embedder: Callable[[list[str]], list[list[float]]] | None = None,
    scope: str = "default",
    force: bool = False,
) -> int:
    """为 active 且 sensitivity=normal 的记忆写入向量（同一 model 已存在则跳过，除非 force）。

    ``private`` / ``local_only`` 默认永远不会发送给云端 embedding 客户端。
    """
    store = store or get_store()
    embedder = embedder or current_embedder()
    model = getattr(embedder, "model", "default")
    items = [m for m in store.list(scope=scope) if (m.sensitivity or "normal") == "normal"]
    todo = [m for m in items if force or store.get_embedding(m.id, model) is None]
    if not todo:
        return 0
    vectors = embedder([m.content for m in todo])
    for item, vec in zip(todo, vectors):
        store.put_embedding(item.id, model, list(vec))
    return len(todo)


def main() -> None:
    parser = argparse.ArgumentParser(description="记忆向量索引")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index", help="为 active 记忆补写向量")
    p.add_argument("--force", action="store_true")
    p.add_argument("--scope", default="default")
    args = parser.parse_args()
    count = index_memories(scope=args.scope, force=args.force)
    print(f"已写入 {count} 条记忆向量")


if __name__ == "__main__":
    main()
