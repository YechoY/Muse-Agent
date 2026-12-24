"""长期记忆门面：实现拆到 muse.memory 包。

- 契约与存储：muse.memory.contracts.models / muse.memory.storage.store（SQLite + FTS5）
- 写入管线：muse.memory.ingest.pipeline（去重、subject 冲突取代、更新、软删除）
- 召回策略：muse.memory.recall.recall（常驻 profile + 按需 FTS5/BM25 top-k）
这里保留少量旧函数名，避免破坏既有调用方。
"""

from __future__ import annotations

from muse.memory import (
    MEMORY_FILE,
    MemoryItem,
    build_memory_prompt,
    forget_memory,
    get_store,
    list_memories,
    write_memory,
)


def load_facts() -> list[dict]:
    """读出全部生效记忆（兼容旧版 dict 结构）"""
    return [item.to_dict() for item in list_memories()]


def save_fact(content: str) -> str:
    """写入一条事实（content 为完整一句话）"""
    return write_memory(content).message


__all__ = [
    "MEMORY_FILE", "MemoryItem", "load_facts", "save_fact",
    "forget_memory", "build_memory_prompt", "get_store", "list_memories",
]
