"""记忆系统：契约 / 存储 / 写入管线 / 召回策略。

- models.py   字段契约（长期稳定）与存储 Protocol
- store.py    SQLite 实现（memory_items / memory_history / memory_embeddings / FTS5）
- tokenize.py 中文分词与 FTS 查询构造
- pipeline.py 写入、更新、遗忘（事务 + 历史）
- recall.py   常驻 profile + FTS5/BM25 按需召回（可选向量 RRF 融合）
"""

from muse.memory.models import (
    CATEGORY_ALIASES,
    PROFILE_CATEGORIES,
    STATUS_ACTIVE,
    STATUS_EXPIRED,
    STATUS_SUPERSEDED,
    MemoryItem,
    MemoryStore,
    new_id,
    now_iso,
)
from muse.memory.pipeline import (
    VALID_CATEGORIES,
    WriteResult,
    build_keywords,
    forget_memory,
    list_memories,
    memory_history,
    normalize_subject,
    normalize_text,
    update_memory,
    write_memory,
)
from muse.memory.recall import (
    CANDIDATE_K,
    DEFAULT_TOP_K,
    PROFILE_MIN_IMPORTANCE,
    PROFILE_TOP_N,
    RRF_K,
    build_memory_prompt,
    merge_recall,
    recall_all,
    recall_memories,
    recall_profile,
    render_memories,
)
from muse.memory.store import MEMORY_FILE, SqliteMemoryStore, get_store, reset_default_store

__all__ = [
    "MemoryItem", "MemoryStore", "new_id", "now_iso",
    "CATEGORY_ALIASES", "PROFILE_CATEGORIES",
    "STATUS_ACTIVE", "STATUS_EXPIRED", "STATUS_SUPERSEDED",
    "WriteResult", "VALID_CATEGORIES", "write_memory", "update_memory",
    "forget_memory", "list_memories", "memory_history", "build_keywords",
    "normalize_text", "normalize_subject",
    "DEFAULT_TOP_K", "CANDIDATE_K", "RRF_K", "PROFILE_TOP_N", "PROFILE_MIN_IMPORTANCE",
    "build_memory_prompt", "recall_all", "recall_memories", "recall_profile",
    "merge_recall", "render_memories",
    "MEMORY_FILE", "SqliteMemoryStore", "get_store", "reset_default_store",
]
