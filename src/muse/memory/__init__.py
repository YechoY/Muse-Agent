"""记忆系统：契约 / 存储 / 写入管线 / 召回策略。

- models.py   字段契约（长期稳定）与存储 Protocol
- store.py    SQLite 实现（memory_items / memory_history / memory_embeddings / FTS5）
- tokenize.py 中文分词与 FTS 查询构造
- pipeline.py 写入、更新、遗忘（事务 + 历史）
- recall.py   旧版召回与字符串入口
- recall_assembly.py 类型感知的记忆装配（稳定画像 + 选择性召回 + 角色预算）
- episodes.py / extractor.py / worker.py 事件原文、候选抽取与持久化任务
- schema.py / service.py / jobs.py 扩展表契约、统一写入边界与任务租约
- reflection.py 有依据的反思、记忆体检与整理
"""

from muse.memory.models import (
    CATEGORY_ALIASES,
    PROFILE_CATEGORIES,
    STATUS_ACTIVE,
    STATUS_DISPUTED,
    STATUS_EXPIRED,
    STATUS_INVALIDATED,
    STATUS_SUPERSEDED,
    PROCEDURE_ACTIVE,
    PROCEDURE_DRAFT,
    PROCEDURE_RETIRED,
    MemoryItem,
    MemoryStore,
    Procedure,
    new_id,
    now_iso,
)
from muse.memory.pipeline import (
    VALID_CATEGORIES,
    WriteResult,
    build_keywords,
    expire_due,
    forget_memory,
    invalidate_dependents,
    list_memories,
    memory_history,
    normalize_subject,
    normalize_text,
    update_memory,
    write_memory,
)
from muse.memory.reflection import (
    consolidate_memories,
    create_reflection,
    memory_stats,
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
from muse.memory.store import (
    MEMORY_FILE,
    SqliteMemoryStore,
    get_store,
    reset_default_store,
)
from muse.memory.episodes import (
    Episode,
    EpisodeMessage,
    EpisodeRecorder,
    EpisodeSearchHit,
    MemoryEvidence,
    MemoryLink,
    episode_content_hash,
    list_evidence,
    list_links,
    search_episodes,
)
from muse.memory.jobs import (
    DEFAULT_LEASE_SECONDS,
    JobLeaseLostError,
    MemoryJob,
    claim_due_job,
    enqueue_job,
    fail_job,
    finish_job,
    get_job,
    list_jobs,
)
from muse.memory.service import EvidenceRef, MemoryService, MemoryWriteResult
from muse.memory.procedures import ProcedureService, procedure_card
from muse.memory.entities import SELF_ENTITY_KEY, normalize_entity_key
from muse.memory.projection import MemoryProjectionService
from muse.memory.recall_assembly import (
    MemoryContext,
    RecallCandidate,
    assemble_memory_context,
    recall_context,
)

__all__ = [
    "MemoryItem", "MemoryStore", "new_id", "now_iso",
    "CATEGORY_ALIASES", "PROFILE_CATEGORIES",
    "STATUS_ACTIVE", "STATUS_DISPUTED", "STATUS_EXPIRED", "STATUS_INVALIDATED", "STATUS_SUPERSEDED",
    "WriteResult", "VALID_CATEGORIES", "write_memory", "update_memory",
    "forget_memory", "list_memories", "memory_history", "build_keywords",
    "normalize_text", "normalize_subject",
    "expire_due", "invalidate_dependents",
    "create_reflection", "memory_stats", "consolidate_memories",
    "DEFAULT_TOP_K", "CANDIDATE_K", "RRF_K", "PROFILE_TOP_N", "PROFILE_MIN_IMPORTANCE",
    "build_memory_prompt", "recall_all", "recall_memories", "recall_profile",
    "merge_recall", "render_memories",
    "MEMORY_FILE", "SqliteMemoryStore", "get_store", "reset_default_store",
    "Episode", "EpisodeMessage", "EpisodeRecorder", "MemoryEvidence", "MemoryLink",
    "episode_content_hash", "list_evidence", "list_links",
    "EpisodeSearchHit", "search_episodes",
    "MemoryJob", "enqueue_job", "get_job", "list_jobs", "claim_due_job",
    "finish_job", "fail_job",
    "DEFAULT_LEASE_SECONDS", "JobLeaseLostError",
    "EvidenceRef", "MemoryService", "MemoryWriteResult",
    "Procedure", "ProcedureService", "procedure_card",
    "PROCEDURE_ACTIVE", "PROCEDURE_DRAFT", "PROCEDURE_RETIRED",
    "SELF_ENTITY_KEY", "normalize_entity_key", "MemoryProjectionService",
    "MemoryContext", "RecallCandidate", "assemble_memory_context",
    "recall_context",
]
