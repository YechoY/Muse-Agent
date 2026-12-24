"""记忆系统：契约 / 存储 / 写入管线 / 召回策略。

- contracts/ 字段契约、类别、实体键与扩展表 schema
- storage/   SQLite 实现、仓储、分词、向量索引与持久化任务
- ingest/    写入、更新、遗忘、事件原文、候选抽取与任务执行
- recall/    旧版召回、字符串入口与类型感知的记忆装配
- evolution/ 程序性记忆、有依据的反思、投影与可移植导出
- open_loops/ 个人承诺 / 未完成事项的闭环
- followup.py 跟进事项辅助
"""

from muse.memory.contracts.models import (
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
from muse.memory.ingest.pipeline import (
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
from muse.memory.evolution.reflection import (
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
from muse.memory.storage.store import (
    MEMORY_FILE,
    SqliteMemoryStore,
    get_store,
    reset_default_store,
)
from muse.memory.ingest.episodes import (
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
from muse.memory.storage.jobs import (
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
from muse.memory.ingest.service import EvidenceRef, MemoryService, MemoryWriteResult
from muse.memory.evolution.procedures import ProcedureService, procedure_card
from muse.memory.contracts.entities import SELF_ENTITY_KEY, normalize_entity_key
from muse.memory.evolution.projection import MemoryProjectionService
from muse.memory.recall.recall_assembly import (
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
