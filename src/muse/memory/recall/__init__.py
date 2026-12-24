"""记忆召回：旧版召回策略与类型感知的上下文装配。

``muse.memory.recall`` 保持原 ``recall.py`` 的公开导出；装配实现位于
``muse.memory.recall.recall_assembly``。
"""

from muse.memory.recall.recall import (
    CANDIDATE_K,
    DEFAULT_TOP_K,
    PROFILE_MIN_IMPORTANCE,
    PROFILE_TOP_N,
    RRF_K,
    Embedder,
    build_memory_prompt,
    merge_recall,
    recall_all,
    recall_memories,
    recall_profile,
    render_memories,
)

__all__ = [
    "PROFILE_TOP_N",
    "PROFILE_MIN_IMPORTANCE",
    "DEFAULT_TOP_K",
    "CANDIDATE_K",
    "RRF_K",
    "recall_profile",
    "recall_memories",
    "recall_all",
    "merge_recall",
    "render_memories",
    "build_memory_prompt",
]
