"""实体键的规范化约定。

实体键不是新的记忆种类，也不替代 subject_key 的“单值槽位”。它只回答
“这条记忆在讲谁/什么”，供 relationship 与 self_model 按需重建投影。
"""

from __future__ import annotations

import unicodedata


SELF_ENTITY_KEY = "self:muse"
MAX_ENTITY_KEY_LENGTH = 160


def normalize_entity_key(value: object) -> str:
    """把 'Person: 小王 ' 之类输入收敛成稳定的投影键。"""
    if not isinstance(value, str):
        raise ValueError("entity_key 必须是字符串")
    text = unicodedata.normalize("NFKC", value).strip().casefold()
    text = "-".join(text.split())
    if not text:
        raise ValueError("entity_key 不能为空")
    if len(text) > MAX_ENTITY_KEY_LENGTH:
        raise ValueError(f"entity_key 不能超过 {MAX_ENTITY_KEY_LENGTH} 个字符")
    if any(ord(ch) < 32 for ch in text):
        raise ValueError("entity_key 不能包含控制字符")
    return text
