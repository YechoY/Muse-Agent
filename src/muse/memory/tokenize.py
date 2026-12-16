"""记忆检索用的分词/查询构造（jieba 中文分词 + 英文数字词）。

FTS5 的 unicode61 分词器会把连续 CJK 当成一个 token，所以写入索引的关键词
是空格分隔的词项集合：原文 CJK 连续串切出的 jieba 词 + 二元组 + 单字，
英文数字按词小写。查询侧用 jieba 词 + 二元组构造 OR 查询，避免单字噪声。
"""

from __future__ import annotations

import re

import jieba

import muse.jieba_env  # noqa: F401  # 统一 jieba 缓存目录与日志

_ASCII_WORD = re.compile(r"[a-zA-Z0-9_]+")
_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")

# 查询侧过滤的常见虚词单字（索引侧仍保留，避免漏检）
_QUERY_STOP = set("的了是在有和就也都吗呢吧啊你他她它我你们这那一个不很与及或把被让给从到为以于对")
# 疑问词：几乎每条查询都有，不携带主题信息，留在查询里会稀释 BM25
_QUERY_STOP_WORDS = {"什么", "哪个", "哪些", "哪里", "怎么", "为什么", "怎样", "如何", "多少", "是否"}


def _cjk_tokens(text: str, *, with_unigrams: bool) -> set[str]:
    tokens: set[str] = set()
    for run in _CJK_RUN.findall(text):
        for word in jieba.cut_for_search(run):
            if word.strip():
                tokens.add(word)
        for i in range(len(run) - 1):
            tokens.add(run[i : i + 2])
        if with_unigrams:
            tokens.update(run)
    return tokens


def index_keywords(text: str) -> str:
    """索引文本 → 空格分隔词项（供 FTS5 建索引）"""
    if not text:
        return ""
    text = str(text)
    tokens: set[str] = set()
    tokens.update(w.lower() for w in _ASCII_WORD.findall(text))
    tokens |= _cjk_tokens(text, with_unigrams=True)
    # 过滤纯空白与引号类字符
    tokens = {t for t in tokens if t.strip() and '"' not in t}
    return " ".join(sorted(tokens))


def query_tokens(text: str) -> list[str]:
    """用户查询 → 词项列表（去重、去虚词单字）"""
    if not text:
        return []
    text = str(text)
    out: list[str] = []
    seen: set[str] = set()

    def push(token: str) -> None:
        token = token.strip().lower()
        if not token or token in seen or '"' in token or " " in token:
            return
        if token in _QUERY_STOP_WORDS:
            return
        if len(token) == 1 and token in _QUERY_STOP:
            return
        seen.add(token)
        out.append(token)

    for w in _ASCII_WORD.findall(text):
        push(w)
    for run in _CJK_RUN.findall(text):
        for word in jieba.cut_for_search(run):
            word = word.strip()
            if len(word) >= 2 or word not in _QUERY_STOP:
                push(word)
        for i in range(len(run) - 1):
            push(run[i:i + 2])
        # 单字兜底：查询和记忆用词不同时（「不吃什么」vs「不喜欢吃香菜」）留一条
        # 弱匹配；BM25 会给单字低权重，不会压过双字词命中。
        for ch in run:
            if ch not in _QUERY_STOP:
                push(ch)
    return out


def build_match_query(text: str) -> str:
    """构造 FTS5 查询：各词项 OR，带引号避免运算符注入"""
    tokens = query_tokens(text)
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens)
