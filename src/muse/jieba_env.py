"""jieba 全局环境：缓存集中到 data/cache/jieba，并关闭启动日志。

jieba 默认把 9MB 的词典缓存写到当前工作目录/临时目录（jieba.cache），
每次换目录或清理临时文件就要重建，且会在 stderr 刷出 "Building prefix dict ..."。
这里在第一次分词前统一配置：固定缓存路径、只保留 warning 以上日志。
"""

from __future__ import annotations

import logging

import jieba

from muse.config import DATA_DIR

JIEBA_CACHE_DIR = DATA_DIR / "cache" / "jieba"


def configure_jieba() -> None:
    """配置 jieba 的缓存目录和日志级别（幂等）。"""
    JIEBA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jieba.dt.tmp_dir = str(JIEBA_CACHE_DIR)
    jieba.dt.cache_file = "jieba.cache"
    jieba.setLogLevel(logging.WARNING)


configure_jieba()
