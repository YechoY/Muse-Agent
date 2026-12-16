"""时间相关工具"""
from datetime import datetime
from muse.core.tool import tool

@tool
def get_time() -> str:
    """返回当前日期和时间，格式如：2026-12-06 16:07:36"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
