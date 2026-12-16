"""可观测性：把 agent 每一步落成 JSONL，事后能完整回放"""
import json
import os
import time
from pathlib import Path
from typing import Any

from muse.config import DATA_DIR, PROJECT_ROOT

TRACE_DIR = Path(os.getenv("MUSE_TRACE_DIR") or DATA_DIR / "traces")

def log_event(event: dict[str, Any]) -> None:
    """追加一条事件到当天的 trace文件"""
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    path = TRACE_DIR / f"{time.strftime('%Y-%m-%d')}.jsonl"
    record = {"ts": round(time.time(), 3), **event}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False)+"\n")