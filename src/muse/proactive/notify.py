"""主动任务结果的输出端（可替换为企微/邮件/桌面通知的扩展点）。

引擎只调用 ``notify(payload)``；默认实现把结构化结果追加到 JSONL，
不耦合任何渠道。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Protocol

_FILE_LOCK = threading.Lock()


class Notifier(Protocol):
    """通知出口协议。

    带 ``idempotency_key`` 的 payload 可能因进程在外部投递成功后、本地结算前
    崩溃而被重试；支持可靠投递的出口应按该键去重，避免用户重复收到同一条。
    """

    def notify(self, payload: dict[str, Any]) -> None: ...


class NullNotifier:
    def notify(self, payload: dict[str, Any]) -> None:
        return None


class FileNotifier:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = _FILE_LOCK

    def notify(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False)
        key = payload.get("idempotency_key")
        with self._lock, self.path.open("a+", encoding="utf-8") as handle:
            if key:
                # outbox 保证外部投递至少一次；“不重复打扰”由这里按动作键
                # 做持久去重。即使写完记录、DB 结算前崩溃，重试也不会多写一行。
                handle.seek(0)
                for existing in handle:
                    try:
                        if json.loads(existing).get("idempotency_key") == key:
                            return
                    except (TypeError, ValueError):
                        continue
                handle.seek(0, 2)
            handle.write(line + "\n")


class CallbackNotifier:
    def __init__(self, callback: Any) -> None:
        self._callback = callback

    def notify(self, payload: dict[str, Any]) -> None:
        self._callback(payload)
