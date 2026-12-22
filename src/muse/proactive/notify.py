"""主动任务结果的输出端（可替换为企微/邮件/桌面通知的扩展点）。

引擎只调用 ``notify(payload)``；默认实现把结构化结果追加到 JSONL，
不耦合任何渠道。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Protocol


class Notifier(Protocol):
    def notify(self, payload: dict[str, Any]) -> None: ...


class NullNotifier:
    def notify(self, payload: dict[str, Any]) -> None:
        return None


class FileNotifier:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def notify(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


class CallbackNotifier:
    def __init__(self, callback: Any) -> None:
        self._callback = callback

    def notify(self, payload: dict[str, Any]) -> None:
        self._callback(payload)
