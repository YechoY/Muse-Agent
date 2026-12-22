"""运行中补充消息的队列：输入线程只负责入队，Agent 循环在安全边界取走。

这里只做线程安全的缓冲，不碰终端输出，也不决定何时注入。
- ``put``：用户输入一行后调用（空行也会入队，让等待输入的 CLI 能重画提示符）
- ``drain``：Agent 在每个安全边界取走当前所有消息，按输入顺序返回
- ``get``：CLI 在等待下一轮输入时阻塞取一条
- ``close``：stdin 结束（EOF）时关闭，唤醒等待者
"""

from __future__ import annotations

from collections import deque
from threading import Condition
from time import monotonic


class SteeringInbox:
    def __init__(self) -> None:
        self._items: deque[str] = deque()
        self._closed = False
        self._cond = Condition()

    def put(self, text: str) -> bool:
        """加入一条输入；队列已关闭时返回 False。

        空白行保留为队列里的空字符串：CLI 用它知道用户按了回车可以重画提示符；
        Agent 在安全边界注入前会过滤掉空白。
        """
        text = str(text).rstrip("\r\n")
        with self._cond:
            if self._closed:
                return False
            self._items.append(text)
            self._cond.notify()
            return True

    def drain(self) -> list[str]:
        """取走当前积压的全部消息（不阻塞）。"""
        with self._cond:
            items = list(self._items)
            self._items.clear()
            return items

    def take_nowait(self) -> str | None:
        with self._cond:
            return self._items.popleft() if self._items else None

    def get(self, timeout: float | None = None) -> str | None:
        """阻塞取一条；超时或已关闭且为空时返回 None。"""
        deadline = None if timeout is None else monotonic() + timeout
        with self._cond:
            while not self._items and not self._closed:
                if deadline is None:
                    self._cond.wait()
                    continue
                left = deadline - monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)
            if self._items:
                return self._items.popleft()
            return None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def pending(self) -> int:
        with self._cond:
            return len(self._items)


__all__ = ["SteeringInbox"]
