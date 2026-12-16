"""Защита от спама и повторных запусков LLM.

Всё хранится в памяти процесса: для учебного проекта этого достаточно.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    """Скользящее окно: не больше max_requests за window_seconds и пауза min_interval."""

    def __init__(
        self, max_requests: int, window_seconds: float, min_interval: float = 0.0
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.min_interval = min_interval
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, float]:
        """Возвращает (разрешено, через сколько секунд повторить)."""
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self.window_seconds:
                hits.popleft()

            last = self._last.get(key)
            if last is not None and self.min_interval:
                if now - last < self.min_interval:
                    return False, self.min_interval - (now - last)

            if len(hits) >= self.max_requests:
                return False, self.window_seconds - (now - hits[0])

            hits.append(now)
            self._last[key] = now
            return True, 0.0


class AnswerCache:
    """Кэш ответов LLM: одинаковый вопрос не тратит запрос повторно."""

    def __init__(self, max_items: int = 200, ttl_seconds: float = 3600.0) -> None:
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self._items: dict[tuple, tuple[float, object]] = {}
        self._lock = threading.Lock()

    def get(self, key: tuple):
        now = time.monotonic()
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            expires, value = item
            if expires < now:
                self._items.pop(key, None)
                return None
            return value

    def set(self, key: tuple, value: object) -> None:
        now = time.monotonic()
        with self._lock:
            if len(self._items) >= self.max_items:
                oldest = min(self._items, key=lambda item: self._items[item][0])
                self._items.pop(oldest, None)
            self._items[key] = (now + self.ttl_seconds, value)


class InFlight:
    """Не даёт одному клиенту запустить второй запрос, пока первый ещё считается."""

    def __init__(self) -> None:
        self._keys: set[str] = set()
        self._lock = threading.Lock()

    def acquire(self, key: str) -> bool:
        with self._lock:
            if key in self._keys:
                return False
            self._keys.add(key)
            return True

    def release(self, key: str) -> None:
        with self._lock:
            self._keys.discard(key)
