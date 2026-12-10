"""Persistent rate limiter for the OpenRouter free tier (per minute and per UTC day)."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from .base import DailyBudgetExceeded


def _utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


class RateLimiter:
    def __init__(
        self,
        path: Path | str,
        per_minute: int,
        per_day: int,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.per_minute = per_minute
        self.per_day = per_day
        self.clock = clock
        self.sleep = sleep
        self._lock = threading.Lock()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS requests (ts REAL, day TEXT)")
        self._conn.commit()

    def used_today(self) -> int:
        with self._lock:
            return self._count_day(_utc_day(self.clock()))

    def remaining_today(self) -> int:
        return max(0, self.per_day - self.used_today())

    def _count_day(self, day: str) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM requests WHERE day=?", (day,)).fetchone()[0]

    def acquire(self) -> None:
        """Block until a request is allowed this minute; raise if the day is used up."""
        while True:
            with self._lock:
                now = self.clock()
                if self._count_day(_utc_day(now)) >= self.per_day:
                    raise DailyBudgetExceeded(f"daily limit of {self.per_day} requests reached")
                recent = self._conn.execute(
                    "SELECT ts FROM requests WHERE ts > ? ORDER BY ts", (now - 60,)
                ).fetchall()
                if len(recent) < self.per_minute:
                    self._conn.execute("INSERT INTO requests VALUES (?, ?)", (now, _utc_day(now)))
                    self._conn.execute("DELETE FROM requests WHERE ts < ?", (now - 3 * 86400,))
                    self._conn.commit()
                    return
                wait = recent[0][0] + 60 - now + 0.05
            self.sleep(max(wait, 0.05))
