"""SQLite-backed response cache: identical prompts never cost a second request."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path


def cache_key(model_chain: list[str], messages: list[dict], params: dict) -> str:
    payload = json.dumps({"chain": model_chain, "messages": messages, "params": params}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, path: Path | str, ttl_days: int = 30) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl_days * 86400
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, model TEXT, text TEXT, created REAL)"
        )
        self._conn.commit()

    def get(self, key: str) -> tuple[str, str] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT model, text, created FROM responses WHERE key=?", (key,)
            ).fetchone()
        if not row or time.time() - row[2] > self.ttl:
            return None
        return row[0], row[1]

    def put(self, key: str, model: str, text: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?)", (key, model, text, time.time())
            )
            self._conn.commit()
