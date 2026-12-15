"""Persistencia de interacciones registradas por la API (SQLite en volumen)."""
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path


class InteractionStore:
    def __init__(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS interactions (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   user_id INTEGER NOT NULL,
                   product_id INTEGER NOT NULL,
                   interaction_type TEXT NOT NULL,
                   created_at TEXT NOT NULL)"""
        )
        self._conn.commit()

    def add(self, user_id: int, product_id: int, interaction_type: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO interactions (user_id, product_id, interaction_type, created_at) "
                "VALUES (?, ?, ?, ?)",
                (user_id, product_id, interaction_type, datetime.now(timezone.utc).isoformat()),
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0])

    def close(self) -> None:
        self._conn.close()
