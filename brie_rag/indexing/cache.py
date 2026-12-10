from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EntityExtractionCache:
    _RESETTABLE_ERRORS = (
        "file is not a database",
        "unable to open database file",
        "database disk image is malformed",
        "disk i/o error",
        "malformed",
    )

    def __init__(self, db_path: str | Path) -> None:
        target = Path(db_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.requested_path = target
        self.path = target
        self._lock = threading.RLock()
        self._journal_mode = self._choose_journal_mode(target)
        self.conn: sqlite3.Connection | None = None
        self._warned_fallback = False
        self._open_with_recovery()

    @classmethod
    def _choose_journal_mode(cls, target: Path) -> str:
        override = os.getenv("BRIE_RAG_ENTITY_CACHE_JOURNAL_MODE", "").strip()
        if override:
            return override.upper()
        resolved = target.expanduser().resolve(strict=False)
        if len(resolved.parts) > 1 and resolved.parts[1] == "mnt":
            return "DELETE"
        return "WAL"

    @staticmethod
    def _sidecar_paths(target: Path) -> list[Path]:
        return [
            target.parent / f"{target.name}-wal",
            target.parent / f"{target.name}-shm",
        ]

    def _fallback_path(self) -> Path:
        override = os.getenv("BRIE_RAG_ENTITY_CACHE_FALLBACK_DIR", "").strip()
        root = Path(override) if override else Path(tempfile.gettempdir()) / "brie-rag-cache"
        scope = hashlib.sha256(
            str(self.requested_path.parent.expanduser().resolve(strict=False)).encode("utf-8")
        ).hexdigest()[:16]
        return root / scope / self.requested_path.name

    @classmethod
    def _is_resettable_error(cls, exc: Exception) -> bool:
        message = str(exc).lower()
        return any(pattern in message for pattern in cls._RESETTABLE_ERRORS)

    @staticmethod
    def _is_lock_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return "locked" in message or "busy" in message

    def _cleanup_stale_sidecars_locked(self) -> None:
        if self.path.exists():
            return
        for candidate in self._sidecar_paths(self.path):
            if candidate.exists() or candidate.is_symlink():
                try:
                    candidate.unlink()
                except FileNotFoundError:
                    continue

    def _remove_db_files_locked(self) -> None:
        for candidate in [self.path, *self._sidecar_paths(self.path)]:
            if candidate.exists() or candidate.is_symlink():
                try:
                    candidate.unlink()
                except FileNotFoundError:
                    continue

    def _close_locked(self) -> None:
        if self.conn is None:
            return
        try:
            self.conn.close()
        finally:
            self.conn = None

    def _configure_connection(self, conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA busy_timeout=60000;")
        conn.execute(f"PRAGMA journal_mode={self._journal_mode};")
        if self._journal_mode == "WAL":
            conn.execute("PRAGMA synchronous=NORMAL;")
        else:
            conn.execute("PRAGMA synchronous=FULL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entity_extractions (
                cache_key TEXT PRIMARY KEY,
                item_type TEXT NOT NULL,
                item_id TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                backend_name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at INTEGER DEFAULT (strftime('%s','now'))
            )
            """
        )

    def _switch_to_fallback_locked(self, reason: Exception | None) -> bool:
        fallback = self._fallback_path()
        if self.path == fallback:
            return False
        fallback.parent.mkdir(parents=True, exist_ok=True)
        self.path = fallback
        self._journal_mode = self._choose_journal_mode(fallback)
        if not self._warned_fallback:
            warnings.warn(
                f"Entity extraction cache fallback in use: {self.requested_path} -> {self.path} ({reason})",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_fallback = True
        return True

    def _open_with_recovery(self) -> None:
        with self._lock:
            last_error: Exception | None = None
            while True:
                self._cleanup_stale_sidecars_locked()
                for attempt in range(4):
                    try:
                        conn = sqlite3.connect(
                            str(self.path),
                            timeout=60,
                            check_same_thread=False,
                            isolation_level=None,
                        )
                        try:
                            self._configure_connection(conn)
                        except Exception:
                            conn.close()
                            raise
                        self.conn = conn
                        return
                    except (sqlite3.DatabaseError, sqlite3.OperationalError) as exc:
                        last_error = exc
                        self._close_locked()
                        if self._is_lock_error(exc):
                            time.sleep(0.25 * (attempt + 1))
                            continue
                        if self._is_resettable_error(exc):
                            self._remove_db_files_locked()
                            time.sleep(0.1 * (attempt + 1))
                            continue
                        raise
                if self._switch_to_fallback_locked(last_error):
                    last_error = None
                    continue
                break
        raise RuntimeError(f"Failed to initialize entity extraction cache database: {last_error}") from last_error

    def _recover_runtime_error(self, exc: Exception) -> None:
        with self._lock:
            if self._is_lock_error(exc):
                return
            self._close_locked()
            if self._is_resettable_error(exc):
                self._remove_db_files_locked()
            self._open_with_recovery()

    def _execute(self, operation):
        last_error: Exception | None = None
        for attempt in range(3):
            with self._lock:
                if self.conn is None:
                    self._open_with_recovery()
                assert self.conn is not None
                try:
                    return operation(self.conn)
                except (sqlite3.DatabaseError, sqlite3.OperationalError) as exc:
                    last_error = exc
            self._recover_runtime_error(last_error)
            time.sleep(0.1 * (attempt + 1))
        if last_error is not None:
            raise last_error
        raise RuntimeError("Entity extraction cache operation failed without an SQLite error.")

    @staticmethod
    def make_cache_key(item_type: str, item_id: str, text: str, backend_name: str) -> str:
        return f"{item_type}::{item_id}::{backend_name}::{_hash_text(text)}"

    def get(self, item_type: str, item_id: str, text: str, backend_name: str) -> Optional[Dict[str, Any]]:
        cache_key = self.make_cache_key(item_type=item_type, item_id=item_id, text=text, backend_name=backend_name)
        row = self._execute(
            lambda conn: conn.execute(
                "SELECT payload_json FROM entity_extractions WHERE cache_key=?",
                (cache_key,),
            ).fetchone()
        )
        if row is None:
            return None
        return json.loads(row[0])

    def put(
        self,
        item_type: str,
        item_id: str,
        text: str,
        backend_name: str,
        payload: Dict[str, Any],
    ) -> None:
        cache_key = self.make_cache_key(item_type=item_type, item_id=item_id, text=text, backend_name=backend_name)
        self._execute(
            lambda conn: conn.execute(
                """
                INSERT OR REPLACE INTO entity_extractions
                (cache_key, item_type, item_id, text_hash, backend_name, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    item_type,
                    item_id,
                    _hash_text(text),
                    backend_name,
                    json.dumps(payload, ensure_ascii=False),
                ),
            )
        )

    def close(self) -> None:
        with self._lock:
            self._close_locked()
