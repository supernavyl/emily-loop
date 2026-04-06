"""Failure pattern database — SQLite + FTS5."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from emily_loop.models import FailureCategory, FailurePattern, FailureType

_SCHEMA = """
CREATE TABLE IF NOT EXISTS failure_patterns (
    id TEXT PRIMARY KEY,
    trigger TEXT NOT NULL,
    category TEXT NOT NULL,
    failure_type TEXT NOT NULL,
    what_happened TEXT NOT NULL,
    root_cause TEXT NOT NULL,
    prevention TEXT NOT NULL,
    severity INTEGER DEFAULT 3,
    occurrences INTEGER DEFAULT 1,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    step_context TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS failures_fts USING fts5(
    trigger, root_cause, step_context, prevention,
    content=failure_patterns, content_rowid=rowid
);

CREATE TRIGGER IF NOT EXISTS failures_ai AFTER INSERT ON failure_patterns BEGIN
    INSERT INTO failures_fts(rowid, trigger, root_cause, step_context, prevention)
    VALUES (new.rowid, new.trigger, new.root_cause, new.step_context, new.prevention);
END;

CREATE TRIGGER IF NOT EXISTS failures_au AFTER UPDATE ON failure_patterns BEGIN
    INSERT INTO failures_fts(failures_fts, rowid, trigger, root_cause, step_context, prevention)
    VALUES ('delete', old.rowid, old.trigger, old.root_cause, old.step_context, old.prevention);
    INSERT INTO failures_fts(rowid, trigger, root_cause, step_context, prevention)
    VALUES (new.rowid, new.trigger, new.root_cause, new.step_context, new.prevention);
END;
"""


class FailureDB:
    """SQLite + FTS5 failure pattern store."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None

    async def initialize(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await asyncio.to_thread(self._init_db)

    def _init_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA)
        conn.commit()
        return conn

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            msg = "FailureDB not initialized — call initialize() first"
            raise RuntimeError(msg)
        return self._conn

    async def store(self, pattern: FailurePattern) -> None:
        def _insert() -> None:
            conn = self._get_conn()
            conn.execute(
                """INSERT INTO failure_patterns
                (id, trigger, category, failure_type, what_happened, root_cause,
                 prevention, severity, occurrences, first_seen, last_seen, step_context)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    pattern.id,
                    pattern.trigger,
                    pattern.category.value,
                    pattern.failure_type.value,
                    pattern.what_happened,
                    pattern.root_cause,
                    pattern.prevention,
                    pattern.severity,
                    pattern.occurrences,
                    pattern.first_seen.isoformat(),
                    pattern.last_seen.isoformat(),
                    pattern.step_context,
                ),
            )
            conn.commit()

        await asyncio.to_thread(_insert)

    async def query(self, keywords: str, limit: int = 5) -> list[FailurePattern]:
        def _query() -> list[FailurePattern]:
            conn = self._get_conn()
            try:
                rows = conn.execute(
                    """SELECT fp.* FROM failure_patterns fp
                    JOIN failures_fts fts ON fp.rowid = fts.rowid
                    WHERE failures_fts MATCH ?
                    ORDER BY fp.severity DESC, fp.occurrences DESC
                    LIMIT ?""",
                    (keywords, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = conn.execute(
                    """SELECT * FROM failure_patterns
                    WHERE trigger LIKE ? OR root_cause LIKE ?
                    ORDER BY severity DESC, occurrences DESC
                    LIMIT ?""",
                    (f"%{keywords}%", f"%{keywords}%", limit),
                ).fetchall()
            return [_row_to_pattern(r) for r in rows]

        return await asyncio.to_thread(_query)

    async def increment_occurrence(self, pattern_id: str) -> None:
        def _update() -> None:
            conn = self._get_conn()
            now = datetime.now(tz=timezone.utc).isoformat()
            conn.execute(
                """UPDATE failure_patterns
                SET occurrences = occurrences + 1, last_seen = ?
                WHERE id = ?""",
                (now, pattern_id),
            )
            conn.commit()

        await asyncio.to_thread(_update)

    async def get_next_id(self) -> str:
        def _next_id() -> str:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT COUNT(*) as cnt FROM failure_patterns"
            ).fetchone()
            return f"fail-{row['cnt'] + 1:04d}"

        return await asyncio.to_thread(_next_id)

    async def all(self) -> list[FailurePattern]:
        def _all() -> list[FailurePattern]:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT * FROM failure_patterns ORDER BY last_seen DESC"
            ).fetchall()
            return [_row_to_pattern(r) for r in rows]

        return await asyncio.to_thread(_all)


def _row_to_pattern(row: sqlite3.Row) -> FailurePattern:
    return FailurePattern(
        id=row["id"],
        trigger=row["trigger"],
        category=FailureCategory(row["category"]),
        failure_type=FailureType(row["failure_type"]),
        what_happened=row["what_happened"],
        root_cause=row["root_cause"],
        prevention=row["prevention"],
        severity=row["severity"],
        occurrences=row["occurrences"],
        first_seen=datetime.fromisoformat(row["first_seen"]),
        last_seen=datetime.fromisoformat(row["last_seen"]),
        step_context=row["step_context"],
    )
