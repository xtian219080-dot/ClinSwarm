"""SQLite Multi-Turn Working Memory Store (`data/sessions.db`).

Provides two-tier working memory to prevent context/token explosion:
1. Short-term sliding window: last `SLIDING_WINDOW_TURNS` (default 6) turns of
   `(user_message, assistant_answer)` — strictly final answers, NEVER verbose
   intermediate swarm drafts.
2. Long-term rolling summary: when history exceeds 6 turns, older turns are
   asynchronously compressed by the local Gemma 4 (`propagator`) node into a
   <= 200-character `rolling_summary` stored in session metadata.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional

from kernel.config import DATA_DIR, KernelSettings
from kernel.doctors_adapter import DoctorsAdapter
from kernel.orchestrator import compress_session_rolling_summary

logger = logging.getLogger("helix.luma.sessions")

SESSIONS_DB_PATH = DATA_DIR / "sessions.db"
SLIDING_WINDOW_TURNS = 6
ROLLING_SUMMARY_MAX_CHARS = 200


def _auto_title(text: str) -> str:
    clean = " ".join((text or "").strip().split()).lstrip("，。？！、,.!? ")
    if not clean:
        return "新建对话"
    return (clean[:16] + "…") if len(clean) > 16 else clean


class SessionMemoryStore:
    """SQLite-backed multi-turn conversation & rolling summary store."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else SESSIONS_DB_PATH
        self._compression_tasks: Dict[str, asyncio.Task[Any]] = {}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    project_id TEXT NOT NULL DEFAULT 'global',
                    rolling_summary TEXT NOT NULL DEFAULT '',
                    summarized_up_to_id INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS session_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    user_message TEXT NOT NULL,
                    assistant_answer TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'auto',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_session_turns_sid_id
                    ON session_turns(session_id, id);
                """
            )

    def ensure_session(
        self,
        session_id: Optional[str] = None,
        project_id: str = "global",
        title: str = "",
    ) -> Dict[str, Any]:
        sid = (session_id or "").strip() or f"sess-{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (sid,),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO sessions (session_id, title, project_id, rolling_summary, summarized_up_to_id, created_at, updated_at)
                    VALUES (?, ?, ?, '', 0, ?, ?)
                    """,
                    (sid, title.strip(), project_id or "global", now, now),
                )
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ?",
                    (sid,),
                ).fetchone()
        return dict(row) if row else {
            "session_id": sid,
            "title": title.strip(),
            "project_id": project_id or "global",
            "rolling_summary": "",
            "summarized_up_to_id": 0,
            "created_at": now,
            "updated_at": now,
        }

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_answer: str,
        mode: str = "auto",
        project_id: str = "global",
    ) -> Dict[str, Any]:
        """Persist one completed turn (user_message + final assistant_answer only)."""
        sid = session_id.strip()
        if not sid:
            raise ValueError("session_id must not be empty")
        now = time.time()
        self.ensure_session(sid, project_id=project_id)

        with self._connect() as conn:
            cnt_row = conn.execute(
                "SELECT COUNT(*) AS c FROM session_turns WHERE session_id = ?",
                (sid,),
            ).fetchone()
            turn_index = int(cnt_row["c"]) + 1 if cnt_row else 1

            cur = conn.execute(
                """
                INSERT INTO session_turns (session_id, turn_index, user_message, assistant_answer, mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, turn_index, user_message.strip(), assistant_answer.strip(), mode, now),
            )
            turn_id = int(cur.lastrowid or 0)

            sess = conn.execute(
                "SELECT title FROM sessions WHERE session_id = ?",
                (sid,),
            ).fetchone()
            existing_title = (sess["title"] if sess else "") or ""
            next_title = existing_title if existing_title.strip() else _auto_title(user_message)
            conn.execute(
                "UPDATE sessions SET title = ?, project_id = ?, updated_at = ? WHERE session_id = ?",
                (next_title, project_id or "global", now, sid),
            )

        return {
            "id": turn_id,
            "session_id": sid,
            "turn_index": turn_index,
            "user_message": user_message.strip(),
            "assistant_answer": assistant_answer.strip(),
            "mode": mode,
            "created_at": now,
        }

    def get_working_memory(
        self,
        session_id: str,
        window_turns: int = SLIDING_WINDOW_TURNS,
    ) -> Dict[str, Any]:
        """Return sliding-window recent turns + rolling_summary metadata for `session_id`."""
        sid = (session_id or "").strip()
        if not sid:
            return {
                "session_id": "",
                "rolling_summary": "",
                "summarized_up_to_id": 0,
                "recent_turns": [],
                "recent_turns_count": 0,
                "total_turns": 0,
                "older_turns_count": 0,
                "unsummarized_older_turns": [],
                "has_summary": False,
            }

        with self._connect() as conn:
            sess = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (sid,),
            ).fetchone()
            if sess is None:
                return {
                    "session_id": sid,
                    "rolling_summary": "",
                    "summarized_up_to_id": 0,
                    "recent_turns": [],
                    "recent_turns_count": 0,
                    "total_turns": 0,
                    "older_turns_count": 0,
                    "unsummarized_older_turns": [],
                    "has_summary": False,
                }
            rows = conn.execute(
                """
                SELECT id, turn_index, user_message, assistant_answer, mode, created_at
                FROM session_turns
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (sid,),
            ).fetchall()

        all_turns = [dict(r) for r in rows]
        total_turns = len(all_turns)
        w = max(1, int(window_turns))
        recent_turns = all_turns[-w:] if total_turns > 0 else []
        older_turns = all_turns[:-w] if total_turns > w else []
        summarized_up_to_id = int(sess["summarized_up_to_id"] or 0)
        unsummarized_older = [t for t in older_turns if int(t["id"]) > summarized_up_to_id]
        rolling_summary = str(sess["rolling_summary"] or "").strip()[:ROLLING_SUMMARY_MAX_CHARS]

        return {
            "session_id": sid,
            "rolling_summary": rolling_summary,
            "summarized_up_to_id": summarized_up_to_id,
            "recent_turns": recent_turns,
            "recent_turns_count": len(recent_turns),
            "total_turns": total_turns,
            "older_turns_count": len(older_turns),
            "unsummarized_older_turns": unsummarized_older,
            "has_summary": bool(rolling_summary),
        }

    def update_rolling_summary(
        self,
        session_id: str,
        rolling_summary: str,
        summarized_up_to_id: int,
    ) -> str:
        clean = (rolling_summary or "").strip()[:ROLLING_SUMMARY_MAX_CHARS]
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET rolling_summary = ?, summarized_up_to_id = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (clean, int(summarized_up_to_id), now, session_id),
            )
        return clean

    async def compress_if_needed(
        self,
        session_id: str,
        adapter: DoctorsAdapter,
        settings: KernelSettings,
        window_turns: int = SLIDING_WINDOW_TURNS,
        max_chars: int = ROLLING_SUMMARY_MAX_CHARS,
    ) -> str:
        """Compress any turns older than `window_turns` into <=200-char rolling_summary."""
        wm = self.get_working_memory(session_id, window_turns=window_turns)
        unsummarized = wm["unsummarized_older_turns"]
        if not unsummarized:
            return wm["rolling_summary"]

        new_summary = await compress_session_rolling_summary(
            previous_summary=wm["rolling_summary"],
            older_turns=unsummarized,
            adapter=adapter,
            settings=settings,
            max_chars=max_chars,
        )
        last_id = int(unsummarized[-1]["id"])
        return self.update_rolling_summary(session_id, new_summary, last_id)

    def schedule_async_compression(
        self,
        session_id: str,
        adapter: DoctorsAdapter,
        settings: KernelSettings,
        window_turns: int = SLIDING_WINDOW_TURNS,
    ) -> Optional[asyncio.Task[Any]]:
        """Schedule background async compression when history exceeds `window_turns`."""
        wm = self.get_working_memory(session_id, window_turns=window_turns)
        if not wm["unsummarized_older_turns"]:
            return None

        existing = self._compression_tasks.get(session_id)
        if existing is not None and not existing.done():
            return existing

        async def _runner() -> str:
            try:
                return await self.compress_if_needed(
                    session_id=session_id,
                    adapter=adapter,
                    settings=settings,
                    window_turns=window_turns,
                )
            except Exception as exc:
                logger.warning("Async rolling_summary compression failed for %s: %s", session_id, exc)
                return ""
            finally:
                cur = self._compression_tasks.get(session_id)
                if cur is asyncio.current_task():
                    self._compression_tasks.pop(session_id, None)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        task = loop.create_task(_runner())
        self._compression_tasks[session_id] = task
        return task

    async def await_pending_compression(self, session_id: str, timeout: float = 3.0) -> None:
        task = self._compression_tasks.get(session_id)
        if task is None or task.done():
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except Exception as exc:
            logger.debug("Pending compression wait ended for %s: %s", session_id, exc)

    def list_sessions(self, limit: int = 40) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.title, s.project_id, s.rolling_summary,
                       s.summarized_up_to_id, s.created_at, s.updated_at,
                       COUNT(t.id) AS turn_count
                FROM sessions s
                LEFT JOIN session_turns t ON s.session_id = t.session_id
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["has_rolling_summary"] = bool((d.get("rolling_summary") or "").strip())
            out.append(d)
        return out

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            sess = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if sess is None:
                return None
            rows = conn.execute(
                """
                SELECT id, turn_index, user_message, assistant_answer, mode, created_at
                FROM session_turns
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        data = dict(sess)
        turns = [dict(r) for r in rows]
        data["turns"] = turns
        data["turn_count"] = len(turns)
        data["has_rolling_summary"] = bool((data.get("rolling_summary") or "").strip())
        return data

    def rename_session(self, session_id: str, title: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                (title.strip()[:80], time.time(), session_id),
            )
            return cur.rowcount > 0

    def delete_session(self, session_id: str) -> bool:
        task = self._compression_tasks.pop(session_id, None)
        if task is not None and not task.done():
            task.cancel()
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            return cur.rowcount > 0
