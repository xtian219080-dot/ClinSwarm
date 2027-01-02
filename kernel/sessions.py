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
import re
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
ROLLING_SUMMARY_MAX_CHARS = 800


LONG_CODE_FOLD_LINE_THRESHOLD = 40

_CODE_FOLLOWUP_CUES = (
    "修改代码", "改一下代码", "改代码", "修一下", "修复", "改一下刚才", "上面的代码", "上面代码",
    "那个网页", "这个网页", "那个html", "这个html", "html中", "html里", "源码", "重构",
    "加个按钮", "改一下样式", "改配色", "debug", "fix the code", "modify the code", "update the html",
    "refactor", "edit the code", "bug",
)

_FENCED_CODE_RE = re.compile(r"```([\w+-]*)\s*\n(.*?)```", re.DOTALL)
_HTML_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_HTML_HEADING_RE = re.compile(r"<h[12][^>]*>(.*?)</h[12]>", re.IGNORECASE | re.DOTALL)


def _prompt_requests_code_edit(current_prompt: str) -> bool:
    low = (current_prompt or "").strip().lower()
    if not low:
        return False
    return any(cue in low for cue in _CODE_FOLLOWUP_CUES)


def _extract_code_summary_title(lang: str, body: str) -> str:
    if lang in ("html", "htm", "svg"):
        m = _HTML_TITLE_RE.search(body)
        if m:
            t = re.sub(r"<[^>]+>", "", m.group(1)).strip()
            t = " ".join(t.split())
            if t:
                return t[:42]
        m2 = _HTML_HEADING_RE.search(body)
        if m2:
            t2 = re.sub(r"<[^>]+>", "", m2.group(1)).strip()
            t2 = " ".join(t2.split())
            if t2:
                return t2[:42]
    return ""


def fold_long_code_blocks_for_memory(
    text: str,
    *,
    current_prompt: str = "",
    line_threshold: int = LONG_CODE_FOLD_LINE_THRESHOLD,
) -> str:
    """Fold fenced code blocks exceeding `line_threshold` lines in historical turns into
    compact summaries (e.g. `[已生成交互式 HTML：高钾血症急救模拟器，约 150 行]`) so prior giant
    code artifacts do not bloat subsequent turns' latency and token cost.

    Automatically preserves full code when `current_prompt` explicitly asks to edit/debug it.
    """
    raw = str(text or "")
    if "```" not in raw or _prompt_requests_code_edit(current_prompt):
        return raw

    def _replace_block(match: re.Match[str]) -> str:
        lang = (match.group(1) or "").strip().lower()
        body = match.group(2) or ""
        lines = body.splitlines()
        if len(lines) <= line_threshold:
            return match.group(0)
        approx = len(lines)
        if lang in ("html", "htm"):
            title = _extract_code_summary_title(lang, body)
            if title:
                return f"[已生成交互式 HTML：{title}，约 {approx} 行]"
            return f"[已生成交互式 HTML 代码，约 {approx} 行]"
        if lang == "svg":
            title = _extract_code_summary_title(lang, body)
            if title:
                return f"[已生成 SVG 矢量图：{title}，约 {approx} 行]"
            return f"[已生成 SVG 代码，约 {approx} 行]"
        lang_label = lang.upper() if lang else "代码"
        return f"[已生成 {lang_label} 代码块，约 {approx} 行]"

    return _FENCED_CODE_RE.sub(_replace_block, raw)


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
            # Optional SQLite FTS5 full-text index for cross-session episodic recall
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS session_turns_fts
                    USING fts5(turn_id UNINDEXED, session_id UNINDEXED, project_id UNINDEXED, content);
                    """
                )
            except Exception:
                pass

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
            try:
                fts_blob = _build_fts_tokens(f"{user_message}\n{assistant_answer[:1200]}")
                conn.execute(
                    "INSERT INTO session_turns_fts (turn_id, session_id, project_id, content) VALUES (?, ?, ?, ?)",
                    (turn_id, sid, project_id or "global", fts_blob),
                )
            except Exception:
                pass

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

    def move_session_to_project(self, session_id: str, project_id: str) -> bool:
        """Move a session (e.g. Daily Chat) into a target Project Notebook."""
        target_pid = (project_id or "global").strip() or "global"
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE sessions SET project_id = ?, updated_at = ? WHERE session_id = ?",
                (target_pid, now, session_id),
            )
            try:
                conn.execute(
                    "UPDATE session_turns_fts SET project_id = ? WHERE session_id = ?",
                    (target_pid, session_id),
                )
            except Exception:
                pass
            return cur.rowcount > 0

    def delete_session(self, session_id: str) -> bool:
        task = self._compression_tasks.pop(session_id, None)
        if task is not None and not task.done():
            task.cancel()
        with self._connect() as conn:
            try:
                conn.execute("DELETE FROM session_turns_fts WHERE session_id = ?", (session_id,))
            except Exception:
                pass
            cur = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            return cur.rowcount > 0

    def search_episodic_memory(
        self,
        query: str,
        *,
        project_id: Optional[str] = None,
        exclude_session_id: Optional[str] = None,
        limit: int = 4,
    ) -> List[Dict[str, Any]]:
        """Cross-session episodic memory recall via SQLite FTS5 (+ CJK token fallback)."""
        tokens = _extract_query_tokens(query)
        if not tokens:
            return []

        hit_ids: List[int] = []
        with self._connect() as conn:
            # 1) Try SQLite FTS5 BM25 search first
            try:
                fts_q = " OR ".join(f'"{t}"' for t in tokens[:10])
                sql = (
                    "SELECT turn_id FROM session_turns_fts "
                    "WHERE session_turns_fts MATCH ? "
                )
                params: List[Any] = [fts_q]
                if exclude_session_id:
                    sql += "AND session_id != ? "
                    params.append(exclude_session_id)
                if project_id and project_id != "global":
                    sql += "AND project_id IN (?, 'global') "
                    params.append(project_id)
                sql += "ORDER BY bm25(session_turns_fts) LIMIT ?"
                params.append(max(1, int(limit) * 2))
                rows = conn.execute(sql, params).fetchall()
                hit_ids = [int(r["turn_id"]) for r in rows]
            except Exception:
                hit_ids = []

            results: List[Dict[str, Any]] = []
            if hit_ids:
                placeholders = ",".join("?" for _ in hit_ids)
                t_rows = conn.execute(
                    f"""
                    SELECT t.id, t.session_id, t.turn_index, t.user_message, t.assistant_answer,
                           t.created_at, s.title AS session_title, s.project_id
                    FROM session_turns t
                    JOIN sessions s ON s.session_id = t.session_id
                    WHERE t.id IN ({placeholders})
                    ORDER BY t.created_at DESC
                    """,
                    hit_ids,
                ).fetchall()
                for r in t_rows[:limit]:
                    results.append(dict(r))
                if results:
                    return results

            # 2) Fallback scan across recent turns (handles pre-FTS5 legacy turns seamlessly)
            sql2 = """
                SELECT t.id, t.session_id, t.turn_index, t.user_message, t.assistant_answer,
                       t.created_at, s.title AS session_title, s.project_id
                FROM session_turns t
                JOIN sessions s ON s.session_id = t.session_id
                WHERE 1=1
            """
            params2: List[Any] = []
            if exclude_session_id:
                sql2 += " AND t.session_id != ?"
                params2.append(exclude_session_id)
            if project_id and project_id != "global":
                sql2 += " AND s.project_id IN (?, 'global')"
                params2.append(project_id)
            sql2 += " ORDER BY t.created_at DESC LIMIT 180"
            cand_rows = conn.execute(sql2, params2).fetchall()

        scored = []
        tok_set = set(tokens)
        for r in cand_rows:
            blob = f"{r['user_message']} {r['assistant_answer'][:800]}".lower()
            hits = sum(1 for tk in tok_set if tk in blob)
            if hits >= 2 or (len(tok_set) == 1 and hits == 1):
                scored.append((hits, float(r["created_at"]), dict(r)))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [d for _h, _ts, d in scored[:limit]]


def _extract_query_tokens(text: str) -> List[str]:
    low = (text or "").lower()
    out: List[str] = []
    seen = set()
    for w in re.findall(r"[a-z0-9_]{2,}", low):
        if w not in seen:
            seen.add(w)
            out.append(w)
    for seg in re.findall(r"[\u4e00-\u9fff]+", low):
        if len(seg) == 1:
            if seg not in seen:
                seen.add(seg)
                out.append(seg)
        else:
            for i in range(len(seg) - 1):
                bg = seg[i : i + 2]
                if bg not in seen:
                    seen.add(bg)
                    out.append(bg)
    return out[:24]


def _build_fts_tokens(text: str) -> str:
    """Emit space-separated English words + Chinese bigrams so SQLite FTS5 matches CJK accurately."""
    low = (text or "").lower()[:3000]
    toks: List[str] = re.findall(r"[a-z0-9_]{2,}", low)
    for seg in re.findall(r"[\u4e00-\u9fff]+", low):
        if len(seg) == 1:
            toks.append(seg)
        else:
            toks.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return " ".join(toks)
