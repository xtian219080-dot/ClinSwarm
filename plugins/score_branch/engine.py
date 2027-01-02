"""Score Branch & Context Scalpel Engine (平行乐章 · 分叉树与上下文手术刀).

Provides:
- Non-destructive conversation branching (`fork` from any turn, `switch` between parallel branches,
  `merge` highlights back into main).
- Per-turn Context Scalpel (`mute` / `pin` / `normal`) that keeps muted turns visible in UI
  while excluding them from cloud `history_messages` to save tokens and keep focus sharp.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from kernel.config import DATA_DIR

logger = logging.getLogger("kanade.plugins.score_branch")

STORE_PATH = DATA_DIR / "score_branches.json"


class ScoreBranchEngine:
    def __init__(self, store_path: Optional[Path] = None) -> None:
        self.store_path = store_path or STORE_PATH
        self._data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "enabled": True,
            "sessions": {},  # session_id -> {active_branch_id, branches: [...], scalpel: {turn_idx: "muted"|"pinned"}}
        }
        try:
            if self.store_path.exists():
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    base.update(raw)
        except Exception as exc:
            logger.warning("Failed to load score_branches.json: %s", exc)
        return base

    def _save(self) -> None:
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            self.store_path.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to save score_branches.json: %s", exc)

    def is_enabled(self) -> bool:
        return bool(self._data.get("enabled", True))

    def set_enabled(self, enabled: bool) -> bool:
        self._data["enabled"] = bool(enabled)
        self._save()
        return self.is_enabled()

    def _ensure_session(self, session_id: str) -> Dict[str, Any]:
        sid = str(session_id or "default").strip() or "default"
        sessions = self._data.setdefault("sessions", {})
        if sid not in sessions or not isinstance(sessions[sid], dict):
            sessions[sid] = {
                "active_branch_id": "main",
                "branches": [
                    {
                        "id": "main",
                        "label": "主乐章 · Main",
                        "parent_id": None,
                        "fork_turn_index": 0,
                        "created_at": round(time.time(), 2),
                        "turns": [],
                    }
                ],
                "scalpel": {},
            }
        return sessions[sid]

    def get_session_state(self, session_id: str) -> Dict[str, Any]:
        st = self._ensure_session(session_id)
        branches = st.get("branches") or []
        active_id = str(st.get("active_branch_id") or "main")
        active_branch = next((b for b in branches if b.get("id") == active_id), branches[0] if branches else None)
        return {
            "enabled": self.is_enabled(),
            "session_id": session_id,
            "active_branch_id": active_id,
            "branches": [
                {
                    "id": b.get("id"),
                    "label": b.get("label"),
                    "parent_id": b.get("parent_id"),
                    "fork_turn_index": int(b.get("fork_turn_index") or 0),
                    "turn_count": len(b.get("turns") or []),
                    "created_at": b.get("created_at"),
                }
                for b in branches
            ],
            "active_turns": list((active_branch or {}).get("turns") or []),
            "scalpel": dict(st.get("scalpel") or {}),
        }

    def fork_branch(
        self,
        *,
        session_id: str,
        fork_turn_index: int,
        current_turns: List[Dict[str, Any]],
        label: str = "",
    ) -> Dict[str, Any]:
        st = self._ensure_session(session_id)
        branches = st.setdefault("branches", [])
        active_id = str(st.get("active_branch_id") or "main")

        # Persist current active branch snapshot before forking
        for b in branches:
            if b.get("id") == active_id:
                b["turns"] = list(current_turns or [])
                break

        idx = max(0, min(int(fork_turn_index), len(current_turns or [])))
        forked_turns = [dict(t) for t in (current_turns or [])[:idx]]
        new_id = f"br_{uuid.uuid4().hex[:8]}"
        new_label = str(label or "").strip() or f"平行乐章 #{len(branches)}（自第 {idx} 轮分叉）"
        new_branch = {
            "id": new_id,
            "label": new_label,
            "parent_id": active_id,
            "fork_turn_index": idx,
            "created_at": round(time.time(), 2),
            "turns": forked_turns,
        }
        branches.append(new_branch)
        st["active_branch_id"] = new_id
        self._save()
        return self.get_session_state(session_id)

    def switch_branch(
        self,
        *,
        session_id: str,
        branch_id: str,
        current_turns: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        st = self._ensure_session(session_id)
        branches = st.get("branches") or []
        cur_active = str(st.get("active_branch_id") or "main")
        if current_turns is not None:
            for b in branches:
                if b.get("id") == cur_active:
                    b["turns"] = list(current_turns)
                    break
        target = next((b for b in branches if b.get("id") == branch_id), None)
        if not target:
            raise KeyError(f"未找到分支: {branch_id}")
        st["active_branch_id"] = branch_id
        self._save()
        return self.get_session_state(session_id)

    def merge_branch(
        self,
        *,
        session_id: str,
        source_branch_id: str,
        target_branch_id: str = "main",
        summary_note: str = "",
    ) -> Dict[str, Any]:
        st = self._ensure_session(session_id)
        branches = st.get("branches") or []
        src = next((b for b in branches if b.get("id") == source_branch_id), None)
        dst = next((b for b in branches if b.get("id") == target_branch_id), None)
        if not src or not dst:
            raise KeyError("源分支或目标分支不存在")
        src_turns = src.get("turns") or []
        tail = src_turns[-1] if src_turns else {}
        merged_text = str(summary_note or "").strip() or str(tail.get("assistant_answer") or "")[:1200]
        if merged_text:
            dst.setdefault("turns", []).append(
                {
                    "user_message": f"【分支合流 ← {src.get('label')}】",
                    "assistant_answer": merged_text,
                    "merged_from": source_branch_id,
                    "ts": round(time.time(), 2),
                }
            )
        st["active_branch_id"] = target_branch_id
        self._save()
        return self.get_session_state(session_id)

    def set_turn_scalpel(
        self,
        *,
        session_id: str,
        turn_index: int,
        state: str,  # "muted" | "pinned" | "normal"
    ) -> Dict[str, Any]:
        if state not in ("muted", "pinned", "normal"):
            raise ValueError("state 仅支持 muted / pinned / normal")
        st = self._ensure_session(session_id)
        scalpel = st.setdefault("scalpel", {})
        key = str(int(turn_index))
        if state == "normal":
            scalpel.pop(key, None)
        else:
            scalpel[key] = state
        self._save()
        return self.get_session_state(session_id)

    def filter_history_for_cloud(
        self,
        *,
        session_id: str,
        history_messages: List[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], int]:
        """Exclude muted turns from `(user, assistant)` history pairs before cloud dispatch."""
        if not self.is_enabled() or not session_id or not history_messages:
            return list(history_messages or []), 0
        st = (self._data.get("sessions") or {}).get(str(session_id))
        if not isinstance(st, dict):
            return list(history_messages), 0
        scalpel = st.get("scalpel") or {}
        if not scalpel:
            return list(history_messages), 0

        muted_turn_indices = {int(k) for k, v in scalpel.items() if v == "muted" and str(k).isdigit()}
        if not muted_turn_indices:
            return list(history_messages), 0

        filtered: List[Dict[str, Any]] = []
        muted_count = 0
        # History messages come in user/assistant pairs (turn 0 = idx 0,1; turn 1 = idx 2,3; ...)
        for msg_idx, msg in enumerate(history_messages):
            t_idx = msg_idx // 2
            if t_idx in muted_turn_indices:
                if msg_idx % 2 == 0:
                    muted_count += 1
                continue
            filtered.append(msg)
        return filtered, muted_count
