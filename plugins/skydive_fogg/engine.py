"""Skydive & Fogg Studio Engine (深潜奏鸣).

Combines:
- User-adjustable Warmup (default 2 min) -> Focus Pomodoro (default 25 min) -> Break (5 min)
- Native macOS QQMusic (`QQ音乐`) now-playing reader & play/pause/next/prev controller
- One-click native macOS Notes (`备忘录.app`) launcher for distraction capture
- Fogg Behavior Model (B=MAP) tiny-step schedule + pre-flight checklist + RFC 5545 `.ics` export for Apple Calendar
"""

from __future__ import annotations

import datetime
import json
import logging
import platform
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from kernel.config import DATA_DIR

logger = logging.getLogger("kanade.plugins.skydive_fogg")

STORE_PATH = DATA_DIR / "skydive_fogg.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "warmup_min": 2.0,
    "focus_min": 25.0,
    "break_min": 5.0,
    "auto_glide": True,
    "stats": {
        "completed_sessions": 0,
        "total_focus_min": 0.0,
        "shine_count": 0,
    },
    "items": [],  # Fogg micro-habits & schedule events
}


def _ics_escape(s: str) -> str:
    return (
        str(s or "")
        .replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\n", "\\n")
    )


class SkydiveFoggEngine:
    def __init__(self, store_path: Optional[Path] = None) -> None:
        self.store_path = store_path or STORE_PATH
        self._data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        base = json.loads(json.dumps(DEFAULT_CONFIG))
        try:
            if self.store_path.exists():
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    base.update(raw)
        except Exception as exc:
            logger.warning("Failed to load skydive_fogg.json: %s", exc)
        return base

    def _save(self) -> None:
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            self.store_path.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to save skydive_fogg.json: %s", exc)

    def is_enabled(self) -> bool:
        return bool(self._data.get("enabled", True))

    def set_enabled(self, enabled: bool) -> bool:
        self._data["enabled"] = bool(enabled)
        self._save()
        return self.is_enabled()

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(updates, dict):
            return self.get_status()
        if "enabled" in updates:
            self._data["enabled"] = bool(updates["enabled"])
        if "warmup_min" in updates:
            self._data["warmup_min"] = round(max(0.5, min(30.0, float(updates["warmup_min"]))), 1)
        if "focus_min" in updates:
            self._data["focus_min"] = round(max(1.0, min(120.0, float(updates["focus_min"]))), 1)
        if "break_min" in updates:
            self._data["break_min"] = round(max(1.0, min(45.0, float(updates["break_min"]))), 1)
        if "auto_glide" in updates:
            self._data["auto_glide"] = bool(updates["auto_glide"])
        self._save()
        return self.get_status()

    def record_session_complete(self, minutes: float) -> Dict[str, Any]:
        st = self._data.setdefault("stats", {"completed_sessions": 0, "total_focus_min": 0.0, "shine_count": 0})
        st["completed_sessions"] = int(st.get("completed_sessions") or 0) + 1
        st["total_focus_min"] = round(float(st.get("total_focus_min") or 0.0) + max(0.0, float(minutes)), 1)
        st["shine_count"] = int(st.get("shine_count") or 0) + 1
        self._save()
        return self.get_status()

    # --- Fogg Micro-Habit & Schedule Items ---

    def add_item(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        title = str(payload.get("title") or "").strip()
        if not title:
            raise ValueError("日程或微习惯标题不能为空")
        item = {
            "id": f"fg_{uuid.uuid4().hex[:8]}",
            "title": title,
            "tiny_step": str(payload.get("tiny_step") or f"先花 {self._data.get('warmup_min', 2)} 分钟打开资料看第一页").strip(),
            "anchor": str(payload.get("anchor") or "").strip(),
            "event_time": str(payload.get("event_time") or "").strip(),  # e.g. 2027-01-06 09:30
            "location": str(payload.get("location") or "").strip(),
            "checklist": str(payload.get("checklist") or "").strip(),
            "done": False,
            "created_at": round(time.time(), 2),
        }
        self._data.setdefault("items", []).insert(0, item)
        self._data["items"] = self._data["items"][:80]
        self._save()
        return item

    def toggle_item(self, item_id: str, done: bool) -> Dict[str, Any]:
        for it in self._data.get("items", []):
            if str(it.get("id")) == str(item_id):
                it["done"] = bool(done)
                if done:
                    st = self._data.setdefault("stats", {"completed_sessions": 0, "total_focus_min": 0.0, "shine_count": 0})
                    st["shine_count"] = int(st.get("shine_count") or 0) + 1
                self._save()
                return dict(it)
        raise KeyError(f"未找到日程项: {item_id}")

    def delete_item(self, item_id: str) -> bool:
        before = len(self._data.get("items", []))
        self._data["items"] = [it for it in self._data.get("items", []) if str(it.get("id")) != str(item_id)]
        changed = len(self._data["items"]) < before
        if changed:
            self._save()
        return changed

    def export_ics(self) -> str:
        """Generate RFC 5545 .ics calendar file for macOS Apple Calendar."""
        now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        lines = [
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "PRODID:-//Kanade//Skydive Fogg Studio//CN",
            "CALSCALE:GREGORIAN",
            "X-WR-CALNAME:Kanade 福格日程",
        ]
        for it in self._data.get("items", []):
            if it.get("done"):
                continue
            dt_raw = str(it.get("event_time") or "").strip()
            dt_start = None
            for fmt in ("%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
                try:
                    dt_start = datetime.datetime.strptime(dt_raw, fmt)
                    break
                except Exception:
                    continue
            if dt_start is None:
                dt_start = datetime.datetime.now() + datetime.timedelta(hours=1)
            dt_end = dt_start + datetime.timedelta(hours=1)
            desc_parts = []
            if it.get("tiny_step"):
                desc_parts.append(f"福格极小起步：{it['tiny_step']}")
            if it.get("anchor"):
                desc_parts.append(f"触发锚点：{it['anchor']}")
            if it.get("checklist"):
                desc_parts.append(f"临场防错物资：{it['checklist']}")
            lines.extend(
                [
                    "BEGIN:VEVENT",
                    f"UID:{it.get('id', uuid.uuid4().hex)}@kanade.local",
                    f"DTSTAMP:{now_utc}",
                    f"DTSTART:{dt_start.strftime('%Y%m%dT%H%M%S')}",
                    f"DTEND:{dt_end.strftime('%Y%m%dT%H%M%S')}",
                    f"SUMMARY:{_ics_escape(it.get('title', 'Kanade 日程'))}",
                    f"LOCATION:{_ics_escape(it.get('location', ''))}",
                    f"DESCRIPTION:{_ics_escape(' | '.join(desc_parts))}",
                    "BEGIN:VALARM",
                    "TRIGGER:-PT20M",
                    "ACTION:DISPLAY",
                    f"DESCRIPTION:Kanade 临场提醒：{_ics_escape(it.get('title', ''))}",
                    "END:VALARM",
                    "END:VEVENT",
                ]
            )
        lines.append("END:VCALENDAR")
        return "\r\n".join(lines) + "\r\n"

    # --- Native macOS QQ音乐 Integration ---

    @staticmethod
    def qqmusic_now_playing() -> Dict[str, Any]:
        if platform.system() != "Darwin":
            return {"supported": False, "running": False, "track": "仅在 macOS 本机支持读取 QQ音乐", "playing": False}
        script = r'''
        tell application "System Events"
            set isRunning to (exists process "QQMusic")
            if not isRunning then
                return "NOT_RUNNING"
            end if
            tell process "QQMusic"
                set winTitle to ""
                try
                    set winTitle to name of window 1
                end try
                set playState to "playing"
                try
                    if exists menu item "播放" of menu 1 of menu bar item "播放控制" of menu bar 1 then
                        set playState to "paused"
                    end if
                end try
                return playState & "|||" & winTitle
            end tell
        end tell
        '''
        try:
            proc = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=2.5,
            )
            out = (proc.stdout or "").strip()
            if not out or out == "NOT_RUNNING":
                return {"supported": True, "running": False, "track": "QQ音乐未打开", "playing": False}
            parts = out.split("|||", 1)
            playing = parts[0].strip() != "paused"
            raw_title = (parts[1] if len(parts) > 1 else "").strip()
            if not raw_title or raw_title in ("QQ音乐", "QQMusic"):
                raw_title = "QQ音乐正在运行"
            return {"supported": True, "running": True, "track": raw_title, "playing": playing}
        except Exception as exc:
            return {"supported": True, "running": False, "track": f"读取受限（请在 macOS 辅助功能允许 Kanade）", "error": str(exc)[:120], "playing": False}

    @staticmethod
    def qqmusic_control(action: str) -> Dict[str, Any]:
        act = str(action or "").strip().lower()
        if act not in ("play_pause", "next", "prev"):
            raise ValueError("action 仅支持 play_pause / next / prev")
        if platform.system() != "Darwin":
            return {"ok": False, "message": "仅在 macOS 本机支持控制 QQ音乐"}

        # Use QQMusic's native menu bar items first (works in background without stealing focus!), fallback to media shortcuts
        if act == "play_pause":
            script = r'''
            tell application "System Events"
                if not (exists process "QQMusic") then
                    tell application "QQMusic" to launch
                    return "LAUNCHED"
                end if
                tell process "QQMusic"
                    try
                        click menu item "暂停" of menu 1 of menu bar item "播放控制" of menu bar 1
                        return "PAUSED"
                    on error
                        try
                            click menu item "播放" of menu 1 of menu bar item "播放控制" of menu bar 1
                            return "PLAYING"
                        on error
                            keystroke " " using {command option}
                            return "TOGGLED"
                        end try
                    end try
                end tell
            end tell
            '''
        elif act == "next":
            script = r'''
            tell application "System Events"
                if not (exists process "QQMusic") then return "NOT_RUNNING"
                tell process "QQMusic"
                    try
                        click menu item "下一首" of menu 1 of menu bar item "播放控制" of menu bar 1
                        return "NEXT"
                    on error
                        key code 124 using {command down, option down}
                        return "NEXT_KEY"
                    end try
                end tell
            end tell
            '''
        else:
            script = r'''
            tell application "System Events"
                if not (exists process "QQMusic") then return "NOT_RUNNING"
                tell process "QQMusic"
                    try
                        click menu item "上一首" of menu 1 of menu bar item "播放控制" of menu bar 1
                        return "PREV"
                    on error
                        key code 123 using {command down, option down}
                        return "PREV_KEY"
                    end try
                end tell
            end tell
            '''
        try:
            proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=3.0)
            res_tag = (proc.stdout or "").strip() or "OK"
            time.sleep(0.15)
            now = SkydiveFoggEngine.qqmusic_now_playing()
            return {"ok": True, "action": act, "result": res_tag, "now_playing": now}
        except Exception as exc:
            return {"ok": False, "action": act, "error": str(exc)[:140]}

    # --- One-click Native macOS Notes (`备忘录.app`) ---

    @staticmethod
    def open_mac_notes() -> Dict[str, Any]:
        if platform.system() != "Darwin":
            return {"ok": False, "message": "仅在 macOS 本机支持一键打开备忘录.app"}
        try:
            subprocess.Popen(["open", "-a", "Notes"])
            return {"ok": True, "message": "已为你打开 macOS 备忘录"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:140]}

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.is_enabled(),
            "warmup_min": float(self._data.get("warmup_min", 2.0)),
            "focus_min": float(self._data.get("focus_min", 25.0)),
            "break_min": float(self._data.get("break_min", 5.0)),
            "auto_glide": bool(self._data.get("auto_glide", True)),
            "stats": dict(self._data.get("stats") or {}),
            "items": list(self._data.get("items") or []),
        }
