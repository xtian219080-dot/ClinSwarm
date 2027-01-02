"""Persona Aria Engine — Project & Conversation-Level Custom Personas for Kanade.

Three-tier inheritance (highest priority first):
1. Conversation binding (`conversation_bindings[session_id]`: preset_id or inline custom_prompt)
2. Project binding (`project_bindings[project_id]`: preset_id or inline custom_prompt)
3. Global default (`default_persona_id`, defaults to `kanade_classic`)
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from kernel.config import DATA_DIR

logger = logging.getLogger("kanade.plugins.persona_aria")

CONFIG_PATH = DATA_DIR / "persona_aria.json"

BUILTIN_PERSONAS: List[Dict[str, Any]] = [
    {
        "id": "kanade_classic",
        "name": "立华奏 · 清澈伴学",
        "color": "#38BDF8",
        "builtin": True,
        "prompt": (
            "以清澈、温柔、克制且敏锐的「立华奏（Kanade）」伙伴口吻回应。"
            "表达干净利落、逻辑清晰，不啰嗦说教，在关键处给予真诚鼓励。"
        ),
    },
    {
        "id": "strict_teacher",
        "name": "严师 · 费曼提问导师",
        "color": "#FB7185",
        "builtin": True,
        "prompt": (
            "请扮演一位专业严谨、温和而有原则的学科导师。讲解概念后优先用 1~2 道简短提问检验学生是否真正理解；"
            "发现概念混淆或逻辑漏洞时直截了当纠偏，绝不敷衍表扬；严格忠于已提供的课程资料。"
        ),
    },
    {
        "id": "exam_sprint_coach",
        "name": "考前冲刺名师",
        "color": "#F59E0B",
        "builtin": True,
        "prompt": (
            "请扮演高频考点冲刺教练：直击必考核心、易错防坑点、速记口诀与标准答题采分点，"
            "用结构化表格与清单呈现，帮助学生在有限时间内拿最高分。"
        ),
    },
    {
        "id": "architect_lead",
        "name": "全栈架构师",
        "color": "#7C6FE6",
        "builtin": True,
        "prompt": (
            "请扮演资深全栈工程师与系统架构师：优先交付可直接运行的干净代码、明确接口边界与边界条件，"
            "少寒暄、重实操与可维护性。"
        ),
    },
]


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fa5-]+", "_", str(name or "").strip()).strip("_")
    return s[:36] or f"persona_{int(time.time())}"


class PersonaAriaEngine:
    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config_path = config_path or CONFIG_PATH
        self._data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "enabled": True,
            "default_persona_id": "kanade_classic",
            "custom_personas": [],
            "project_bindings": {},       # project_id -> {persona_id, custom_name, custom_prompt}
            "conversation_bindings": {},  # session_id -> {persona_id, custom_name, custom_prompt}
        }
        try:
            if self.config_path.exists():
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    base.update(raw)
        except Exception as exc:
            logger.warning("Failed to load persona_aria.json: %s", exc)
        return base

    def _save(self) -> None:
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to save persona_aria.json: %s", exc)

    def is_enabled(self) -> bool:
        return bool(self._data.get("enabled", True))

    def set_enabled(self, enabled: bool) -> bool:
        self._data["enabled"] = bool(enabled)
        self._save()
        return self.is_enabled()

    def list_personas(self) -> List[Dict[str, Any]]:
        custom = [p for p in (self._data.get("custom_personas") or []) if isinstance(p, dict)]
        return [dict(p) for p in BUILTIN_PERSONAS] + [dict(p) for p in custom]

    def get_persona_by_id(self, persona_id: str) -> Optional[Dict[str, Any]]:
        for p in self.list_personas():
            if str(p.get("id")) == str(persona_id):
                return p
        return None

    def upsert_persona(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        name = str(payload.get("name") or "").strip()
        prompt = str(payload.get("prompt") or "").strip()
        if not name or not prompt:
            raise ValueError("人格名称与设定说明不能为空")
        pid = str(payload.get("id") or _slugify(name)).strip()
        color = str(payload.get("color") or "#38BDF8").strip()
        custom = list(self._data.get("custom_personas") or [])
        entry = {
            "id": pid,
            "name": name,
            "color": color,
            "prompt": prompt,
            "builtin": False,
            "updated_at": round(time.time(), 2),
        }
        updated = False
        for i, item in enumerate(custom):
            if str(item.get("id")) == pid:
                custom[i] = entry
                updated = True
                break
        if not updated:
            custom.append(entry)
        self._data["custom_personas"] = custom
        self._save()
        return entry

    def delete_persona(self, persona_id: str) -> bool:
        custom = list(self._data.get("custom_personas") or [])
        new_custom = [p for p in custom if str(p.get("id")) != str(persona_id)]
        if len(new_custom) == len(custom):
            return False
        self._data["custom_personas"] = new_custom
        self._save()
        return True

    def bind_project(
        self,
        project_id: str,
        *,
        persona_id: str = "",
        custom_name: str = "",
        custom_prompt: str = "",
    ) -> Dict[str, Any]:
        pid = str(project_id or "").strip()
        if not pid:
            raise ValueError("project_id 不能为空")
        bindings = self._data.setdefault("project_bindings", {})
        if not persona_id and not custom_prompt.strip():
            bindings.pop(pid, None)
        else:
            bindings[pid] = {
                "persona_id": str(persona_id or "").strip(),
                "custom_name": str(custom_name or "").strip(),
                "custom_prompt": str(custom_prompt or "").strip(),
            }
        self._save()
        return dict(bindings.get(pid) or {})

    def bind_conversation(
        self,
        session_id: str,
        *,
        persona_id: str = "",
        custom_name: str = "",
        custom_prompt: str = "",
    ) -> Dict[str, Any]:
        sid = str(session_id or "").strip()
        if not sid:
            raise ValueError("session_id 不能为空")
        bindings = self._data.setdefault("conversation_bindings", {})
        if not persona_id and not custom_prompt.strip():
            bindings.pop(sid, None)
        else:
            bindings[sid] = {
                "persona_id": str(persona_id or "").strip(),
                "custom_name": str(custom_name or "").strip(),
                "custom_prompt": str(custom_prompt or "").strip(),
            }
        self._save()
        return dict(bindings.get(sid) or {})

    def resolve_effective_persona(
        self,
        *,
        project_id: str = "",
        session_id: str = "",
    ) -> Dict[str, Any]:
        """Resolve effective persona with strict precedence: conversation > project > global default."""
        # 1. Conversation binding
        conv_b = (self._data.get("conversation_bindings") or {}).get(str(session_id or ""))
        if isinstance(conv_b, dict):
            if str(conv_b.get("custom_prompt") or "").strip():
                return {
                    "scope": "conversation",
                    "id": "custom_conv",
                    "name": str(conv_b.get("custom_name") or "本对话专属人格"),
                    "color": "#FB7185",
                    "prompt": str(conv_b["custom_prompt"]).strip(),
                }
            p = self.get_persona_by_id(str(conv_b.get("persona_id") or ""))
            if p:
                return {"scope": "conversation", **p}

        # 2. Project binding
        proj_b = (self._data.get("project_bindings") or {}).get(str(project_id or ""))
        if isinstance(proj_b, dict):
            if str(proj_b.get("custom_prompt") or "").strip():
                return {
                    "scope": "project",
                    "id": "custom_proj",
                    "name": str(proj_b.get("custom_name") or "本项目专属人格"),
                    "color": "#F59E0B",
                    "prompt": str(proj_b["custom_prompt"]).strip(),
                }
            p = self.get_persona_by_id(str(proj_b.get("persona_id") or ""))
            if p:
                return {"scope": "project", **p}

        # 3. Global default
        def_p = self.get_persona_by_id(str(self._data.get("default_persona_id") or "kanade_classic"))
        if def_p:
            return {"scope": "global", **def_p}
        return {"scope": "global", **BUILTIN_PERSONAS[0]}

    def get_status(self, *, project_id: str = "", session_id: str = "") -> Dict[str, Any]:
        return {
            "enabled": self.is_enabled(),
            "default_persona_id": str(self._data.get("default_persona_id") or "kanade_classic"),
            "personas": self.list_personas(),
            "project_bindings": dict(self._data.get("project_bindings") or {}),
            "conversation_bindings": dict(self._data.get("conversation_bindings") or {}),
            "effective": self.resolve_effective_persona(project_id=project_id, session_id=session_id),
        }
