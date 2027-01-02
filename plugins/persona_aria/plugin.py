"""Pluggable Kernel Plugin Entry: Persona Aria (声部人格)."""

from __future__ import annotations

from typing import Any, Dict, List

from plugins.persona_aria.engine import PersonaAriaEngine


class PersonaAriaPlugin:
    id = "persona_aria"
    name = "声部人格 · Persona Aria"
    type = "kernel"
    meta = {
        "icon": "masks",
        "badge": "项目 + 对话双层自定义人格",
        "description": "支持在每个 Project 与每场独立对话中自由绑定或手写专属人格（如期末复习严师、立华奏、架构师），底层保持蜂群满血专业推理。",
        "version": "1.0.0",
        "hook_priority": 15,
        "hooks": ["on_before_cloud_prompt"],
    }

    def __init__(self) -> None:
        self.engine = PersonaAriaEngine()

    def is_enabled(self) -> bool:
        return self.engine.is_enabled()

    def set_enabled(self, enabled: bool) -> bool:
        return self.engine.set_enabled(enabled)

    def on_before_cloud_prompt(
        self,
        *,
        prompt: str,
        history_messages: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self.is_enabled():
            return {}
        eff = self.engine.resolve_effective_persona(
            project_id=str(context.get("project_id") or ""),
            session_id=str(context.get("session_id") or ""),
        )
        p_text = str(eff.get("prompt") or "").strip()
        if not p_text:
            return {}
        scope_label = {"conversation": "本对话专属", "project": "项目默认", "global": "全局默认"}.get(eff.get("scope", "global"), "")
        return {
            "extra_context": (
                f"【当前激活声部人格：{eff['name']}（{scope_label}）】\n"
                f"{p_text}\n"
                "（注意：人格仅决定表达口吻与教学/互动风格，所有事实、计算与资料引用仍须保持 100% 严谨，严禁泄露内部模型名或审查过程。）"
            ),
            "ecg_notes": [f"🎭 声部人格已激活：{eff['name']}（{scope_label}）"],
        }

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        st = self.engine.get_status(
            project_id=str(context.get("project_id") or ""),
            session_id=str(context.get("session_id") or ""),
        )
        return {"plugin_id": self.id, "status": st}


PLUGIN = PersonaAriaPlugin()
