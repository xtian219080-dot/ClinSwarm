"""Pluggable Kernel Plugin Entry: Rhythm Architect (神经节律调谐器).

Loaded automatically by `PluginRegistry` (`plugins/*/plugin.py`).
Exposes the 2 standard microkernel hooks:
- `on_before_rhythm_select(project_id, user_prompt, default_rhythm, available_rhythms)`
- `on_after_turn_feedback(turn_record)`
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from plugins.rhythm_architect.engine import RhythmArchitectEngine


class RhythmArchitectPlugin:
    id = "rhythm_architect"
    name = "节律调谐器 · Rhythm Architect"
    type = "kernel"
    meta = {
        "icon": "waveform",
        "badge": "神经节律调谐 · 0-Token 哨兵",
        "description": "负责项目默认节律绑定、单轮跨节律无缝切换、0-Token 震荡/低置信冲突监测与人工审批谱入新节律。",
        "version": "1.0.0",
        "hooks": ["on_before_rhythm_select", "on_after_turn_feedback"],
    }

    def __init__(self) -> None:
        self.engine = RhythmArchitectEngine()

    def is_enabled(self) -> bool:
        return self.engine.is_enabled()

    def set_enabled(self, enabled: bool) -> bool:
        return self.engine.set_enabled(enabled)

    def on_before_rhythm_select(
        self,
        *,
        project_id: str,
        user_prompt: str,
        default_rhythm: str,
        available_rhythms: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        return self.engine.on_before_rhythm_select(
            project_id=project_id,
            user_prompt=user_prompt,
            default_rhythm=default_rhythm,
            available_rhythms=available_rhythms,
        )

    def on_after_turn_feedback(self, turn_record: Dict[str, Any]) -> None:
        self.engine.on_after_turn_feedback(turn_record)

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        status = self.engine.get_status_summary()
        return {
            "plugin_id": self.id,
            "status": status,
            "slide_markdown": (
                "#### 🎼 节律调谐器（Rhythm Architect）\n"
                f"- **运行状态**：{'✅ 已启用（两级预检 + 0-Token 哨兵）' if status['enabled'] else '⏸️ 已停用（已回退微内核默认节律）'}\n"
                f"- **已谱节律**：{status['total_rhythms']} / {status['max_rhythms']} 套\n"
                f"- **待审批提案**：{status['pending_count']} 条"
            ),
        }


PLUGIN = RhythmArchitectPlugin()
