"""Pluggable Kernel Plugin Entry: Skydive & Fogg Studio (深潜奏鸣)."""

from __future__ import annotations

from typing import Any, Dict

from plugins.skydive_fogg.engine import SkydiveFoggEngine


class SkydiveFoggPlugin:
    id = "skydive_fogg"
    name = "Skydive · 心流起搏"
    type = "ui"
    meta = {
        "icon": "waves",
        "badge": "起搏→心流→舒张 · QQ音乐 · 备忘录 · 苹果日历",
        "description": "极简毛玻璃深潜专注模式：自由调控起搏与心流双时长、本机 QQ音乐曲目与切歌、一键打开 Mac 备忘录、福格日程与苹果日历 .ics 导出，并与 Angel Beats! 外观原生联动。",
        "version": "1.0.0",
        "hook_priority": 50,
    }

    def __init__(self) -> None:
        self.engine = SkydiveFoggEngine()

    def is_enabled(self) -> bool:
        return self.engine.is_enabled()

    def set_enabled(self, enabled: bool) -> bool:
        return self.engine.set_enabled(enabled)

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        return {"plugin_id": self.id, "status": self.engine.get_status()}


PLUGIN = SkydiveFoggPlugin()
