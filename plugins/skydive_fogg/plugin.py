"""Pluggable Kernel Plugin Entry: Skydive & Fogg Studio (深潜奏鸣)."""

from __future__ import annotations

from typing import Any, Dict

from plugins.skydive_fogg.engine import SkydiveFoggEngine


class SkydiveFoggPlugin:
    id = "skydive_fogg"
    name = "深潜奏鸣 · Skydive & Fogg Studio"
    type = "ui"
    meta = {
        "icon": "waves",
        "badge": "自由调双时长 · QQ音乐联动 · 一键备忘录 · 苹果日历",
        "description": "全屏毛玻璃深潜伴学舱：2min 试学无感滑行至 25min 番茄钟（双时长自由调控）、本机 QQ音乐曲目读取与切歌/暂停、一键打开 Mac 备忘录记杂念、福格微习惯与 .ics 苹果日历导出。",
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
