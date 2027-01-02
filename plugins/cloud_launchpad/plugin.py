"""Pluggable Kernel Plugin Entry: Cloud Launchpad (星云发射台)."""

from __future__ import annotations

from typing import Any, Dict

from plugins.cloud_launchpad.engine import CloudLaunchpadEngine


class CloudLaunchpadPlugin:
    id = "cloud_launchpad"
    name = "云端释放 · Release"
    type = "ui"
    meta = {
        "icon": "rocket",
        "badge": "GitHub Pages · Google Drive · 每次自选",
        "description": "将生成的 HTML 作品或笔记一键释放至 GitHub Pages（独立仓库 / 作品集）或同步至 Google Drive，每次均由你自选去向。",
        "version": "1.0.0",
        "hook_priority": 55,
    }

    def __init__(self) -> None:
        self.engine = CloudLaunchpadEngine()

    def is_enabled(self) -> bool:
        return self.engine.is_enabled()

    def set_enabled(self, enabled: bool) -> bool:
        return self.engine.set_enabled(enabled)

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        return {"plugin_id": self.id, "status": self.engine.get_status()}


PLUGIN = CloudLaunchpadPlugin()
