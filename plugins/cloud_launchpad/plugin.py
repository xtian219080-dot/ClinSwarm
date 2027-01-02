"""Pluggable Kernel Plugin Entry: Cloud Launchpad (星云发射台)."""

from __future__ import annotations

from typing import Any, Dict

from plugins.cloud_launchpad.engine import CloudLaunchpadEngine


class CloudLaunchpadPlugin:
    id = "cloud_launchpad"
    name = "星云发射台 · Cloud Launchpad"
    type = "ui"
    meta = {
        "icon": "rocket",
        "badge": "GitHub Pages · Google Drive · 每次自选",
        "description": "将 Kanade 生成的 HTML 作品或 Markdown 笔记一键发布至 GitHub Pages（新建独立仓库 / 存入作品集仓库）或同步至 Google Drive，每次发射均由你自选去向。",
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
