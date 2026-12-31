"""Pre-installed UI Plugin: BBB Memory (双轨血脑屏障记忆管理)."""

from __future__ import annotations

import time
from typing import Any, Dict

from kernel.config import load_settings
from kernel.memory import list_private_memory, list_shared_memory


class BBBMemoryPlugin:
    id = "bbb_memory"
    name = "双轨记忆 · BBB"
    type = "ui"
    meta = {
        "icon": "shield",
        "badge": "血脑屏障 · 双轨记忆",
        "description": "管理本地绝对隔离的 mem_private.json 与脱敏共享的 mem_shared.json。",
        "version": "0.1.0",
    }

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        project_id = str(context.get("project_id", "global"))
        settings = load_settings()
        shared = list_shared_memory(project_id=project_id)
        private = list_private_memory()

        slide_md = (
            "#### 🛡️ 血脑屏障（BBB）状态简报\n"
            f"- **物理隔离锁**：{'🔒 已强制锁定（私密记忆严禁出境）' if settings.bbb_private_locked else '⚠️ 未锁定'}\n"
            f"- **私密记忆（仅本机）**：{len(private)} 条（永不拼接至云端请求）\n"
            f"- **脱敏共享记忆**：{len(shared)} 条"
        )

        return {
            "plugin_id": self.id,
            "locked": settings.bbb_private_locked,
            "private_count": len(private),
            "shared_count": len(shared),
            "slide_markdown": slide_md,
            "timestamp": time.time(),
        }


PLUGIN = BBBMemoryPlugin()
