"""Pluggable Kernel Plugin Entry: MCP Universal Bridge (#7)."""

from __future__ import annotations

from typing import Any, Dict, List

from plugins.mcp_bridge.engine import MCPBridgeEngine


class MCPBridgePlugin:
    id = "mcp_bridge"
    name = "MCP 万能接口桥 · MCP Bridge"
    type = "kernel"
    meta = {
        "icon": "plug",
        "badge": "HTTP / stdio · 工具发现 · 审批门禁",
        "description": "标准 Model Context Protocol (MCP) 客户端桥接器，一键接入 Zotero、Obsidian、Notion、本地数据库等外部工具，并支持按策略人工审批调用。",
        "version": "1.0.0",
        "hook_priority": 30,
        "hooks": ["on_before_cloud_prompt"],
    }

    def __init__(self) -> None:
        self.engine = MCPBridgeEngine()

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
        manifest = self.engine.build_prompt_tool_manifest()
        if not manifest:
            return {}
        st = self.engine.get_status()
        return {
            "extra_context": manifest,
            "ecg_notes": [
                f"🔌 MCP 接口桥已挂载 {st['enabled_server_count']} 个服务（共 {st['total_tools']} 个工具，策略：{st['approval_policy']}）"
            ],
        }

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        st = self.engine.get_status()
        return {
            "plugin_id": self.id,
            "status": st,
            "slide_markdown": (
                "#### 🔌 MCP 万能接口桥（MCP Bridge）\n"
                f"- **状态**：{'✅ 已启用' if st['enabled'] else '⏸️ 已停用'} · 审批策略 `{st['approval_policy']}`\n"
                f"- **已挂载服务**：{st['enabled_server_count']} / {st['server_count']}（已发现 {st['total_tools']} 个工具）"
            ),
        }


PLUGIN = MCPBridgePlugin()
