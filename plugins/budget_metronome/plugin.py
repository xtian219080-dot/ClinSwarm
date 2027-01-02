"""Pluggable Kernel Plugin Entry: Budget Metronome (#5)."""

from __future__ import annotations

from typing import Any, Dict, List

from plugins.budget_metronome.engine import BudgetMetronomeEngine


class BudgetMetronomePlugin:
    id = "budget_metronome"
    name = "账单与预算节拍器 · Budget Metronome"
    type = "kernel"
    meta = {
        "icon": "gauge",
        "badge": "日/单轮预算 · 节点账单 · 超线自动降级",
        "description": "按日、按项目、按模型统计真实 Token 与花销，超预算时自动将高价旗舰席位切到高性价比节点。",
        "version": "1.0.0",
        "hook_priority": 40,
        "hooks": ["on_before_node_dispatch", "on_after_turn_feedback"],
    }

    def __init__(self) -> None:
        self.engine = BudgetMetronomeEngine()

    def is_enabled(self) -> bool:
        return self.engine.is_enabled()

    def set_enabled(self, enabled: bool) -> bool:
        return self.engine.set_enabled(enabled)

    def on_before_node_dispatch(
        self,
        *,
        candidate_nodes: List[str],
        available_cloud_nodes: List[str],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self.engine.check_and_adjust_nodes(
            candidate_nodes=candidate_nodes,
            available_cloud_nodes=available_cloud_nodes,
            turn_spent_cny=float(context.get("spent_cny") or 0.0),
        )

    def on_after_turn_feedback(self, turn_record: Dict[str, Any]) -> None:
        self.engine.record_turn(turn_record)

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        dash = self.engine.get_dashboard()
        return {
            "plugin_id": self.id,
            "dashboard": dash,
            "slide_markdown": (
                "#### 💰 账单与预算节拍器（Budget Metronome）\n"
                f"- **今日花销**：¥{dash['today_cny']:.4f}（≈ \\${dash['today_usd']:.4f}） / 日预算 ¥{dash['daily_budget_cny']:.2f}\n"
                f"- **状态**：`{dash['budget_state']}` · 累计记录 {dash['total_turns']} 轮"
            ),
        }


PLUGIN = BudgetMetronomePlugin()
