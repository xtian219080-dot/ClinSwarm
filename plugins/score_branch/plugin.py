"""Pluggable Kernel Plugin Entry: Score Branch & Context Scalpel (平行乐章)."""

from __future__ import annotations

from typing import Any, Dict, List

from plugins.score_branch.engine import ScoreBranchEngine


class ScoreBranchPlugin:
    id = "score_branch"
    name = "平行乐章 · Score Branch & Scalpel"
    type = "kernel"
    meta = {
        "icon": "git-branch",
        "badge": "对话分叉树 · 单轮静音手术刀 · 分支合流",
        "description": "从任意历史轮次无损分叉出平行乐章、换模型对比重跑与分支合流；支持对过期/跑偏轮次一键静音，节省 Token 并保持注意力纯净。",
        "version": "1.0.0",
        "hook_priority": 10,
        "hooks": ["on_before_cloud_prompt"],
    }

    def __init__(self) -> None:
        self.engine = ScoreBranchEngine()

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
        sid = str(context.get("session_id") or "")
        filtered, muted_cnt = self.engine.filter_history_for_cloud(
            session_id=sid,
            history_messages=history_messages,
        )
        if muted_cnt <= 0:
            return {}
        return {
            "history_messages": filtered,
            "ecg_notes": [f"🎼 上下文手术刀已静音 {muted_cnt} 轮历史对话，云端上下文更清爽省费"],
        }

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        sid = str(context.get("session_id") or "default")
        return {"plugin_id": self.id, "state": self.engine.get_session_state(sid)}


PLUGIN = ScoreBranchPlugin()
