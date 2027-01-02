"""Pluggable Kernel Plugin Entry: Clinical & Personal Privacy Shield (#6)."""

from __future__ import annotations

from typing import Any, Dict, List

from plugins.privacy_shield.engine import PrivacyShieldEngine


class PrivacyShieldPlugin:
    id = "privacy_shield"
    name = "临床与隐私脱敏防火墙 · Privacy Shield"
    type = "kernel"
    meta = {
        "icon": "shield",
        "badge": "本地零泄露脱敏 · 自动还原",
        "description": "请求发往云端前在本地自动将患者姓名、住院号、手机号、身份证、邮箱、密钥与自定义敏感词替换为占位符，回复返回后再本地无感还原。",
        "version": "1.0.0",
        "hook_priority": 90,
        "hooks": ["on_before_cloud_prompt", "on_after_final_response"],
    }

    def __init__(self) -> None:
        self.engine = PrivacyShieldEngine()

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
        if not self.is_enabled() or context.get("local_only"):
            return {}
        fwd: Dict[str, str] = {}
        rev: Dict[str, str] = {}
        counters: Dict[str, int] = {}
        total_counts: Dict[str, int] = {}

        redacted_prompt, rev, p_counts = self.engine.redact_text(
            prompt, forward_map=fwd, reverse_map=rev, counters=counters
        )
        for k, v in p_counts.items():
            total_counts[k] = total_counts.get(k, 0) + v

        redacted_history: List[Dict[str, Any]] = []
        for msg in (history_messages or []):
            m2 = dict(msg)
            if isinstance(m2.get("content"), str):
                r_c, rev, h_counts = self.engine.redact_text(
                    m2["content"], forward_map=fwd, reverse_map=rev, counters=counters
                )
                m2["content"] = r_c
                for k, v in h_counts.items():
                    total_counts[k] = total_counts.get(k, 0) + v
            redacted_history.append(m2)

        total_hits = sum(total_counts.values())
        if total_hits <= 0:
            return {}

        self.engine.record_protection(total_hits)
        return {
            "prompt": redacted_prompt,
            "history_messages": redacted_history,
            "ecg_notes": [
                f"🛡️ 隐私防火墙已在本地脱敏 {total_hits} 处敏感信息（{len(rev)} 个独立实体），云端不可见原文"
            ],
            "state": {
                "reverse_map": rev,
                "total_hits": total_hits,
            },
        }

    def on_after_final_response(
        self,
        *,
        text: str,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self.is_enabled() or not self.engine._config.get("auto_restore", True):
            return {}
        st = (context.get("turn_plugin_states") or {}).get(self.id) or {}
        rev_map = st.get("reverse_map") or {}
        if not rev_map:
            return {}
        restored, count = self.engine.restore_text(text, rev_map)
        if count <= 0:
            return {}
        return {
            "text": restored,
            "ecg_notes": [f"🔓 隐私防火墙已在本地无感还原 {count} 处脱敏占位符"],
        }

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        sample = str(context.get("text") or "").strip()
        if sample:
            res = self.engine.preview(sample)
            return {"plugin_id": self.id, "preview": res}
        st = self.engine.get_status()
        return {
            "plugin_id": self.id,
            "status": st,
            "slide_markdown": (
                "#### 🛡️ 临床与隐私脱敏防火墙（Privacy Shield）\n"
                f"- **状态**：{'✅ 已启用' if st['enabled'] else '⏸️ 已停用'} · 自动还原：{'开' if st['auto_restore'] else '关'}\n"
                f"- **累计拦截**：{st['stats']['total_redactions']} 处敏感信息（保护 {st['stats']['turns_protected']} 轮对话）"
            ),
        }


PLUGIN = PrivacyShieldPlugin()
