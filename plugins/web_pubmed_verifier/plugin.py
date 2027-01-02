"""Pluggable Kernel Plugin Entry: Web & PubMed/arXiv Evidence Verifier (#1)."""

from __future__ import annotations

from typing import Any, Dict, List

from plugins.web_pubmed_verifier.engine import WebPubMedVerifierEngine


class WebPubMedVerifierPlugin:
    id = "web_pubmed_verifier"
    name = "联网检索与文献核验 · Evidence Verifier"
    type = "kernel"
    meta = {
        "icon": "search",
        "badge": "PubMed · arXiv · Crossref · 联网循证",
        "description": "自动检索 PubMed / arXiv / Crossref 与联网来源，向蜂群注入真实文献证据并附带可点击引用，减少临床与科研幻觉。",
        "version": "1.0.0",
        "hook_priority": 20,
        "hooks": ["on_before_cloud_prompt", "on_after_final_response"],
    }

    def __init__(self) -> None:
        self.engine = WebPubMedVerifierEngine()

    def is_enabled(self) -> bool:
        return self.engine.is_enabled()

    def set_enabled(self, enabled: bool) -> bool:
        return self.engine.set_enabled(enabled)

    async def on_before_cloud_prompt(
        self,
        *,
        prompt: str,
        history_messages: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        raw_q = str(context.get("raw_user_prompt") or prompt or "")
        if not self.engine.should_trigger(raw_q):
            return {}
        res = await self.engine.verify_and_retrieve(raw_q)
        items = list(res.get("items") or [])
        if not items:
            return {}
        sources_hit = sorted({str(i.get("source") or "") for i in items if i.get("source")})
        return {
            "extra_context": str(res.get("evidence_block") or ""),
            "ecg_notes": [
                f"🔎 文献核验已召回 {len(items)} 条真实来源（{' / '.join(sources_hit)}）"
            ],
            "state": {
                "items": items,
                "references_markdown": str(res.get("references_markdown") or ""),
            },
        }

    def on_after_final_response(
        self,
        *,
        text: str,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self.is_enabled() or not self.engine._config.get("append_citations_footer", True):
            return {}
        st = (context.get("turn_plugin_states") or {}).get(self.id) or {}
        ref_md = str(st.get("references_markdown") or "")
        if not ref_md or "循证检索参考来源" in text:
            return {}
        return {"text": text.rstrip() + ref_md}

    async def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        q = str(context.get("query") or context.get("prompt") or "").strip()
        if q:
            res = await self.engine.verify_and_retrieve(q)
            return {
                "plugin_id": self.id,
                "result": res,
                "slide_markdown": res.get("references_markdown") or "未检索到相关公开文献。",
            }
        status = self.engine.get_status()
        return {
            "plugin_id": self.id,
            "status": status,
            "slide_markdown": (
                "#### 🔎 联网检索与文献核验（Evidence Verifier）\n"
                f"- **状态**：{'✅ 已启用' if status['enabled'] else '⏸️ 已停用'} · 模式 `{status['config']['mode']}`\n"
                f"- **数据源**：{', '.join(status['config']['sources'])}"
            ),
        }


PLUGIN = WebPubMedVerifierPlugin()
