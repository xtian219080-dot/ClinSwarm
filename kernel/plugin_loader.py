"""Everything-as-a-Plugin Hot-Pluggable Loader.

Scans `plugins/*/plugin.py` for objects/modules exposing:
- id: str
- name: str
- type: Literal["skill", "ui"]
- run(context: dict) -> dict | Awaitable[dict]
- meta: dict
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional

from kernel.config import BASE_DIR

PLUGINS_DIR = BASE_DIR / "plugins"


class PluginRegistry:
    def __init__(self) -> None:
        self._plugins: Dict[str, Dict[str, Any]] = {}
        self.reload()

    def reload(self) -> List[Dict[str, Any]]:
        self._plugins.clear()
        if not PLUGINS_DIR.exists():
            return []

        for plugin_file in sorted(PLUGINS_DIR.glob("*/plugin.py")):
            try:
                mod_name = f"clinswarm_plugin_{plugin_file.parent.name}"
                spec = importlib.util.spec_from_file_location(mod_name, str(plugin_file))
                if not spec or not spec.loader:
                    continue
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)

                plugin_obj = getattr(mod, "PLUGIN", mod)
                pid = getattr(plugin_obj, "id", None)
                pname = getattr(plugin_obj, "name", None)
                ptype = getattr(plugin_obj, "type", None)
                prun = getattr(plugin_obj, "run", None)
                pmeta = getattr(plugin_obj, "meta", {})

                if not (pid and pname and ptype in ("skill", "ui", "kernel") and callable(prun)):
                    continue

                self._plugins[str(pid)] = {
                    "id": str(pid),
                    "name": str(pname),
                    "type": str(ptype),
                    "meta": dict(pmeta) if isinstance(pmeta, dict) else {},
                    "run": prun,
                    "instance": plugin_obj,
                    "path": str(plugin_file),
                }
            except Exception:
                continue
        return self.list_plugins()

    def is_enabled(self, plugin_id: str) -> bool:
        plugin = self._plugins.get(plugin_id)
        if not plugin:
            return False
        inst = plugin.get("instance")
        fn = getattr(inst, "is_enabled", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return False
        return True

    def set_enabled(self, plugin_id: str, enabled: bool) -> bool:
        plugin = self._plugins.get(plugin_id)
        if not plugin:
            raise KeyError(f"未找到插件: {plugin_id}")
        inst = plugin.get("instance")
        fn = getattr(inst, "set_enabled", None)
        if callable(fn):
            return bool(fn(bool(enabled)))
        return bool(enabled)

    def list_plugins(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": p["id"],
                "name": p["name"],
                "type": p["type"],
                "meta": p["meta"],
                "enabled": self.is_enabled(p["id"]),
            }
            for p in self._plugins.values()
        ]

    def get(self, plugin_id: str) -> Optional[Dict[str, Any]]:
        return self._plugins.get(plugin_id)

    def get_instance(self, plugin_id: str) -> Optional[Any]:
        plugin = self._plugins.get(plugin_id)
        return plugin.get("instance") if plugin else None

    async def execute(self, plugin_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        plugin = self._plugins.get(plugin_id)
        if not plugin:
            raise KeyError(f"未找到插件: {plugin_id}")
        fn = plugin["run"]
        res = fn(context)
        if inspect.isawaitable(res):
            res = await res
        return res if isinstance(res, dict) else {"result": res}

    # --- Minimal Standard Microkernel Hooks (Zero hardcoded plugin business logic) ---

    def dispatch_before_rhythm_select(
        self,
        *,
        project_id: str,
        user_prompt: str,
        default_rhythm: str,
        available_rhythms: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Hook 1: Allow an enabled plugin to refine/override this turn's active rhythm.

        Returns `{selected_rhythm, confidence, reason, is_cross_rhythm}` or `None` to fall back
        seamlessly to the microkernel's default rhythm selection.
        """
        valid_ids = {str(r.get("id") or "") for r in (available_rhythms or []) if isinstance(r, dict)}
        for pid, entry in self._plugins.items():
            if not self.is_enabled(pid):
                continue
            inst = entry.get("instance")
            hook = getattr(inst, "on_before_rhythm_select", None)
            if not callable(hook):
                continue
            try:
                res = hook(
                    project_id=project_id,
                    user_prompt=user_prompt,
                    default_rhythm=default_rhythm,
                    available_rhythms=available_rhythms,
                )
                if isinstance(res, dict) and str(res.get("selected_rhythm") or "") in valid_ids:
                    return res
            except Exception:
                continue
        return None

    def dispatch_after_turn_feedback(self, turn_record: Dict[str, Any]) -> None:
        """Hook 2: Push read-only post-turn telemetry to enabled plugins after Fast-Loop tuning."""
        snapshot = dict(turn_record or {})
        for pid, entry in self._plugins.items():
            if not self.is_enabled(pid):
                continue
            inst = entry.get("instance")
            hook = getattr(inst, "on_after_turn_feedback", None)
            if not callable(hook):
                continue
            try:
                hook(dict(snapshot))
            except Exception:
                continue

    def _ordered_enabled_plugins(self) -> List[tuple[str, Dict[str, Any]]]:
        items = [(pid, entry) for pid, entry in self._plugins.items() if self.is_enabled(pid)]
        items.sort(key=lambda kv: (int((kv[1].get("meta") or {}).get("hook_priority", 50)), kv[0]))
        return items

    async def dispatch_before_cloud_prompt(
        self,
        *,
        prompt: str,
        history_messages: List[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Hook 3: Allow enabled plugins to enrich or sanitize prompt/history before cloud dispatch."""
        cur_prompt = str(prompt or "")
        cur_history = [dict(m) for m in (history_messages or []) if isinstance(m, dict)]
        extra_blocks: List[str] = []
        ecg_notes: List[str] = []
        plugin_states: Dict[str, Any] = {}

        for pid, entry in self._ordered_enabled_plugins():
            inst = entry.get("instance")
            hook = getattr(inst, "on_before_cloud_prompt", None)
            if not callable(hook):
                continue
            try:
                res = hook(
                    prompt=cur_prompt,
                    history_messages=cur_history,
                    context=dict(context or {}),
                )
                if inspect.isawaitable(res):
                    res = await res
                if not isinstance(res, dict):
                    continue
                if isinstance(res.get("prompt"), str):
                    cur_prompt = res["prompt"]
                if isinstance(res.get("history_messages"), list):
                    cur_history = res["history_messages"]
                if isinstance(res.get("extra_context"), str) and res["extra_context"].strip():
                    extra_blocks.append(res["extra_context"].strip())
                for note in (res.get("ecg_notes") or []):
                    if isinstance(note, str) and note.strip():
                        ecg_notes.append(note.strip())
                if "state" in res:
                    plugin_states[pid] = res["state"]
            except Exception:
                continue

        if extra_blocks:
            cur_prompt = "\n\n".join(extra_blocks) + "\n\n" + cur_prompt
        return {
            "prompt": cur_prompt,
            "history_messages": cur_history,
            "ecg_notes": ecg_notes,
            "plugin_states": plugin_states,
        }

    def dispatch_before_node_dispatch(
        self,
        *,
        candidate_nodes: List[str],
        available_cloud_nodes: List[str],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Hook 4: Allow enabled plugins (e.g. budget metronome) to adjust candidate nodes before dispatch."""
        cur_nodes = list(candidate_nodes or [])
        ecg_notes: List[str] = []
        for pid, entry in self._ordered_enabled_plugins():
            inst = entry.get("instance")
            hook = getattr(inst, "on_before_node_dispatch", None)
            if not callable(hook):
                continue
            try:
                res = hook(
                    candidate_nodes=list(cur_nodes),
                    available_cloud_nodes=list(available_cloud_nodes or []),
                    context=dict(context or {}),
                )
                if not isinstance(res, dict):
                    continue
                if isinstance(res.get("nodes"), list) and res["nodes"]:
                    cur_nodes = [str(n) for n in res["nodes"] if str(n).strip()]
                for note in (res.get("ecg_notes") or []):
                    if isinstance(note, str) and note.strip():
                        ecg_notes.append(note.strip())
            except Exception:
                continue
        return {"nodes": cur_nodes, "ecg_notes": ecg_notes}

    def dispatch_after_final_response(
        self,
        *,
        text: str,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Hook 5: Allow enabled plugins to post-process final response (e.g. restore redacted PII, append citations)."""
        cur_text = str(text or "")
        ecg_notes: List[str] = []
        for pid, entry in self._ordered_enabled_plugins():
            inst = entry.get("instance")
            hook = getattr(inst, "on_after_final_response", None)
            if not callable(hook):
                continue
            try:
                res = hook(text=cur_text, context=dict(context or {}))
                if not isinstance(res, dict):
                    continue
                if isinstance(res.get("text"), str):
                    cur_text = res["text"]
                for note in (res.get("ecg_notes") or []):
                    if isinstance(note, str) and note.strip():
                        ecg_notes.append(note.strip())
            except Exception:
                continue
        return {"text": cur_text, "ecg_notes": ecg_notes}

