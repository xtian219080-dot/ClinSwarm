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

                if not (pid and pname and ptype in ("skill", "ui") and callable(prun)):
                    continue

                self._plugins[str(pid)] = {
                    "id": str(pid),
                    "name": str(pname),
                    "type": str(ptype),
                    "meta": dict(pmeta) if isinstance(pmeta, dict) else {},
                    "run": prun,
                    "path": str(plugin_file),
                }
            except Exception:
                continue
        return self.list_plugins()

    def list_plugins(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": p["id"],
                "name": p["name"],
                "type": p["type"],
                "meta": p["meta"],
            }
            for p in self._plugins.values()
        ]

    def get(self, plugin_id: str) -> Optional[Dict[str, Any]]:
        return self._plugins.get(plugin_id)

    async def execute(self, plugin_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        plugin = self._plugins.get(plugin_id)
        if not plugin:
            raise KeyError(f"未找到插件: {plugin_id}")
        fn = plugin["run"]
        res = fn(context)
        if inspect.isawaitable(res):
            res = await res
        return res if isinstance(res, dict) else {"result": res}
