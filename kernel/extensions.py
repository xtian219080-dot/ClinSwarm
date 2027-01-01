"""Dual-Track Extension Bus — Track B: External Themes & Tools (`plugins/extensions/*/manifest.json`).

Standard `manifest.json` schema:
- id: str
- name: str
- type: "ui_theme" | "external_tool"
- entry: str (relative CSS file for ui_theme, or script/MCP command for external_tool)
- permissions: list[str]
- enabled: bool

Security Guardrail:
- Any `external_tool` declaring sensitive permissions (`system_control`, `file_write`,
  `shell_exec`, `desktop_control`, `network_raw`) MUST receive explicit `human_approved=True`
  for every sensitive execution — raises `PermissionApprovalRequired` otherwise.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from kernel.config import BASE_DIR

EXTENSIONS_DIR = BASE_DIR / "plugins" / "extensions"
SENSITIVE_PERMISSIONS = {
    "system_control",
    "file_write",
    "shell_exec",
    "desktop_control",
    "network_raw",
}


class PermissionApprovalRequired(PermissionError):
    """Raised when an external_tool with sensitive permissions is invoked without explicit human approval."""

    def __init__(self, ext_id: str, permissions: List[str]) -> None:
        self.ext_id = ext_id
        self.permissions = permissions
        super().__init__(
            f"安全护栏拦截：外部插件 `{ext_id}` 声明了敏感权限 {permissions}，必须经人类弹窗确认放行后方可执行。"
        )


class ExtensionManifest(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=80)
    type: Literal["ui_theme", "external_tool"]
    entry: str = Field(..., min_length=1, max_length=256)
    permissions: List[str] = Field(default_factory=list)
    enabled: bool = False
    description: str = ""
    protocol: Literal["subprocess", "mcp_stdio", "css"] = "css"


class ExtensionBus:
    def __init__(self, extensions_dir: Optional[Path] = None) -> None:
        self.extensions_dir = extensions_dir or EXTENSIONS_DIR
        self._items: Dict[str, tuple[ExtensionManifest, Path]] = {}
        self.reload()

    def reload(self) -> List[Dict[str, Any]]:
        self._items.clear()
        self.extensions_dir.mkdir(parents=True, exist_ok=True)
        for manifest_file in sorted(self.extensions_dir.glob("*/manifest.json")):
            try:
                raw = json.loads(manifest_file.read_text(encoding="utf-8"))
                man = ExtensionManifest(**raw)
                self._items[man.id] = (man, manifest_file.parent)
            except Exception:
                continue
        return self.list_extensions()

    def list_extensions(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for man, _folder in self._items.values():
            d = man.model_dump()
            d["sensitive_permissions"] = [p for p in man.permissions if p in SENSITIVE_PERMISSIONS]
            d["requires_approval"] = len(d["sensitive_permissions"]) > 0
            out.append(d)
        return out

    def get(self, ext_id: str) -> Optional[ExtensionManifest]:
        pair = self._items.get(ext_id)
        return pair[0] if pair else None

    def set_enabled(self, ext_id: str, enabled: bool) -> Dict[str, Any]:
        pair = self._items.get(ext_id)
        if not pair:
            raise KeyError(f"未找到外部插件: {ext_id}")
        man, folder = pair
        # For ui_theme, enabling one theme disables other ui_theme packs to avoid CSS collision
        if enabled and man.type == "ui_theme":
            for oid, (oman, ofolder) in self._items.items():
                if oid != ext_id and oman.type == "ui_theme" and oman.enabled:
                    oman.enabled = False
                    (ofolder / "manifest.json").write_text(
                        json.dumps(oman.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
                    )
        man.enabled = enabled
        (folder / "manifest.json").write_text(
            json.dumps(man.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return next(x for x in self.list_extensions() if x["id"] == ext_id)

    def import_extension(
        self,
        manifest_data: Dict[str, Any],
        entry_content: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Import a Track-B external theme or tool package into `plugins/extensions/<id>/`."""
        raw_id = str(manifest_data.get("id") or "").strip()
        safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_id).strip("_")
        if not safe_id:
            raise ValueError("插件 id 不合法")
        manifest_data = {**manifest_data, "id": safe_id}
        if manifest_data.get("type") == "ui_theme":
            manifest_data.setdefault("protocol", "css")
        else:
            manifest_data.setdefault("protocol", "subprocess")

        man = ExtensionManifest(**manifest_data)
        folder = self.extensions_dir / man.id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "manifest.json").write_text(
            json.dumps(man.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if entry_content is not None:
            # Prevent path traversal
            entry_name = Path(man.entry).name
            (folder / entry_name).write_text(entry_content, encoding="utf-8")
        self.reload()
        return next(x for x in self.list_extensions() if x["id"] == man.id)

    def delete_extension(self, ext_id: str) -> bool:
        pair = self._items.get(ext_id)
        if not pair:
            return False
        _, folder = pair
        import shutil

        shutil.rmtree(folder, ignore_errors=True)
        self._items.pop(ext_id, None)
        return True

    def get_active_theme_css(self) -> str:
        """Return concatenated CSS for currently enabled `ui_theme` extension(s)."""
        chunks: List[str] = []
        for man, folder in self._items.values():
            if man.type == "ui_theme" and man.enabled:
                css_file = folder / Path(man.entry).name
                if css_file.exists():
                    chunks.append(f"/* Theme: {man.name} ({man.id}) */\n" + css_file.read_text(encoding="utf-8"))
        return "\n\n".join(chunks)

    async def execute_external_tool(
        self,
        ext_id: str,
        payload: Optional[Dict[str, Any]] = None,
        human_approved: bool = False,
        timeout_sec: float = 15.0,
    ) -> Dict[str, Any]:
        """Run an enabled `external_tool` with strict human-approval gate on sensitive permissions."""
        pair = self._items.get(ext_id)
        if not pair:
            raise KeyError(f"未找到外部工具插件: {ext_id}")
        man, folder = pair
        if man.type != "external_tool":
            raise ValueError(f"插件 {ext_id} 不是 external_tool 类型")
        if not man.enabled:
            raise ValueError(f"插件 {ext_id} 当前未启用")

        sensitive = [p for p in man.permissions if p in SENSITIVE_PERMISSIONS]
        if sensitive and not human_approved:
            raise PermissionApprovalRequired(ext_id=ext_id, permissions=sensitive)

        entry_path = folder / Path(man.entry).name
        if not entry_path.exists():
            raise FileNotFoundError(f"未找到工具入口文件: {entry_path.name}")

        stdin_json = json.dumps(payload or {}, ensure_ascii=False)
        cmd = ["python3", str(entry_path)] if entry_path.suffix == ".py" else [str(entry_path)]

        def _run() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                cmd,
                input=stdin_json,
                text=True,
                capture_output=True,
                timeout=timeout_sec,
                cwd=str(folder),
            )

        proc = await asyncio.to_thread(_run)
        return {
            "ext_id": ext_id,
            "returncode": proc.returncode,
            "ok": proc.returncode == 0,
            "stdout": proc.stdout.strip()[:4000],
            "stderr": proc.stderr.strip()[:1000],
        }
