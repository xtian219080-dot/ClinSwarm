"""Universal Drag-and-Drop Mod Loader & Hook Auto-Loader Bus (v0.2.2).

Supports zero-category flat plugin management for:
- `ui_hook` (`.css` / theme packages): hot-injected frontend CSS without restart.
- `evolution_hook` (`.md` / `.jsonl` / playbook JSON / LoRA patches): dynamically mounted
  into planner & shared memory; disabling triggers instant rollback.
- `tool_hook` (`.py` / MCP server configs): mounted as external tool interfaces (ready for
  desktop agent tools like Skydive).

Security Guardrails:
1. Drop Security Gate: Any dropped package containing `tool_hook` or sensitive permissions
   (`code_exec`, `system_control`, `file_write`, `shell_exec`, `desktop_control`, `network_raw`)
   is NEVER silently activated — it pauses in quarantine (`pending_security_gate`) until
   the user reviews the file manifest & permissions and confirms mounting.
2. Execution Approval Gate: Invoking any `external_tool` / `tool_hook` declaring sensitive
   permissions without `human_approved=True` raises `PermissionApprovalRequired`.
3. Backward compatibility: Preserves all v0.2.1 `ExtensionBus` APIs and `plugins/extensions/`.
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import shutil
import subprocess
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

from kernel.config import BASE_DIR

PLUGINS_DIR = BASE_DIR / "plugins"
EXTENSIONS_DIR = PLUGINS_DIR / "extensions"
RESERVED_PLUGIN_DIRS = {"skills", "extensions", "contract_coder", "bbb_memory", "__pycache__"}

SUPPORTED_DROP_EXTENSIONS = {".zip", ".luma", ".json", ".css", ".md", ".jsonl", ".py"}
SENSITIVE_PERMISSIONS = {
    "code_exec",
    "system_control",
    "file_write",
    "shell_exec",
    "desktop_control",
    "network_raw",
}

HOOK_LABELS: Dict[str, str] = {
    "ui_hook": "外观皮肤 (ui_hook)",
    "evolution_hook": "进化记忆 (evolution_hook)",
    "tool_hook": "外部工具 (tool_hook)",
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
    type: Literal["ui_theme", "external_tool", "evolution_pack", "hybrid_mod"] = "hybrid_mod"
    entry: str = Field(..., min_length=1, max_length=256)
    permissions: List[str] = Field(default_factory=list)
    hooks: List[str] = Field(default_factory=list)
    files: List[str] = Field(default_factory=list)
    enabled: bool = False
    description: str = ""
    protocol: Literal["subprocess", "mcp_stdio", "css", "evolution"] = "css"


def _sanitize_id(raw: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip()).strip("_").lower()
    if not stem:
        stem = f"mod_{uuid.uuid4().hex[:8]}"
    if stem in RESERVED_PLUGIN_DIRS:
        stem = f"mod_{stem}"
    return stem[:48]


def _normalize_hooks_for_manifest(man: ExtensionManifest) -> List[str]:
    if man.hooks:
        return list(dict.fromkeys(man.hooks))
    if man.type == "ui_theme":
        return ["ui_hook"]
    if man.type == "external_tool":
        return ["tool_hook"]
    if man.type == "evolution_pack":
        return ["evolution_hook"]
    return []


def _sniff_file_hooks(rel_path: str, content_bytes: bytes) -> Tuple[List[str], List[str], str]:
    """Infer `(hooks, permissions, protocol)` from a single file's suffix & content."""
    suf = Path(rel_path).suffix.lower()
    if suf == ".css":
        return ["ui_hook"], ["ui_css"], "css"
    if suf in (".md", ".jsonl"):
        return ["evolution_hook"], ["planner_context"], "evolution"
    if suf == ".py":
        return ["tool_hook"], ["code_exec", "file_write", "system_control"], "subprocess"
    if suf == ".json":
        try:
            obj = json.loads(content_bytes.decode("utf-8", errors="ignore"))
        except Exception:
            obj = {}
        if isinstance(obj, dict) and (
            "mcpServers" in obj
            or "command" in obj
            or obj.get("type") == "external_tool"
            or "tool_hook" in (obj.get("hooks") or [])
        ):
            return ["tool_hook"], ["shell_exec", "system_control"], "mcp_stdio"
        return ["evolution_hook"], ["planner_context"], "evolution"
    return [], [], "evolution"


class ExtensionBus:
    def __init__(self, extensions_dir: Optional[Path] = None) -> None:
        if extensions_dir is not None:
            self.extensions_dir = Path(extensions_dir)
            self.mods_dir = self.extensions_dir
            self._scan_dirs = [self.extensions_dir]
        else:
            self.extensions_dir = EXTENSIONS_DIR
            self.mods_dir = PLUGINS_DIR
            self._scan_dirs = [self.extensions_dir, self.mods_dir]

        self._items: Dict[str, Tuple[ExtensionManifest, Path]] = {}
        self._pending_drops: Dict[str, Dict[str, Any]] = {}
        self.reload()

    def reload(self) -> List[Dict[str, Any]]:
        self._items.clear()
        self.extensions_dir.mkdir(parents=True, exist_ok=True)
        self.mods_dir.mkdir(parents=True, exist_ok=True)

        seen_folders: set[Path] = set()
        for base in self._scan_dirs:
            if not base.exists():
                continue
            for manifest_file in sorted(base.glob("*/manifest.json")):
                folder = manifest_file.parent.resolve()
                if folder in seen_folders:
                    continue
                if base == PLUGINS_DIR and manifest_file.parent.name in RESERVED_PLUGIN_DIRS:
                    continue
                seen_folders.add(folder)
                try:
                    raw = json.loads(manifest_file.read_text(encoding="utf-8"))
                    man = ExtensionManifest(**raw)
                    if not man.hooks:
                        man.hooks = _normalize_hooks_for_manifest(man)
                    if not man.files:
                        man.files = sorted(
                            str(p.relative_to(folder))
                            for p in folder.rglob("*")
                            if p.is_file() and p.name != "manifest.json"
                        )
                    self._items[man.id] = (man, folder)
                except Exception:
                    continue
        return self.list_extensions()

    def list_extensions(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for man, _folder in self._items.values():
            d = man.model_dump()
            hooks = _normalize_hooks_for_manifest(man)
            d["hooks"] = hooks
            d["hook_labels"] = [HOOK_LABELS.get(h, h) for h in hooks]
            d["sensitive_permissions"] = [p for p in man.permissions if p in SENSITIVE_PERMISSIONS]
            d["requires_approval"] = len(d["sensitive_permissions"]) > 0 or ("tool_hook" in hooks)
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
        hooks = _normalize_hooks_for_manifest(man)
        # For pure ui_theme packs, enabling one theme disables conflicting ui_theme packs
        if enabled and ("ui_hook" in hooks and man.type == "ui_theme"):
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
        """Import a plugin package via explicit manifest JSON."""
        raw_id = str(manifest_data.get("id") or "").strip()
        safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_id).strip("_")
        if not safe_id:
            raise ValueError("插件 id 不合法")
        manifest_data = {**manifest_data, "id": safe_id}
        ext_type = manifest_data.get("type", "hybrid_mod")
        if ext_type == "ui_theme":
            manifest_data.setdefault("protocol", "css")
            manifest_data.setdefault("hooks", ["ui_hook"])
        elif ext_type == "evolution_pack":
            manifest_data.setdefault("protocol", "evolution")
            manifest_data.setdefault("hooks", ["evolution_hook"])
        elif ext_type == "external_tool":
            manifest_data.setdefault("protocol", "subprocess")
            manifest_data.setdefault("hooks", ["tool_hook"])

        man = ExtensionManifest(**manifest_data)
        folder = self.extensions_dir / man.id
        folder.mkdir(parents=True, exist_ok=True)
        if entry_content is not None:
            entry_name = Path(man.entry).name
            (folder / entry_name).write_text(entry_content, encoding="utf-8")
            if entry_name not in man.files:
                man.files.append(entry_name)
        (folder / "manifest.json").write_text(
            json.dumps(man.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.reload()
        return next(x for x in self.list_extensions() if x["id"] == man.id)

    def ingest_dropped_file(
        self,
        filename: str,
        raw_bytes: bytes,
        confirmed: bool = False,
    ) -> Dict[str, Any]:
        """Drag-and-drop universal mod loader with automatic hook sniffing & tool_hook security gate."""
        clean_name = Path(filename or "mod.txt").name
        suffix = Path(clean_name).suffix.lower()
        if suffix not in SUPPORTED_DROP_EXTENSIONS:
            raise ValueError(
                f"不支持的插件文件格式 `{suffix}`，支持：{', '.join(sorted(SUPPORTED_DROP_EXTENSIONS))}"
            )

        extracted_files: Dict[str, bytes] = {}
        manifest_override: Optional[Dict[str, Any]] = None

        if suffix in (".zip", ".luma"):
            try:
                zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
            except zipfile.BadZipFile as exc:
                raise ValueError(f"压缩包损坏或非合法 ZIP/.luma 格式：{exc}")
            with zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    rel = Path(info.filename)
                    # Strip macOS resource forks & block Zip-Slip path traversal
                    if "__MACOSX" in rel.parts or rel.name.startswith("._"):
                        continue
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ValueError(f"安全拦截：检测到非法路径穿越条目 `{info.filename}`")
                    norm_rel = "/".join(rel.parts)
                    data = zf.read(info)
                    extracted_files[norm_rel] = data
                    if rel.name == "manifest.json" and manifest_override is None:
                        try:
                            parsed = json.loads(data.decode("utf-8"))
                            if isinstance(parsed, dict):
                                manifest_override = parsed
                        except Exception:
                            pass
            if not extracted_files:
                raise ValueError("压缩包为空，未检测到任何插件文件")
            # If everything was nested inside a single top-level directory, strip that wrapper prefix
            top_parts = {Path(p).parts[0] for p in extracted_files if len(Path(p).parts) > 1}
            if len(top_parts) == 1 and all(len(Path(p).parts) > 1 for p in extracted_files):
                prefix = next(iter(top_parts)) + "/"
                extracted_files = {k[len(prefix):]: v for k, v in extracted_files.items()}
        else:
            extracted_files[clean_name] = raw_bytes
            if suffix == ".json":
                try:
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                    if isinstance(parsed, dict) and {"id", "name", "entry"}.issubset(parsed.keys()):
                        manifest_override = parsed
                except Exception:
                    pass

        # Sniff hooks & permissions across all files
        hooks: List[str] = []
        permissions: List[str] = []
        detected_protocol = "evolution"
        primary_entry = ""

        for rel_path, fbytes in sorted(extracted_files.items()):
            if Path(rel_path).name == "manifest.json":
                continue
            f_hooks, f_perms, f_proto = _sniff_file_hooks(rel_path, fbytes)
            for h in f_hooks:
                if h not in hooks:
                    hooks.append(h)
            for p in f_perms:
                if p not in permissions:
                    permissions.append(p)
            if not primary_entry and f_hooks:
                primary_entry = rel_path
                detected_protocol = f_proto
            if "tool_hook" in f_hooks:
                detected_protocol = f_proto

        if manifest_override:
            plugin_id = _sanitize_id(str(manifest_override.get("id") or Path(clean_name).stem))
            plugin_name = str(manifest_override.get("name") or plugin_id).strip()[:80]
            m_hooks = manifest_override.get("hooks") if isinstance(manifest_override.get("hooks"), list) else []
            for h in m_hooks:
                if str(h) not in hooks:
                    hooks.append(str(h))
            m_type = str(manifest_override.get("type") or "")
            if m_type == "ui_theme" and "ui_hook" not in hooks:
                hooks.append("ui_hook")
            elif m_type == "external_tool" and "tool_hook" not in hooks:
                hooks.append("tool_hook")
            elif m_type == "evolution_pack" and "evolution_hook" not in hooks:
                hooks.append("evolution_hook")
            m_perms = manifest_override.get("permissions") if isinstance(manifest_override.get("permissions"), list) else []
            for p in m_perms:
                if str(p) not in permissions:
                    permissions.append(str(p))
            primary_entry = str(manifest_override.get("entry") or primary_entry or clean_name)
            description = str(manifest_override.get("description") or "")
            detected_protocol = str(manifest_override.get("protocol") or detected_protocol)
        else:
            plugin_id = _sanitize_id(Path(clean_name).stem)
            plugin_name = Path(clean_name).stem[:80] or plugin_id
            primary_entry = primary_entry or next(iter(extracted_files.keys()))
            description = f"通过拖放自动识别挂载 ({clean_name})"

        if not hooks:
            hooks = ["evolution_hook"]
            if not permissions:
                permissions = ["planner_context"]

        if hooks == ["ui_hook"]:
            mod_type: Literal["ui_theme", "external_tool", "evolution_pack", "hybrid_mod"] = "ui_theme"
            detected_protocol = "css"
        elif hooks == ["tool_hook"]:
            mod_type = "external_tool"
            if detected_protocol not in ("subprocess", "mcp_stdio"):
                detected_protocol = "subprocess"
        elif hooks == ["evolution_hook"]:
            mod_type = "evolution_pack"
            detected_protocol = "evolution"
        else:
            mod_type = "hybrid_mod"

        file_list = sorted(k for k in extracted_files.keys() if Path(k).name != "manifest.json")
        sensitive = [p for p in permissions if p in SENSITIVE_PERMISSIONS]
        needs_gate = ("tool_hook" in hooks) or bool(sensitive)

        manifest_dict: Dict[str, Any] = {
            "id": plugin_id,
            "name": plugin_name,
            "type": mod_type,
            "entry": primary_entry,
            "permissions": list(dict.fromkeys(permissions)),
            "hooks": list(dict.fromkeys(hooks)),
            "files": file_list,
            "enabled": True,
            "description": description,
            "protocol": detected_protocol if detected_protocol in ("subprocess", "mcp_stdio", "css", "evolution") else "evolution",
        }

        # Security Gate: NEVER silently activate tool_hook or sensitive-permission mods!
        if needs_gate and not confirmed:
            token = f"gate-{uuid.uuid4().hex[:12]}"
            self._pending_drops[token] = {
                "token": token,
                "created_at": time.time(),
                "manifest": manifest_dict,
                "files_map": extracted_files,
            }
            return {
                "status": "pending_security_gate",
                "requires_security_gate": True,
                "pending_token": token,
                "plugin_id": plugin_id,
                "name": plugin_name,
                "hooks": manifest_dict["hooks"],
                "hook_labels": [HOOK_LABELS.get(h, h) for h in manifest_dict["hooks"]],
                "files": file_list,
                "permissions": manifest_dict["permissions"],
                "sensitive_permissions": sensitive,
                "message": "🛡️ 拖放安检门拦截：检测到 tool_hook 或敏感系统权限，请核对文件清单与权限后点击确认挂载。",
            }

        mounted = self._commit_mod_files(manifest_dict, extracted_files)
        return {
            "status": "mounted",
            "requires_security_gate": False,
            "extension": mounted,
            "active_theme_css": self.get_active_theme_css(),
        }

    def confirm_pending_drop(self, pending_token: str, approved: bool) -> Dict[str, Any]:
        """Approve or reject a quarantined tool_hook drop from the Security Gate card."""
        item = self._pending_drops.pop(pending_token, None)
        if not item:
            raise KeyError("安检会话已过期或不存在，请重新拖入插件文件。")
        if not approved:
            return {"status": "rejected", "discarded": True, "plugin_id": item["manifest"]["id"]}
        mounted = self._commit_mod_files(item["manifest"], item["files_map"])
        return {
            "status": "mounted",
            "requires_security_gate": False,
            "extension": mounted,
            "active_theme_css": self.get_active_theme_css(),
        }

    def _commit_mod_files(
        self,
        manifest_dict: Dict[str, Any],
        files_map: Dict[str, bytes],
    ) -> Dict[str, Any]:
        man = ExtensionManifest(**manifest_dict)
        folder = self.mods_dir / man.id
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)
        for rel_path, content in files_map.items():
            if Path(rel_path).name == "manifest.json":
                continue
            target = (folder / rel_path).resolve()
            if not str(target).startswith(str(folder.resolve())):
                raise ValueError(f"非法写入路径: {rel_path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        (folder / "manifest.json").write_text(
            json.dumps(man.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.reload()
        # Apply single-theme toggle rule if pure ui_theme
        if man.enabled and man.type == "ui_theme":
            self.set_enabled(man.id, True)
        return next(x for x in self.list_extensions() if x["id"] == man.id)

    def delete_extension(self, ext_id: str) -> bool:
        pair = self._items.get(ext_id)
        if not pair:
            return False
        _, folder = pair
        shutil.rmtree(folder, ignore_errors=True)
        self._items.pop(ext_id, None)
        return True

    def get_active_theme_css(self) -> str:
        """Return concatenated CSS for currently enabled mods carrying `ui_hook`."""
        chunks: List[str] = []
        for man, folder in self._items.values():
            hooks = _normalize_hooks_for_manifest(man)
            if not man.enabled or ("ui_hook" not in hooks and man.type != "ui_theme"):
                continue
            css_paths = sorted(p for p in folder.rglob("*.css") if p.is_file())
            if not css_paths:
                candidate = folder / Path(man.entry).name
                if candidate.exists() and candidate.suffix.lower() == ".css":
                    css_paths = [candidate]
            for css_file in css_paths:
                chunks.append(
                    f"/* Theme: {man.name} ({man.id}) · {css_file.name} */\n"
                    + css_file.read_text(encoding="utf-8", errors="ignore")
                )
        return "\n\n".join(chunks)

    def get_active_evolution_context(self, max_chars: int = 2400) -> str:
        """Return combined rules/lessons from enabled `evolution_hook` mods (instant rollback when disabled)."""
        blocks: List[str] = []
        for man, folder in self._items.values():
            hooks = _normalize_hooks_for_manifest(man)
            if not man.enabled or ("evolution_hook" not in hooks and man.type != "evolution_pack"):
                continue
            snippets: List[str] = []
            for p in sorted(folder.rglob("*")):
                if not p.is_file() or p.name == "manifest.json":
                    continue
                suf = p.suffix.lower()
                if suf == ".md":
                    txt = p.read_text(encoding="utf-8", errors="ignore").strip()
                    if txt:
                        snippets.append(txt[:900])
                elif suf == ".jsonl":
                    lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                    parsed_lines = []
                    for ln in lines[-8:]:
                        try:
                            obj = json.loads(ln)
                            if isinstance(obj, dict):
                                strat = obj.get("improved_strategy") or obj.get("principle") or obj.get("content") or ln
                                topic = obj.get("topic") or obj.get("name") or ""
                                parsed_lines.append(f"- {topic}: {strat}" if topic else f"- {strat}")
                        except Exception:
                            parsed_lines.append(f"- {ln[:160]}")
                    if parsed_lines:
                        snippets.append("\n".join(parsed_lines))
                elif suf == ".json":
                    try:
                        obj = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
                        if isinstance(obj, dict):
                            principle = obj.get("principle") or obj.get("improved_strategy") or json.dumps(obj, ensure_ascii=False)[:400]
                            snippets.append(f"- {obj.get('name', p.stem)}: {principle}")
                    except Exception:
                        pass
            if snippets:
                blocks.append(f"【插件 {man.name} ({man.id})】\n" + "\n".join(snippets))
        combined = "\n\n".join(blocks)
        return combined[:max_chars]

    def export_extension_archive(self, ext_id: str) -> Tuple[str, bytes]:
        """Export an installed plugin directory into a shareable `.luma` (ZIP) archive."""
        pair = self._items.get(ext_id)
        if not pair:
            raise KeyError(f"未找到插件: {ext_id}")
        _, folder = pair
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(folder.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    zf.write(p, arcname=str(p.relative_to(folder)))
        return f"{ext_id}.luma", buf.getvalue()

    def export_playbook_as_mod(self, playbook_entries: List[Dict[str, Any]]) -> Tuple[str, bytes]:
        """Bundle pain-feedback distilled lessons into a standalone shareable `.luma` evolution_hook plugin."""
        mod_id = f"playbook_lessons_{time.strftime('%Y%m%d')}"
        md_lines = ["# Helix • Luma 痛觉避坑策略包", ""]
        for idx, it in enumerate(playbook_entries[:50], start=1):
            topic = str(it.get("topic") or "通用任务")
            reason = str(it.get("failure_reason") or "")
            strat = str(it.get("improved_strategy") or "")
            md_lines.append(f"{idx}. **{topic}** | 错因：{reason} → 避坑策略：{strat}")
        if not playbook_entries:
            md_lines.append("暂无痛觉纠偏条目，提交 👎 纠偏后将自动沉淀至此。")

        jsonl_body = "\n".join(json.dumps(it, ensure_ascii=False) for it in playbook_entries[:100])
        manifest = {
            "id": mod_id,
            "name": f"避坑策略包 ({len(playbook_entries)} 条)",
            "type": "evolution_pack",
            "entry": "lessons.md",
            "hooks": ["evolution_hook"],
            "permissions": ["planner_context"],
            "files": ["lessons.md", "playbook.jsonl"],
            "enabled": True,
            "description": "由 Helix • Luma 痛觉纠偏池一键导出的独立进化策略插件，可拖放复现或禁用回滚。",
            "protocol": "evolution",
        }
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            zf.writestr("lessons.md", "\n".join(md_lines) + "\n")
            zf.writestr("playbook.jsonl", jsonl_body + ("\n" if jsonl_body else ""))
        return f"{mod_id}.luma", buf.getvalue()

    async def execute_external_tool(
        self,
        ext_id: str,
        payload: Optional[Dict[str, Any]] = None,
        human_approved: bool = False,
        timeout_sec: float = 15.0,
    ) -> Dict[str, Any]:
        """Run an enabled `external_tool` / `tool_hook` with strict human-approval gate on sensitive permissions."""
        pair = self._items.get(ext_id)
        if not pair:
            raise KeyError(f"未找到外部工具插件: {ext_id}")
        man, folder = pair
        hooks = _normalize_hooks_for_manifest(man)
        if man.type != "external_tool" and "tool_hook" not in hooks:
            raise ValueError(f"插件 {ext_id} 不包含 tool_hook / external_tool 能力")
        if not man.enabled:
            raise ValueError(f"插件 {ext_id} 当前未启用")

        sensitive = [p for p in man.permissions if p in SENSITIVE_PERMISSIONS]
        if sensitive and not human_approved:
            raise PermissionApprovalRequired(ext_id=ext_id, permissions=sensitive)

        entry_path = folder / man.entry
        if not entry_path.exists():
            entry_path = folder / Path(man.entry).name
        if not entry_path.exists():
            # Fallback to first .py file inside mod folder
            py_files = sorted(folder.rglob("*.py"))
            if py_files:
                entry_path = py_files[0]
        if not entry_path.exists():
            raise FileNotFoundError(f"未找到工具入口文件: {man.entry}")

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
