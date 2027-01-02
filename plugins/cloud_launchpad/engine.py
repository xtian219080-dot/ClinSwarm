"""Cloud Launchpad Engine (星云发射台).

Supports 3 explicit user-chosen launch targets every time:
1. `github_new_repo`: Create a new GitHub repo, push `index.html`, enable GitHub Pages -> live URL.
2. `github_portfolio`: Push `<slug>/index.html` into a shared portfolio repo (default `kanade-works`) -> live URL.
3. `google_drive`: Upload formatted HTML or Markdown directly to Google Drive (`gdrive` CLI) -> shareable URL.

Always also saves a clean local staging copy under `DATA_DIR / "launchpad_exports"` so nothing is ever lost.
"""

from __future__ import annotations

import base64
import html as html_lib
import json
import logging
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from kernel.config import DATA_DIR

logger = logging.getLogger("kanade.plugins.cloud_launchpad")

STORE_PATH = DATA_DIR / "cloud_launchpad.json"
EXPORTS_DIR = DATA_DIR / "launchpad_exports"


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9-]+", "-", str(name or "").strip().lower()).strip("-")
    return s[:40] or f"kanade-work-{int(time.time()) % 100000}"


def extract_or_wrap_html(title: str, content: str) -> tuple[str, bool]:
    """If content contains a fenced ```html block or <!DOCTYPE html>, extract it;
    otherwise wrap Markdown/text in a clean standalone Kanade HTML page."""
    raw = str(content or "").strip()
    m = re.search(r"```(?:html|htm)\s*\n([\s\S]*?)```", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip(), True
    if raw.lower().startswith("<!doctype html") or "<html" in raw.lower()[:200]:
        return raw, True
    safe_title = html_lib.escape(title or "Kanade 作品")
    safe_body = html_lib.escape(raw).replace("\n", "<br>\n")
    wrapped = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{safe_title}</title>
<style>
  body {{ margin:0; padding:36px 20px; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif; background:linear-gradient(150deg,#f0f7ff,#fffaf2); color:#1e293b; line-height:1.75; }}
  main {{ max-width:820px; margin:0 auto; background:rgba(255,255,255,0.88); backdrop-filter:blur(12px); border:1px solid rgba(56,189,248,0.22); border-radius:20px; padding:32px 36px; box-shadow:0 18px 48px -20px rgba(37,99,235,0.22); }}
  h1 {{ margin:0 0 18px; font-size:24px; color:#0f172a; border-bottom:1px solid rgba(148,163,184,0.25); padding-bottom:10px; }}
  .foot {{ margin-top:24px; font-size:12px; color:#64748b; text-align:right; }}
</style>
</head>
<body><main><h1>{safe_title}</h1><div>{safe_body}</div><div class="foot">Published via Kanade · 星云发射台</div></main></body>
</html>"""
    return wrapped, False


class CloudLaunchpadEngine:
    def __init__(self, store_path: Optional[Path] = None) -> None:
        self.store_path = store_path or STORE_PATH
        self._data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "enabled": True,
            "default_portfolio_repo": "kanade-works",
            "default_drive_folder_id": "",
            "deployments": [],
        }
        try:
            if self.store_path.exists():
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    base.update(raw)
        except Exception as exc:
            logger.warning("Failed to load cloud_launchpad.json: %s", exc)
        return base

    def _save(self) -> None:
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            self._data["deployments"] = list(self._data.get("deployments") or [])[:50]
            self.store_path.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to save cloud_launchpad.json: %s", exc)

    def is_enabled(self) -> bool:
        return bool(self._data.get("enabled", True))

    def set_enabled(self, enabled: bool) -> bool:
        self._data["enabled"] = bool(enabled)
        self._save()
        return self.is_enabled()

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(updates, dict):
            if "enabled" in updates:
                self._data["enabled"] = bool(updates["enabled"])
            if "default_portfolio_repo" in updates:
                val = _slugify(str(updates["default_portfolio_repo"] or "kanade-works"))
                self._data["default_portfolio_repo"] = val
            if "default_drive_folder_id" in updates:
                self._data["default_drive_folder_id"] = str(updates["default_drive_folder_id"] or "").strip()
            self._save()
        return self.get_status()

    def _record_deployment(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        self._data.setdefault("deployments", []).insert(0, rec)
        self._save()
        return rec

    @staticmethod
    def _gh_owner() -> str:
        if not shutil.which("gh"):
            return ""
        try:
            p = subprocess.run(["gh", "api", "user", "-q", ".login"], capture_output=True, text=True, timeout=6)
            if p.returncode == 0:
                return (p.stdout or "").strip()
        except Exception:
            pass
        return ""

    def launch(
        self,
        *,
        target: str,  # "github_new_repo" | "github_portfolio" | "google_drive"
        title: str,
        content: str,
        repo_name: str = "",
        slug: str = "",
        drive_folder_id: str = "",
        file_format: str = "html",  # "html" | "md"
    ) -> Dict[str, Any]:
        if target not in ("github_new_repo", "github_portfolio", "google_drive"):
            raise ValueError("target 仅支持 github_new_repo / github_portfolio / google_drive")

        clean_title = str(title or "Kanade 作品").strip()
        clean_slug = _slugify(slug or repo_name or clean_title)
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

        html_body, is_native_html = extract_or_wrap_html(clean_title, content)
        ext = "md" if (target == "google_drive" and file_format == "md") else "html"
        local_file = EXPORTS_DIR / f"{clean_slug}.{ext}"
        local_file.write_text(content if ext == "md" else html_body, encoding="utf-8")

        if target in ("github_new_repo", "github_portfolio"):
            if not shutil.which("gh"):
                return {
                    "ok": False,
                    "target": target,
                    "local_path": str(local_file),
                    "error": "本机未检测到 `gh` CLI（请先在终端安装并执行 `gh auth login`），已为你把成品保存到本地：" + str(local_file),
                }
            owner = self._gh_owner()
            if not owner:
                return {
                    "ok": False,
                    "target": target,
                    "local_path": str(local_file),
                    "error": "`gh` 尚未登录 GitHub（请在终端执行 `gh auth login`），成品已保存到本地：" + str(local_file),
                }

            target_repo = (
                _slugify(repo_name or clean_slug)
                if target == "github_new_repo"
                else _slugify(repo_name or self._data.get("default_portfolio_repo") or "kanade-works")
            )
            full_repo = f"{owner}/{target_repo}"
            file_path_in_repo = "index.html" if target == "github_new_repo" else f"{clean_slug}/index.html"

            # Ensure repo exists
            chk = subprocess.run(["gh", "repo", "view", full_repo], capture_output=True, text=True, timeout=10)
            if chk.returncode != 0:
                mk = subprocess.run(
                    ["gh", "repo", "create", full_repo, "--public", "--add-readme", "--description", f"Published via Kanade Cloud Launchpad: {clean_title}"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if mk.returncode != 0:
                    return {"ok": False, "target": target, "local_path": str(local_file), "error": f"创建仓库失败: {(mk.stderr or mk.stdout)[:200]}"}

            # Check existing file sha if updating
            sha = ""
            sha_p = subprocess.run(
                ["gh", "api", f"repos/{full_repo}/contents/{file_path_in_repo}", "-q", ".sha"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if sha_p.returncode == 0:
                sha = (sha_p.stdout or "").strip()

            b64 = base64.b64encode(html_body.encode("utf-8")).decode("ascii")
            put_args = [
                "gh", "api", "-X", "PUT", f"repos/{full_repo}/contents/{file_path_in_repo}",
                "-f", f"message=publish: {clean_title} via Kanade",
                "-f", f"content={b64}",
            ]
            if sha:
                put_args.extend(["-f", f"sha={sha}"])
            put_p = subprocess.run(put_args, capture_output=True, text=True, timeout=15)
            if put_p.returncode != 0:
                return {"ok": False, "target": target, "local_path": str(local_file), "error": f"推送文件失败: {(put_p.stderr or put_p.stdout)[:200]}"}

            # Enable GitHub Pages (idempotent)
            subprocess.run(
                ["gh", "api", "-X", "POST", f"repos/{full_repo}/pages", "-f", "source[branch]=main", "-f", "source[path]=/"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            live_url = (
                f"https://{owner}.github.io/{target_repo}/"
                if target == "github_new_repo"
                else f"https://{owner}.github.io/{target_repo}/{clean_slug}/"
            )
            rec = self._record_deployment(
                {
                    "id": f"dep_{uuid.uuid4().hex[:8]}",
                    "target": target,
                    "title": clean_title,
                    "repo": full_repo,
                    "url": live_url,
                    "repo_url": f"https://github.com/{full_repo}",
                    "local_path": str(local_file),
                    "ts": round(time.time(), 2),
                }
            )
            return {"ok": True, "deployment": rec}

        # Target: Google Drive
        folder_id = str(drive_folder_id or self._data.get("default_drive_folder_id") or "").strip()
        if not shutil.which("gdrive"):
            return {
                "ok": False,
                "target": target,
                "local_path": str(local_file),
                "error": "本机未检测到 `gdrive` CLI，已为你把成品导出到本地：" + str(local_file),
            }
        cmd = ["gdrive", "mutate", "upload", str(local_file)]
        if folder_id:
            cmd.extend(["--parent", folder_id])
        up = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if up.returncode != 0:
            return {"ok": False, "target": target, "local_path": str(local_file), "error": f"Google Drive 上传失败: {(up.stderr or up.stdout)[:200]}"}
        out_txt = (up.stdout or "").strip()
        id_m = re.search(r"ID:\s*([A-Za-z0-9_-]+)", out_txt)
        file_id = id_m.group(1) if id_m else ""
        drive_url = f"https://drive.google.com/file/d/{file_id}/view" if file_id else "https://drive.google.com/"
        rec = self._record_deployment(
            {
                "id": f"dep_{uuid.uuid4().hex[:8]}",
                "target": "google_drive",
                "title": clean_title,
                "file_id": file_id,
                "url": drive_url,
                "local_path": str(local_file),
                "ts": round(time.time(), 2),
            }
        )
        return {"ok": True, "deployment": rec}

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.is_enabled(),
            "gh_available": bool(shutil.which("gh")),
            "gdrive_available": bool(shutil.which("gdrive")),
            "default_portfolio_repo": str(self._data.get("default_portfolio_repo") or "kanade-works"),
            "default_drive_folder_id": str(self._data.get("default_drive_folder_id") or ""),
            "deployments": list(self._data.get("deployments") or [])[:20],
        }
