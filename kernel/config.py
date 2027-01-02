"""Microkernel physical fuse & sovereign configuration management.

Never reads, modifies, or exposes `.env` secrets to frontend or logs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Literal
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("HELIX_LUMA_DATA_DIR", str(BASE_DIR / "data")))
DATA_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_PATH = DATA_DIR / "settings.json"

# Hard-coded absolute ceiling to prevent runaway costs even if config is tampered
ABSOLUTE_MAX_BUDGET_CNY = 100.00


NodeSeatMode = Literal["active", "standby", "disabled"]
NodeRoleTier = Literal["commander", "worker", "auto"]

DEFAULT_COMMANDER_NODE_HINTS = frozenset({
    "cf_opus",
    "cf_astra",
    "vertex_claude_opus",
    "vertex_claude_sonnet",
    "vertex_claude_fable",
    "vertex_gemini",
})

DEFAULT_WORKER_NODE_HINTS = frozenset({
    "deepseek",
    "local_mlx",
    "mimo",
    "kimi",
    "mistral",
    "minimax",
})


class KernelSettings(BaseModel):
    # 1. Physical Fuses
    budget_limit_cny: float = Field(default=5.0, ge=0.001, le=ABSOLUTE_MAX_BUDGET_CNY)
    max_rounds: int = Field(default=30, ge=1, le=200)
    node_timeout_sec: float = Field(default=120.0, ge=2.0, le=1800.0)

    # 2. Blood-Brain Barrier (BBB)
    bbb_private_locked: bool = Field(default=True)

    # 3. Compute Nodes & Google Vertex AI Defaults
    mlx_base_url: str = Field(default="http://127.0.0.1:8080/v1")
    mlx_model: str = Field(default="Qwen/Qwen2.5-7B-Instruct-4bit")
    vertex_project_id: str = Field(default="gen-lang-client-0420090509")
    vertex_location: str = Field(default="global")
    vertex_proxy_url: str = Field(default="")
    enabled_nodes: Dict[str, bool] = Field(
        default_factory=lambda: {
            "local_mlx": True,
            "cf_opus": True,
            "cf_astra": True,
            "vertex_gemini": True,
            "vertex_claude_sonnet": False,
            "vertex_claude_opus": False,
            "vertex_claude_fable": False,
            "deepseek": True,
            "mimo": True,
            "kimi": True,
            "mistral": True,
            "minimax": False,
        }
    )
    # Three-state node seats: "active" (常驻主力), "standby" (静默替补), "disabled" (停用)
    node_modes: Dict[str, NodeSeatMode] = Field(default_factory=dict)
    # Lightweight tier role: "commander" (指挥/架构), "worker" (工蜂), "auto" (自动推断)
    node_roles: Dict[str, NodeRoleTier] = Field(default_factory=dict)
    standby_auto_failover: bool = Field(default=True)

    # 4. Evolution Sovereignty & Appearance
    evolution_mode: Literal["human_approval", "frozen"] = Field(default="human_approval")
    theme: Literal["dark", "light"] = Field(default="dark")
    lambda_cost: float = Field(default=10.0, ge=0.0, le=500.0)
    dev_reload: bool = Field(default=False)

    def get_node_mode(self, node_id: str, default_enabled: bool = False) -> NodeSeatMode:
        """Resolve effective three-state mode with seamless legacy `enabled_nodes` fallback."""
        nid = str(node_id or "").strip()
        if nid in self.node_modes and self.node_modes[nid] in ("active", "standby", "disabled"):
            return self.node_modes[nid]
        return "active" if self.enabled_nodes.get(nid, default_enabled) else "disabled"

    def set_node_mode(self, node_id: str, mode: NodeSeatMode) -> None:
        nid = str(node_id or "").strip()
        if not nid:
            return
        clean_mode: NodeSeatMode = mode if mode in ("active", "standby", "disabled") else "disabled"
        self.node_modes[nid] = clean_mode
        # Keep legacy `enabled_nodes` in sync: only `active` is auto-enabled by default
        self.enabled_nodes[nid] = clean_mode == "active"

    def get_node_role(self, node_id: str) -> Literal["commander", "worker"]:
        """Resolve effective hierarchical role tier (commander vs worker)."""
        nid = str(node_id or "").strip()
        explicit = self.node_roles.get(nid, "auto")
        if explicit in ("commander", "worker"):
            return explicit
        low = nid.lower()
        if nid in DEFAULT_COMMANDER_NODE_HINTS or any(k in low for k in ("opus", "astra", "claude", "gpt", "gemini", "pro", "o1", "o3")):
            return "commander"
        if nid in DEFAULT_WORKER_NODE_HINTS or any(k in low for k in ("deepseek", "mlx", "flash", "mini", "haiku", "mimo", "kimi", "mistral")):
            return "worker"
        return "worker"


def load_settings() -> KernelSettings:
    if SETTINGS_PATH.exists():
        try:
            raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            settings = KernelSettings(**raw)
            # Backfill missing node_modes from enabled_nodes seamlessly
            changed = False
            for nid, on in settings.enabled_nodes.items():
                if nid not in settings.node_modes:
                    settings.node_modes[nid] = "active" if on else "disabled"
                    changed = True
            if changed:
                save_settings(settings)
            return settings
        except Exception:
            pass
    settings = KernelSettings()
    for nid, on in settings.enabled_nodes.items():
        settings.node_modes[nid] = "active" if on else "disabled"
    save_settings(settings)
    return settings


def save_settings(settings: KernelSettings) -> KernelSettings:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Keep enabled_nodes & node_modes consistent on save
    for nid, mode in list(settings.node_modes.items()):
        settings.enabled_nodes[nid] = mode == "active"
    for nid, on in list(settings.enabled_nodes.items()):
        if nid not in settings.node_modes:
            settings.node_modes[nid] = "active" if on else "disabled"
    SETTINGS_PATH.write_text(
        json.dumps(settings.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return settings
