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


class KernelSettings(BaseModel):
    # 1. Physical Fuses
    budget_limit_cny: float = Field(default=5.0, ge=0.001, le=ABSOLUTE_MAX_BUDGET_CNY)
    max_rounds: int = Field(default=30, ge=1, le=200)
    node_timeout_sec: float = Field(default=120.0, ge=2.0, le=300.0)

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

    # 4. Evolution Sovereignty & Appearance
    evolution_mode: Literal["human_approval", "frozen"] = Field(default="human_approval")
    theme: Literal["dark", "light"] = Field(default="dark")
    lambda_cost: float = Field(default=10.0, ge=0.0, le=500.0)
    dev_reload: bool = Field(default=False)


def load_settings() -> KernelSettings:
    if SETTINGS_PATH.exists():
        try:
            raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            return KernelSettings(**raw)
        except Exception:
            pass
    settings = KernelSettings()
    save_settings(settings)
    return settings


def save_settings(settings: KernelSettings) -> KernelSettings:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(
        json.dumps(settings.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return settings
