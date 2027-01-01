"""Universal Compute Registry (`data/models_registry.json`).

Security Invariant:
- API keys NEVER reside in `models_registry.json` or frontend payloads.
- Registry entries only reference environment variable names (`api_key_env`), resolved
  server-side from `.env` / process environment at dispatch time.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from kernel.config import DATA_DIR

REGISTRY_PATH = DATA_DIR / "models_registry.json"


DEFAULT_VERTEX_PROJECT = "gen-lang-client-0420090509"
DEFAULT_VERTEX_LOCATION = "global"


class ComputeNodeSpec(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    display_name: str = Field(..., min_length=1, max_length=80)
    provider_type: Literal["mlx_local", "doctors_py", "openai_compat", "vertex_ai"] = "openai_compat"
    base_url: str = ""
    model_id: str = ""
    api_key_env: str = ""
    vertex_project: str = ""
    vertex_location: str = ""
    vertex_publisher: Literal["auto", "google", "anthropic"] = "auto"
    price_in_per_1m: float = Field(default=2.0, ge=0.0)
    price_out_per_1m: float = Field(default=6.0, ge=0.0)
    enabled: bool = True
    role_tags: List[str] = Field(default_factory=list)


NodeSpec = ComputeNodeSpec


DEFAULT_VERTEX_NODES: List[Dict[str, Any]] = [
    {
        "id": "vertex_gemini",
        "display_name": "Vertex Gemini (Helium)",
        "provider_type": "vertex_ai",
        "base_url": "",
        "model_id": "gemini-helium",
        "api_key_env": "",
        "vertex_project": DEFAULT_VERTEX_PROJECT,
        "vertex_location": DEFAULT_VERTEX_LOCATION,
        "vertex_publisher": "google",
        "price_in_per_1m": 9.0,
        "price_out_per_1m": 36.0,
        "enabled": True,
        "role_tags": ["vertex", "gemini", "multimodal", "long_context", "reasoning", "worker"],
    },
    {
        "id": "vertex_claude_sonnet",
        "display_name": "Vertex Claude Sonnet",
        "provider_type": "vertex_ai",
        "base_url": "",
        "model_id": "claude-sonnet-5-6",
        "api_key_env": "",
        "vertex_project": DEFAULT_VERTEX_PROJECT,
        "vertex_location": DEFAULT_VERTEX_LOCATION,
        "vertex_publisher": "anthropic",
        "price_in_per_1m": 22.0,
        "price_out_per_1m": 108.0,
        "enabled": False,
        "role_tags": ["vertex", "claude", "coder", "critique", "reasoning", "worker"],
    },
    {
        "id": "vertex_claude_opus",
        "display_name": "Vertex Claude Opus",
        "provider_type": "vertex_ai",
        "base_url": "",
        "model_id": "claude-opus-5-6",
        "api_key_env": "",
        "vertex_project": DEFAULT_VERTEX_PROJECT,
        "vertex_location": DEFAULT_VERTEX_LOCATION,
        "vertex_publisher": "anthropic",
        "price_in_per_1m": 36.0,
        "price_out_per_1m": 180.0,
        "enabled": False,
        "role_tags": ["vertex", "claude", "council", "critique", "reasoning", "worker"],
    },
    {
        "id": "vertex_claude_fable",
        "display_name": "Vertex Claude Fable",
        "provider_type": "vertex_ai",
        "base_url": "",
        "model_id": "claude-fable",
        "api_key_env": "",
        "vertex_project": DEFAULT_VERTEX_PROJECT,
        "vertex_location": DEFAULT_VERTEX_LOCATION,
        "vertex_publisher": "anthropic",
        "price_in_per_1m": 22.0,
        "price_out_per_1m": 108.0,
        "enabled": False,
        "role_tags": ["vertex", "claude", "writing", "reasoning", "worker"],
    },
]


DEFAULT_REGISTRY: List[Dict[str, Any]] = [
    {
        "id": "local_mlx",
        "display_name": "本地主脑 MLX (Gemma 4)",
        "provider_type": "mlx_local",
        "base_url": "http://127.0.0.1:8080/v1",
        "model_id": "gemma-4-12B-it-4bit",
        "api_key_env": "",
        "price_in_per_1m": 0.0,
        "price_out_per_1m": 0.0,
        "enabled": True,
        "role_tags": ["orchestrator", "propagator", "worker"],
    },
    {
        "id": "medgemma",
        "display_name": "医学专科 MLX (MedGemma)",
        "provider_type": "mlx_local",
        "base_url": "http://127.0.0.1:8080/v1",
        "model_id": "medgemma",
        "api_key_env": "",
        "price_in_per_1m": 0.0,
        "price_out_per_1m": 0.0,
        "enabled": True,
        "role_tags": ["medical_worker", "worker"],
    },
    *DEFAULT_VERTEX_NODES,
    {
        "id": "deepseek",
        "display_name": "DeepSeek",
        "provider_type": "doctors_py",
        "base_url": "https://api.deepseek.com/v1",
        "model_id": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
        "price_in_per_1m": 2.0,
        "price_out_per_1m": 8.0,
        "enabled": True,
        "role_tags": ["coder", "reasoning", "worker"],
    },
    {
        "id": "mimo",
        "display_name": "MiMo",
        "provider_type": "doctors_py",
        "base_url": "",
        "model_id": "mimo-v2-flash",
        "api_key_env": "MIMO_API_KEY",
        "price_in_per_1m": 1.0,
        "price_out_per_1m": 3.0,
        "enabled": True,
        "role_tags": ["fast", "review", "general"],
    },
    {
        "id": "kimi",
        "display_name": "Kimi",
        "provider_type": "doctors_py",
        "base_url": "https://api.moonshot.cn/v1",
        "model_id": "moonshot-v1-8k",
        "api_key_env": "MOONSHOT_API_KEY",
        "price_in_per_1m": 3.0,
        "price_out_per_1m": 12.0,
        "enabled": True,
        "role_tags": ["critique", "long_context", "research"],
    },
    {
        "id": "mistral",
        "display_name": "Mistral",
        "provider_type": "doctors_py",
        "base_url": "https://api.mistral.ai/v1",
        "model_id": "mistral-large-latest",
        "api_key_env": "MISTRAL_API_KEY",
        "price_in_per_1m": 2.5,
        "price_out_per_1m": 7.5,
        "enabled": True,
        "role_tags": ["contract", "safety", "multilingual"],
    },
    {
        "id": "minimax",
        "display_name": "MiniMax",
        "provider_type": "doctors_py",
        "base_url": "",
        "model_id": "MiniMax-Text-01",
        "api_key_env": "MINIMAX_API_KEY",
        "price_in_per_1m": 2.0,
        "price_out_per_1m": 8.0,
        "enabled": False,
        "role_tags": ["writing", "synthesis"],
    },
]


def ensure_registry_file() -> List[Dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        REGISTRY_PATH.write_text(
            json.dumps(DEFAULT_REGISTRY, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return [dict(item) for item in DEFAULT_REGISTRY]
    try:
        data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            changed = False
            # Non-destructive one-time migration: seed built-in vertex_ai presets when upgrading from v0.3.0
            has_vertex = any(isinstance(x, dict) and x.get("provider_type") == "vertex_ai" for x in data)
            merged = list(data)
            if not has_vertex:
                existing_ids = {str(x.get("id", "")) for x in merged if isinstance(x, dict)}
                added = [dict(v) for v in DEFAULT_VERTEX_NODES if v["id"] not in existing_ids]
                if added:
                    insert_at = next(
                        (i for i, x in enumerate(merged) if isinstance(x, dict) and x.get("provider_type") != "mlx_local"),
                        len(merged),
                    )
                    merged[insert_at:insert_at] = added
                    changed = True
            # Non-destructive upgrade of untouched legacy Vertex Claude preset IDs
            legacy_vertex_map = {
                ("vertex_claude_sonnet", "claude-sonnet-4-5@20250929"): "claude-sonnet-5-6",
                ("vertex_claude_opus", "claude-opus-4-5@20251101"): "claude-opus-5-6",
            }
            for item in merged:
                if not isinstance(item, dict):
                    continue
                key = (str(item.get("id", "")), str(item.get("model_id", "")).strip())
                if key in legacy_vertex_map:
                    item["model_id"] = legacy_vertex_map[key]
                    changed = True
            if changed:
                REGISTRY_PATH.write_text(
                    json.dumps(merged, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            return merged
    except Exception:
        pass
    return [dict(item) for item in DEFAULT_REGISTRY]


def list_registry_nodes() -> List[ComputeNodeSpec]:
    raw = ensure_registry_file()
    out: List[ComputeNodeSpec] = []
    for item in raw:
        try:
            out.append(ComputeNodeSpec(**item))
        except Exception:
            continue
    return out


def save_registry_nodes(nodes: List[ComputeNodeSpec]) -> List[ComputeNodeSpec]:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Strip any accidental raw secret if someone mistakenly typed sk-... into api_key_env
    clean_payload = []
    for n in nodes:
        d = n.model_dump()
        env_name = str(d.get("api_key_env", "")).strip()
        if env_name.startswith(("sk-", "AIza")) or len(env_name) > 64 or " " in env_name:
            raise ValueError("安全红线拦截：api_key_env 只能填写 .env 中的环境变量名（如 OPENAI_API_KEY），严禁填入明文密钥。")
        d["api_key_env"] = env_name
        clean_payload.append(d)
    REGISTRY_PATH.write_text(
        json.dumps(clean_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return [ComputeNodeSpec(**d) for d in clean_payload]


def get_node_spec(node_id: str) -> Optional[ComputeNodeSpec]:
    for n in list_registry_nodes():
        if n.id == node_id:
            return n
    return None


def upsert_registry_node(spec: ComputeNodeSpec) -> ComputeNodeSpec:
    nodes = list_registry_nodes()
    replaced = False
    for idx, existing in enumerate(nodes):
        if existing.id == spec.id:
            nodes[idx] = spec
            replaced = True
            break
    if not replaced:
        nodes.append(spec)
    save_registry_nodes(nodes)
    return spec


def delete_registry_node(node_id: str) -> bool:
    if node_id == "local_mlx":
        raise ValueError("内置本地大脑 MLX 节点不可删除。")
    nodes = list_registry_nodes()
    filtered = [n for n in nodes if n.id != node_id]
    if len(filtered) == len(nodes):
        return False
    save_registry_nodes(filtered)
    return True


def resolve_api_key(env_var_name: str) -> Optional[str]:
    """Server-side only lookup of API key from environment (never returned to frontend)."""
    if not env_var_name:
        return None
    val = os.environ.get(env_var_name.strip())
    return val.strip() if val else None


def find_nodes_by_role(role: str, enabled_only: bool = True) -> List[ComputeNodeSpec]:
    """Return registry nodes carrying a specific role tag (e.g., orchestrator, propagator, worker, medical_worker)."""
    out: List[ComputeNodeSpec] = []
    for n in list_registry_nodes():
        tags = set(n.role_tags or [])
        if n.provider_type == "mlx_local":
            tags.add("worker")
        if role in tags and (not enabled_only or n.enabled):
            out.append(n)
    return out


def is_local_mlx_node(node_id: str) -> bool:
    """Return True if node_id maps to a local Apple MLX model (shares 16GB unified memory)."""
    spec = get_node_spec(node_id)
    if spec is not None:
        return spec.provider_type == "mlx_local"
    return node_id in ("local_mlx", "medgemma")


def estimate_cost_cny(
    spec: Optional[ComputeNodeSpec],
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    if not spec or spec.provider_type == "mlx_local":
        return 0.0
    cost_in = (max(0, prompt_tokens) / 1_000_000.0) * float(spec.price_in_per_1m)
    cost_out = (max(0, completion_tokens) / 1_000_000.0) * float(spec.price_out_per_1m)
    return round(cost_in + cost_out, 6)
