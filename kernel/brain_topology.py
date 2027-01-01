"""Kanade Dynamic Brain Topology & Brainstem Pacemaker Gate (v0.3).

Replaces the rigid single-model "local brain" bottleneck with a biologically-inspired,
dynamically reconfigurable multi-region brain topology:

- Brainstem Pacemaker (deterministic, 0ms): enforces BBB `local_only`, 16GB memory guard,
  core directives, and adaptive node-health timeout cooldowns (eliminating repeated 90s hangs).
- Sensory Cortex (local, 0 MLX VRAM): pypdf / PDFKit / macOS Apple Vision offline OCR /
  conversation parsers.
- Hippocampus (local): Notebook sources + SQLite FTS5 cross-session episodic recall +
  human-editable `MEMORY.md`.
- Prefrontal Conductor (morphable topology): dynamically switches between:
    * `reflex`        — single fastest healthy node
    * `hybrid_dual`   — local sensory/memory + healthy fast-slow prefrontal pair
    * `council`       — multi-node brain deliberation + consensus synthesis
    * `local_offline` — 100% air-gapped local MLX loop
- Hands Worker (free ¥0 cloud assistant): separate optional local node binding for bulk
  pre-work, formatting, distillation, and background memory consolidation.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Literal, Optional, Tuple

from kernel.config import DATA_DIR

BRAIN_TOPOLOGY_CONFIG_PATH = DATA_DIR / "brain_topology.json"

BrainMode = Literal["auto", "reflex", "hybrid_dual", "council", "local_offline"]

DEFAULT_BRAIN_TOPOLOGY_CONFIG: Dict[str, Any] = {
    "mode": "auto",
    "conductor_node": "local_mlx",
    "hands_node": "local_mlx",
    "auto_failover_on_timeout": True,
    "timeout_cooldown_sec": 180,
}

# In-memory live health registry (per process) for adaptive timeout failover
_NODE_HEALTH: Dict[str, Dict[str, Any]] = {}


def load_brain_topology_config() -> Dict[str, Any]:
    cfg = dict(DEFAULT_BRAIN_TOPOLOGY_CONFIG)
    if BRAIN_TOPOLOGY_CONFIG_PATH.exists():
        try:
            raw = json.loads(BRAIN_TOPOLOGY_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg.update({k: v for k, v in raw.items() if k in DEFAULT_BRAIN_TOPOLOGY_CONFIG})
        except Exception:
            pass
    if cfg.get("mode") not in ("auto", "reflex", "hybrid_dual", "council", "local_offline"):
        cfg["mode"] = "auto"
    return cfg


def save_brain_topology_config(patch: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_brain_topology_config()
    for k in DEFAULT_BRAIN_TOPOLOGY_CONFIG:
        if k in patch and patch[k] is not None:
            cfg[k] = patch[k]
    if cfg.get("mode") not in ("auto", "reflex", "hybrid_dual", "council", "local_offline"):
        cfg["mode"] = "auto"
    cfg["timeout_cooldown_sec"] = max(30, min(900, int(cfg.get("timeout_cooldown_sec") or 180)))
    BRAIN_TOPOLOGY_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    BRAIN_TOPOLOGY_CONFIG_PATH.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return cfg


def record_node_health(
    node_id: str,
    *,
    ok: bool,
    latency_ms: int = 0,
    error: str = "",
) -> None:
    """Update live node health telemetry; consecutive timeouts trigger short cooldown."""
    now = time.time()
    entry = _NODE_HEALTH.setdefault(
        node_id,
        {
            "ok_count": 0,
            "fail_count": 0,
            "consecutive_failures": 0,
            "last_latency_ms": 0,
            "last_error": "",
            "cooldown_until": 0.0,
            "updated_at": now,
        },
    )
    entry["last_latency_ms"] = int(latency_ms or 0)
    entry["updated_at"] = now
    if ok:
        entry["ok_count"] += 1
        entry["consecutive_failures"] = 0
        entry["last_error"] = ""
        entry["cooldown_until"] = 0.0
    else:
        entry["fail_count"] += 1
        entry["consecutive_failures"] += 1
        entry["last_error"] = str(error or "")[:200]
        err_low = entry["last_error"].lower()
        is_timeout_or_offline = any(
            k in err_low
            for k in ("超时", "timeout", "timed out", "未启动", "connection", "refused", "offline", "离线")
        )
        cfg = load_brain_topology_config()
        if cfg.get("auto_failover_on_timeout", True) and (
            is_timeout_or_offline or entry["consecutive_failures"] >= 2
        ):
            cooldown = int(cfg.get("timeout_cooldown_sec") or 180)
            entry["cooldown_until"] = now + cooldown


def is_node_in_cooldown(node_id: str) -> Tuple[bool, str]:
    """Return `(in_cooldown, reason)` if node recently timed out or went offline."""
    entry = _NODE_HEALTH.get(node_id)
    if not entry:
        return False, ""
    rem = float(entry.get("cooldown_until", 0.0)) - time.time()
    if rem > 0:
        reason = entry.get("last_error") or "近期推理超时"
        return True, f"{reason}（冷静期剩余 {int(rem)}s）"
    return False, ""


def reset_node_health(node_id: Optional[str] = None) -> None:
    if node_id:
        _NODE_HEALTH.pop(node_id, None)
    else:
        _NODE_HEALTH.clear()


def get_node_health_snapshot() -> Dict[str, Any]:
    now = time.time()
    out: Dict[str, Any] = {}
    for nid, info in _NODE_HEALTH.items():
        rem = max(0, int(float(info.get("cooldown_until", 0.0)) - now))
        out[nid] = {
            **info,
            "in_cooldown": rem > 0,
            "cooldown_remaining_sec": rem,
        }
    return out


def _estimate_task_complexity(
    prompt: str,
    has_attachments: bool,
    has_notebook_sources: bool,
    effective_mode: str,
) -> Literal["light", "medium", "heavy"]:
    p = (prompt or "").strip()
    heavy_kw = (
        "架构", "深度", "对比", "综述", "押题", "论述", "设计方案", "多维度",
        "vibe", "可视化", "交互", "代码", "重构", "辩论", "挑刺", "系统",
        "architecture", "benchmark", "comprehensive", "interactive",
    )
    if effective_mode == "swarm" and (
        len(p) >= 120 or has_attachments or has_notebook_sources or any(k in p.lower() for k in heavy_kw)
    ):
        if len(p) >= 200 or (has_attachments and has_notebook_sources) or any(
            k in p.lower() for k in ("架构", "押题", "辩论", "深度", "vibe", "重构")
        ):
            return "heavy"
        return "medium"
    if len(p) <= 45 and not has_attachments and not has_notebook_sources and effective_mode == "chat":
        return "light"
    return "medium"


def _rank_cloud_nodes(
    available_cloud_nodes: List[str],
    *,
    has_attachments: bool = False,
    has_notebook_sources: bool = False,
) -> List[str]:
    """Order cloud nodes so healthy nodes come first and Vertex AI multimodal/long-context nodes are scheduled cleanly."""
    if not available_cloud_nodes:
        return []
    try:
        from kernel.registry import get_node_spec
    except Exception:
        get_node_spec = None  # type: ignore

    def _score(idx_nid: Tuple[int, str]) -> Tuple[int, int, int]:
        idx, nid = idx_nid
        in_cd, _ = is_node_in_cooldown(nid)
        cd_pen = 1 if in_cd else 0
        priority = 0
        if get_node_spec is not None and (has_attachments or has_notebook_sources):
            spec = get_node_spec(nid)
            if spec and spec.provider_type == "vertex_ai":
                tags = set(spec.role_tags or [])
                if has_attachments and ("multimodal" in tags or "gemini" in tags):
                    priority = -2
                elif has_notebook_sources and ("long_context" in tags or "vertex" in tags):
                    priority = -1
        return (cd_pen, priority, idx)

    return [nid for _, nid in sorted(enumerate(available_cloud_nodes), key=_score)]


def plan_brain_topology(
    *,
    prompt: str,
    effective_mode: str,
    local_only_locked: bool,
    available_local_nodes: List[str],
    available_cloud_nodes: List[str],
    order_directives: Optional[Dict[str, Any]] = None,
    has_attachments: bool = False,
    has_notebook_sources: bool = False,
    has_episodic_hits: bool = False,
    has_semantic_memory: bool = False,
    sensory_notes: Optional[List[str]] = None,
    config_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministic Brainstem Pacemaker: select active brain topology for this turn."""
    cfg = dict(load_brain_topology_config())
    if config_override:
        cfg.update(config_override)

    dirs = order_directives or {}
    requested_brain_mode: str = str(cfg.get("mode") or "auto")
    conductor_local = str(cfg.get("conductor_node") or "local_mlx")
    hands_local = str(cfg.get("hands_node") or conductor_local or "local_mlx")

    if available_local_nodes:
        if conductor_local not in available_local_nodes:
            conductor_local = available_local_nodes[0]
        if hands_local not in available_local_nodes:
            hands_local = available_local_nodes[0]

    local_cooldown, cooldown_reason = is_node_in_cooldown(conductor_local)
    hands_cooldown, _ = is_node_in_cooldown(hands_local)
    ranked_cloud = _rank_cloud_nodes(
        available_cloud_nodes,
        has_attachments=has_attachments,
        has_notebook_sources=has_notebook_sources,
    )

    # Forced air-gapped local mode
    if local_only_locked or requested_brain_mode == "local_offline" or not ranked_cloud:
        topo_mode = "local_offline"
        label = "纯本地离线闭环"
        prefrontal_nodes = [conductor_local]
        failover_used = False
        reason = (
            "BBB local_only 物理断网保护"
            if local_only_locked
            else ("已锁定纯本地离线大脑" if requested_brain_mode == "local_offline" else "无可用云端节点")
        )
    else:
        complexity = _estimate_task_complexity(
            prompt=prompt,
            has_attachments=has_attachments,
            has_notebook_sources=has_notebook_sources,
            effective_mode=effective_mode,
        )
        if requested_brain_mode != "auto":
            topo_mode = requested_brain_mode
        elif effective_mode == "chat" and complexity == "light":
            topo_mode = "reflex"
        elif complexity == "heavy" or dirs.get("prefer_discussion") or dirs.get("require_critique"):
            topo_mode = "council"
        else:
            topo_mode = "hybrid_dual"

        failover_used = False
        if topo_mode == "reflex":
            label = "单核轻拍（Reflex）"
            if dirs.get("prefer_local_for_simple") and available_local_nodes and not local_cooldown:
                prefrontal_nodes = [conductor_local]
                reason = "遵循核心指令：简单任务走本地快速脑区（¥0）"
            elif local_cooldown:
                prefrontal_nodes = ranked_cloud[:1]
                failover_used = True
                reason = f"本地脑区处于冷静期（{cooldown_reason}），自动切云端轻拍"
            else:
                prefrontal_nodes = ranked_cloud[:1] or [conductor_local]
                reason = "轻量任务单核直出，最低延迟"
        elif topo_mode == "council":
            label = "深度协奏委员会（Brain Council）"
            prefrontal_nodes = []
            if not local_cooldown and available_local_nodes:
                prefrontal_nodes.append(conductor_local)
            else:
                failover_used = bool(local_cooldown)
            for cn in ranked_cloud[:2]:
                if cn not in prefrontal_nodes:
                    prefrontal_nodes.append(cn)
            reason = (
                f"复杂任务启用多脑区协奏（本地冷静期已自动降权：{cooldown_reason}）"
                if failover_used
                else "复杂任务启用多脑区深度协奏（本地记忆/隐私 + 云端推理/挑刺）"
            )
        else:
            topo_mode = "hybrid_dual"
            label = "异构双脑协奏（Fast-Slow）"
            if local_cooldown:
                prefrontal_nodes = ranked_cloud[:2]
                failover_used = True
                reason = f"本地主脑刚超时（{cooldown_reason}），已由云端双脑无缝接力，避免再次干等 90s"
            else:
                prefrontal_nodes = [conductor_local, *ranked_cloud[:1]]
                reason = "本地感知/海马体零成本前置 + 本地/云端异构双脑协同"

    sensory_active = list(sensory_notes or [])
    if not sensory_active:
        sensory_active = ["文本直通"]

    hippo_active: List[str] = []
    if has_notebook_sources:
        hippo_active.append("Notebook 资料源")
    if has_episodic_hits:
        hippo_active.append("FTS5 跨会话情景")
    if has_semantic_memory:
        hippo_active.append("MEMORY.md 语义记忆")
    if not hippo_active:
        hippo_active.append("会话工作记忆")

    hands_duties: List[str] = []
    if not hands_cooldown:
        hands_duties = ["长文分块预处理", "后台记忆巩固"]
        if dirs.get("require_local_distill"):
            hands_duties.append("末层本地蒸馏")

    # Performance & Anti-90s Timeout Guard:
    # Skip redundant local contract_lock when local is in cooldown, in reflex mode,
    # or when prompt is already well-specified / accompanied by Notebook/file attachments.
    skip_local_contract_lock = (
        local_cooldown
        or topo_mode == "reflex"
        or (len((prompt or "").strip()) >= 140 and (has_attachments or has_notebook_sources))
    )
    skip_local_vlm = local_cooldown
    # Always avoid burning two extra 90s local MLX calls for forward compression;
    # rely on deterministic chunked retrieval instead!
    skip_mlx_compression = True

    prefrontal_str = " + ".join(prefrontal_nodes) if prefrontal_nodes else "fallback"
    path_summary = (
        f"感知: {' / '.join(sensory_active[:2])} → "
        f"海马体: {'+'.join(hippo_active)} → "
        f"前额叶[{label}]: {prefrontal_str}"
    )

    return {
        "topology_mode": topo_mode,
        "requested_mode": requested_brain_mode,
        "label": label,
        "reason": reason,
        "failover_used": failover_used,
        "local_in_cooldown": local_cooldown,
        "cooldown_reason": cooldown_reason,
        "conductor_node": conductor_local,
        "hands_node": hands_local,
        "skip_local_contract_lock": skip_local_contract_lock,
        "skip_local_vlm": skip_local_vlm,
        "skip_mlx_compression": skip_mlx_compression,
        "path_summary": path_summary,
        "regions": {
            "sensory": sensory_active,
            "hippocampus": hippo_active,
            "prefrontal": {
                "mode": topo_mode,
                "nodes": prefrontal_nodes,
                "failover_used": failover_used,
            },
            "hands": {
                "node": hands_local,
                "active": not hands_cooldown,
                "duties": hands_duties,
            },
        },
    }
