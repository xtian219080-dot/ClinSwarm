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

BrainMode = Literal["auto", "emergent", "reflex", "hybrid_dual", "council", "local_offline"]
VALID_BRAIN_MODES = frozenset({"auto", "emergent", "reflex", "hybrid_dual", "council", "local_offline"})

DEFAULT_BRAIN_TOPOLOGY_CONFIG: Dict[str, Any] = {
    "mode": "emergent",
    "thalamus_node": "local_mlx",
    "cloud_cortex_node": "auto",
    "conductor_node": "local_mlx",
    "hands_node": "local_mlx",
    "slow_brain_pool": ["cf_opus", "cf_astra", "deepseek"],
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
    if cfg.get("mode") not in VALID_BRAIN_MODES:
        cfg["mode"] = "emergent"
    # Sync thalamus_node <-> conductor_node seamlessly
    thalamus = str(cfg.get("thalamus_node") or cfg.get("conductor_node") or "local_mlx")
    cfg["thalamus_node"] = thalamus
    cfg["conductor_node"] = thalamus
    cfg["cloud_cortex_node"] = str(cfg.get("cloud_cortex_node") or "auto").strip() or "auto"
    if not isinstance(cfg.get("slow_brain_pool"), list):
        cfg["slow_brain_pool"] = list(DEFAULT_BRAIN_TOPOLOGY_CONFIG["slow_brain_pool"])
    return cfg


def save_brain_topology_config(patch: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_brain_topology_config()
    for k in DEFAULT_BRAIN_TOPOLOGY_CONFIG:
        if k in patch and patch[k] is not None:
            cfg[k] = patch[k]
    if "thalamus_node" in patch and patch["thalamus_node"]:
        cfg["conductor_node"] = str(patch["thalamus_node"])
        cfg["hands_node"] = str(patch["thalamus_node"])
    elif "conductor_node" in patch and patch["conductor_node"]:
        cfg["thalamus_node"] = str(patch["conductor_node"])
    cfg["cloud_cortex_node"] = str(cfg.get("cloud_cortex_node") or "auto").strip() or "auto"
    if cfg.get("mode") not in VALID_BRAIN_MODES:
        cfg["mode"] = "emergent"
    if isinstance(cfg.get("slow_brain_pool"), list):
        cfg["slow_brain_pool"] = list(dict.fromkeys(str(x).strip() for x in cfg["slow_brain_pool"] if str(x).strip()))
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


# Flagship & role-tiered cloud routing priorities
PRIMARY_GEN_PRIORITY: Tuple[str, ...] = (
    "cf_opus",
    "vertex_claude_opus",
    "vertex_claude_sonnet",
    "cf_astra",
    "deepseek",
    "kimi",
    "mistral",
    "vertex_gemini",
    "mimo",
    "minimax",
)

L2_CRITIC_PRIORITY: Tuple[str, ...] = (
    "mistral",
    "kimi",
    "cf_astra",
    "cf_opus",
    "vertex_claude_opus",
    "vertex_claude_sonnet",
    "deepseek",
    "vertex_gemini",
    "mimo",
    "minimax",
)

REFLEX_SOLO_PRIORITY: Tuple[str, ...] = (
    "deepseek",
    "vertex_gemini",
    "mimo",
    "minimax",
    "cf_opus",
    "cf_astra",
    "kimi",
    "mistral",
    "vertex_claude_sonnet",
    "vertex_claude_opus",
)

# Backup / low-cost solo nodes: NOT pulled into every dual-brain consultation by default
BACKUP_SOLO_NODES = frozenset({"vertex_gemini", "minimax"})


def _classify_flagship_alias(node_id: str) -> Optional[str]:
    """Identify Cloudflare flagship roles by canonical ID or registry spec metadata."""
    low = (node_id or "").strip().lower()
    if low == "cf_opus":
        return "cf_opus"
    if low == "cf_astra":
        return "cf_astra"
    try:
        from kernel.registry import get_node_spec

        spec = get_node_spec(node_id)
        if spec:
            hay = f"{spec.id} {spec.display_name} {spec.model_id}".lower()
            if "astra" in hay or "gpt-6.3" in hay or "gpt6.3" in hay:
                return "cf_astra"
            if ("cloudflare" in hay or low.startswith("cf_")) and "opus" in hay:
                return "cf_opus"
    except Exception:
        pass
    return None


def _estimate_task_complexity(
    prompt: str,
    has_attachments: bool,
    has_notebook_sources: bool,
    effective_mode: str,
) -> Literal["light", "medium", "heavy"]:
    """Classify task complexity for dynamic brain triage.

    - Ordinary Q&A, short text rewrites, and basic concept queries -> `light` (forces `reflex`).
    - Complex mechanism reviews, long literature analysis, Live Canvas single-file code gen,
      mounted attachments/notebook sources, or long multi-part briefs -> `medium` / `heavy`
      (routes to `hybrid_dual` in auto mode; NEVER auto-escalates to `council`).
    """
    p = (prompt or "").strip()
    low = p.lower()

    complex_kw = (
        # Complex mechanism review & adversarial critique
        "挑刺", "会诊", "审稿", "多视角", "辩论", "盲跑", "多模型", "交叉验证", "复核",
        "机制", "通路", "分子机制", "病理生理", "临床试验", "混杂偏倚", "样本量", "meta分析", "rct",
        "系统架构", "全面重构", "综述", "文献综述", "文献分析", "长文献", "长文整合", "跨文档", "多源", "循证",
        "architecture", "benchmark", "comprehensive", "peer review", "debate", "critique", "council", "mechanism",
        # Live Canvas / single-file HTML / rich interactive code generation
        "live canvas", "canvas", "单文件", "单文件html", "单文件代码", "html", "网页应用", "交互演示",
        "可视化", "仪表盘", "dashboard", "小游戏", "前端页面", "svg动画", "three.js", "echarts",
    )

    if has_attachments or has_notebook_sources:
        return "heavy" if (has_attachments and has_notebook_sources) or len(p) >= 220 else "medium"

    if any(k in low for k in complex_kw):
        return "heavy" if len(p) >= 220 else "medium"

    if len(p) >= 220:
        return "heavy"

    # Ordinary Q&A, short text rewrite, basic concept query -> strictly `light` (forces `reflex`)
    if effective_mode in ("chat", "auto"):
        return "light"

    # Even when effective_mode == "swarm", explicit simple Q&A / rewrite / concept queries stay `light` (`reflex`)
    short_simple_cues = (
        "改写", "润色", "翻译", "解释", "什么是", "什么叫", "简介", "定义",
        "区别", "举个例子", "小脚本", "你好", "谢谢", "是谁", "含义",
    )
    if len(p) < 120 and any(k in low for k in short_simple_cues):
        return "light"

    return "medium"


def _rank_cloud_nodes(
    available_cloud_nodes: List[str],
    *,
    has_attachments: bool = False,
    has_notebook_sources: bool = False,
    role: Literal["gen", "critic", "reflex"] = "gen",
    prefer_nodes: Optional[List[str]] = None,
    node_trust_map: Optional[Dict[str, float]] = None,
) -> List[str]:
    """Order cloud nodes by health (non-cooldown first), synaptic trust weight, and flagship priority."""
    if not available_cloud_nodes:
        return []
    if role == "critic":
        table = L2_CRITIC_PRIORITY
    elif role == "reflex":
        table = REFLEX_SOLO_PRIORITY
    else:
        table = PRIMARY_GEN_PRIORITY
    rank_map = {nid: idx for idx, nid in enumerate(table)}
    pref_set = set(prefer_nodes or [])
    trust_map = dict(node_trust_map or {})

    def _score(idx_nid: Tuple[int, str]) -> Tuple[int, int, int, int, int, int]:
        idx, nid = idx_nid
        in_cd, _ = is_node_in_cooldown(nid)
        cd_pen = 1 if in_cd else 0
        pref_pen = 0 if nid in pref_set else 1
        # Penalized / low-trust nodes from pain feedback drop behind healthy trusted peers
        t_val = float(trust_map.get(nid, 0.85))
        trust_pen = 2 if (t_val < 0.55 and nid not in pref_set) else (1 if (t_val < 0.72 and nid not in pref_set) else 0)
        alias = _classify_flagship_alias(nid)
        canonical = alias or nid
        # Demote backup solo nodes (vertex_gemini, minimax) during dual-brain gen/critic selection
        backup_pen = 1 if (role in ("gen", "critic") and canonical in BACKUP_SOLO_NODES and nid not in pref_set) else 0
        role_rank = rank_map.get(canonical, 50)
        return (cd_pen, pref_pen, trust_pen, backup_pen, role_rank, idx)

    return [nid for _, nid in sorted(enumerate(dict.fromkeys(available_cloud_nodes)), key=_score)]


def pick_dual_cloud_chain(
    available_cloud_nodes: List[str],
    *,
    prefer_nodes: Optional[List[str]] = None,
    has_attachments: bool = False,
    has_notebook_sources: bool = False,
    node_trust_map: Optional[Dict[str, float]] = None,
) -> List[str]:
    """Pick strictly at most 2 cloud nodes in serial `[L1_gen, L2_critic]` order.

    Default flagship chain when available: `cf_opus` (draft/code) -> `cf_astra` (adversarial final review).
    Penalized/low-trust nodes drop behind healthy peers when `node_trust_map` reflects pain feedback.
    """
    gen_ranked = _rank_cloud_nodes(
        available_cloud_nodes,
        has_attachments=has_attachments,
        has_notebook_sources=has_notebook_sources,
        role="gen",
        prefer_nodes=prefer_nodes,
        node_trust_map=node_trust_map,
    )
    if not gen_ranked:
        return []
    l1_gen = gen_ranked[0]
    if len(gen_ranked) == 1:
        return [l1_gen]

    critic_ranked = _rank_cloud_nodes(
        available_cloud_nodes,
        has_attachments=has_attachments,
        has_notebook_sources=has_notebook_sources,
        role="critic",
        prefer_nodes=prefer_nodes,
        node_trust_map=node_trust_map,
    )
    l2_critic = next((n for n in critic_ranked if n != l1_gen), None)
    return [l1_gen, l2_critic] if l2_critic else [l1_gen]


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
    synaptic_pool_weights: Optional[Dict[str, Any]] = None,
    node_trust_map: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Deterministic Brainstem Pacemaker: select active brain topology for this turn.

    Reads active Rhythm `synaptic_pool_weights` (λ/α/β) & `node_trust_map` so pain-card updates
    immediately reshape node ordering and concurrency on the very next turn.
    """
    cfg = dict(load_brain_topology_config())
    if config_override:
        cfg.update(config_override)

    spw = dict(synaptic_pool_weights or {})
    syn_lam = float(spw.get("lambda", 0.80))
    syn_alpha = float(spw.get("alpha", 0.36))
    syn_beta = float(spw.get("beta", 0.60))
    syn_anchor = float(spw.get("residual_anchor_weight", 1.0))
    cost_tightened = bool(spw) and (syn_lam >= 0.86 or syn_alpha <= 0.30)
    rigor_elevated = bool(spw) and (syn_beta >= 0.82)

    dirs = order_directives or {}
    prefer_nodes = list(dirs.get("prefer_nodes") or [])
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
    ranked_cloud_gen = _rank_cloud_nodes(
        available_cloud_nodes,
        has_attachments=has_attachments,
        has_notebook_sources=has_notebook_sources,
        role="gen",
        prefer_nodes=prefer_nodes,
        node_trust_map=node_trust_map,
    )
    ranked_cloud_reflex = _rank_cloud_nodes(
        available_cloud_nodes,
        has_attachments=has_attachments,
        has_notebook_sources=has_notebook_sources,
        role="reflex",
        prefer_nodes=prefer_nodes,
        node_trust_map=node_trust_map,
    )
    dual_cloud_chain = pick_dual_cloud_chain(
        available_cloud_nodes,
        prefer_nodes=prefer_nodes,
        has_attachments=has_attachments,
        has_notebook_sources=has_notebook_sources,
        node_trust_map=node_trust_map,
    )

    # Forced air-gapped local mode
    if local_only_locked or requested_brain_mode == "local_offline" or not ranked_cloud_gen:
        topo_mode = "local_offline"
        label = "纯本地离线闭环"
        prefrontal_nodes = [conductor_local]
        dual_cloud_chain = []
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
        if requested_brain_mode not in ("auto", "emergent"):
            # Only explicit top-panel lock can enter `council` (or force `reflex` / `hybrid_dual`)
            topo_mode = requested_brain_mode
        elif complexity == "light":
            topo_mode = "hybrid_dual" if (rigor_elevated and effective_mode == "swarm") else "reflex"
        elif complexity == "medium" and cost_tightened and not rigor_elevated and not has_attachments:
            # High metabolic penalty λ / dampened expansion α from `overkill_cost` feedback trims medium tasks to lean reflex
            topo_mode = "reflex"
        else:
            # Smart / Emergent mode (`auto` / `emergent`) STRICTLY caps complex tasks to `hybrid_dual`;
            # NEVER auto-triggers 4~8 node `council`.
            topo_mode = "hybrid_dual"

        failover_used = False
        if topo_mode == "reflex":
            label = "单核轻拍（Reflex）"
            if dirs.get("prefer_local_for_simple") and available_local_nodes and not local_cooldown:
                prefrontal_nodes = [conductor_local]
                reason = "遵循核心指令：简单任务走本地快速脑区（¥0）"
            elif local_cooldown:
                prefrontal_nodes = ranked_cloud_reflex[:1]
                failover_used = True
                reason = f"本地脑区处于冷静期（{cooldown_reason}），自动切云端单核轻拍"
            elif cost_tightened and complexity == "medium":
                prefrontal_nodes = ranked_cloud_reflex[:1] or [conductor_local]
                reason = f"当前节律代谢惩罚偏高（λ={syn_lam:.2f} / α={syn_alpha:.2f}），自动精简为单核直出"
            else:
                prefrontal_nodes = ranked_cloud_reflex[:1] or [conductor_local]
                reason = "普通问答/短改写/基础概念查询：强制单核轻拍直出，最低延迟"
        elif topo_mode == "council":
            label = "深度协奏委员会（Brain Council）"
            prefrontal_nodes = []
            if cost_tightened:
                # When user flagged overkill_cost, prune council down to lean 2-node cloud dual (drop redundant local tail)
                prefrontal_nodes = list(dual_cloud_chain[:2])
                reason = f"节律代谢惩罚生效（λ={syn_lam:.2f}），委员会已自动瘦身为精简云端双核（{' + '.join(prefrontal_nodes)}）"
            else:
                if not local_cooldown and available_local_nodes and float((node_trust_map or {}).get(conductor_local, 0.80)) >= 0.70:
                    prefrontal_nodes.append(conductor_local)
                else:
                    failover_used = bool(local_cooldown)
                for cn in ranked_cloud_gen[:3]:
                    if cn not in prefrontal_nodes:
                        prefrontal_nodes.append(cn)
                reason = (
                    f"用户已手动锁定委员会模式（本地冷静期已降权：{cooldown_reason}）"
                    if failover_used
                    else "用户已手动锁定顶部委员会模式，启用多脑区深度协奏"
                )
        else:
            topo_mode = "hybrid_dual"
            label = "异构双脑串联（Hybrid Dual）"
            prefrontal_nodes = list(dual_cloud_chain[:2])
            if local_cooldown:
                failover_used = True
                reason = f"本地脑区处于冷静期（{cooldown_reason}），云端双旗舰串联无缝接力（{' → '.join(prefrontal_nodes)}）"
            elif rigor_elevated:
                reason = f"当前节律核验强度提升（β={syn_beta:.2f}），启用云端双核对抗终审（{' → '.join(prefrontal_nodes)}）"
            else:
                reason = f"复杂审稿/长文献/代码任务：异构双脑串联直出（{' → '.join(prefrontal_nodes)}），禁止过度会诊"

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

    # Performance & Anti-Latency Guard:
    # Skip redundant pre-L1 local contract_lock whenever cloud nodes are online (eliminates 30-45s
    # hidden overhead before L1 starts), or when local is in cooldown / reflex mode.
    skip_local_contract_lock = (
        bool(ranked_cloud_gen)
        or local_cooldown
        or topo_mode == "reflex"
        or (len((prompt or "").strip()) >= 140 and (has_attachments or has_notebook_sources))
    )
    skip_local_vlm = local_cooldown
    # Always avoid burning two extra 90s local MLX calls for forward compression;
    # rely on deterministic chunked retrieval instead!
    skip_mlx_compression = True

    prefrontal_str = " → ".join(prefrontal_nodes) if topo_mode == "hybrid_dual" else (
        " + ".join(prefrontal_nodes) if prefrontal_nodes else "fallback"
    )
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
        "thalamus_node": conductor_local,
        "conductor_node": conductor_local,
        "hands_node": hands_local,
        "slow_brain_pool": list(cfg.get("slow_brain_pool") or []),
        "dual_cloud_chain": dual_cloud_chain[:2],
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
