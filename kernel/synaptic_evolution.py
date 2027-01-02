"""Dual-Loop Synaptic Plasticity Engine (Pure-Python Fast Loop + Safe Slow Loop).

Strict Separation of Responsibilities:
1. Dual Pain Signals:
   - Explicit: user clicks `采纳` (`explicit_accept`) or `纠偏` (`explicit_reject`).
   - Implicit: immediate follow-up rewrite (`implicit_followup_rewrite`),
     truncated code/HTML tags (`implicit_code_truncation`),
     node timeout/error (`implicit_node_error`),
     single-turn spend overrun (`implicit_budget_overrun`).
2. Fast Loop Parameter Tuning (100% Pure Python deterministic math — ZERO LLM tokens):
   - Updates `data/synaptic_weights.json`: `lambda in [0.5, 0.95]`, `alpha in [0.15, 0.60]`,
     `beta in [0.30, 0.95]`, and per-node base trust weights `node_trust[node_id] in [0.30, 1.00]`.
   - Spinal Reflex Memory: when a low-cost task signature receives 3 consecutive positive
     adoptions in `reflex` mode, caches a lightweight direct strategy to reduce latency.
   - Observation Window Canary: tracks the first 5 turns after a Slow-Loop `Gen N` formula
     promotion; if implicit/explicit pain rises, Python automatically and silently rolls back
     to the previous stable generation!
3. Slow Loop Formula Evolution (Cloud Slow-Thinking Draft + 3 Python Safety Valves):
   - Triggered ONLY when 3 consecutive same-type tasks exhibit pain and fast-loop tuning fails.
   - Safety Valve 1: AST-whitelisted formula validation (`validate_formula_expression`, ZERO `eval`).
   - Safety Valve 2: Offline replay exam on the last 10~20 real trajectories with strict rubric
     `Human Sovereignty Score (0.55) > Metabolic Cost/Latency (0.25) > Completeness (0.20)`.
   - Safety Valve 3: `Gen N` snapshot + 5-turn canary observation window with silent auto-rollback.
4. Human Sovereignty Isolation:
   - NEVER modifies, deletes, or dilutes user orders in `orders.json`.
"""

from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kernel.config import DATA_DIR, KernelSettings
from kernel.synaptic_field import (
    DEFAULT_FORMULA_EXPR,
    UnsafeFormulaError,
    safe_eval_synaptic_formula,
    validate_formula_expression,
)

SYNAPTIC_WEIGHTS_PATH = DATA_DIR / "synaptic_weights.json"
SYNAPTIC_TRAJECTORIES_PATH = DATA_DIR / "synaptic_trajectories.jsonl"

# Hard physical safety bounds for Pure-Python Fast-Loop parameter tuning
LAMBDA_BOUNDS = (0.50, 0.95)
MU_BOUNDS = (0.10, 0.95)        # Decoupled metabolic/cost penalty (higher = faster & cheaper)
RHO_BOUNDS = (0.50, 0.95)       # Decoupled card retention rate (higher = ideas live longer)
ALPHA_BOUNDS = (0.15, 0.60)
ALPHA_CROSS_BOUNDS = (0.20, 0.65)
ALPHA_SAME_BOUNDS = (0.10, 0.60)
BETA_BOUNDS = (0.30, 0.95)
TRUST_BOUNDS = (0.30, 1.00)     # Hard anti-Dead-ReLU floor >= 0.30
RESIDUAL_ANCHOR_BOUNDS = (0.50, 2.00)
DEPTH_BIAS_BOUNDS = (1.0, 3.5)  # Recursive squad tree depth tendency (unbounded hard cap in engine)
LEAD_WORKER_RATIO_BOUNDS = (0.10, 0.90)
VALID_HUMAN_GATES = ("auto", "plan_gate", "milestone")

HOMEOSTATIC_REBOUND_INTERVAL = 3  # Idle turns before uncalled low-trust node rebounds
HOMEOSTATIC_REBOUND_RATE = 0.05   # 5% rebound toward neutral baseline 1.0
HOMEOSTATIC_NEUTRAL_TRUST = 1.00

OBSERVATION_CANARY_TURNS = 5
SPINAL_REFLEX_STREAK_REQUIRED = 3
SLOW_LOOP_PAIN_STREAK_REQUIRED = 3
UCB_EXPLORATION_GAMMA = 0.10      # 90% steady exploitation + 10% gentle curiosity

MAX_TOTAL_RHYTHMS = 8

RHYTHM_DEFAULT_COLORS: Dict[str, str] = {
    "clinical_rigor": "#4A5D8F",    # 深靛蓝 · 严谨节律
    "engineering_build": "#3E8E7E", # 松石绿 · 工程节律
    "open_explore": "#C88A4B",      # 暖琥珀 · 探索节律
    "quick_qa": "#8C96A6",          # 雾银灰 · 快反节律
}

POOL_LABELS: Dict[str, str] = {
    "clinical_rigor": "严谨节律",
    "engineering_build": "工程节律",
    "open_explore": "探索节律",
    "quick_qa": "快反节律",
}

DEFAULT_NEUROMODULATOR_POOLS: Dict[str, Dict[str, Any]] = {
    "clinical_rigor": {
        "label": "严谨节律",
        "color_hex": "#4A5D8F",
        "description": "临床与科研求证 · 高 β 红牌敏感、严守双人核对与临床禁忌",
        "lambda": 0.82,
        "mu": 0.35,
        "rho": 0.82,
        "alpha": 0.32,
        "alpha_cross_vendor": 0.42,
        "alpha_same_model": 0.22,
        "beta": 0.78,
        "residual_anchor_weight": 1.0,
        "depth_bias": 2.0,
        "lead_worker_ratio": 0.55,
        "human_gate": "plan_gate",
    },
    "engineering_build": {
        "label": "工程节律",
        "color_hex": "#3E8E7E",
        "description": "代码与工程交付 · 旗舰定契约 + 工蜂并行施工、中等 β 审校",
        "lambda": 0.80,
        "mu": 0.45,
        "rho": 0.80,
        "alpha": 0.36,
        "alpha_cross_vendor": 0.40,
        "alpha_same_model": 0.34,
        "beta": 0.60,
        "residual_anchor_weight": 1.0,
        "depth_bias": 2.0,
        "lead_worker_ratio": 0.70,
        "human_gate": "plan_gate",
    },
    "open_explore": {
        "label": "探索节律",
        "color_hex": "#C88A4B",
        "description": "发散脑暴与新课题 · 高 ρ 低 β，保护少数派创意多活几轮",
        "lambda": 0.90,
        "mu": 0.30,
        "rho": 0.90,
        "alpha": 0.34,
        "alpha_cross_vendor": 0.38,
        "alpha_same_model": 0.26,
        "beta": 0.40,
        "residual_anchor_weight": 1.0,
        "depth_bias": 1.5,
        "lead_worker_ratio": 0.45,
        "human_gate": "auto",
    },
    "quick_qa": {
        "label": "快反节律",
        "color_hex": "#8C96A6",
        "description": "日常轻量快答 · 高 μ 低耗快速收口，不展开多层编队",
        "lambda": 0.65,
        "mu": 0.78,
        "rho": 0.65,
        "alpha": 0.45,
        "alpha_cross_vendor": 0.48,
        "alpha_same_model": 0.32,
        "beta": 0.55,
        "residual_anchor_weight": 1.0,
        "depth_bias": 1.0,
        "lead_worker_ratio": 0.25,
        "human_gate": "auto",
    },
}

DEFAULT_SYNAPTIC_WEIGHTS: Dict[str, Any] = {
    "schema_version": 4,
    "generation": 1,
    "formula_expr": DEFAULT_FORMULA_EXPR,
    "active_pool": "engineering_build",
    "lambda": 0.80,
    "mu": 0.45,
    "rho": 0.80,
    "alpha": 0.36,
    "alpha_cross_vendor": 0.40,
    "alpha_same_model": 0.34,
    "beta": 0.60,
    "neuromodulator_pools": copy.deepcopy(DEFAULT_NEUROMODULATOR_POOLS),
    "frozen": False,
    "node_trust": {
        "cf_opus": 0.95,
        "cf_astra": 0.95,
        "deepseek": 0.86,
        "vertex_gemini": 0.82,
        "local_mlx": 0.78,
        "kimi": 0.80,
        "mimo": 0.76,
        "mistral": 0.76,
        "minimax": 0.72,
    },
    # Dual-role Bandit stats: node_id -> {"commander": {"succ": float, "fail": float}, "worker": {"succ": float, "fail": float}}
    "role_trust": {},
    "node_idle_rounds": {},
    "task_pain_streaks": {},
    "spinal_reflex_cache": {},
    "observation_window": {
        "active": False,
        "generation": 1,
        "remaining_turns": 0,
        "pain_hits": 0,
        "baseline_pain_rate": 0.25,
        "prev_snapshot": None,
    },
    "formula_history": [
        {
            "generation": 1,
            "formula_expr": DEFAULT_FORMULA_EXPR,
            "lambda": 0.80,
            "mu": 0.45,
            "rho": 0.80,
            "alpha": 0.36,
            "alpha_cross_vendor": 0.40,
            "alpha_same_model": 0.34,
            "beta": 0.60,
            "note": "默认突触动力学基线 (Gen 1)",
            "timestamp": 0.0,
        }
    ],
    "last_rollback_event": None,
    "updated_at": 0.0,
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return round(max(lo, min(hi, float(val))), 4)


def _normalize_pool_bucket(raw: Dict[str, Any], default_bucket: Dict[str, Any]) -> Dict[str, Any]:
    b = dict(default_bucket)
    if isinstance(raw, dict):
        b.update(raw)
    raw_dict = raw if isinstance(raw, dict) else {}
    b["lambda"] = _clamp(b.get("lambda", default_bucket["lambda"]), *LAMBDA_BOUNDS)
    # Lossless migration: if old file lacks mu/rho, derive cleanly from raw legacy lambda
    b["mu"] = _clamp(raw_dict.get("mu", default_bucket.get("mu", 0.45)), *MU_BOUNDS)
    b["rho"] = _clamp(raw_dict.get("rho", raw_dict.get("lambda", default_bucket.get("rho", 0.80))), *RHO_BOUNDS)
    b["alpha"] = _clamp(b.get("alpha", default_bucket["alpha"]), *ALPHA_BOUNDS)
    b["alpha_cross_vendor"] = _clamp(b.get("alpha_cross_vendor", default_bucket["alpha_cross_vendor"]), *ALPHA_CROSS_BOUNDS)
    b["alpha_same_model"] = _clamp(
        float(b.get("alpha_same_model", default_bucket["alpha_same_model"])),
        *ALPHA_SAME_BOUNDS,
    )
    b["beta"] = _clamp(b.get("beta", default_bucket["beta"]), *BETA_BOUNDS)
    b["residual_anchor_weight"] = _clamp(
        b.get("residual_anchor_weight", default_bucket.get("residual_anchor_weight", 1.0)),
        *RESIDUAL_ANCHOR_BOUNDS,
    )
    b["depth_bias"] = _clamp(b.get("depth_bias", default_bucket.get("depth_bias", 2.0)), *DEPTH_BIAS_BOUNDS)
    b["lead_worker_ratio"] = _clamp(
        b.get("lead_worker_ratio", default_bucket.get("lead_worker_ratio", 0.60)),
        *LEAD_WORKER_RATIO_BOUNDS,
    )
    hg = str(b.get("human_gate", default_bucket.get("human_gate", "plan_gate")) or "plan_gate")
    b["human_gate"] = hg if hg in VALID_HUMAN_GATES else "plan_gate"
    return b


def _normalize_all_pools(raw_pools: Any) -> Dict[str, Dict[str, Any]]:
    """Normalize the 4 built-in rhythms and preserve any approved custom rhythms (up to MAX_TOTAL_RHYTHMS)."""
    src = raw_pools if isinstance(raw_pools, dict) else {}
    norm: Dict[str, Dict[str, Any]] = {}
    for pname, def_b in DEFAULT_NEUROMODULATOR_POOLS.items():
        merged_b = _normalize_pool_bucket(src.get(pname) or {}, def_b)
        merged_b["color_hex"] = str(merged_b.get("color_hex") or def_b.get("color_hex") or "#8C96A6")
        merged_b["is_builtin"] = True
        norm[pname] = merged_b
    for pname, raw_b in src.items():
        if pname in norm or not isinstance(raw_b, dict):
            continue
        if len(norm) >= MAX_TOTAL_RHYTHMS:
            break
        parent_id = str(raw_b.get("parent_rhythm_id") or "engineering_build")
        base_def = DEFAULT_NEUROMODULATOR_POOLS.get(parent_id, DEFAULT_NEUROMODULATOR_POOLS["engineering_build"])
        custom_b = _normalize_pool_bucket(raw_b, base_def)
        custom_b["label"] = str(raw_b.get("label") or raw_b.get("display_name") or pname).strip() or pname
        custom_b["color_hex"] = str(raw_b.get("color_hex") or "#7B6B8D").strip() or "#7B6B8D"
        custom_b["description"] = str(raw_b.get("description") or "").strip()
        custom_b["parent_rhythm_id"] = parent_id
        custom_b["is_builtin"] = False
        norm[str(pname)] = custom_b
    return norm


def classify_neuromodulator_pool(
    prompt: str,
    explicit_pool: Optional[str] = None,
    weights_data: Optional[Dict[str, Any]] = None,
) -> str:
    """Map task intent to an active rhythm (4 built-ins + any approved custom rhythms)."""
    if explicit_pool:
        if explicit_pool in DEFAULT_NEUROMODULATOR_POOLS:
            return explicit_pool
        w = weights_data if isinstance(weights_data, dict) else load_synaptic_weights()
        if explicit_pool in (w.get("neuromodulator_pools") or {}):
            return explicit_pool
    low = (prompt or "").strip().lower()
    if any(
        k in low
        for k in (
            "临床", "休克", "禁忌", "处方", "剂量", "病例", "病理", "分子机制", "审稿",
            "统计", "假阳性", "ppv", "fpr", "校准", "rct", "meta", "循证", "综述", "论文", "文献",
        )
    ):
        return "clinical_rigor"
    if any(
        k in low
        for k in (
            "html", "canvas", "单文件", "网页", "前端", "仪表盘", "dashboard", "代码",
            "python", "javascript", "架构", "重构", "api", "debug", "报错", "算法", "脚本", "sql",
        )
    ):
        return "engineering_build"
    if any(
        k in low
        for k in (
            "脑暴", "头脑风暴", "创意", "新课题", "发散", "假设", "灵感", "多视角", "探索",
            "点子", "构思", "brainstorm", "ideation", "novel",
        )
    ):
        return "open_explore"
    return "quick_qa"


def list_available_rhythms(weights_data: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Return ordered metadata for all active rhythms (4 built-ins + approved custom rhythms)."""
    w = weights_data if isinstance(weights_data, dict) else load_synaptic_weights()
    pools = w.get("neuromodulator_pools") or DEFAULT_NEUROMODULATOR_POOLS
    out: List[Dict[str, Any]] = []
    for rid, bucket in pools.items():
        if not isinstance(bucket, dict):
            continue
        out.append(
            {
                "id": str(rid),
                "label": str(bucket.get("label") or POOL_LABELS.get(rid, rid)),
                "color_hex": str(bucket.get("color_hex") or RHYTHM_DEFAULT_COLORS.get(rid, "#7B6B8D")),
                "description": str(bucket.get("description") or ""),
                "is_builtin": bool(rid in DEFAULT_NEUROMODULATOR_POOLS),
                "parent_rhythm_id": bucket.get("parent_rhythm_id"),
                "lambda": float(bucket.get("lambda", 0.80)),
                "alpha": float(bucket.get("alpha", 0.36)),
                "alpha_cross_vendor": float(bucket.get("alpha_cross_vendor", 0.40)),
                "alpha_same_model": float(bucket.get("alpha_same_model", 0.26)),
                "beta": float(bucket.get("beta", 0.60)),
            }
        )
    return out


def add_custom_rhythm_pool(
    *,
    rhythm_id: str,
    display_name: str,
    parent_rhythm_id: str = "engineering_build",
    color_hex: str = "#7B6B8D",
    description: str = "",
) -> Dict[str, Any]:
    """Create a new custom rhythm in `synaptic_weights.json` by deep-copying its parent's parameters.

    Strictly called ONLY via explicit human approval (never automatically by background monitors).
    Enforces the hard cap `MAX_TOTAL_RHYTHMS <= 8`.
    """
    clean_id = re.sub(r"[^a-z0-9_]+", "_", str(rhythm_id or "").strip().lower()).strip("_")
    if not clean_id:
        raise ValueError("无效的节律 ID")
    w = load_synaptic_weights()
    pools = dict(w.get("neuromodulator_pools") or {})
    if clean_id in pools:
        raise ValueError(f"节律 `{clean_id}` 已存在")
    if len(pools) >= MAX_TOTAL_RHYTHMS:
        raise ValueError(f"节律总数已达上限（{MAX_TOTAL_RHYTHMS} 个），请先合并或归档冷门节律")

    parent_key = parent_rhythm_id if parent_rhythm_id in pools else "engineering_build"
    parent_bucket = copy.deepcopy(pools.get(parent_key) or DEFAULT_NEUROMODULATOR_POOLS["engineering_build"])
    new_bucket = _normalize_pool_bucket(
        {
            "label": str(display_name or clean_id).strip()[:32],
            "color_hex": str(color_hex or "#7B6B8D").strip(),
            "description": str(description or f"派生自 {parent_bucket.get('label', parent_key)}").strip()[:160],
            "parent_rhythm_id": parent_key,
            "is_builtin": False,
            "created_at": time.time(),
            "lambda": parent_bucket["lambda"],
            "alpha": parent_bucket["alpha"],
            "alpha_cross_vendor": parent_bucket["alpha_cross_vendor"],
            "alpha_same_model": parent_bucket["alpha_same_model"],
            "beta": parent_bucket["beta"],
        },
        DEFAULT_NEUROMODULATOR_POOLS.get(parent_key, DEFAULT_NEUROMODULATOR_POOLS["engineering_build"]),
    )
    pools[clean_id] = new_bucket
    w["neuromodulator_pools"] = pools
    saved = save_synaptic_weights(w)
    return {
        "rhythm_id": clean_id,
        "rhythm": saved["neuromodulator_pools"][clean_id],
        "total_rhythms": len(saved["neuromodulator_pools"]),
    }


def _seed_role_trust_entry(node_id: str, base_trust: float) -> Dict[str, Dict[str, float]]:
    """Convert a legacy scalar node_trust into Bandit Beta(succ, fail) dual-role priors."""
    t = _clamp(base_trust, *TRUST_BOUNDS)
    # 5 pseudo-observations preserve smooth Bayesian inertia
    low = (node_id or "").lower()
    is_cmd = any(k in low for k in ("opus", "astra", "claude", "gpt", "gemini", "pro"))
    cmd_t = _clamp(t + (0.04 if is_cmd else -0.06), *TRUST_BOUNDS)
    wrk_t = _clamp(t + (-0.02 if is_cmd else 0.04), *TRUST_BOUNDS)
    return {
        "commander": {"succ": round(cmd_t * 5.0, 3), "fail": round((1.0 - cmd_t) * 5.0, 3)},
        "worker": {"succ": round(wrk_t * 5.0, 3), "fail": round((1.0 - wrk_t) * 5.0, 3)},
    }


def _normalize_role_trust(raw_rt: Any, node_trust: Dict[str, float]) -> Dict[str, Dict[str, Dict[str, float]]]:
    rt: Dict[str, Dict[str, Dict[str, float]]] = {}
    src = raw_rt if isinstance(raw_rt, dict) else {}
    all_ids = set(node_trust.keys()) | set(src.keys())
    for nid in all_ids:
        base = float(node_trust.get(nid, 0.80))
        entry = src.get(nid)
        if isinstance(entry, dict) and isinstance(entry.get("commander"), dict) and isinstance(entry.get("worker"), dict):
            c = entry["commander"]
            w = entry["worker"]
            rt[nid] = {
                "commander": {
                    "succ": round(max(0.5, float(c.get("succ", base * 5.0))), 3),
                    "fail": round(max(0.2, float(c.get("fail", (1.0 - base) * 5.0))), 3),
                },
                "worker": {
                    "succ": round(max(0.5, float(w.get("succ", base * 5.0))), 3),
                    "fail": round(max(0.2, float(w.get("fail", (1.0 - base) * 5.0))), 3),
                },
            }
        else:
            rt[nid] = _seed_role_trust_entry(nid, base)
    return rt


def get_role_trust_score(weights_data: Dict[str, Any], node_id: str, role: str = "worker") -> Tuple[float, float]:
    """Return `(mean_Q, total_trials)` for `node_id` in `role` ('commander' | 'worker')."""
    rt = weights_data.get("role_trust") or {}
    entry = rt.get(node_id)
    if not isinstance(entry, dict):
        base = float((weights_data.get("node_trust") or {}).get(node_id, 0.80))
        entry = _seed_role_trust_entry(node_id, base)
    bucket = entry.get("commander" if role == "commander" else "worker") or {"succ": 4.0, "fail": 1.0}
    succ = max(0.5, float(bucket.get("succ", 4.0)))
    fail = max(0.2, float(bucket.get("fail", 1.0)))
    total = succ + fail
    mean_q = _clamp(succ / total, *TRUST_BOUNDS)
    return mean_q, total


def get_pool_weights(pool_name: str, weights_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return an isolated parameter view for a specific rhythm (built-in or custom)."""
    w = weights_data if isinstance(weights_data, dict) else load_synaptic_weights()
    pools = w.get("neuromodulator_pools") or {}
    pname = pool_name if pool_name in pools else ("engineering_build" if "engineering_build" in pools else next(iter(pools.keys()), "engineering_build"))
    fallback_def = DEFAULT_NEUROMODULATOR_POOLS.get(pname, DEFAULT_NEUROMODULATOR_POOLS["engineering_build"])
    bucket = _normalize_pool_bucket(pools.get(pname) or {}, fallback_def)
    return {
        "pool": pname,
        "label": bucket.get("label", POOL_LABELS.get(pname, pname)),
        "color_hex": str(bucket.get("color_hex") or RHYTHM_DEFAULT_COLORS.get(pname, "#7B6B8D")),
        "lambda": bucket["lambda"],
        "mu": bucket["mu"],
        "rho": bucket["rho"],
        "alpha": bucket["alpha"],
        "alpha_cross_vendor": bucket["alpha_cross_vendor"],
        "alpha_same_model": bucket["alpha_same_model"],
        "beta": bucket["beta"],
        "residual_anchor_weight": bucket["residual_anchor_weight"],
        "depth_bias": bucket["depth_bias"],
        "lead_worker_ratio": bucket["lead_worker_ratio"],
        "human_gate": bucket["human_gate"],
        "formula_expr": str(w.get("formula_expr") or DEFAULT_FORMULA_EXPR),
        "generation": int(w.get("generation", 1)),
        "node_trust": dict(w.get("node_trust") or {}),
        "role_trust": copy.deepcopy(w.get("role_trust") or {}),
    }


def ensure_synaptic_files() -> None:
    SYNAPTIC_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not SYNAPTIC_WEIGHTS_PATH.exists():
        seed = copy.deepcopy(DEFAULT_SYNAPTIC_WEIGHTS)
        now = time.time()
        seed["updated_at"] = now
        seed["role_trust"] = _normalize_role_trust({}, seed["node_trust"])
        seed["formula_history"][0]["timestamp"] = now
        SYNAPTIC_WEIGHTS_PATH.write_text(json.dumps(seed, ensure_ascii=False, indent=2), encoding="utf-8")
    SYNAPTIC_TRAJECTORIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not SYNAPTIC_TRAJECTORIES_PATH.exists():
        SYNAPTIC_TRAJECTORIES_PATH.write_text("", encoding="utf-8")


def load_synaptic_weights() -> Dict[str, Any]:
    ensure_synaptic_files()
    try:
        raw = json.loads(SYNAPTIC_WEIGHTS_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            merged = copy.deepcopy(DEFAULT_SYNAPTIC_WEIGHTS)
            merged.update(raw)
            merged["schema_version"] = 4
            norm_pools = _normalize_all_pools(raw.get("neuromodulator_pools"))
            merged["neuromodulator_pools"] = norm_pools
            ap = str(merged.get("active_pool") or "engineering_build")
            if ap not in norm_pools:
                ap = "engineering_build"
            merged["active_pool"] = ap
            ab = norm_pools[ap]
            merged["lambda"] = ab["lambda"]
            merged["mu"] = ab["mu"]
            merged["rho"] = ab["rho"]
            merged["alpha"] = ab["alpha"]
            merged["alpha_cross_vendor"] = ab["alpha_cross_vendor"]
            merged["alpha_same_model"] = ab["alpha_same_model"]
            merged["beta"] = ab["beta"]
            # Enforce anti-Dead-ReLU hard floor >= 0.30 on all node_trust entries
            nt = dict(merged.get("node_trust") or {})
            merged["node_trust"] = {k: _clamp(v, *TRUST_BOUNDS) for k, v in nt.items()}
            merged["role_trust"] = _normalize_role_trust(raw.get("role_trust"), merged["node_trust"])
            try:
                validate_formula_expression(str(merged.get("formula_expr") or DEFAULT_FORMULA_EXPR))
            except UnsafeFormulaError:
                merged["formula_expr"] = DEFAULT_FORMULA_EXPR
            return merged
    except Exception:
        pass
    seed = copy.deepcopy(DEFAULT_SYNAPTIC_WEIGHTS)
    seed["role_trust"] = _normalize_role_trust({}, seed["node_trust"])
    return seed


def save_synaptic_weights(data: Dict[str, Any]) -> Dict[str, Any]:
    ensure_synaptic_files()
    data["schema_version"] = 4
    norm_pools = _normalize_all_pools(data.get("neuromodulator_pools"))
    data["neuromodulator_pools"] = norm_pools

    ap = str(data.get("active_pool") or "engineering_build")
    if ap not in norm_pools:
        ap = "engineering_build"
    data["active_pool"] = ap
    ab = norm_pools[ap]
    data["lambda"] = ab["lambda"]
    data["mu"] = ab["mu"]
    data["rho"] = ab["rho"]
    data["alpha"] = ab["alpha"]
    data["alpha_cross_vendor"] = ab["alpha_cross_vendor"]
    data["alpha_same_model"] = ab["alpha_same_model"]
    data["beta"] = ab["beta"]

    nt = dict(data.get("node_trust") or {})
    data["node_trust"] = {k: _clamp(v, *TRUST_BOUNDS) for k, v in nt.items()}
    data["role_trust"] = _normalize_role_trust(data.get("role_trust"), data["node_trust"])
    data["updated_at"] = time.time()
    SYNAPTIC_WEIGHTS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def apply_homeostatic_trust_rebound(
    trust_map: Dict[str, float],
    idle_rounds: Dict[str, int],
    *,
    called_nodes: List[str],
    rebound_interval: int = HOMEOSTATIC_REBOUND_INTERVAL,
    rebound_rate: float = HOMEOSTATIC_REBOUND_RATE,
) -> Tuple[Dict[str, float], Dict[str, int], List[str]]:
    """Homeostatic Rebound (Anti-Dead-ReLU):
    - Every node's trust is strictly floored at `>= 0.30`.
    - Uncalled nodes increment their idle counter; every `rebound_interval` idle turns,
      low-trust nodes (`< 1.0`) rebound by `rebound_rate` (5%) toward neutral `1.0`.
    """
    called_set = {str(n) for n in (called_nodes or []) if n}
    next_trust = {k: _clamp(v, *TRUST_BOUNDS) for k, v in trust_map.items()}
    next_idle = {k: int(v or 0) for k, v in idle_rounds.items()}
    rebounded: List[str] = []

    all_keys = set(next_trust.keys()) | called_set
    for nid in all_keys:
        if nid not in next_trust:
            next_trust[nid] = 0.80
        if nid in called_set:
            next_idle[nid] = 0
        else:
            next_idle[nid] = int(next_idle.get(nid, 0)) + 1
            if next_idle[nid] >= max(1, int(rebound_interval)) and next_trust[nid] < HOMEOSTATIC_NEUTRAL_TRUST:
                gap = HOMEOSTATIC_NEUTRAL_TRUST - next_trust[nid]
                next_trust[nid] = _clamp(next_trust[nid] + gap * float(rebound_rate), *TRUST_BOUNDS)
                next_idle[nid] = 0
                rebounded.append(nid)

    return next_trust, next_idle, rebounded


def classify_task_signature(prompt: str) -> str:
    """Coarse deterministic task family tag for pain streaks & spinal reflex memory."""
    low = (prompt or "").strip().lower()
    if any(k in low for k in ("html", "canvas", "单文件", "网页", "仪表盘", "dashboard", "代码", "脚本", "python")):
        return "code_canvas"
    if any(k in low for k in ("审稿", "挑刺", "统计", "偏倚", "临床", "休克", "机制", "文献", "综述", "rct")):
        return "clinical_review"
    if any(k in low for k in ("改写", "润色", "翻译", "总结", "摘要")):
        return "rewrite_summary"
    if any(k in low for k in ("什么是", "解释", "定义", "区别", "简介", "你好")):
        return "concept_qa"
    return "general"


def detect_implicit_pain_signals(
    *,
    prompt: str,
    final_markdown: str,
    had_node_error: bool = False,
    spent_cny: float = 0.0,
    budget_limit_cny: float = 0.50,
    previous_user_prompt: str = "",
) -> List[str]:
    """Detect implicit pain signals deterministically in pure Python (0 LLM tokens)."""
    signals: List[str] = []
    text = str(final_markdown or "")
    p_low = (prompt or "").strip().lower()

    rewrite_cues = ("重写", "不对", "截断了", "不完整", "重来", "换个说法", "错了", "太水了", "漏了")
    if previous_user_prompt and any(k in p_low for k in rewrite_cues):
        signals.append("implicit_followup_rewrite")

    fence_count = text.count("```")
    if fence_count % 2 == 1:
        signals.append("implicit_code_truncation")
    elif ("<html" in text.lower() or "<!doctype html" in text.lower()) and "</html>" not in text.lower():
        signals.append("implicit_code_truncation")
    elif "<script" in text.lower() and "</script>" not in text.lower():
        signals.append("implicit_code_truncation")

    if had_node_error:
        signals.append("implicit_node_error")

    if budget_limit_cny > 0 and spent_cny >= budget_limit_cny * 0.95:
        signals.append("implicit_budget_overrun")

    return signals


def append_synaptic_trajectory(record: Dict[str, Any]) -> None:
    """Append a real card/outcome trajectory for Slow-Loop offline replay examination."""
    ensure_synaptic_files()
    line = json.dumps(record, ensure_ascii=False)
    with SYNAPTIC_TRAJECTORIES_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def list_synaptic_trajectories(limit: int = 20) -> List[Dict[str, Any]]:
    ensure_synaptic_files()
    rows: List[Dict[str, Any]] = []
    for raw in SYNAPTIC_TRAJECTORIES_PATH.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                rows.append(obj)
        except Exception:
            continue
    return rows[-max(1, limit) :]


def lookup_spinal_reflex(prompt: str, metabolic_mode: str) -> Optional[Dict[str, Any]]:
    """Return cached fast reflex strategy when task family has >=3 consecutive reflex adoptions."""
    if metabolic_mode != "reflex":
        return None
    w = load_synaptic_weights()
    sig = classify_task_signature(prompt)
    entry = (w.get("spinal_reflex_cache") or {}).get(sig)
    if isinstance(entry, dict) and int(entry.get("streak", 0)) >= SPINAL_REFLEX_STREAK_REQUIRED:
        return dict(entry)
    return None


def _rollback_observation_window_inplace(w: Dict[str, Any], reason: str) -> Dict[str, Any]:
    """Silently roll back an observed Gen N formula to its saved stable previous snapshot."""
    obs = w.get("observation_window") or {}
    prev = obs.get("prev_snapshot")
    if not isinstance(prev, dict):
        obs["active"] = False
        obs["remaining_turns"] = 0
        w["observation_window"] = obs
        return {"rolled_back": False}

    rolled_from = int(w.get("generation", 1))
    w["generation"] = int(prev.get("generation", max(1, rolled_from - 1)))
    w["formula_expr"] = str(prev.get("formula_expr") or DEFAULT_FORMULA_EXPR)
    ap = str(w.get("active_pool") or "engineering_build")
    pools = w.setdefault("neuromodulator_pools", copy.deepcopy(DEFAULT_NEUROMODULATOR_POOLS))
    if isinstance(prev.get("neuromodulator_pools"), dict):
        w["neuromodulator_pools"] = copy.deepcopy(prev["neuromodulator_pools"])
    elif ap in pools:
        pools[ap]["lambda"] = _clamp(prev.get("lambda", 0.80), *LAMBDA_BOUNDS)
        pools[ap]["alpha"] = _clamp(prev.get("alpha", 0.35), *ALPHA_BOUNDS)
        pools[ap]["beta"] = _clamp(prev.get("beta", 0.60), *BETA_BOUNDS)
    w["observation_window"] = {
        "active": False,
        "generation": w["generation"],
        "remaining_turns": 0,
        "pain_hits": 0,
        "baseline_pain_rate": 0.25,
        "prev_snapshot": None,
    }
    evt = {
        "rolled_back": True,
        "from_generation": rolled_from,
        "to_generation": w["generation"],
        "reason": reason,
        "timestamp": time.time(),
    }
    w["last_rollback_event"] = evt
    return evt


def run_fast_loop_tuning(
    *,
    prompt: str,
    nodes_used: List[str],
    metabolic_mode: str = "emergent",
    pool_name: Optional[str] = None,
    explicit_rating: Optional[str] = None,
    implicit_signals: Optional[List[str]] = None,
    pain_tag: Optional[str] = None,
    pacemaker_reward: Optional[float] = None,
    redundant_nodes: Optional[List[str]] = None,
    spent_cny: float = 0.0,
    total_ms: int = 0,
    complete_delivery: bool = True,
    card_events: Optional[List[Dict[str, Any]]] = None,
    rebound_interval: int = HOMEOSTATIC_REBOUND_INTERVAL,
) -> Dict[str, Any]:
    """Pure-Python deterministic fast-loop parameter tuner (ZERO LLM tokens).

    - Tunes ONLY the active neuromodulator scenario pool (ZERO cross-pool contamination!).
    - Connects explicit human pain tags directly into clamped deterministic updates + rollback snapshot:
      * `overkill_cost`: λ +0.08, α -0.06, slowest/redundant node trust -0.12
      * `missed_hallucination`: β +0.10, λ -0.03, primary offending node trust -0.15
      * `context_drift`: residual_anchor_weight +0.15, β +0.03 (plus forwarded to rhythm_architect)
    - Enforces hard anti-Dead-ReLU trust floor (`>= 0.30`) and homeostatic rebound.
    """
    w = load_synaptic_weights()
    sig = classify_task_signature(prompt)
    active_pool = classify_neuromodulator_pool(prompt, explicit_pool=pool_name, weights_data=w)
    w["active_pool"] = active_pool
    imp = list(implicit_signals or [])
    norm_pain_tag = str(pain_tag or "").strip().lower()
    is_positive = explicit_rating == "positive"
    is_negative = (explicit_rating == "negative") or bool(imp) or bool(norm_pain_tag)

    if card_events is not None or explicit_rating is not None or norm_pain_tag:
        append_synaptic_trajectory(
            {
                "ts": time.time(),
                "task_sig": sig,
                "pool": active_pool,
                "metabolic_mode": metabolic_mode,
                "nodes_used": list(dict.fromkeys(nodes_used or [])),
                "explicit_rating": explicit_rating,
                "pain_tag": norm_pain_tag or None,
                "pacemaker_reward": round(float(pacemaker_reward), 3) if pacemaker_reward is not None else None,
                "implicit_signals": imp,
                "spent_cny": round(float(spent_cny or 0.0), 6),
                "total_ms": int(total_ms or 0),
                "complete_delivery": bool(complete_delivery),
                "card_events": list(card_events or [])[:12],
            }
        )

    if w.get("frozen"):
        save_synaptic_weights(w)
        return {
            "tuned": False,
            "frozen": True,
            "active_pool": active_pool,
            "generation": w["generation"],
            "delta_alpha": 0.0,
            "delta_beta": 0.0,
            "delta_lambda": 0.0,
            "delta_residual_anchor": 0.0,
            "node_weight_deltas": {},
            "param_summary": "进化已冻结（参数保持不变）",
            "needs_slow_loop": False,
            "rollback_event": None,
            "rebounded_nodes": [],
        }

    pools = w.setdefault("neuromodulator_pools", copy.deepcopy(DEFAULT_NEUROMODULATOR_POOLS))
    raw_bucket = pools.get(active_pool) or {}
    fallback_def = DEFAULT_NEUROMODULATOR_POOLS.get(
        active_pool,
        DEFAULT_NEUROMODULATOR_POOLS.get(str(raw_bucket.get("parent_rhythm_id") or ""), DEFAULT_NEUROMODULATOR_POOLS["engineering_build"]),
    )
    bucket = _normalize_pool_bucket(raw_bucket, fallback_def)

    # Save pre-tuning snapshot for 1-click rollback whenever an explicit pain-tag correction arrives
    if norm_pain_tag in ("overkill_cost", "missed_hallucination", "context_drift"):
        hist = list(w.get("formula_history") or [])
        hist.append(
            {
                "generation": int(w.get("generation", 1)),
                "formula_expr": str(w.get("formula_expr") or DEFAULT_FORMULA_EXPR),
                "active_pool": active_pool,
                "lambda": float(bucket["lambda"]),
                "alpha": float(bucket["alpha"]),
                "alpha_cross_vendor": float(bucket["alpha_cross_vendor"]),
                "alpha_same_model": float(bucket["alpha_same_model"]),
                "beta": float(bucket["beta"]),
                "neuromodulator_pools": copy.deepcopy(pools),
                "node_trust": copy.deepcopy(dict(w.get("node_trust") or {})),
                "is_param_snapshot": True,
                "note": f"纠偏调参前快照 ({norm_pain_tag})",
                "timestamp": time.time(),
            }
        )
        w["formula_history"] = hist[-16:]

    trust_map: Dict[str, float] = dict(w.get("node_trust") or {})
    role_trust: Dict[str, Dict[str, Dict[str, float]]] = _normalize_role_trust(w.get("role_trust"), trust_map)
    idle_rounds: Dict[str, int] = dict(w.get("node_idle_rounds") or {})
    prev_lam = float(bucket["lambda"])
    prev_mu = float(bucket.get("mu", 0.45))
    prev_rho = float(bucket.get("rho", prev_lam))
    prev_depth = float(bucket.get("depth_bias", 2.0))
    prev_alpha = float(bucket["alpha"])
    prev_beta = float(bucket["beta"])
    prev_anchor = float(bucket.get("residual_anchor_weight", 1.0))
    lam = prev_lam
    mu = prev_mu
    rho = prev_rho
    depth_bias = prev_depth
    alpha = prev_alpha
    alpha_cross = float(bucket["alpha_cross_vendor"])
    alpha_same = float(bucket["alpha_same_model"])
    beta = prev_beta
    anchor_w = prev_anchor
    node_weight_deltas: Dict[str, float] = {}
    unique_nodes = list(dict.fromkeys([str(n) for n in (nodes_used or []) if n]))

    def _bump_role_bandit(nid: str, succ_delta: float = 0.0, fail_delta: float = 0.0, role: str = "worker") -> None:
        entry = role_trust.setdefault(nid, _seed_role_trust_entry(nid, float(trust_map.get(nid, 0.80))))
        rb = entry.setdefault("commander" if role == "commander" else "worker", {"succ": 4.0, "fail": 1.0})
        rb["succ"] = round(max(0.5, float(rb.get("succ", 4.0)) + succ_delta), 3)
        rb["fail"] = round(max(0.2, float(rb.get("fail", 1.0)) + fail_delta), 3)

    if is_positive and not imp:
        rw_boost = 1.5 if (pacemaker_reward is not None and float(pacemaker_reward) >= 1.0) else 1.0
        alpha = _clamp(alpha + 0.01 * rw_boost, *ALPHA_BOUNDS)
        alpha_cross = _clamp(alpha_cross + 0.01 * rw_boost, *ALPHA_CROSS_BOUNDS)
        alpha_same = _clamp(alpha_same + 0.015 * rw_boost, *ALPHA_SAME_BOUNDS)
        lam = _clamp(lam + 0.005, *LAMBDA_BOUNDS)
        rho = _clamp(rho + 0.005, *RHO_BOUNDS)
        beta = _clamp(beta - 0.005, *BETA_BOUNDS)
        for idx, nid in enumerate(unique_nodes):
            old_t = float(trust_map.get(nid, 0.80))
            new_t = _clamp(old_t + 0.02 * rw_boost, *TRUST_BOUNDS)
            trust_map[nid] = new_t
            node_weight_deltas[nid] = round(new_t - old_t, 4)
            _bump_role_bandit(nid, succ_delta=0.6 * rw_boost, role="commander" if idx == 0 else "worker")
    elif is_negative:
        if norm_pain_tag == "overkill_cost":
            # 杀鸡用牛刀（太贵太慢）: raise metabolic/latency penalty μ (+0.08) & legacy λ (+0.08),
            # tighten depth_bias (-0.20), lower expansion α (-0.06), gently favor cost-effective same-model clones,
            # penalize slowest/redundant non-essential node (-0.12)
            lam = _clamp(lam + 0.08, *LAMBDA_BOUNDS)
            mu = _clamp(mu + 0.08, *MU_BOUNDS)
            depth_bias = _clamp(depth_bias - 0.20, *DEPTH_BIAS_BOUNDS)
            alpha = _clamp(alpha - 0.06, *ALPHA_BOUNDS)
            alpha_cross = _clamp(alpha_cross - 0.05, *ALPHA_CROSS_BOUNDS)
            alpha_same = _clamp(alpha_same + 0.02, *ALPHA_SAME_BOUNDS)
            targets = list(dict.fromkeys([str(n) for n in (redundant_nodes or []) if n]))
            if not targets and unique_nodes:
                targets = [unique_nodes[-1]]
            for nid in targets:
                old_t = float(trust_map.get(nid, 0.80))
                new_t = _clamp(old_t - 0.12, *TRUST_BOUNDS)
                trust_map[nid] = new_t
                node_weight_deltas[nid] = round(new_t - old_t, 4)
                _bump_role_bandit(nid, fail_delta=0.8, role="worker")
        elif norm_pain_tag == "missed_hallucination":
            # 漏幻觉了（应加盲跑/挑刺）: raise critique/veto intensity β (+0.10), raise cross-vendor diversity,
            # slightly lower μ (-0.04) & legacy λ (-0.03), allow deeper audit (+0.15), penalize primary node(s) (-0.15)
            beta = _clamp(beta + 0.10, *BETA_BOUNDS)
            lam = _clamp(lam - 0.03, *LAMBDA_BOUNDS)
            mu = _clamp(mu - 0.04, *MU_BOUNDS)
            depth_bias = _clamp(depth_bias + 0.15, *DEPTH_BIAS_BOUNDS)
            alpha_cross = _clamp(alpha_cross + 0.04, *ALPHA_CROSS_BOUNDS)
            alpha_same = _clamp(alpha_same - 0.03, *ALPHA_SAME_BOUNDS)
            targets = unique_nodes[:2] if unique_nodes else []
            for idx, nid in enumerate(targets):
                old_t = float(trust_map.get(nid, 0.80))
                new_t = _clamp(old_t - 0.15, *TRUST_BOUNDS)
                trust_map[nid] = new_t
                node_weight_deltas[nid] = round(new_t - old_t, 4)
                _bump_role_bandit(nid, fail_delta=1.0, role="commander" if idx == 0 else "worker")
        elif norm_pain_tag == "context_drift":
            # 上下文跑偏: boost residual intent anchor weight (+0.15) + modestly tighten veto β (+0.03)
            anchor_w = _clamp(anchor_w + 0.15, *RESIDUAL_ANCHOR_BOUNDS)
            beta = _clamp(beta + 0.03, *BETA_BOUNDS)
            for nid in unique_nodes:
                old_t = float(trust_map.get(nid, 0.80))
                new_t = _clamp(old_t - 0.03, *TRUST_BOUNDS)
                trust_map[nid] = new_t
                node_weight_deltas[nid] = round(new_t - old_t, 4)
                _bump_role_bandit(nid, fail_delta=0.35, role="commander")
        else:
            beta = _clamp(beta + 0.02, *BETA_BOUNDS)
            alpha = _clamp(alpha - 0.01, *ALPHA_BOUNDS)
            alpha_cross = _clamp(alpha_cross - 0.01, *ALPHA_CROSS_BOUNDS)
            alpha_same = _clamp(alpha_same - 0.01, *ALPHA_SAME_BOUNDS)
            if "implicit_budget_overrun" in imp or "implicit_node_error" in imp:
                lam = _clamp(lam - 0.02, *LAMBDA_BOUNDS)
                mu = _clamp(mu + 0.04, *MU_BOUNDS)
            for nid in unique_nodes:
                old_t = float(trust_map.get(nid, 0.80))
                new_t = _clamp(old_t - 0.03, *TRUST_BOUNDS)
                trust_map[nid] = new_t
                node_weight_deltas[nid] = round(new_t - old_t, 4)
                _bump_role_bandit(nid, fail_delta=0.3, role="worker")

    delta_lam = round(lam - prev_lam, 4)
    delta_alpha = round(alpha - prev_alpha, 4)
    delta_beta = round(beta - prev_beta, 4)
    delta_anchor = round(anchor_w - prev_anchor, 4)

    # Apply homeostatic trust rebound for idle low-trust nodes (anti-Dead-ReLU)
    trust_map, idle_rounds, rebounded_nodes = apply_homeostatic_trust_rebound(
        trust_map,
        idle_rounds,
        called_nodes=unique_nodes,
        rebound_interval=rebound_interval,
    )

    # Write ONLY into active_pool bucket — ZERO cross-pool contamination!
    bucket["lambda"] = lam
    bucket["mu"] = mu
    bucket["rho"] = rho
    bucket["depth_bias"] = depth_bias
    bucket["alpha"] = alpha
    bucket["alpha_cross_vendor"] = alpha_cross
    bucket["alpha_same_model"] = alpha_same
    bucket["beta"] = beta
    bucket["residual_anchor_weight"] = anchor_w
    pools[active_pool] = bucket
    w["neuromodulator_pools"] = pools
    w["node_trust"] = trust_map
    w["role_trust"] = role_trust
    w["node_idle_rounds"] = idle_rounds

    streaks: Dict[str, int] = dict(w.get("task_pain_streaks") or {})
    if is_negative:
        streaks[sig] = int(streaks.get(sig, 0)) + 1
    elif is_positive:
        streaks[sig] = 0
    w["task_pain_streaks"] = streaks

    reflex_cache: Dict[str, Dict[str, Any]] = dict(w.get("spinal_reflex_cache") or {})
    if metabolic_mode == "reflex":
        entry = dict(reflex_cache.get(sig) or {"streak": 0, "node_id": "", "hits": 0})
        if is_positive and not imp:
            entry["streak"] = int(entry.get("streak", 0)) + 1
            if unique_nodes:
                entry["node_id"] = unique_nodes[0]
            entry["updated_at"] = time.time()
            reflex_cache[sig] = entry
        elif is_negative:
            entry["streak"] = 0
            reflex_cache[sig] = entry
    w["spinal_reflex_cache"] = reflex_cache

    rollback_event = None
    obs = dict(w.get("observation_window") or {})
    if obs.get("active") and int(obs.get("remaining_turns", 0)) > 0:
        obs["remaining_turns"] = int(obs["remaining_turns"]) - 1
        if is_negative:
            obs["pain_hits"] = int(obs.get("pain_hits", 0)) + 1
        turns_observed = OBSERVATION_CANARY_TURNS - int(obs["remaining_turns"])
        pain_hits = int(obs.get("pain_hits", 0))
        baseline = float(obs.get("baseline_pain_rate", 0.25))
        if pain_hits >= 2 or (turns_observed >= 2 and (pain_hits / max(1, turns_observed)) > baseline + 0.20):
            rollback_event = _rollback_observation_window_inplace(
                w,
                reason=f"观察期前 {turns_observed} 轮检测到 {pain_hits} 次痛觉抬头，Python 已自动静默回滚",
            )
        elif obs["remaining_turns"] <= 0:
            obs["active"] = False
            obs["prev_snapshot"] = None
            w["observation_window"] = obs
        else:
            w["observation_window"] = obs

    save_synaptic_weights(w)
    needs_slow = int(streaks.get(sig, 0)) >= SLOW_LOOP_PAIN_STREAK_REQUIRED and not w.get("frozen")
    pool_label = str(bucket.get("label") or active_pool)
    diff_parts = []
    if delta_lam:
        diff_parts.append(f"λ {prev_lam:.2f} → {lam:.2f}")
    if delta_alpha:
        diff_parts.append(f"α {prev_alpha:.2f} → {alpha:.2f}")
    if delta_beta:
        diff_parts.append(f"β {prev_beta:.2f} → {beta:.2f}")
    if delta_anchor:
        diff_parts.append(f"残差锚点 {prev_anchor:.2f} → {anchor_w:.2f}")
    if node_weight_deltas:
        first_nid, first_d = next(iter(node_weight_deltas.items()))
        if first_d < 0:
            role_txt = "冗余节点权重" if norm_pain_tag == "overkill_cost" else f"节点 {first_nid} 信任"
            diff_parts.append(f"{role_txt} {first_d:+.2f}")
    param_summary = (
        f"{pool_label}已微调：" + " · ".join(diff_parts)
        if diff_parts
        else f"{pool_label}保持稳态（λ={lam:.2f} · α={alpha:.2f} · β={beta:.2f}）"
    )
    return {
        "tuned": True,
        "frozen": False,
        "active_pool": active_pool,
        "pool_label": pool_label,
        "task_sig": sig,
        "generation": w["generation"],
        "lambda": w["lambda"],
        "alpha": w["alpha"],
        "alpha_cross_vendor": w["alpha_cross_vendor"],
        "alpha_same_model": w["alpha_same_model"],
        "beta": w["beta"],
        "residual_anchor_weight": anchor_w,
        "delta_lambda": delta_lam,
        "delta_alpha": delta_alpha,
        "delta_beta": delta_beta,
        "delta_residual_anchor": delta_anchor,
        "node_weight_deltas": node_weight_deltas,
        "param_summary": param_summary,
        "pain_tag": norm_pain_tag or None,
        "pacemaker_reward": round(float(pacemaker_reward), 3) if pacemaker_reward is not None else None,
        "pain_streak": int(streaks.get(sig, 0)),
        "needs_slow_loop": needs_slow,
        "rollback_event": rollback_event,
        "rebounded_nodes": rebounded_nodes,
        "spinal_reflex_ready": (
            int((w.get("spinal_reflex_cache") or {}).get(sig, {}).get("streak", 0))
            >= SPINAL_REFLEX_STREAK_REQUIRED
        ),
    }


def evaluate_formula_offline_replay(
    formula_expr: str,
    trajectories: List[Dict[str, Any]],
    *,
    lam: float = 0.80,
    alpha: float = 0.35,
    beta: float = 0.60,
) -> Dict[str, Any]:
    """Safety Valve 2: Offline replay exam on 10~20 historical card trajectories.

    Weighted rubric (strictly ordered):
      1. Human Sovereignty Score (weight 0.55): matches positive adoption / catches negative veto
      2. Metabolic Cost & Latency Score (weight 0.25): prefers low-cost / fast convergence
      3. Delivery Completeness Score (weight 0.20): penalizes truncated / incomplete artifacts
    """
    # Safety Valve 1 runs first — rejects unsafe syntax before replay!
    validate_formula_expression(formula_expr)

    if not trajectories:
        return {
            "total_score": 0.0,
            "human_sovereignty": 0.0,
            "metabolic_efficiency": 0.0,
            "completeness": 0.0,
            "cases": 0,
        }

    human_scores: List[float] = []
    metabolic_scores: List[float] = []
    completeness_scores: List[float] = []

    for tr in trajectories[-20:]:
        events = tr.get("card_events") or [
            {"c": 0.45, "confirm": 1.0, "veto": 0.0, "trust": 0.85}
        ]
        c_val = 0.45
        for ev in events:
            c_val = safe_eval_synaptic_formula(
                formula_expr,
                c=float(ev.get("c", c_val)),
                lam=lam,
                alpha=alpha,
                beta=beta,
                confirm=float(ev.get("confirm", 0.0)),
                veto=float(ev.get("veto", 0.0)),
                trust=float(ev.get("trust", 0.85)),
                cost_penalty=min(1.0, float(tr.get("spent_cny", 0.0)) / 0.50),
            )
        rating = tr.get("explicit_rating")
        has_pain = (rating == "negative") or bool(tr.get("implicit_signals"))
        if has_pain:
            # On painful historical cases, a GOOD formula suppresses concentration (stays below firing 0.8)
            h_score = 1.0 - c_val
        else:
            # On accepted / clean cases, a GOOD formula converges confidently toward >= 0.8
            h_score = c_val
        human_scores.append(max(0.0, min(1.0, h_score)))

        spent = float(tr.get("spent_cny", 0.0))
        ms = int(tr.get("total_ms", 1000))
        cost_eff = max(0.0, 1.0 - spent / 0.50)
        speed_eff = max(0.0, 1.0 - ms / 60000.0)
        metabolic_scores.append(0.6 * cost_eff + 0.4 * speed_eff)

        comp = 1.0 if (tr.get("complete_delivery", True) and "implicit_code_truncation" not in (tr.get("implicit_signals") or [])) else 0.2
        completeness_scores.append(comp)

    h_avg = sum(human_scores) / len(human_scores)
    m_avg = sum(metabolic_scores) / len(metabolic_scores)
    c_avg = sum(completeness_scores) / len(completeness_scores)
    total = 0.55 * h_avg + 0.25 * m_avg + 0.20 * c_avg
    return {
        "total_score": round(total, 4),
        "human_sovereignty": round(h_avg, 4),
        "metabolic_efficiency": round(m_avg, 4),
        "completeness": round(c_avg, 4),
        "cases": len(human_scores),
    }


def validate_and_promote_formula_candidate(
    candidate_formula: str,
    *,
    rationale: str = "",
    trajectories: Optional[List[Dict[str, Any]]] = None,
    min_cases: int = 10,
) -> Dict[str, Any]:
    """Run all 3 Python Safety Valves on a Slow-Loop candidate formula draft.

    1) AST allowlist validation (blocks any code injection / eval)
    2) Historical offline replay exam (candidate MUST beat current on human_sovereignty & total_score)
    3) Gen N version snapshot + 5-turn canary observation window for automatic silent rollback
    """
    w = load_synaptic_weights()
    if w.get("frozen"):
        return {"promoted": False, "reason": "进化已由人类主权冻结（frozen=True）"}

    # Valve 1: AST whitelist
    try:
        validate_formula_expression(candidate_formula)
    except UnsafeFormulaError as exc:
        return {"promoted": False, "reason": f"安全阀①拦截（白名单公式校验失败）: {exc}"}

    # Valve 2: Offline replay exam on past 10~20 real trajectories
    replay_data = list(trajectories) if trajectories is not None else list_synaptic_trajectories(limit=20)
    if len(replay_data) < min_cases:
        return {
            "promoted": False,
            "reason": f"安全阀②暂缓：历史病历轨迹不足（当前 {len(replay_data)} 条，至少需要 {min_cases} 条离线回放）",
        }

    lam = float(w.get("lambda", 0.80))
    alpha = float(w.get("alpha", 0.35))
    beta = float(w.get("beta", 0.60))
    old_expr = str(w.get("formula_expr") or DEFAULT_FORMULA_EXPR)

    old_eval = evaluate_formula_offline_replay(old_expr, replay_data, lam=lam, alpha=alpha, beta=beta)
    new_eval = evaluate_formula_offline_replay(candidate_formula, replay_data, lam=lam, alpha=alpha, beta=beta)

    passed = (
        new_eval["human_sovereignty"] >= old_eval["human_sovereignty"] + 0.01
        and new_eval["total_score"] > old_eval["total_score"] + 0.005
    )
    if not passed:
        return {
            "promoted": False,
            "reason": (
                f"安全阀②淘汰：候选公式离线回放未全面胜出 "
                f"(新总分 {new_eval['total_score']} vs 旧总分 {old_eval['total_score']}；"
                f"人类主权分 {new_eval['human_sovereignty']} vs {old_eval['human_sovereignty']})"
            ),
            "old_eval": old_eval,
            "new_eval": new_eval,
        }

    # Valve 3: Snapshot previous generation + promote to Gen N+1 with 5-turn canary observation window
    prev_snapshot = {
        "generation": int(w.get("generation", 1)),
        "formula_expr": old_expr,
        "lambda": lam,
        "alpha": alpha,
        "beta": beta,
        "timestamp": time.time(),
    }
    new_gen = int(w.get("generation", 1)) + 1
    history = list(w.get("formula_history") or [])
    history.append(
        {
            "generation": new_gen,
            "formula_expr": candidate_formula.strip(),
            "lambda": lam,
            "alpha": alpha,
            "beta": beta,
            "note": rationale[:180] or f"慢环离线回放胜出晋升 Gen {new_gen}",
            "score": new_eval["total_score"],
            "timestamp": time.time(),
        }
    )

    pain_cases = sum(1 for tr in replay_data if tr.get("explicit_rating") == "negative" or tr.get("implicit_signals"))
    baseline_pain_rate = pain_cases / max(1, len(replay_data))

    w["generation"] = new_gen
    w["formula_expr"] = candidate_formula.strip()
    w["formula_history"] = history[-20:]
    w["observation_window"] = {
        "active": True,
        "generation": new_gen,
        "remaining_turns": OBSERVATION_CANARY_TURNS,
        "pain_hits": 0,
        "baseline_pain_rate": round(baseline_pain_rate, 3),
        "prev_snapshot": prev_snapshot,
    }
    # Reset pain streaks after new formula enters observation
    w["task_pain_streaks"] = {}
    save_synaptic_weights(w)
    return {
        "promoted": True,
        "generation": new_gen,
        "formula_expr": candidate_formula.strip(),
        "old_eval": old_eval,
        "new_eval": new_eval,
        "observation_turns": OBSERVATION_CANARY_TURNS,
    }


def set_synaptic_evolution_frozen(frozen: bool) -> Dict[str, Any]:
    """Human sovereignty toggle: freeze or unfreeze synaptic fast/slow evolution."""
    w = load_synaptic_weights()
    w["frozen"] = bool(frozen)
    return save_synaptic_weights(w)


def rollback_synaptic_generation(target_generation: Optional[int] = None) -> Dict[str, Any]:
    """Human 1-click rollback to a previous stable `Gen N` formula snapshot."""
    w = load_synaptic_weights()
    history = list(w.get("formula_history") or [])
    if not history:
        raise KeyError("尚无可回滚的公式快照")

    cur_gen = int(w.get("generation", 1))
    chosen = None
    popped_param_snap = False
    if target_generation is not None:
        for snap in reversed(history):
            if int(snap.get("generation", 0)) == int(target_generation):
                chosen = snap
                break
    else:
        if history and history[-1].get("is_param_snapshot"):
            chosen = history.pop()
            popped_param_snap = True
            w["formula_history"] = history
        else:
            for snap in reversed(history):
                if int(snap.get("generation", 0)) < cur_gen:
                    chosen = snap
                    break
            if chosen is None:
                chosen = history[0]

    if chosen is None:
        raise KeyError(f"未找到目标版本 Gen {target_generation}")

    w["generation"] = int(chosen.get("generation", 1))
    w["formula_expr"] = str(chosen.get("formula_expr") or DEFAULT_FORMULA_EXPR)
    ap = str(chosen.get("active_pool") or w.get("active_pool") or "engineering_build")
    if isinstance(chosen.get("neuromodulator_pools"), dict):
        w["neuromodulator_pools"] = copy.deepcopy(chosen["neuromodulator_pools"])
    elif ap in (w.get("neuromodulator_pools") or {}):
        w["neuromodulator_pools"][ap]["lambda"] = _clamp(chosen.get("lambda", 0.80), *LAMBDA_BOUNDS)
        w["neuromodulator_pools"][ap]["alpha"] = _clamp(chosen.get("alpha", 0.35), *ALPHA_BOUNDS)
        w["neuromodulator_pools"][ap]["beta"] = _clamp(chosen.get("beta", 0.60), *BETA_BOUNDS)
    if isinstance(chosen.get("node_trust"), dict):
        w["node_trust"] = copy.deepcopy(chosen["node_trust"])
    w["lambda"] = _clamp(chosen.get("lambda", 0.80), *LAMBDA_BOUNDS)
    w["alpha"] = _clamp(chosen.get("alpha", 0.35), *ALPHA_BOUNDS)
    w["beta"] = _clamp(chosen.get("beta", 0.60), *BETA_BOUNDS)
    w["observation_window"] = {
        "active": False,
        "generation": w["generation"],
        "remaining_turns": 0,
        "pain_hits": 0,
        "baseline_pain_rate": 0.25,
        "prev_snapshot": None,
    }
    w["last_rollback_event"] = {
        "rolled_back": True,
        "from_generation": cur_gen,
        "to_generation": w["generation"],
        "restored_param_snapshot": popped_param_snap,
        "reason": "人类主权一键回滚（已恢复调参前快照）" if popped_param_snap else "人类主权一键回滚",
        "timestamp": time.time(),
    }
    return save_synaptic_weights(w)


async def run_slow_loop_formula_draft(
    *,
    adapter: Any,
    settings: KernelSettings,
    slow_brain_node: str,
    task_sig: str = "general",
    local_only_locked: bool = False,
) -> Dict[str, Any]:
    """Slow Loop: ask a cloud slow-thinking model to propose a new formula expression, then pass all 3 Python valves."""
    if local_only_locked:
        return {"promoted": False, "reason": "BBB 纯本地离线模式下禁止唤醒云端慢思考写公式"}

    w = load_synaptic_weights()
    if w.get("frozen"):
        return {"promoted": False, "reason": "突触进化已冻结"}

    trajectories = list_synaptic_trajectories(limit=20)
    pain_brief = [
        {
            "task": tr.get("task_sig"),
            "rating": tr.get("explicit_rating"),
            "implicit": tr.get("implicit_signals"),
            "spent_cny": tr.get("spent_cny"),
            "complete": tr.get("complete_delivery"),
        }
        for tr in trajectories[-10:]
    ]
    prompt = (
        f"当前突触公式（Gen {w['generation']}）：{w['formula_expr']}\n"
        f"当前参数：lam={w['lambda']}, alpha={w['alpha']}, beta={w['beta']}\n"
        f"近期脱敏病历痛觉摘要（任务族={task_sig}）：{json.dumps(pain_brief, ensure_ascii=False)}\n\n"
        "请只输出合法 JSON：{\"formula_expr\": \"...\", \"rationale\": \"...\"}\n"
        "可用变量仅限: c, lam, alpha, beta, confirm, veto, trust, cost_penalty；"
        "可用函数仅限: min, max, abs, round, clamp；禁止任何其他语法。"
    )
    res = await adapter.call_cloud_node(
        node_id=slow_brain_node,
        prompt=prompt,
        system_prompt="你是突触动力学数学配方专家，只能输出单行白名单数学表达式 JSON。",
        settings=settings,
        max_tokens=512,
    )
    if not res.ok or not res.content.strip():
        return {"promoted": False, "reason": f"云端慢思考节点不可用: {res.error or 'empty'}"}

    raw_txt = res.content.strip()
    m = re.search(r"\{[\s\S]*\}", raw_txt)
    if not m:
        return {"promoted": False, "reason": "慢思考返回未包含 JSON 公式草案"}
    try:
        parsed = json.loads(m.group(0))
        cand_expr = str(parsed.get("formula_expr") or "").strip()
        rationale = str(parsed.get("rationale") or "").strip()
    except Exception as exc:
        return {"promoted": False, "reason": f"公式草案 JSON 解析失败: {exc}"}

    return validate_and_promote_formula_candidate(
        cand_expr,
        rationale=rationale,
        trajectories=trajectories,
    )


# ==============================================================================
# Kanade v0.4 Unified Evolution: Formation Utility (Eq. A), Local Squad Credit
# Assignment, Silent Synapse Suggestions & Manual Rhythm Tuning
# ==============================================================================

import math as _math


def score_formation_utility(
    *,
    commander_node: str,
    worker_nodes: List[str],
    pool_weights: Dict[str, Any],
    weights_data: Optional[Dict[str, Any]] = None,
    depth: int = 1,
    mode: str = "parallel_subtasks",  # "parallel_subtasks" | "cross_verify"
    estimated_cost_norm: float = 0.25,
    total_dispatch_count: int = 20,
    gamma: float = UCB_EXPLORATION_GAMMA,
) -> Dict[str, Any]:
    """Equation A — Pre-dispatch Formation Utility:
    U(a | x, r) = Q_r(L_cmd, W_work) + Synergy_r(m, d) - mu_r * Cost(a) + gamma * UCB(a)
    """
    w = weights_data if isinstance(weights_data, dict) else load_synaptic_weights()
    cmd_q, cmd_n = get_role_trust_score(w, commander_node, role="commander")
    if worker_nodes:
        w_scores = [get_role_trust_score(w, nid, role="worker") for nid in worker_nodes]
        wrk_q = sum(q for q, _ in w_scores) / len(w_scores)
        min_trials = min(cmd_n, min(n for _, n in w_scores))
    else:
        wrk_q = cmd_q
        min_trials = cmd_n

    q_total = 0.55 * cmd_q + 0.45 * wrk_q

    # Mode synergy: same-model clones shine on parallel distinct subtasks; cross-vendor shines on verification
    all_workers = list(worker_nodes or [commander_node])
    is_same_model = len(all_workers) >= 2 and len(set(all_workers)) == 1
    is_cross_vendor = len(set([commander_node] + all_workers)) >= 2
    alpha_same = float(pool_weights.get("alpha_same_model", 0.34))
    alpha_cross = float(pool_weights.get("alpha_cross_vendor", 0.40))
    depth_bias = float(pool_weights.get("depth_bias", 2.0))

    if mode == "parallel_subtasks":
        synergy = (alpha_same * 0.45 if is_same_model else alpha_cross * 0.30)
    else:
        synergy = (alpha_cross * 0.50 if is_cross_vendor else alpha_same * 0.20)

    # Smooth depth alignment bonus/penalty relative to pool depth_bias
    depth_penalty = abs(float(depth) - depth_bias) * 0.08
    mu = float(pool_weights.get("mu", 0.45))
    cost_term = mu * max(0.0, float(estimated_cost_norm)) + depth_penalty

    # Gentle UCB curiosity bonus (90% exploitation + 10% exploration)
    ucb = float(gamma) * _math.sqrt(_math.log(max(2.0, float(total_dispatch_count) + 1.0)) / max(1.0, min_trials))
    utility = round(q_total + synergy - cost_term + ucb, 4)
    return {
        "utility": utility,
        "q_commander": round(cmd_q, 4),
        "q_worker": round(wrk_q, 4),
        "synergy": round(synergy, 4),
        "cost_term": round(cost_term, 4),
        "ucb_bonus": round(ucb, 4),
        "is_same_model": is_same_model,
        "is_cross_vendor": is_cross_vendor,
    }


def record_squad_attribution(
    *,
    squad_id: str,
    commander_node: str,
    worker_nodes: List[str],
    outcome: str,  # "pin_positive" | "retry_negative" | "steer_negative"
    pool_name: str = "engineering_build",
    project_id: str = "global",
    lesson_text: str = "",
) -> Dict[str, Any]:
    """Local credit assignment for a single Squad in the recursive tree.

    Updates ONLY this squad's commander/worker Bandit counters without penalizing sibling squads,
    and optionally distills a concise experience rule into `experience_rules.json`.
    """
    w = load_synaptic_weights()
    if w.get("frozen"):
        return {"updated": False, "frozen": True, "squad_id": squad_id, "summary": "进化已冻结"}

    trust_map = dict(w.get("node_trust") or {})
    role_trust = _normalize_role_trust(w.get("role_trust"), trust_map)
    is_pos = outcome == "pin_positive"

    def _apply(nid: str, role: str, weight: float) -> Tuple[float, float]:
        if not nid:
            return 0.80, 0.80
        before_q, _ = get_role_trust_score({"role_trust": role_trust, "node_trust": trust_map}, nid, role=role)
        entry = role_trust.setdefault(nid, _seed_role_trust_entry(nid, float(trust_map.get(nid, 0.80))))
        rb = entry.setdefault(role, {"succ": 4.0, "fail": 1.0})
        if is_pos:
            rb["succ"] = round(float(rb.get("succ", 4.0)) + weight, 3)
            trust_map[nid] = _clamp(float(trust_map.get(nid, 0.80)) + 0.025 * weight, *TRUST_BOUNDS)
        else:
            rb["fail"] = round(float(rb.get("fail", 1.0)) + weight, 3)
            trust_map[nid] = _clamp(float(trust_map.get(nid, 0.80)) - 0.04 * weight, *TRUST_BOUNDS)
        after_q, _ = get_role_trust_score({"role_trust": role_trust, "node_trust": trust_map}, nid, role=role)
        return before_q, after_q

    deltas: Dict[str, Dict[str, float]] = {}
    if commander_node:
        b, a = _apply(commander_node, "commander", 1.0 if is_pos else 0.9)
        deltas[f"{commander_node}:commander"] = {"before": b, "after": a, "delta": round(a - b, 4)}
    for wn in list(dict.fromkeys([str(x) for x in (worker_nodes or []) if x])):
        b, a = _apply(wn, "worker", 0.8 if is_pos else 1.0)
        deltas[f"{wn}:worker"] = {"before": b, "after": a, "delta": round(a - b, 4)}

    w["node_trust"] = trust_map
    w["role_trust"] = role_trust
    save_synaptic_weights(w)

    distilled_rule: Dict[str, Any] = {}
    if (lesson_text or "").strip():
        try:
            from kernel.dual_evolution import distill_experience_rule
            distilled_rule = distill_experience_rule(
                rule_text=lesson_text.strip(),
                category="blueprint" if is_pos else "worker_pitfall",
                project_id=project_id,
                source=f"squad:{squad_id}:{outcome}",
            )
        except Exception:
            distilled_rule = {}

    verb = "锁定嘉奖" if is_pos else "局部纠偏"
    return {
        "updated": True,
        "frozen": False,
        "squad_id": squad_id,
        "pool": pool_name,
        "deltas": deltas,
        "distilled_rule": distilled_rule,
        "summary": f"✨ 声部 {squad_id} 已{verb}" + (" · 已蒸馏 1 条经验规则" if distilled_rule else ""),
    }


def get_standby_suggestions(
    node_modes: Dict[str, str],
    weights_data: Optional[Dict[str, Any]] = None,
    *,
    trust_threshold: float = 0.58,
) -> List[Dict[str, Any]]:
    """Suggest demoting chronically low-trust active nodes to `standby` (Silent Synapse) instead of deleting."""
    w = weights_data if isinstance(weights_data, dict) else load_synaptic_weights()
    suggestions: List[Dict[str, Any]] = []
    for nid, mode in (node_modes or {}).items():
        if mode != "active":
            continue
        cmd_q, cmd_n = get_role_trust_score(w, nid, role="commander")
        wrk_q, wrk_n = get_role_trust_score(w, nid, role="worker")
        best_q = max(cmd_q, wrk_q)
        base_t = float((w.get("node_trust") or {}).get(nid, 0.80))
        if min(best_q, base_t) < trust_threshold and (cmd_n + wrk_n) >= 6.0:
            suggestions.append(
                {
                    "node_id": nid,
                    "commander_trust": cmd_q,
                    "worker_trust": wrk_q,
                    "node_trust": base_t,
                    "recommended_mode": "standby",
                    "reason": f"{nid} 近期综合信任偏低（{min(best_q, base_t):.2f}），建议转为「🌙 静默替补」以节省开销，需要时仍可随时唤醒。",
                }
            )
    return suggestions


def update_rhythm_pool_params(
    pool_name: str,
    updates: Dict[str, Any],
) -> Dict[str, Any]:
    """Manually adjust rhythm pool knobs (mu, rho, beta, alpha_same_model, alpha_cross_vendor, depth_bias, lead_worker_ratio, human_gate)."""
    w = load_synaptic_weights()
    pools = dict(w.get("neuromodulator_pools") or {})
    if pool_name not in pools:
        raise ValueError(f"Unknown rhythm pool: {pool_name}")
    fallback_def = DEFAULT_NEUROMODULATOR_POOLS.get(pool_name, DEFAULT_NEUROMODULATOR_POOLS["engineering_build"])
    bucket = _normalize_pool_bucket(pools[pool_name], fallback_def)

    # Save snapshot before manual tuning for 1-click rollback
    hist = list(w.get("formula_history") or [])
    hist.append(
        {
            "generation": int(w.get("generation", 1)),
            "formula_expr": str(w.get("formula_expr") or DEFAULT_FORMULA_EXPR),
            "active_pool": pool_name,
            "lambda": float(bucket["lambda"]),
            "mu": float(bucket["mu"]),
            "rho": float(bucket["rho"]),
            "alpha": float(bucket["alpha"]),
            "alpha_cross_vendor": float(bucket["alpha_cross_vendor"]),
            "alpha_same_model": float(bucket["alpha_same_model"]),
            "beta": float(bucket["beta"]),
            "neuromodulator_pools": copy.deepcopy(pools),
            "node_trust": copy.deepcopy(dict(w.get("node_trust") or {})),
            "is_param_snapshot": True,
            "note": f"手动微调节律参数 ({pool_name})",
            "timestamp": time.time(),
        }
    )
    w["formula_history"] = hist[-16:]

    for key in ("mu", "rho", "lambda", "alpha", "alpha_same_model", "alpha_cross_vendor", "beta", "depth_bias", "lead_worker_ratio", "residual_anchor_weight", "human_gate"):
        if key in updates and updates[key] is not None:
            bucket[key] = updates[key]

    pools[pool_name] = _normalize_pool_bucket(bucket, fallback_def)
    w["neuromodulator_pools"] = pools
    saved = save_synaptic_weights(w)
    return {
        "pool": pool_name,
        "weights": get_pool_weights(pool_name, weights_data=saved),
    }

