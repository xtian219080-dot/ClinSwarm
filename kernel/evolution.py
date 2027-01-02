"""Human-Sovereign 3-Stage Evolution Engine.

Absolute Sovereignty Invariant:
- System diagnostics and swarm runs NEVER silently overwrite `data/rules.json`.
- Any routing change, synapse pruning, or skill draft MUST become an Evolution Proposal
  with a readable Diff in `data/proposals.json`, and only takes effect after explicit
  human approval (`approve_proposal`).
- Every approved change snapshots the prior generation into `data/rules_history.json`
  for 1-click Time-Machine rollback.
"""

from __future__ import annotations

import copy
import difflib
import json
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from kernel.config import BASE_DIR, DATA_DIR, load_settings

RULES_PATH = DATA_DIR / "rules.json"
RULES_HISTORY_PATH = DATA_DIR / "rules_history.json"
PROPOSALS_PATH = DATA_DIR / "proposals.json"
DISTILL_PATH = DATA_DIR / "distill_samples.jsonl"
LORA_DIR = BASE_DIR / "lora_adapters"

MAX_PENDING_PROPOSALS = 4

DEFAULT_RULES: Dict[str, Any] = {
    "generation": 1,
    "updated_at": 0,
    "updated_by": "seed",
    "routing": {
        "default_swarm_nodes": ["cf_opus", "cf_astra", "deepseek"],
        "primary_coding_node": "cf_opus",
        "primary_critic_node": "cf_astra",
        "backup_solo_nodes": ["deepseek", "vertex_gemini", "minimax"],
        "contract_lock_node": "local_mlx",
        "synthesis_strategy": "purified_single_slide",
        "slow_node_threshold_ms": 15000,
    },
    "synapse_weights": {
        "local_mlx->contract": 0.92,
        "contract->cf_opus": 0.98,
        "contract->cf_astra": 0.97,
        "cf_opus->cf_astra": 0.98,
        "contract->deepseek": 0.88,
        "contract->mimo": 0.74,
        "contract->kimi": 0.72,
        "contract->vertex_gemini": 0.70,
        "contract->mistral": 0.68,
        "contract->minimax": 0.58,
        "cloud->verify": 0.95,
    },
    "pruned_nodes": [],
    "physician_orders": [],
}


class EvolutionFrozenError(RuntimeError):
    """Raised when evolution_mode is 'frozen' and an approval is attempted."""


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return copy.deepcopy(default)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return copy.deepcopy(default)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def ensure_evolution_files() -> None:
    if not RULES_PATH.exists():
        seed = copy.deepcopy(DEFAULT_RULES)
        seed["updated_at"] = time.time()
        _write_json(RULES_PATH, seed)
        _write_json(
            RULES_HISTORY_PATH,
            [
                {
                    "generation": 1,
                    "timestamp": seed["updated_at"],
                    "note": "初始稳态基线 (Gen 1)",
                    "rules": seed,
                }
            ],
        )
    if not PROPOSALS_PATH.exists():
        _write_json(PROPOSALS_PATH, [])
    if not DISTILL_PATH.exists():
        DISTILL_PATH.parent.mkdir(parents=True, exist_ok=True)
        DISTILL_PATH.write_text("", encoding="utf-8")


def get_rules() -> Dict[str, Any]:
    ensure_evolution_files()
    return _read_json(RULES_PATH, DEFAULT_RULES)


def get_rules_history() -> List[Dict[str, Any]]:
    ensure_evolution_files()
    return _read_json(RULES_HISTORY_PATH, [])


def list_proposals(status: Optional[str] = None) -> List[Dict[str, Any]]:
    ensure_evolution_files()
    items = _read_json(PROPOSALS_PATH, [])
    if status:
        filtered = [p for p in items if p.get("status") == status]
        if status == "pending":
            return filtered[:MAX_PENDING_PROPOSALS]
        return filtered
    return items


def _apply_patch_preview(current_rules: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    candidate = copy.deepcopy(current_rules)
    if "routing" in patch and isinstance(patch["routing"], dict):
        candidate.setdefault("routing", {}).update(patch["routing"])
    if "synapse_weights" in patch and isinstance(patch["synapse_weights"], dict):
        candidate.setdefault("synapse_weights", {}).update(patch["synapse_weights"])
    if "prune_node" in patch and patch["prune_node"]:
        node = str(patch["prune_node"])
        pruned = set(candidate.get("pruned_nodes", []))
        pruned.add(node)
        candidate["pruned_nodes"] = sorted(pruned)
        nodes = candidate.get("routing", {}).get("default_swarm_nodes", [])
        candidate["routing"]["default_swarm_nodes"] = [n for n in nodes if n != node]
        edge_key = f"contract->{node}"
        if edge_key in candidate.get("synapse_weights", {}):
            candidate["synapse_weights"][edge_key] = 0.15
    if "restore_node" in patch and patch["restore_node"]:
        node = str(patch["restore_node"])
        candidate["pruned_nodes"] = [n for n in candidate.get("pruned_nodes", []) if n != node]
        nodes = candidate.get("routing", {}).get("default_swarm_nodes", [])
        if node not in nodes and node != "local_mlx":
            nodes.append(node)
        candidate["routing"]["default_swarm_nodes"] = nodes
        candidate.setdefault("synapse_weights", {})[f"contract->{node}"] = 0.80
    if "replace_node" in patch and isinstance(patch["replace_node"], dict):
        old_n = patch["replace_node"].get("from")
        new_n = patch["replace_node"].get("to")
        if old_n and new_n:
            nodes = candidate.get("routing", {}).get("default_swarm_nodes", [])
            nodes = [new_n if n == old_n else n for n in nodes]
            if new_n not in nodes:
                nodes.append(new_n)
            candidate["routing"]["default_swarm_nodes"] = list(dict.fromkeys(nodes))
            repl = dict(candidate.get("node_replacements") or {})
            repl.pop(new_n, None)
            repl[old_n] = new_n
            candidate["node_replacements"] = repl
    if "physician_order" in patch and patch["physician_order"]:
        orders = candidate.setdefault("physician_orders", [])
        orders.append(
            {
                "order": str(patch["physician_order"]),
                "ts": round(time.time(), 2),
            }
        )
        candidate["physician_orders"] = orders[-20:]
    return candidate


def _compute_diff(before: Dict[str, Any], after: Dict[str, Any]) -> str:
    b_lines = json.dumps(before, ensure_ascii=False, indent=2).splitlines(keepends=True)
    a_lines = json.dumps(after, ensure_ascii=False, indent=2).splitlines(keepends=True)
    diff = list(
        difflib.unified_diff(
            b_lines,
            a_lines,
            fromfile="rules.json (当前生效)",
            tofile="rules.json (提案预览)",
            n=2,
        )
    )
    return "".join(diff) or "(无结构变化)"


def _patch_fingerprint(patch: Dict[str, Any]) -> str:
    try:
        return json.dumps(patch or {}, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(patch)


def create_proposal(
    title: str,
    rationale: str,
    patch: Dict[str, Any],
    source: str = "system_diagnostic",
    project_id: str = "global",
) -> Dict[str, Any]:
    """Create a pending Evolution Proposal WITHOUT touching `rules.json`.

    v0.2.3 queue hygiene:
    - Deduplicates identical pending patches in-place (refreshes rationale & timestamp).
    - Keeps at most `MAX_PENDING_PROPOSALS` (4) newest pending proposals; older excess
      pending items are automatically marked `superseded` so the queue never floods.
    """
    ensure_evolution_files()
    current = get_rules()
    preview = _apply_patch_preview(current, patch)
    diff_text = _compute_diff(current, preview)

    proposals = _read_json(PROPOSALS_PATH, [])
    fp = _patch_fingerprint(patch)
    now_ts = time.time()

    # Deduplicate existing pending proposal with identical patch
    existing_idx = next(
        (
            i
            for i, p in enumerate(proposals)
            if p.get("status") == "pending" and _patch_fingerprint(p.get("patch") or {}) == fp
        ),
        None,
    )
    if existing_idx is not None:
        proposal = proposals.pop(existing_idx)
        proposal["title"] = title
        proposal["rationale"] = rationale
        proposal["source"] = source
        proposal["project_id"] = project_id
        proposal["diff"] = diff_text
        proposal["created_at"] = now_ts
        proposals.insert(0, proposal)
    else:
        proposal = {
            "id": f"prop-{uuid.uuid4().hex[:8]}",
            "title": title,
            "rationale": rationale,
            "source": source,
            "project_id": project_id,
            "patch": patch,
            "diff": diff_text,
            "status": "pending",
            "created_at": now_ts,
            "decided_at": None,
            "decided_by": None,
        }
        proposals.insert(0, proposal)

    # Enforce hard cap of MAX_PENDING_PROPOSALS (4) newest pending items
    pending_seen = 0
    for item in proposals:
        if item.get("status") == "pending":
            pending_seen += 1
            if pending_seen > MAX_PENDING_PROPOSALS:
                item["status"] = "superseded"
                item["decided_at"] = now_ts
                item["decided_by"] = "auto_queue_cap"

    _write_json(PROPOSALS_PATH, proposals[:100])
    return proposal


def approve_proposal(proposal_id: str, decided_by: str = "human_physician") -> Dict[str, Any]:
    """Explicit human sign-off required to mutate `rules.json`."""
    settings = load_settings()
    if settings.evolution_mode == "frozen":
        raise EvolutionFrozenError("进化权限总开关当前处于「完全冻结进化」模式，禁止上线任何规则变更。")

    ensure_evolution_files()
    proposals = _read_json(PROPOSALS_PATH, [])
    target = next((p for p in proposals if p.get("id") == proposal_id), None)
    if not target:
        raise KeyError(f"未找到进化提案: {proposal_id}")
    if target.get("status") != "pending":
        raise ValueError(f"提案 {proposal_id} 当前状态为 {target.get('status')}，无法重复审批。")

    current = get_rules()
    updated = _apply_patch_preview(current, target.get("patch", {}))
    next_gen = int(current.get("generation", 1)) + 1
    updated["generation"] = next_gen
    updated["updated_at"] = time.time()
    updated["updated_by"] = decided_by

    _write_json(RULES_PATH, updated)

    history = get_rules_history()
    history.append(
        {
            "generation": next_gen,
            "timestamp": updated["updated_at"],
            "note": f"批准提案: {target.get('title')}",
            "proposal_id": proposal_id,
            "rules": updated,
        }
    )
    _write_json(RULES_HISTORY_PATH, history[-50:])

    target["status"] = "approved"
    target["decided_at"] = time.time()
    target["decided_by"] = decided_by
    _write_json(PROPOSALS_PATH, proposals)
    return {"proposal": target, "rules": updated}


def reject_proposal(proposal_id: str, decided_by: str = "human_physician") -> Dict[str, Any]:
    ensure_evolution_files()
    proposals = _read_json(PROPOSALS_PATH, [])
    target = next((p for p in proposals if p.get("id") == proposal_id), None)
    if not target:
        raise KeyError(f"未找到进化提案: {proposal_id}")
    target["status"] = "rejected"
    target["decided_at"] = time.time()
    target["decided_by"] = decided_by
    _write_json(PROPOSALS_PATH, proposals)
    return target


def rollback_generation(generation: int) -> Dict[str, Any]:
    """1-click Time Machine rollback to any recorded generation."""
    ensure_evolution_files()
    history = get_rules_history()
    snap = next((h for h in history if int(h.get("generation", -1)) == int(generation)), None)
    if not snap:
        raise KeyError(f"未找到 Gen {generation} 的历史快照。")

    restored = copy.deepcopy(snap["rules"])
    restored["updated_at"] = time.time()
    restored["updated_by"] = f"rollback_to_gen_{generation}"
    _write_json(RULES_PATH, restored)
    return restored


# --- Stage 2 & 3: Local Model Teaching Casebook (distill_samples.jsonl) & MLX LoRA ---

def harvest_teaching_case(
    prompt: str,
    final_output: str,
    contract: str = "",
    physician_note: str = "",
    project_id: str = "global",
) -> Dict[str, Any]:
    """Human-confirmed harvesting into `data/distill_samples.jsonl`."""
    ensure_evolution_files()
    sample = {
        "id": f"case-{uuid.uuid4().hex[:8]}",
        "timestamp": time.time(),
        "project_id": project_id,
        "messages": [
            {"role": "system", "content": "你是 Helix • Luma 本地大脑，擅长精准契约拆解与高提纯输出。"},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": final_output},
        ],
        "contract": contract,
        "physician_note": physician_note,
    }
    with DISTILL_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    return sample


def list_teaching_cases(limit: int = 50) -> List[Dict[str, Any]]:
    ensure_evolution_files()
    cases: List[Dict[str, Any]] = []
    for line in DISTILL_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            cases.append(json.loads(line))
        except Exception:
            continue
    return list(reversed(cases))[:limit]


def retrieve_few_shot(query: str, k: int = 2) -> List[Dict[str, Any]]:
    """Lightweight token-overlap Few-Shot retrieval from `distill_samples.jsonl`."""
    cases = list_teaching_cases(limit=200)
    if not cases or not query.strip():
        return []
    q_chars = set(query.lower())

    def _score(c: Dict[str, Any]) -> float:
        msgs = c.get("messages", [])
        user_txt = msgs[1].get("content", "") if len(msgs) > 1 else ""
        if not user_txt:
            return 0.0
        u_chars = set(user_txt.lower())
        inter = len(q_chars & u_chars)
        return inter / max(1, len(q_chars | u_chars))

    ranked = sorted(cases, key=_score, reverse=True)
    return [c for c in ranked[:k] if _score(c) > 0.08]


def trigger_mlx_lora_training(min_samples: int = 5) -> Dict[str, Any]:
    """Human-triggered MLX LoRA residency training into an observation adapter."""
    cases = list_teaching_cases(limit=500)
    count = len(cases)
    adapter_name = f"obs_gen_{int(time.time())}"
    adapter_path = LORA_DIR / adapter_name

    cmd = [
        "python3.14",
        "-m",
        "mlx_lm.lora",
        "--model",
        load_settings().mlx_model,
        "--train",
        "--data",
        str(DATA_DIR),
        "--adapter-path",
        str(adapter_path),
        "--iters",
        "100",
    ]
    cmd_str = " ".join(cmd)

    if count < min_samples:
        return {
            "started": False,
            "status": "insufficient_samples",
            "sample_count": count,
            "min_samples": min_samples,
            "observation_adapter": str(adapter_path),
            "command": cmd_str,
            "message": f"当前教学病例库仅有 {count} 条样本（建议 ≥ {min_samples} 条后再启动 MLX LoRA 规培）。",
        }

    has_mlx = shutil.which("mlx_lm.lora") is not None
    if not has_mlx:
        return {
            "started": False,
            "status": "mlx_not_installed",
            "sample_count": count,
            "observation_adapter": str(adapter_path),
            "command": cmd_str,
            "message": "当前环境未检测到 Apple Silicon `mlx-lm`，已生成就绪命令供本机 Mac 终端一键执行，新权重将进入观察期供双盲对比。",
        }

    LORA_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {
        "started": True,
        "status": "training_observation_adapter",
        "sample_count": count,
        "observation_adapter": str(adapter_path),
        "command": cmd_str,
        "message": f"已启动本地 MLX LoRA 规培任务（{count} 条病例），新权重输出至观察期目录 {adapter_name}，供双盲对比验收。",
    }


# ==============================================================================
# v0.2 MDTeamGPT Dual-Track Evolution Pools + Active Dual-RAG
# ==============================================================================

EVOLUTION_DATASET_PATH = DATA_DIR / "evolution_dataset.jsonl"
ERROR_KB_PATH = DATA_DIR / "error_kb.jsonl"
ROUTING_WEIGHTS_PATH = DATA_DIR / "routing_weights.json"
HUMAN_GROWTH_LOG_PATH = DATA_DIR / "human_growth_log.md"


def _ensure_v02_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for p in (EVOLUTION_DATASET_PATH, ERROR_KB_PATH):
        if not p.exists():
            p.write_text("", encoding="utf-8")
    if not ROUTING_WEIGHTS_PATH.exists():
        _write_json(ROUTING_WEIGHTS_PATH, {"edges": {}, "nodes": {}, "updated_at": time.time()})
    if not HUMAN_GROWTH_LOG_PATH.exists():
        HUMAN_GROWTH_LOG_PATH.write_text(
            "# Helix • Luma 人类-AI 双向认知进化档案\n\n> 记录每次「教学查房」与认知碰撞中的盲点与洞见。\n\n",
            encoding="utf-8",
        )


def _tokenize_overlap(text: str) -> set[str]:
    import re

    low = text.lower()
    toks = set(re.findall(r"[a-z0-9_]{2,}", low))
    for seg in re.findall(r"[\u4e00-\u9fff]+", low):
        for i in range(len(seg) - 1):
            toks.add(seg[i : i + 2])
    return toks


def record_positive_feedback(
    prompt: str,
    final_output: str,
    contract: str = "",
    note: str = "人类主治医师采纳",
    project_id: str = "global",
    edges: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """👍 Accept into `data/evolution_dataset.jsonl` (mlx_lm.lora compatible) & update MetaGen rewards."""
    _ensure_v02_files()
    record = {
        "id": f"evo-{uuid.uuid4().hex[:8]}",
        "timestamp": time.time(),
        "project_id": project_id,
        "messages": [
            {"role": "system", "content": "你是 Helix • Luma 本地大脑，擅长精准契约拆解、临床科研推理与高提纯交付。"},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": final_output},
        ],
        "contract": contract,
        "note": note,
    }
    with EVOLUTION_DATASET_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Also mirror into distill_samples.jsonl for Stage-3 LoRA compatibility
    harvest_teaching_case(
        prompt=prompt,
        final_output=final_output,
        contract=contract,
        physician_note=note,
        project_id=project_id,
    )

    lam = load_settings().lambda_cost
    for e in edges or []:
        record_edge_telemetry(
            edge_key=str(e.get("edge", "local_mlx->cloud")),
            latency_ms=int(e.get("latency_ms", 0)),
            cost_rmb=float(e.get("cost_cny", 0.0)),
            pass_score=1.0,
            lambda_cost=lam,
        )
    return record


def record_negative_feedback(
    prompt: str,
    bad_output: str,
    root_cause: str = "",
    project_id: str = "global",
    nodes_used: Optional[List[str]] = None,
    edges: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """👎 Mark hallucination/error into `data/error_kb.jsonl` with 1-sentence root cause."""
    _ensure_v02_files()
    clean_cause = root_cause.strip() or (
        f"针对「{prompt[:36]}」的输出存在幻觉、偏倚或未遵守契约约束，后续同类任务需强制交叉验证并避免臆造。"
    )
    entry = {
        "id": f"err-{uuid.uuid4().hex[:8]}",
        "timestamp": time.time(),
        "project_id": project_id,
        "prompt": prompt,
        "bad_output_snippet": bad_output[:600],
        "root_cause": clean_cause,
        "nodes_used": nodes_used or [],
    }
    with ERROR_KB_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    lam = load_settings().lambda_cost
    for e in edges or []:
        record_edge_telemetry(
            edge_key=str(e.get("edge", "local_mlx->cloud")),
            latency_ms=int(e.get("latency_ms", 0)),
            cost_rmb=float(e.get("cost_cny", 0.0)),
            pass_score=0.0,
            lambda_cost=lam,
        )
    return entry


def list_error_kb(limit: int = 50) -> List[Dict[str, Any]]:
    _ensure_v02_files()
    out: List[Dict[str, Any]] = []
    for line in ERROR_KB_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return list(reversed(out))[:limit]


def list_evolution_dataset(limit: int = 50) -> List[Dict[str, Any]]:
    _ensure_v02_files()
    out: List[Dict[str, Any]] = []
    for line in EVOLUTION_DATASET_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return list(reversed(out))[:limit]


def retrieve_pitfall_warnings(query: str, k: int = 2) -> List[Dict[str, Any]]:
    """Active Dual-RAG: retrieve top 1~2 historical error root causes before a swarm run."""
    errors = list_error_kb(limit=200)
    if not errors or not query.strip():
        return []
    q_toks = _tokenize_overlap(query)
    if not q_toks:
        return []

    scored: List[tuple[float, Dict[str, Any]]] = []
    for err in errors:
        ref = f"{err.get('prompt', '')} {err.get('root_cause', '')}"
        r_toks = _tokenize_overlap(ref)
        if not r_toks:
            continue
        inter = len(q_toks & r_toks)
        score = inter / max(1.0, (len(q_toks) ** 0.5) * (len(r_toks) ** 0.5))
        if inter >= 2 and score >= 0.08:
            scored.append((score, err))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:k]]


def distill_error_to_skill_draft(error_id: str) -> Dict[str, Any]:
    """Generate a 5-field Skill Plasmid draft from an error_kb entry (requires human confirmation)."""
    errors = list_error_kb(limit=500)
    target = next((e for e in errors if e.get("id") == error_id), None)
    if not target:
        raise KeyError(f"未找到错题记录: {error_id}")
    short_topic = str(target.get("prompt", ""))[:18].strip() or "错题防呆"
    cause = str(target.get("root_cause", "")).strip()
    return {
        "name": f"避坑守则：{short_topic}",
        "principle": f"历史复盘防线：{cause}。在得出最终结论前必须显式核对关键事实与边界条件，若证据不足必须明确标注不确定性。",
        "when_to_apply": f"当任务涉及「{short_topic}」或类似主题推理时自动唤醒。",
        "tier": "specialist",
        "bbb_scope": "cloud_desensitized",
        "enabled": True,
        "source_error_id": error_id,
    }


# ==============================================================================
# v0.2 MetaGen Edge-Level Topology Reward Ledger (`data/routing_weights.json`)
# ==============================================================================

def get_routing_weights() -> Dict[str, Any]:
    _ensure_v02_files()
    return _read_json(ROUTING_WEIGHTS_PATH, {"edges": {}, "nodes": {}, "updated_at": time.time()})


def record_edge_telemetry(
    edge_key: str,
    latency_ms: int,
    cost_rmb: float,
    pass_score: Optional[float] = None,
    lambda_cost: float = 10.0,
) -> Dict[str, Any]:
    """Update MetaGen scalar reward: R = pass_score - lambda_cost * cost_rmb."""
    _ensure_v02_files()
    data = get_routing_weights()
    edges = data.setdefault("edges", {})
    st = edges.setdefault(
        edge_key,
        {
            "edge": edge_key,
            "runs": 0,
            "accepted": 0,
            "rejected": 0,
            "avg_latency_ms": 0.0,
            "avg_cost_rmb": 0.0,
            "adoption_rate": 0.5,
            "reward_r": 0.5,
        },
    )

    prev_runs = int(st.get("runs", 0))
    new_runs = prev_runs + 1
    st["runs"] = new_runs
    if latency_ms > 0:
        st["avg_latency_ms"] = round((float(st.get("avg_latency_ms", 0.0)) * prev_runs + latency_ms) / new_runs, 1)
    st["avg_cost_rmb"] = round((float(st.get("avg_cost_rmb", 0.0)) * prev_runs + max(0.0, cost_rmb)) / new_runs, 6)

    if pass_score is not None:
        if pass_score >= 0.5:
            st["accepted"] = int(st.get("accepted", 0)) + 1
        else:
            st["rejected"] = int(st.get("rejected", 0)) + 1

    rated = int(st.get("accepted", 0)) + int(st.get("rejected", 0))
    effective_pass = (int(st.get("accepted", 0)) / rated) if rated > 0 else (pass_score if pass_score is not None else 0.75)
    st["adoption_rate"] = round(effective_pass, 3)
    st["reward_r"] = round(effective_pass - float(lambda_cost) * float(st["avg_cost_rmb"]), 4)

    data["updated_at"] = time.time()
    _write_json(ROUTING_WEIGHTS_PATH, data)
    return st


def propose_topology_evolution(project_id: str = "global") -> Dict[str, Any]:
    """Create a human-approval topology proposal from MetaGen edge rewards (NEVER auto-applies)."""
    weights = get_routing_weights()
    edges: Dict[str, Dict[str, Any]] = weights.get("edges", {})
    if not edges:
        return create_proposal(
            title="MetaGen 拓扑基线校准",
            rationale="当前协作连边样本较少，建议保持现行稳态拓扑并继续采集 👍/👎 反馈。",
            patch={},
            source="metagen_topology",
            project_id=project_id,
        )

    ranked = sorted(edges.values(), key=lambda x: float(x.get("reward_r", 0.0)), reverse=True)
    best = ranked[0]
    worst = ranked[-1]

    patch: Dict[str, Any] = {"synapse_weights": {}}
    for item in ranked:
        ek = str(item["edge"])
        # Map reward_r into [0.25, 0.98] synapse visual & routing weight
        w = max(0.25, min(0.98, round(0.55 + float(item.get("reward_r", 0.0)) * 0.4, 2)))
        patch["synapse_weights"][ek] = w

    rationale = (
        f"MetaGen 账本分析：最优连边 `{best['edge']}` (R={best['reward_r']}, 采纳率={best['adoption_rate']}, "
        f"均费 ¥{best['avg_cost_rmb']:.4f})；最弱连边 `{worst['edge']}` (R={worst['reward_r']})。"
        f"建议按标量奖励 R 动态更新突触权重（需人类签字批准后生效）。"
    )
    return create_proposal(
        title=f"MetaGen 拓扑进化：强化 {best['edge']}",
        rationale=rationale,
        patch=patch,
        source="metagen_topology",
        project_id=project_id,
    )


# ==============================================================================
# v0.2 Human-AI Co-Evolution Log (`data/human_growth_log.md`)
# ==============================================================================

def append_human_growth_log(
    prompt: str,
    human_hypothesis: str,
    swarm_summary: str,
    cognitive_delta: str,
) -> Dict[str, Any]:
    """Record a Teaching Rounds human-AI cognitive collision into `data/human_growth_log.md`."""
    _ensure_v02_files()
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    entry_md = (
        f"## [{ts}] {prompt[:48]}\n"
        f"- **主治医师初步判断**：{human_hypothesis.strip() or '（未填写）'}\n"
        f"- **蜂群核心结论**：{swarm_summary.strip()[:280]}\n"
        f"- **认知差与成长复盘**：{cognitive_delta.strip()}\n\n"
    )
    with HUMAN_GROWTH_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(entry_md)
    return {"saved": True, "timestamp": ts, "path": str(HUMAN_GROWTH_LOG_PATH)}


def read_human_growth_log(max_chars: int = 8000) -> str:
    _ensure_v02_files()
    text = HUMAN_GROWTH_LOG_PATH.read_text(encoding="utf-8")
    return text[-max_chars:]


# ==============================================================================
# v0.2.1 Pain-Driven Preference Evolution (Fast Playbook RAG + Slow DPO Dataset)
# ==============================================================================

PLAYBOOK_PATH = DATA_DIR / "orchestration_playbook.jsonl"
DPO_PREFS_PATH = DATA_DIR / "dpo_preferences.jsonl"


def _ensure_v021_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for p in (PLAYBOOK_PATH, DPO_PREFS_PATH):
        if not p.exists():
            p.write_text("", encoding="utf-8")


def record_pain_feedback(
    prompt: str,
    rejected_output: str,
    pain_reason: str,
    formation: Optional[List[Dict[str, Any]]] = None,
    distilled_strategy: str = "",
    project_id: str = "global",
    edges: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """10-second micro-correction card -> write fast Playbook + slow DPO preference pair."""
    _ensure_v021_files()
    clean_reason = pain_reason.strip() or "输出未满足预期，需加强验证与精简表达"
    topic = prompt.strip().replace("\n", " ")[:36]
    strategy = distilled_strategy.strip() or (
        f"针对同类任务，先显式核查「{clean_reason}」，并在并发求解后引入对抗式挑刺校验。"
    )
    now = time.time()

    playbook_entry = {
        "id": f"pb-{uuid.uuid4().hex[:8]}",
        "timestamp": now,
        "project_id": project_id,
        "topic": topic,
        "formation": formation or [],
        "failure_reason": clean_reason,
        "improved_strategy": strategy,
    }
    with PLAYBOOK_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(playbook_entry, ensure_ascii=False) + "\n")

    dpo_entry = {
        "id": f"dpo-{uuid.uuid4().hex[:8]}",
        "timestamp": now,
        "project_id": project_id,
        "prompt": prompt,
        "rejected": rejected_output[:2400],
        "critique_and_expected": f"用户痛点：{clean_reason}\n期望改进策略：{strategy}",
    }
    with DPO_PREFS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dpo_entry, ensure_ascii=False) + "\n")

    # Also mirror into error_kb.jsonl & MetaGen negative reward
    record_negative_feedback(
        prompt=prompt,
        bad_output=rejected_output,
        root_cause=clean_reason,
        project_id=project_id,
        edges=edges,
    )
    return {"playbook": playbook_entry, "dpo": dpo_entry}


def list_playbook(limit: int = 50) -> List[Dict[str, Any]]:
    _ensure_v021_files()
    out: List[Dict[str, Any]] = []
    for line in PLAYBOOK_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return list(reversed(out))[:limit]


def list_dpo_preferences(limit: int = 50) -> List[Dict[str, Any]]:
    _ensure_v021_files()
    out: List[Dict[str, Any]] = []
    for line in DPO_PREFS_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return list(reversed(out))[:limit]


def retrieve_playbook_hints(query: str, k: int = 2) -> List[Dict[str, Any]]:
    """Active Playbook RAG: retrieve top 1~2 historical orchestration lessons before planning."""
    items = list_playbook(limit=200)
    if not items or not query.strip():
        return []
    q_toks = _tokenize_overlap(query)
    if not q_toks:
        return []

    scored: List[tuple[float, Dict[str, Any]]] = []
    for it in items:
        ref = f"{it.get('topic', '')} {it.get('failure_reason', '')} {it.get('improved_strategy', '')}"
        r_toks = _tokenize_overlap(ref)
        if not r_toks:
            continue
        inter = len(q_toks & r_toks)
        score = inter / max(1.0, (len(q_toks) ** 0.5) * (len(r_toks) ** 0.5))
        if inter >= 2 and score >= 0.08:
            scored.append((score, it))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:k]]


