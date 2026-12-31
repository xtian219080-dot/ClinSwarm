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

DEFAULT_RULES: Dict[str, Any] = {
    "generation": 1,
    "updated_at": 0,
    "updated_by": "seed",
    "routing": {
        "default_swarm_nodes": ["deepseek", "mimo", "kimi"],
        "contract_lock_node": "local_mlx",
        "synthesis_strategy": "purified_single_slide",
        "slow_node_threshold_ms": 4500,
    },
    "synapse_weights": {
        "local_mlx->contract": 0.92,
        "contract->deepseek": 0.90,
        "contract->mimo": 0.84,
        "contract->kimi": 0.78,
        "contract->mistral": 0.74,
        "contract->minimax": 0.65,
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
        return [p for p in items if p.get("status") == status]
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


def create_proposal(
    title: str,
    rationale: str,
    patch: Dict[str, Any],
    source: str = "system_diagnostic",
    project_id: str = "global",
) -> Dict[str, Any]:
    """Create a pending Evolution Proposal WITHOUT touching `rules.json`."""
    ensure_evolution_files()
    current = get_rules()
    preview = _apply_patch_preview(current, patch)
    diff_text = _compute_diff(current, preview)

    proposal = {
        "id": f"prop-{uuid.uuid4().hex[:8]}",
        "title": title,
        "rationale": rationale,
        "source": source,
        "project_id": project_id,
        "patch": patch,
        "diff": diff_text,
        "status": "pending",
        "created_at": time.time(),
        "decided_at": None,
        "decided_by": None,
    }
    proposals = _read_json(PROPOSALS_PATH, [])
    proposals.insert(0, proposal)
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
