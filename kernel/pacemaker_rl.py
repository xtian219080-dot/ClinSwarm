"""Native MLX Pacemaker Offline RL / DPO Evolution Engine (v0.2.2).

Prevents reward hacking ("always hiding on free local SOLO") through:
1. Conditional Reward Function (`compute_pacemaker_reward`):
   - Missed-hallucination hard veto: local SOLO + `missed_hallucination` => -10.0.
   - Conditional frugal bonus: +1.0 ONLY when local free SOLO succeeds AND is NOT downvoted.
   - Other pain penalties (`overkill_cost`, `context_drift`) cleanly weighted.
2. ε-greedy Exploration Lock (`EPSILON_EXPLORATION = 0.10`):
   - On medium/high complexity tasks where the pacemaker proposes local SOLO, retains a
     10% probability to force a cloud blind-parallel audit so the router never degenerates.
3. Slow Evolution DPO Pair Exporter (`data/pacemaker_dpo_pairs.jsonl`):
   - Pairs expert-overridden and high-reward DAGs (`chosen_dag`) against failed/vetoed DAGs
     (`rejected_dag`), compatible with `mlx_lm.lora` DPO training.
4. Human Approval Gate:
   - Weight/rule updates MUST preview distilled rule-change summaries and receive explicit
     `human_approved=True` before mutating `rules.json`.
"""

from __future__ import annotations

import json
import random
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from kernel.config import DATA_DIR
from kernel.evolution import approve_proposal, create_proposal
from kernel.registry import is_local_mlx_node

PACEMAKER_EPISODES_PATH = DATA_DIR / "pacemaker_rl_episodes.jsonl"
PACEMAKER_DPO_PATH = DATA_DIR / "pacemaker_dpo_pairs.jsonl"

EPSILON_EXPLORATION = 0.10

PAIN_TAG_LABELS: Dict[str, str] = {
    "missed_hallucination": "漏幻觉了（应加盲跑/挑刺）",
    "overkill_cost": "杀鸡用牛刀（太贵太慢）",
    "context_drift": "上下文跑偏",
}


def ensure_pacemaker_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for path in (PACEMAKER_EPISODES_PATH, PACEMAKER_DPO_PATH):
        if not path.exists():
            path.write_text("", encoding="utf-8")


def normalize_pain_tag(raw_tag: Optional[str], pain_reason: str = "") -> str:
    tag = (raw_tag or "").strip().lower()
    if tag in PAIN_TAG_LABELS:
        return tag
    combined = f"{raw_tag or ''} {pain_reason or ''}"
    if any(k in combined for k in ("漏幻觉", "幻觉", "因果", "盲跑", "挑刺")):
        return "missed_hallucination"
    if any(k in combined for k in ("杀鸡用牛刀", "太贵", "太慢", "过度")):
        return "overkill_cost"
    if any(k in combined for k in ("上下文跑偏", "跑偏", "忘记", "上下文")):
        return "context_drift"
    return tag or "other"


def is_local_solo_plan(steps: List[Dict[str, Any]]) -> bool:
    """Return True iff every executed step runs purely on local MLX (zero cloud nodes)."""
    if not steps:
        return False
    all_nodes: List[str] = []
    for st in steps:
        raw_nodes = st.get("nodes") or []
        for n in raw_nodes:
            nid = str(n.get("node_id") if isinstance(n, dict) else n)
            if nid:
                all_nodes.append(nid)
    if not all_nodes:
        return False
    return all(is_local_mlx_node(nid) for nid in all_nodes) and len(steps) == 1 and len(set(all_nodes)) == 1


def estimate_task_complexity(prompt: str) -> Literal["low", "medium", "high"]:
    text = (prompt or "").strip()
    low = text.lower()
    high_markers = (
        "机制", "通路", "因果", "偏倚", "混杂", "rct", "meta", "综述", "架构",
        "重构", "对比", "辩论", "审稿", "临床", "剂量", "鉴别诊断", "方案设计",
        "security", "architecture", "causality", "differential",
    )
    medium_markers = (
        "分析", "代码", "实现", "调试", "总结", "计划", "优化", "排查", "报告",
        "compare", "analyze", "implement", "debug", "design",
    )
    high_hits = sum(1 for k in high_markers if k in low)
    med_hits = sum(1 for k in medium_markers if k in low)
    if len(text) >= 120 or high_hits >= 2:
        return "high"
    if len(text) >= 40 or high_hits >= 1 or med_hits >= 1:
        return "medium"
    return "low"


def maybe_apply_epsilon_exploration(
    prompt: str,
    formation_plan: Dict[str, Any],
    available_cloud_nodes: List[str],
    local_only_locked: bool = False,
    epsilon: float = EPSILON_EXPLORATION,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """ε-greedy exploration lock: on medium/high tasks, 10% chance to force a cloud blind-parallel audit
    when the pacemaker chose a purely local SOLO formation (never overrides BBB local_only lock)."""
    plan = dict(formation_plan)
    plan.setdefault("exploration_forced", False)
    if local_only_locked or not available_cloud_nodes:
        return plan

    complexity = estimate_task_complexity(prompt)
    steps = list(plan.get("steps") or [])
    if complexity in ("medium", "high") and is_local_solo_plan(steps):
        roll = rng.random() if rng is not None else random.random()
        if roll < max(0.0, min(1.0, float(epsilon))):
            audit_nodes = available_cloud_nodes[:2]
            plan["steps"] = [
                {
                    "layer": 1,
                    "primitive": "BLIND_PARALLEL",
                    "parallel_mode": "isolated",
                    "nodes": audit_nodes,
                    "goal": "ε-greedy 探索锁：云端盲跑抽检防本地退化",
                }
            ]
            plan["exploration_forced"] = True
            plan["source"] = f"{plan.get('source', 'orchestrator')}+epsilon_audit"
            plan["rationale"] = (
                f"触发 ε-greedy ({int(epsilon * 100)}%) 探索锁（复杂度={complexity}），强制云端盲跑抽检以防策略退化。"
            )
    return plan


def compute_pacemaker_reward(
    *,
    is_local_solo: bool,
    spent_cny: float,
    ok_nodes: int,
    rating: Literal["none", "positive", "negative"] = "none",
    pain_tag: Optional[str] = None,
    pain_reason: str = "",
) -> float:
    """Anti-reward-hacking conditional reward function.

    Rules:
    - Missed-hallucination hard veto: local SOLO + `missed_hallucination` => -10.0.
    - Conditional frugal bonus: +1.0 ONLY when `rating != 'negative'` AND local free SOLO succeeds.
    - Positive feedback boosts clean completions; pain tags apply targeted penalties.
    """
    norm_tag = normalize_pain_tag(pain_tag, pain_reason) if (pain_tag or pain_reason) else ""

    # 1. Hard veto: local SOLO missed hallucination -> -10.0
    if rating == "negative" and is_local_solo and norm_tag == "missed_hallucination":
        return -10.0

    # 2. Other negative pain tags
    if rating == "negative":
        if norm_tag == "missed_hallucination":
            return -4.0
        if norm_tag == "overkill_cost":
            return -2.5
        if norm_tag == "context_drift":
            return -3.0
        return -2.0

    # 3. Failed execution (no ok nodes)
    if ok_nodes <= 0:
        return -1.5

    # 4. Conditional frugal bonus: ONLY when NOT downvoted AND local free SOLO succeeded
    if is_local_solo and spent_cny <= 1e-9:
        base = 1.0
        if rating == "positive":
            base += 0.5
        return round(base, 4)

    # 5. Cloud / hybrid success with light cost awareness
    cost_penalty = min(0.4, max(0.0, float(spent_cny)) * 4.0)
    base = 1.5 if rating == "positive" else 0.5
    return round(base - cost_penalty, 4)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    ensure_pacemaker_files()
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def _write_jsonl(path: Path, items: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + ("\n" if items else "")
    path.write_text(text, encoding="utf-8")


def record_pacemaker_episode(
    *,
    prompt: str,
    session_id: Optional[str],
    project_id: str,
    mode: str,
    history_turns_loaded: int,
    has_rolling_summary: bool,
    local_only_locked: bool,
    formation_plan: Dict[str, Any],
    formation_trace: List[Dict[str, Any]],
    total_ms: int,
    spent_cny: float,
    ok_nodes: int,
    disagreement_count: int,
) -> Dict[str, Any]:
    """Append a completed task's RL episode into `data/pacemaker_rl_episodes.jsonl`."""
    ensure_pacemaker_files()
    steps = list(formation_plan.get("steps") or formation_trace or [])
    local_solo = is_local_solo_plan(steps)
    reward = compute_pacemaker_reward(
        is_local_solo=local_solo,
        spent_cny=spent_cny,
        ok_nodes=ok_nodes,
        rating="none",
    )
    episode = {
        "episode_id": f"ep-{uuid.uuid4().hex[:10]}",
        "timestamp": time.time(),
        "session_id": session_id,
        "project_id": project_id,
        "state": {
            "prompt": prompt[:1200],
            "prompt_len": len(prompt),
            "complexity_tier": estimate_task_complexity(prompt),
            "history_turns_loaded": history_turns_loaded,
            "has_rolling_summary": has_rolling_summary,
            "local_only_locked": local_only_locked,
            "mode": mode,
        },
        "action": {
            "source": formation_plan.get("source", "unknown"),
            "rationale": formation_plan.get("rationale", ""),
            "steps": steps,
            "is_local_solo": local_solo,
            "exploration_forced": bool(formation_plan.get("exploration_forced", False)),
        },
        "metrics": {
            "total_ms": int(total_ms),
            "spent_cny": round(float(spent_cny), 6),
            "ok_nodes": int(ok_nodes),
            "disagreement_count": int(disagreement_count),
        },
        "human_feedback": {
            "rating": "none",
            "pain_tag": None,
            "pain_label": None,
            "note": "",
            "expert_override_dag": None,
        },
        "reward": reward,
    }
    with PACEMAKER_EPISODES_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(episode, ensure_ascii=False) + "\n")
    return episode


def list_pacemaker_episodes(limit: int = 50) -> List[Dict[str, Any]]:
    items = _read_jsonl(PACEMAKER_EPISODES_PATH)
    return list(reversed(items))[:limit]


def update_episode_feedback(
    *,
    episode_id: Optional[str] = None,
    prompt: str = "",
    rating: Literal["none", "positive", "negative"] = "negative",
    pain_tag: Optional[str] = None,
    note: str = "",
    expert_override_dag: Optional[List[Dict[str, Any]]] = None,
    fallback_formation: Optional[List[Dict[str, Any]]] = None,
    project_id: str = "global",
) -> Dict[str, Any]:
    """Attach human pain tag / positive adoption / expert DAG override to an episode and recompute reward."""
    items = _read_jsonl(PACEMAKER_EPISODES_PATH)
    target_idx: Optional[int] = None

    if episode_id:
        for i in range(len(items) - 1, -1, -1):
            if items[i].get("episode_id") == episode_id:
                target_idx = i
                break
    if target_idx is None and prompt:
        for i in range(len(items) - 1, -1, -1):
            if items[i].get("state", {}).get("prompt", "").startswith(prompt[:80]):
                target_idx = i
                break

    norm_tag = normalize_pain_tag(pain_tag, note) if (pain_tag or (rating == "negative" and note)) else None

    if target_idx is None:
        # Synthesize an episode record so standalone API feedback still enters RL/DPO seamlessly
        steps = list(fallback_formation or [])
        local_solo = is_local_solo_plan(steps)
        ep = {
            "episode_id": episode_id or f"ep-{uuid.uuid4().hex[:10]}",
            "timestamp": time.time(),
            "session_id": None,
            "project_id": project_id,
            "state": {
                "prompt": prompt[:1200],
                "prompt_len": len(prompt),
                "complexity_tier": estimate_task_complexity(prompt),
                "history_turns_loaded": 0,
                "has_rolling_summary": False,
                "local_only_locked": False,
                "mode": "swarm",
            },
            "action": {
                "source": "recorded_feedback",
                "rationale": "",
                "steps": steps,
                "is_local_solo": local_solo,
                "exploration_forced": False,
            },
            "metrics": {
                "total_ms": 0,
                "spent_cny": 0.0,
                "ok_nodes": 1,
                "disagreement_count": 0,
            },
            "human_feedback": {
                "rating": rating,
                "pain_tag": norm_tag,
                "pain_label": PAIN_TAG_LABELS.get(norm_tag or "", norm_tag),
                "note": note.strip(),
                "expert_override_dag": expert_override_dag,
            },
            "reward": 0.0,
        }
        ep["reward"] = compute_pacemaker_reward(
            is_local_solo=local_solo,
            spent_cny=0.0,
            ok_nodes=1,
            rating=rating,
            pain_tag=norm_tag,
            pain_reason=note,
        )
        items.append(ep)
        _write_jsonl(PACEMAKER_EPISODES_PATH, items)
        return ep

    ep = items[target_idx]
    fb = ep.setdefault("human_feedback", {})
    if rating != "none":
        fb["rating"] = rating
    if norm_tag:
        fb["pain_tag"] = norm_tag
        fb["pain_label"] = PAIN_TAG_LABELS.get(norm_tag, norm_tag)
    if note.strip():
        fb["note"] = note.strip()
    if expert_override_dag is not None:
        fb["expert_override_dag"] = expert_override_dag

    action = ep.get("action", {})
    metrics = ep.get("metrics", {})
    ep["reward"] = compute_pacemaker_reward(
        is_local_solo=bool(action.get("is_local_solo", False)),
        spent_cny=float(metrics.get("spent_cny", 0.0)),
        ok_nodes=int(metrics.get("ok_nodes", 1)),
        rating=fb.get("rating", "none"),
        pain_tag=fb.get("pain_tag"),
        pain_reason=fb.get("note", ""),
    )
    items[target_idx] = ep
    _write_jsonl(PACEMAKER_EPISODES_PATH, items)
    return ep


def _suggest_corrected_dag_for_pain(pain_tag: str, rejected_steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if pain_tag == "missed_hallucination":
        return [
            {
                "layer": 1,
                "primitive": "BLIND_PARALLEL",
                "parallel_mode": "isolated",
                "nodes": ["deepseek", "kimi"],
                "goal": "视野隔离盲跑防幻觉",
            },
            {
                "layer": 2,
                "primitive": "ADVERSARIAL_CRITIQUE",
                "nodes": ["mimo"],
                "goal": "对抗挑刺核查证据与逻辑漏洞",
            },
        ]
    if pain_tag == "overkill_cost":
        return [
            {
                "layer": 1,
                "primitive": "SOLO",
                "nodes": ["local_mlx"],
                "goal": "轻量任务本地直出省钱提速",
            }
        ]
    if pain_tag == "context_drift":
        return [
            {
                "layer": 1,
                "primitive": "DISCUSSION_PARALLEL",
                "parallel_mode": "discussion",
                "nodes": ["local_mlx", "deepseek"],
                "goal": "紧扣工作记忆摘要展开校准讨论",
                "max_rounds": 2,
            }
        ]
    return rejected_steps or [
        {
            "layer": 1,
            "primitive": "BLIND_PARALLEL",
            "parallel_mode": "isolated",
            "nodes": ["deepseek", "mimo"],
            "goal": "稳健并发求解",
        }
    ]


def export_pacemaker_dpo_pairs() -> Dict[str, Any]:
    """Pair high-reward / expert-overridden DAGs (`chosen_dag`) with failed/vetoed DAGs (`rejected_dag`)
    into `data/pacemaker_dpo_pairs.jsonl` compatible with `mlx_lm.lora` DPO training."""
    episodes = _read_jsonl(PACEMAKER_EPISODES_PATH)
    high_reward_eps = [
        ep for ep in episodes
        if float(ep.get("reward", 0.0)) >= 0.5 and (ep.get("action", {}).get("steps"))
    ]

    pairs: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()

    for ep in episodes:
        ep_id = str(ep.get("episode_id", ""))
        prompt = str(ep.get("state", {}).get("prompt", "")).strip()
        if not prompt:
            continue
        actual_steps = ep.get("action", {}).get("steps") or []
        fb = ep.get("human_feedback") or {}
        override = fb.get("expert_override_dag")
        reward = float(ep.get("reward", 0.0))

        # Case 1: High-purity human expert DAG override
        if override and isinstance(override, list):
            key = f"override:{ep_id}"
            if key not in seen_keys:
                seen_keys.add(key)
                chosen_obj = {"steps": override, "rationale": fb.get("note") or "人类专家改判最优阵型"}
                rejected_obj = {"steps": actual_steps, "rationale": ep.get("action", {}).get("rationale", "")}
                pairs.append(
                    {
                        "id": f"pdpo-{uuid.uuid4().hex[:8]}",
                        "episode_id": ep_id,
                        "source": "expert_override",
                        "prompt": prompt,
                        "chosen_dag": override,
                        "rejected_dag": actual_steps,
                        "chosen": json.dumps(chosen_obj, ensure_ascii=False),
                        "rejected": json.dumps(rejected_obj, ensure_ascii=False),
                        "reward_margin": round(max(2.0, 2.0 - reward), 3),
                        "pain_tag": fb.get("pain_tag"),
                    }
                )
            continue

        # Case 2: Negative / vetoed episode paired with high-reward peer or principled corrected DAG
        if reward < 0 or fb.get("rating") == "negative":
            key = f"neg:{ep_id}"
            if key in seen_keys:
                continue
            seen_keys.add(key)
            complexity = ep.get("state", {}).get("complexity_tier", "medium")
            matched_good = next(
                (
                    g for g in reversed(high_reward_eps)
                    if g.get("episode_id") != ep_id
                    and g.get("state", {}).get("complexity_tier") == complexity
                    and g.get("action", {}).get("steps") != actual_steps
                ),
                None,
            )
            pain_tag = str(fb.get("pain_tag") or "")
            if matched_good is not None and not pain_tag:
                chosen_steps = matched_good["action"]["steps"]
                margin = round(float(matched_good.get("reward", 1.0)) - reward, 3)
                src = "high_vs_low_reward"
            else:
                chosen_steps = _suggest_corrected_dag_for_pain(pain_tag, actual_steps)
                margin = round(1.5 - reward, 3)
                src = f"pain_correction:{pain_tag or 'general'}"

            chosen_obj = {
                "steps": chosen_steps,
                "rationale": f"修正「{PAIN_TAG_LABELS.get(pain_tag, pain_tag or '负反馈')}」",
            }
            rejected_obj = {"steps": actual_steps, "rationale": ep.get("action", {}).get("rationale", "")}
            pairs.append(
                {
                    "id": f"pdpo-{uuid.uuid4().hex[:8]}",
                    "episode_id": ep_id,
                    "source": src,
                    "prompt": prompt,
                    "chosen_dag": chosen_steps,
                    "rejected_dag": actual_steps,
                    "chosen": json.dumps(chosen_obj, ensure_ascii=False),
                    "rejected": json.dumps(rejected_obj, ensure_ascii=False),
                    "reward_margin": margin,
                    "pain_tag": pain_tag or None,
                }
            )

    _write_jsonl(PACEMAKER_DPO_PATH, pairs)
    return {
        "exported": len(pairs),
        "total_episodes": len(episodes),
        "path": str(PACEMAKER_DPO_PATH),
        "pairs": pairs[:20],
    }


def list_pacemaker_dpo_pairs(limit: int = 50) -> List[Dict[str, Any]]:
    items = _read_jsonl(PACEMAKER_DPO_PATH)
    return list(reversed(items))[:limit]


def preview_pacemaker_rule_update() -> Dict[str, Any]:
    """Distill a human-reviewable scheduling rule change summary BEFORE applying any update."""
    episodes = _read_jsonl(PACEMAKER_EPISODES_PATH)
    dpo_pairs = _read_jsonl(PACEMAKER_DPO_PATH)

    veto_eps = [ep for ep in episodes if float(ep.get("reward", 0.0)) <= -10.0]
    overkill_eps = [ep for ep in episodes if ep.get("human_feedback", {}).get("pain_tag") == "overkill_cost"]
    drift_eps = [ep for ep in episodes if ep.get("human_feedback", {}).get("pain_tag") == "context_drift"]
    expert_eps = [ep for ep in episodes if ep.get("human_feedback", {}).get("expert_override_dag")]
    avg_reward = round(
        sum(float(ep.get("reward", 0.0)) for ep in episodes) / len(episodes), 3
    ) if episodes else 0.0

    summary_lines: List[str] = []
    proposed_patch: Dict[str, Any] = {"synapse_weights": {}}

    if veto_eps:
        summary_lines.append(
            f"🚨 检测到 {len(veto_eps)} 例纯本地 SOLO「漏幻觉了」(-10.0 一票否决)：中高复杂度任务将强制提升至 BLIND_PARALLEL(isolated) + ADVERSARIAL_CRITIQUE。"
        )
        proposed_patch["synapse_weights"]["contract->deepseek"] = 0.94
        proposed_patch["synapse_weights"]["contract->kimi"] = 0.90
    if overkill_eps:
        summary_lines.append(
            f"💰 检测到 {len(overkill_eps)} 例「杀鸡用牛刀」反馈：低复杂度日常问答将优先收敛至本地免费 SOLO，降低云端开销。"
        )
        proposed_patch["synapse_weights"]["local_mlx->contract"] = 0.96
    if drift_eps:
        summary_lines.append(
            f"🧠 检测到 {len(drift_eps)} 例「上下文跑偏」反馈：多轮任务将强化滚动摘要与最近 6 轮对齐校验。"
        )
    if expert_eps:
        summary_lines.append(
            f"🩺 汇总 {len(expert_eps)} 条人类专家改判最优阵型样本，已纳入 DPO 偏好数据集（共 {len(dpo_pairs)} 对）。"
        )
    if not summary_lines:
        summary_lines.append(
            f"当前累计 {len(episodes)} 条起搏器轨迹（均分 Reward={avg_reward}），暂无重大偏离，建议保持稳态并继续采集反馈。"
        )

    return {
        "total_episodes": len(episodes),
        "dpo_pairs_count": len(dpo_pairs),
        "veto_count": len(veto_eps),
        "overkill_count": len(overkill_eps),
        "drift_count": len(drift_eps),
        "expert_override_count": len(expert_eps),
        "avg_reward": avg_reward,
        "summary_lines": summary_lines,
        "proposed_patch": proposed_patch,
        "requires_human_approval": True,
    }


def apply_pacemaker_rule_update(
    *,
    human_approved: bool = False,
    project_id: str = "global",
) -> Dict[str, Any]:
    """Human-sovereign gate: MUST receive explicit `human_approved=True` before mutating rules.json."""
    if not human_approved:
        raise PermissionError(
            "人工审批门拦截：起搏器调度规则更新必须先审阅变化摘要并由人类勾选批准（human_approved=True）后方可生效。"
        )
    preview = preview_pacemaker_rule_update()
    export_res = export_pacemaker_dpo_pairs()
    prop = create_proposal(
        title="起搏器离线 RL / DPO 调度规则升级",
        rationale="\n".join(preview["summary_lines"]),
        patch=preview["proposed_patch"],
        source="pacemaker_rl_human_approved",
        project_id=project_id,
    )
    approved = approve_proposal(prop["id"])
    return {
        "applied": True,
        "proposal": approved["proposal"],
        "rules": approved["rules"],
        "dpo_exported": export_res["exported"],
        "summary_lines": preview["summary_lines"],
    }
