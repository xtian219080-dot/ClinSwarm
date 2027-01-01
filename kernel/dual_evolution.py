"""Kanade Dual-Track Local Evolution Engine (v0.3).

Physically separates local model evolution into two non-interfering specialization tracks:

1. Track A — Fluid Conductor Brain (`data/evo_conductor.jsonl`):
   Specializes the local brain for cross-task linkage, cloud+local dynamic orchestration,
   human directive alignment, and preference DPO/SFT (target: `Kanade-Conductor` LoRA).

2. Track B — Cloud-Assistant Free Hands (`data/evo_worker.jsonl`):
   Specializes the local worker as a ¥0 high-obedience labor engine for expensive cloud models:
   long-doc pre-extraction, log compression, format polishing, flashcard generation, local
   distillation, and background memory consolidation — learned via Teacher-Student distillation
   from strong cloud outputs (target: `Kanade-Hands` LoRA).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from kernel.config import DATA_DIR

EVO_CONDUCTOR_PATH = DATA_DIR / "evo_conductor.jsonl"
EVO_WORKER_PATH = DATA_DIR / "evo_worker.jsonl"

EvolutionTrack = Literal["conductor", "worker"]


def ensure_dual_evolution_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for p in (EVO_CONDUCTOR_PATH, EVO_WORKER_PATH):
        if not p.exists():
            p.write_text("", encoding="utf-8")


def _append_jsonl(path: Path, entry: Dict[str, Any]) -> None:
    ensure_dual_evolution_files()
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path, limit: int = 200) -> List[Dict[str, Any]]:
    ensure_dual_evolution_files()
    rows: List[Dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    except Exception:
        return []
    return list(reversed(rows[-max(1, limit) :]))


def _count_jsonl(path: Path) -> int:
    ensure_dual_evolution_files()
    try:
        return sum(1 for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())
    except Exception:
        return 0


def record_conductor_sample(
    *,
    task_prompt: str,
    topology_mode: str,
    formation_steps: List[Dict[str, Any]],
    active_orders: Optional[List[str]] = None,
    linked_context: str = "",
    outcome_ok: bool = True,
    cost_cny: float = 0.0,
    total_ms: int = 0,
    lesson: str = "",
    source: str = "runtime_orchestration",
) -> Dict[str, Any]:
    """Harvest a Track A (Fluid Conductor Brain) orchestration & task-linkage sample."""
    steps_compact = [
        {"primitive": s.get("primitive"), "nodes": s.get("nodes"), "goal": str(s.get("goal", ""))[:80]}
        for s in (formation_steps or [])[:4]
    ]
    orders_str = "\n".join(f"- {o[:140]}" for o in (active_orders or [])[:6]) or "无特殊指令"
    user_turn = (
        f"【任务意图】{task_prompt[:420]}\n"
        f"【生效核心指令】\n{orders_str}\n"
        + (f"【跨任务/资料关联】{linked_context[:320]}\n" if linked_context else "")
        + "请决定最佳大脑形态与端云协奏拓扑："
    )
    assistant_turn = json.dumps(
        {
            "brain_topology": topology_mode,
            "steps": steps_compact,
            "lesson": lesson[:220] or ("执行顺畅，可复用该端云协同范式" if outcome_ok else "需优化节点分配与超时容错"),
        },
        ensure_ascii=False,
    )
    entry = {
        "id": f"cond-{uuid.uuid4().hex[:8]}",
        "track": "conductor",
        "source": source,
        "topology_mode": topology_mode,
        "outcome_ok": bool(outcome_ok),
        "cost_cny": round(float(cost_cny or 0.0), 6),
        "total_ms": int(total_ms or 0),
        "lesson": lesson[:240],
        "messages": [
            {
                "role": "system",
                "content": "你是 Kanade 的流动指挥大脑（Conductor），擅长跨任务关联、理解用户核心指令并编排最优端云协奏拓扑。",
            },
            {"role": "user", "content": user_turn},
            {"role": "assistant", "content": assistant_turn},
        ],
        "created_at": round(time.time(), 2),
    }
    _append_jsonl(EVO_CONDUCTOR_PATH, entry)
    return entry


def record_worker_distillation_sample(
    *,
    subtask_type: str,
    raw_input: str,
    teacher_output: str,
    teacher_node: str,
    student_output: str = "",
    instruction: str = "",
    quality_score: float = 0.85,
) -> Dict[str, Any]:
    """Harvest a Track B (Cloud-Assistant Free Hands) Teacher->Student distillation sample.

    Every high-quality cloud output or structured synthesis automatically teaches Kanade's
    local Hands how to take over repetitive pre-work / post-work at ¥0 cost.
    """
    clean_in = (raw_input or "").strip()[:2400]
    clean_out = (teacher_output or "").strip()[:3200]
    if not clean_in or not clean_out:
        return {}
    sys_msg = (
        "你是 Kanade 的本地免费得力下手（Hands / Minion），专为云端大脑承担高保真预处理、"
        "结构化提取、格式整理、卡片批处理与本地蒸馏收口。要求：极度忠于原文、零幻觉、格式严谨。"
    )
    task_prefix = instruction.strip() or f"子任务类型：{subtask_type}。请严格按高密度结构化格式完成处理："
    entry = {
        "id": f"hand-{uuid.uuid4().hex[:8]}",
        "track": "worker",
        "subtask_type": subtask_type,
        "teacher_node": teacher_node,
        "quality_score": round(float(quality_score), 3),
        "had_student_draft": bool((student_output or "").strip()),
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"{task_prefix}\n\n{clean_in}"},
            {"role": "assistant", "content": clean_out},
        ],
        "created_at": round(time.time(), 2),
    }
    _append_jsonl(EVO_WORKER_PATH, entry)
    return entry


def _overlap_score(query: str, text: str) -> int:
    q_words = set(re.findall(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]{2}", (query or "").lower()))
    if not q_words:
        return 0
    t_low = (text or "").lower()
    return sum(1 for w in q_words if w in t_low)


def retrieve_conductor_hints(query: str, k: int = 2) -> List[Dict[str, Any]]:
    """Retrieve top-k relevant past Conductor orchestration lessons."""
    rows = _read_jsonl(EVO_CONDUCTOR_PATH, limit=120)
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for r in rows:
        if not r.get("outcome_ok", True):
            continue
        blob = " ".join(str(m.get("content", "")) for m in r.get("messages", [])[1:2]) + " " + str(r.get("lesson", ""))
        sc = _overlap_score(query, blob)
        if sc > 0:
            scored.append((sc, r))
    scored.sort(key=lambda x: (-x[0], -float(x[1].get("created_at", 0.0))))
    return [r for _sc, r in scored[:k]]


def retrieve_worker_hints(subtask_type: str, query: str = "", k: int = 2) -> List[Dict[str, Any]]:
    """Retrieve top-k Teacher->Student exemplars for a specific local Hands subtask."""
    rows = _read_jsonl(EVO_WORKER_PATH, limit=150)
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for r in rows:
        bonus = 5 if r.get("subtask_type") == subtask_type else 0
        blob = str(r.get("subtask_type", "")) + " " + str((r.get("messages") or [{}])[-1].get("content", ""))[:400]
        sc = bonus + _overlap_score(query, blob)
        if sc > 0:
            scored.append((sc, r))
    scored.sort(key=lambda x: (-x[0], -float(x[1].get("quality_score", 0.0))))
    return [r for _sc, r in scored[:k]]


def get_dual_evolution_summary(limit: int = 12) -> Dict[str, Any]:
    """Return live stats & recent samples for both local evolution tracks."""
    cond_count = _count_jsonl(EVO_CONDUCTOR_PATH)
    work_count = _count_jsonl(EVO_WORKER_PATH)
    cond_recent = _read_jsonl(EVO_CONDUCTOR_PATH, limit=limit)
    work_recent = _read_jsonl(EVO_WORKER_PATH, limit=limit)

    def _preview(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for r in rows:
            out.append(
                {
                    "id": r.get("id"),
                    "track": r.get("track"),
                    "source": r.get("source") or r.get("subtask_type", ""),
                    "topology_mode": r.get("topology_mode"),
                    "teacher_node": r.get("teacher_node"),
                    "outcome_ok": r.get("outcome_ok", True),
                    "lesson": r.get("lesson") or f"Teacher={r.get('teacher_node', '')} ({r.get('subtask_type', '')})",
                    "created_at": r.get("created_at"),
                }
            )
        return out

    return {
        "conductor": {
            "name": "流动大脑轨（Conductor · 组织与任务关联）",
            "target_lora": "kanade-conductor-lora",
            "count": cond_count,
            "recent": _preview(cond_recent),
        },
        "worker": {
            "name": "免费下手轨（Hands · 云端蒸馏劳动力）",
            "target_lora": "kanade-hands-lora",
            "count": work_count,
            "recent": _preview(work_recent),
        },
        "total_samples": cond_count + work_count,
    }


def export_dual_track_jsonl(track: EvolutionTrack) -> Tuple[str, str]:
    """Export MLX-LoRA ready JSONL (`{\"messages\": [...]}`) for the requested track."""
    path = EVO_CONDUCTOR_PATH if track == "conductor" else EVO_WORKER_PATH
    rows = list(reversed(_read_jsonl(path, limit=5000)))
    lines = [
        json.dumps({"messages": r["messages"]}, ensure_ascii=False)
        for r in rows
        if isinstance(r.get("messages"), list) and len(r["messages"]) >= 2
    ]
    filename = f"kanade_{track}_lora_{time.strftime('%Y%m%d')}.jsonl"
    return filename, "\n".join(lines) + ("\n" if lines else "")
