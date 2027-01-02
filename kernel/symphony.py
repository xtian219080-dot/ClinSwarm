"""Kanade v0.4 Recursive Squad Tree & Symphony Orchestrator (交响声部树引擎).

Implements unbounded-depth recursive orchestration (`SquadNode`):
- Depth 1: Direct solo/dual execution for simple tasks.
- Depth 2 (high-efficiency workhorse): Flagship Commander (Claude/GPT/Gemini) locks
  module contract and drives cost-effective worker clones (e.g. DeepSeek#1..N) in parallel,
  then reviews & verifies before submitting.
- Depth 3+: Automatically expands when task complexity is high and metabolic penalty `mu`
  permits, using the exact same recursive `SquadNode` abstraction (no hard-coded depth cap).

Human Supreme Commander (人类最高指挥官) Controls:
1. Plan Gate (`plan_symphony_tree` -> `approve_symphony_plan`): review/modify squads, swap
   commanders, delete modules, or adjust worker counts before launching execution.
2. Live Baton (`apply_squad_baton`): pause, retry, or send a targeted directive to ANY node
   at ANY depth; only that subtree re-executes while sibling squads continue undisturbed.
3. Human Anchor Lock (`locked=True`): locked squads are strictly immutable during subsequent
   retries or integration passes, and reward local Bandit trust via `record_squad_attribution`.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional

from kernel.config import KernelSettings
from kernel.dual_evolution import build_experience_hints_block
from kernel.synaptic_evolution import (
    get_pool_weights,
    get_role_trust_score,
    load_synaptic_weights,
    record_squad_attribution,
    score_formation_utility,
)

SquadStatus = Literal["pending", "running", "done", "paused", "failed", "locked"]


@dataclass
class SquadNode:
    squad_id: str
    title: str
    goal: str
    depth: int
    commander_node: str
    worker_nodes: List[str] = field(default_factory=list)
    contract: str = ""
    status: SquadStatus = "pending"
    locked: bool = False
    directive: str = ""
    output: str = ""
    latency_ms: int = 0
    utility_score: float = 0.0
    children: List["SquadNode"] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "squad_id": self.squad_id,
            "title": self.title,
            "goal": self.goal,
            "depth": self.depth,
            "commander_node": self.commander_node,
            "worker_nodes": list(self.worker_nodes),
            "contract": self.contract,
            "status": self.status,
            "locked": self.locked,
            "directive": self.directive,
            "output_preview": self.output[:240] if self.output else "",
            "output_chars": len(self.output or ""),
            "latency_ms": self.latency_ms,
            "utility_score": self.utility_score,
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class SymphonySession:
    symphony_id: str
    project_id: str
    prompt: str
    pool_name: str
    human_gate: str
    shared_contract: str
    root: SquadNode
    approved: bool = False
    created_at: float = field(default_factory=time.time)

    def find_squad(self, squad_id: str) -> Optional[SquadNode]:
        def _walk(node: SquadNode) -> Optional[SquadNode]:
            if node.squad_id == squad_id:
                return node
            for ch in node.children:
                hit = _walk(ch)
                if hit is not None:
                    return hit
            return None

        return _walk(self.root)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symphony_id": self.symphony_id,
            "project_id": self.project_id,
            "prompt": self.prompt[:300],
            "pool_name": self.pool_name,
            "human_gate": self.human_gate,
            "shared_contract": self.shared_contract,
            "approved": self.approved,
            "root": self.root.to_dict(),
            "created_at": self.created_at,
        }


# In-memory registry of active Symphony sessions for Plan Gate & Live Baton control
ACTIVE_SYMPHONIES: Dict[str, SymphonySession] = {}


def _partition_commanders_and_workers(
    available_nodes: List[str],
    settings: KernelSettings,
    weights: Dict[str, Any],
) -> tuple[List[str], List[str]]:
    """Rank available active nodes into commander tier and worker tier using Bandit role_trust."""
    commanders: List[str] = []
    workers: List[str] = []
    for nid in available_nodes:
        role = settings.get_node_role(nid)
        if role == "commander":
            commanders.append(nid)
        else:
            workers.append(nid)

    commanders.sort(key=lambda n: -get_role_trust_score(weights, n, role="commander")[0])
    workers.sort(key=lambda n: -get_role_trust_score(weights, n, role="worker")[0])

    if not commanders and workers:
        commanders = [workers[0]]
    if not workers and commanders:
        workers = [commanders[-1]]
    return commanders, workers


def choose_workers_for_squad(
    *,
    commander_node: str,
    candidate_workers: List[str],
    pool_weights: Dict[str, Any],
    weights_data: Dict[str, Any],
    subtask_count: int = 2,
    mode: str = "parallel_subtasks",
) -> tuple[List[str], Dict[str, Any]]:
    """Use Equation A (`score_formation_utility`) to decide same-model clones vs cross-vendor mix."""
    if not candidate_workers:
        return [commander_node], {"utility": 0.5, "is_same_model": False}

    top_w = candidate_workers[0]
    same_clone_team = [top_w] * max(1, min(3, subtask_count))
    cross_team = (
        candidate_workers[: max(1, min(3, subtask_count))]
        if len(candidate_workers) >= 2
        else same_clone_team
    )

    same_eval = score_formation_utility(
        commander_node=commander_node,
        worker_nodes=same_clone_team,
        pool_weights=pool_weights,
        weights_data=weights_data,
        depth=2,
        mode=mode,
        estimated_cost_norm=0.22,
    )
    cross_eval = score_formation_utility(
        commander_node=commander_node,
        worker_nodes=cross_team,
        pool_weights=pool_weights,
        weights_data=weights_data,
        depth=2,
        mode=mode,
        estimated_cost_norm=0.35,
    )

    if same_eval["utility"] >= cross_eval["utility"]:
        return same_clone_team, same_eval
    return cross_team, cross_eval


def resolve_target_depth(
    *,
    complexity_score: float,
    pool_weights: Dict[str, Any],
    explicit_max_depth: Optional[int] = None,
) -> int:
    """Dynamically determine recursion depth (1, 2, 3, ...) from complexity & metabolic brake `mu`.

    No hard-coded 2-level ceiling: very complex projects naturally expand to 3+ levels unless
    high `mu` (metabolic penalty) applies the brake.
    """
    if explicit_max_depth is not None:
        return max(1, int(explicit_max_depth))
    mu = float(pool_weights.get("mu", 0.45))
    depth_bias = float(pool_weights.get("depth_bias", 2.0))
    # Higher complexity lifts depth; higher mu brakes depth
    effective = depth_bias + (complexity_score - 0.55) * 2.2 - (mu - 0.45) * 1.4
    if effective < 1.35:
        return 1
    if effective < 2.45:
        return 2
    return max(3, int(round(effective)))


def plan_symphony_tree(
    *,
    prompt: str,
    project_id: str,
    available_nodes: List[str],
    settings: KernelSettings,
    pool_name: str = "engineering_build",
    tracks: Optional[List[Dict[str, Any]]] = None,
    complexity_score: float = 0.72,
    explicit_depth: Optional[int] = None,
) -> SymphonySession:
    """Build a recursive Squad tree blueprint ready for Plan Gate approval or immediate execution."""
    weights = load_synaptic_weights()
    pool_w = get_pool_weights(pool_name, weights_data=weights)
    commanders, workers = _partition_commanders_and_workers(available_nodes, settings, weights)
    target_depth = resolve_target_depth(
        complexity_score=complexity_score,
        pool_weights=pool_w,
        explicit_max_depth=explicit_depth,
    )

    sym_id = f"sym-{uuid.uuid4().hex[:8]}"
    root_cmd = commanders[0] if commanders else "deepseek"

    raw_tracks = list(tracks or [])
    if not raw_tracks:
        if target_depth == 1:
            raw_tracks = [{"track": "main", "title": "主声部交付", "goal": prompt[:180]}]
        else:
            raw_tracks = [
                {"track": "arch_core", "title": "核心架构与数据契约", "goal": f"设计数据结构与核心逻辑：{prompt[:120]}"},
                {"track": "ui_flow", "title": "交互体验与界面呈现", "goal": f"构建前端交互与视觉呈现：{prompt[:120]}"},
                {"track": "verify_qa", "title": "边界测试与联调验证", "goal": f"编写验收断言与边界检查：{prompt[:120]}"},
            ]

    shared_contract = (
        f"总目标：{prompt[:220]}\n"
        f"模块契约：共 {len(raw_tracks)} 个并行声部，各声部严格遵守统一数据结构与接口命名，禁止互相覆盖已锁定板块。"
    )

    children: List[SquadNode] = []
    for idx, trk in enumerate(raw_tracks):
        # Assign commanders round-robin (naturally enables Claude#1, Claude#2, GPT#1 clones!)
        lead = commanders[idx % len(commanders)] if commanders else root_cmd
        sq_workers, util = choose_workers_for_squad(
            commander_node=lead,
            candidate_workers=workers,
            pool_weights=pool_w,
            weights_data=weights,
            subtask_count=2 if target_depth >= 2 else 1,
            mode="parallel_subtasks",
        )
        sq = SquadNode(
            squad_id=str(trk.get("track") or f"squad_{idx + 1}"),
            title=str(trk.get("title") or trk.get("track") or f"声部 {idx + 1}"),
            goal=str(trk.get("goal") or prompt[:160]),
            depth=2 if target_depth >= 2 else 1,
            commander_node=lead,
            worker_nodes=sq_workers if target_depth >= 2 else [],
            contract=shared_contract,
            utility_score=float(util.get("utility", 0.75)),
        )
        # Depth 3+ recursive expansion: split complex squad into 2 focused sub-squads
        if target_depth >= 3 and idx < 2:
            sub_workers, sub_util = choose_workers_for_squad(
                commander_node=lead,
                candidate_workers=workers,
                pool_weights=pool_w,
                weights_data=weights,
                subtask_count=2,
                mode="parallel_subtasks",
            )
            sq.children = [
                SquadNode(
                    squad_id=f"{sq.squad_id}_impl",
                    title=f"{sq.title} · 实现子组",
                    goal=f"实现模块核心功能：{sq.goal[:120]}",
                    depth=3,
                    commander_node=lead,
                    worker_nodes=sub_workers,
                    contract=shared_contract,
                    utility_score=float(sub_util.get("utility", 0.72)),
                ),
                SquadNode(
                    squad_id=f"{sq.squad_id}_audit",
                    title=f"{sq.title} · 契约自检子组",
                    goal=f"对照接口契约做边界与单测核查：{sq.goal[:120]}",
                    depth=3,
                    commander_node=commanders[(idx + 1) % len(commanders)] if commanders else lead,
                    worker_nodes=workers[:1],
                    contract=shared_contract,
                    utility_score=float(sub_util.get("utility", 0.72)),
                ),
            ]
        children.append(sq)

    root = SquadNode(
        squad_id="root",
        title="交响总谱 · 统筹指挥",
        goal=prompt[:240],
        depth=1,
        commander_node=root_cmd,
        worker_nodes=[],
        contract=shared_contract,
        children=children,
    )

    human_gate = str(pool_w.get("human_gate") or "plan_gate")
    session = SymphonySession(
        symphony_id=sym_id,
        project_id=project_id,
        prompt=prompt,
        pool_name=pool_name,
        human_gate=human_gate,
        shared_contract=shared_contract,
        root=root,
        approved=(human_gate == "auto"),
    )
    ACTIVE_SYMPHONIES[sym_id] = session
    # Keep registry bounded
    if len(ACTIVE_SYMPHONIES) > 24:
        oldest = sorted(ACTIVE_SYMPHONIES.values(), key=lambda s: s.created_at)[0]
        ACTIVE_SYMPHONIES.pop(oldest.symphony_id, None)
    return session


def approve_symphony_plan(
    symphony_id: str,
    *,
    patches: Optional[List[Dict[str, Any]]] = None,
    remove_squad_ids: Optional[List[str]] = None,
    shared_contract_append: str = "",
) -> SymphonySession:
    """Apply Supreme Commander edits to the blueprint and mark it approved for execution."""
    sym = ACTIVE_SYMPHONIES.get(symphony_id)
    if sym is None:
        raise KeyError(f"Symphony session not found: {symphony_id}")

    if shared_contract_append.strip():
        sym.shared_contract = f"{sym.shared_contract}\n【指挥官补充红线】{shared_contract_append.strip()}"
        sym.root.contract = sym.shared_contract

    rem_set = set(remove_squad_ids or [])
    if rem_set:
        def _prune(node: SquadNode) -> None:
            node.children = [c for c in node.children if c.squad_id not in rem_set]
            for c in node.children:
                _prune(c)
        _prune(sym.root)

    for p in (patches or []):
        sid = str(p.get("squad_id") or "").strip()
        target = sym.find_squad(sid)
        if not target:
            continue
        if p.get("commander_node"):
            target.commander_node = str(p["commander_node"]).strip()
        if isinstance(p.get("worker_nodes"), list):
            target.worker_nodes = [str(x).strip() for x in p["worker_nodes"] if str(x).strip()]
        if p.get("goal"):
            target.goal = str(p["goal"]).strip()
        if p.get("directive"):
            target.directive = str(p["directive"]).strip()

    sym.approved = True
    return sym


def apply_squad_baton(
    symphony_id: str,
    squad_id: str,
    action: Literal["pause", "retry", "steer", "lock", "unlock"],
    *,
    directive: str = "",
) -> Dict[str, Any]:
    """Human Live Baton control on ANY squad node at ANY depth + local Bandit credit assignment."""
    sym = ACTIVE_SYMPHONIES.get(symphony_id)
    if sym is None:
        raise KeyError(f"Symphony session not found: {symphony_id}")
    node = sym.find_squad(squad_id)
    if node is None:
        raise KeyError(f"Squad node not found: {squad_id}")

    attribution: Dict[str, Any] = {}
    if action == "lock":
        node.locked = True
        node.status = "locked"
        attribution = record_squad_attribution(
            squad_id=node.squad_id,
            commander_node=node.commander_node,
            worker_nodes=node.worker_nodes,
            outcome="pin_positive",
            pool_name=sym.pool_name,
            project_id=sym.project_id,
            lesson_text=f"板块「{node.title}」由 {node.commander_node} 指挥并获指挥官锁定认可" if node.title else "",
        )
    elif action == "unlock":
        node.locked = False
        node.status = "done" if node.output else "pending"
    elif action == "pause":
        if not node.locked:
            node.status = "paused"
    elif action in ("retry", "steer"):
        if node.locked:
            return {
                "ok": False,
                "reason": f"声部「{node.title}」已被指挥官 🔒 锁定，请先解锁再重奏。",
                "squad": node.to_dict(),
            }
        if directive.strip():
            node.directive = directive.strip()
        node.status = "pending"
        node.output = ""
        attribution = record_squad_attribution(
            squad_id=node.squad_id,
            commander_node=node.commander_node,
            worker_nodes=node.worker_nodes,
            outcome="steer_negative" if action == "steer" else "retry_negative",
            pool_name=sym.pool_name,
            project_id=sym.project_id,
            lesson_text=directive.strip(),
        )

    return {
        "ok": True,
        "action": action,
        "squad": node.to_dict(),
        "attribution": attribution,
        "symphony": sym.to_dict(),
    }


async def execute_squad_recursive(
    node: SquadNode,
    *,
    symphony: SymphonySession,
    call_node_fn: Callable[..., Any],
    on_update: Optional[Callable[[SquadNode], Any]] = None,
) -> str:
    """Recursively execute a Squad subtree while strictly respecting `locked` & `paused` states.

    - Locked nodes return their pinned output untouched (Human Anchor Sovereignty).
    - Parent nodes with children run all unlocked children concurrently via `asyncio.gather`,
      then have the parent's `commander_node` synthesize/verify children outputs.
    - Leaf nodes run `worker_nodes` concurrently (same-model clones or cross-vendor), then
      optionally have `commander_node` review & finalize.
    """
    if node.locked and node.output:
        node.status = "locked"
        return node.output
    if node.status == "paused":
        return node.output

    t0 = time.perf_counter()
    node.status = "running"
    if on_update:
        on_update(node)

    exp_hints = build_experience_hints_block(
        project_id=symphony.project_id,
        query=node.goal,
        role="commander" if node.children else "worker",
        limit=3,
    )
    directive_blk = f"\n【最高指挥官定向指令】{node.directive}\n" if node.directive else ""

    if node.children:
        child_outputs = await asyncio.gather(
            *[
                execute_squad_recursive(ch, symphony=symphony, call_node_fn=call_node_fn, on_update=on_update)
                for ch in node.children
            ]
        )
        merged_children = "\n\n".join(
            f"### 声部：{ch.title}（{'🔒已锁定' if ch.locked else ch.commander_node}）\n{out}"
            for ch, out in zip(node.children, child_outputs)
            if out
        )
        synth_prompt = (
            f"你是声部总指挥（{node.title}）。请整合以下各子声部的达标产物，严格遵守接口契约，"
            "严禁篡改标注为「🔒已锁定」的板块内容：\n\n"
            f"【共享契约】\n{symphony.shared_contract}\n"
            f"{directive_blk}{exp_hints}\n\n{merged_children}"
        )
        res = await call_node_fn(node.commander_node, synth_prompt)
        node.output = str(res or merged_children).strip()
    else:
        workers = list(node.worker_nodes or [node.commander_node])
        if len(workers) == 1 and workers[0] == node.commander_node:
            leaf_prompt = (
                f"【声部任务：{node.title}】\n目标：{node.goal}\n"
                f"【共享契约】\n{symphony.shared_contract}\n{directive_blk}{exp_hints}"
            )
            node.output = str(await call_node_fn(node.commander_node, leaf_prompt) or "").strip()
        else:
            # Parallel worker clones driven by commander
            worker_tasks = []
            for idx, wn in enumerate(workers):
                sub_prompt = (
                    f"你是 {node.title} 的第 {idx + 1}/{len(workers)} 号执行工蜂（模型：{wn}）。\n"
                    f"负责分片目标：{node.goal}\n"
                    f"【共享契约】\n{symphony.shared_contract}\n{directive_blk}{exp_hints}"
                )
                worker_tasks.append(call_node_fn(wn, sub_prompt))
            worker_outs = await asyncio.gather(*worker_tasks)
            bundle = "\n\n".join(
                f"[工蜂 {wn}#{i + 1}]\n{str(o or '').strip()}" for i, (wn, o) in enumerate(zip(workers, worker_outs)) if str(o or "").strip()
            )
            review_prompt = (
                f"你是声部组长（{node.title}）。请验收并整合手下 {len(workers)} 只工蜂的并行产出，"
                f"修补契约漏洞并输出最终干净成品：\n\n{directive_blk}{bundle}"
            )
            reviewed = await call_node_fn(node.commander_node, review_prompt)
            node.output = str(reviewed or bundle).strip()

    node.latency_ms = int((time.perf_counter() - t0) * 1000)
    node.status = "done" if node.output else "failed"
    if on_update:
        on_update(node)
    return node.output
