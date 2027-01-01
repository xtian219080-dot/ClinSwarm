"""Dynamic 2x2 Organization Primitives & Orchestrator/Propagator Engine (v0.2.1).

4 Atomic Primitives (Serial/Parallel x Forward/Backward + Gating):
1. SOLO: Single-node direct execution.
2. BLIND_PARALLEL: Forward parallel via `asyncio.gather` with strict view isolation
   (nodes NEVER see each other's outputs — eliminates serial relay bias).
3. ADVERSARIAL_CRITIQUE: Backward strict peer review requiring >= 1 substantive
   evidence gap or logical flaw (forbids generic rubber-stamping).
4. MINIONS_FUNNEL: Forward serial dehydration + early stop gating.

Dynamic Formation Planner:
- Invokes the `orchestrator` node (default: local Gemma 4) with Active Playbook RAG
  to emit a 1~3 step JSON formation.
- Enforces max 3 steps and graceful fallback to `BLIND_PARALLEL` on parse error or offline.

Propagator:
- Forward: compresses verbose context before cloud dispatch.
- Backward: distills critique outputs into concise "textual gradients" for the blackboard.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Dict, List, Literal, Optional

from kernel.config import KernelSettings
from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
from kernel.registry import find_nodes_by_role

PrimitiveName = Literal["SOLO", "BLIND_PARALLEL", "ADVERSARIAL_CRITIQUE", "MINIONS_FUNNEL"]
VALID_PRIMITIVES = {"SOLO", "BLIND_PARALLEL", "ADVERSARIAL_CRITIQUE", "MINIONS_FUNNEL"}
MAX_FORMATION_STEPS = 3


def _extract_json_any(raw: str) -> Optional[Any]:
    if not raw:
        return None
    m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", raw)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except Exception:
        return None


def _default_blind_parallel_plan(cloud_nodes: List[str], reason: str = "默认盲跑真并发") -> Dict[str, Any]:
    return {
        "source": "fallback",
        "rationale": reason,
        "steps": [
            {
                "primitive": "BLIND_PARALLEL",
                "nodes": cloud_nodes[:3] or ["deepseek", "mimo", "kimi"],
                "goal": "视野隔离真并发独立求解",
            }
        ],
    }


async def plan_dynamic_formation(
    prompt: str,
    available_cloud_nodes: List[str],
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    playbook_hints: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Use local `orchestrator` node (Gemma 4) to dynamically plan a 1~3 step 2x2 formation."""
    orch_nodes = find_nodes_by_role("orchestrator", enabled_only=True)
    orch_id = orch_nodes[0].id if orch_nodes else "local_mlx"

    hints_block = ""
    if playbook_hints:
        lines = [
            f"- 历史教训({h.get('topic', '')}): 原阵型={h.get('formation')} 错因={h.get('failure_reason')} -> 改进={h.get('improved_strategy')}"
            for h in playbook_hints
        ]
        hints_block = "\n【历史编排避坑策略】\n" + "\n".join(lines)

    planner_prompt = (
        f"可用云端节点：{available_cloud_nodes}\n"
        f"可选原语：SOLO, BLIND_PARALLEL, ADVERSARIAL_CRITIQUE, MINIONS_FUNNEL\n"
        f"{hints_block}\n"
        f"用户任务：{prompt[:600]}\n\n"
        '请输出 1~3 步最优协作阵型 JSON，严格格式：{"rationale": "一句理由", "steps": [{"primitive": "BLIND_PARALLEL", "nodes": ["deepseek", "mimo"], "goal": "步骤目标"}]}'
    )
    res = await adapter.call_local_mlx(
        prompt=planner_prompt,
        system_prompt="你是多智能体动态编排指挥官，只输出合法 JSON，最多 3 步。",
        settings=settings,
        max_tokens=360,
        node_id=orch_id,
    )
    if not res.ok:
        return _default_blind_parallel_plan(
            available_cloud_nodes,
            reason=f"指挥官离线/降级（{res.error or 'unavailable'}），自动启用 BLIND_PARALLEL 真并发",
        )

    parsed = _extract_json_any(res.content)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("steps"), list) or not parsed["steps"]:
        return _default_blind_parallel_plan(available_cloud_nodes, reason="阵型 JSON 解析异常，已优雅降级为 BLIND_PARALLEL")

    valid_steps: List[Dict[str, Any]] = []
    avail_set = set(available_cloud_nodes)
    for st in parsed["steps"][:MAX_FORMATION_STEPS]:
        if not isinstance(st, dict):
            continue
        prim = str(st.get("primitive", "")).upper()
        if prim not in VALID_PRIMITIVES:
            continue
        raw_nodes = st.get("nodes") if isinstance(st.get("nodes"), list) else []
        picked = [str(n) for n in raw_nodes if str(n) in avail_set]
        if not picked:
            picked = available_cloud_nodes[: (1 if prim in ("SOLO", "ADVERSARIAL_CRITIQUE") else 3)]
        valid_steps.append(
            {
                "primitive": prim,
                "nodes": picked,
                "goal": str(st.get("goal") or prim)[:120],
            }
        )

    if not valid_steps:
        return _default_blind_parallel_plan(available_cloud_nodes, reason="无合法阵型步骤，已降级为 BLIND_PARALLEL")

    return {
        "source": f"orchestrator:{orch_id}",
        "rationale": str(parsed.get("rationale") or "动态阵型规划完成")[:180],
        "steps": valid_steps,
    }


async def run_solo(
    node_id: str,
    prompt: str,
    system_prompt: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
) -> List[NodeCallResult]:
    """Primitive 1: SOLO — single worker direct execution."""
    res = await adapter.call_cloud_node(node_id=node_id, prompt=prompt, system_prompt=system_prompt, settings=settings)
    return [res]


async def run_blind_parallel(
    node_ids: List[str],
    prompt: str,
    system_prompt: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
) -> List[NodeCallResult]:
    """Primitive 2: BLIND_PARALLEL — true physical concurrency via asyncio.gather with view isolation."""
    unique_nodes = list(dict.fromkeys(node_ids))
    # Every node receives the exact same isolated prompt and NEVER sees peer outputs
    coros = [
        adapter.call_cloud_node(
            node_id=nid,
            prompt=prompt,
            system_prompt=system_prompt,
            settings=settings,
        )
        for nid in unique_nodes
    ]
    results = await asyncio.gather(*coros, return_exceptions=True)
    out: List[NodeCallResult] = []
    for nid, r in zip(unique_nodes, results):
        if isinstance(r, NodeCallResult):
            out.append(r)
        else:
            out.append(
                NodeCallResult(
                    node_id=nid,
                    content="",
                    latency_ms=0,
                    cost_cny=0.0,
                    ok=False,
                    degraded=True,
                    error=f"并发异常: {type(r).__name__}: {r}",
                )
            )
    return out


async def run_adversarial_critique(
    critic_node_id: str,
    original_prompt: str,
    candidate_answer: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
) -> NodeCallResult:
    """Primitive 3: ADVERSARIAL_CRITIQUE — strict reviewer required to expose >=1 substantive flaw."""
    critic_system = (
        "你是严苛的同行审稿人。禁止客套赞美或敷衍放行，"
        "必须明确指出至少 1 条实质性的证据缺口、逻辑漏洞、混杂偏倚或边界风险，并给出可验证的修正建议。"
    )
    critic_prompt = (
        f"原始问题：\n{original_prompt}\n\n"
        f"待审查候选答案：\n{candidate_answer[:2400]}\n\n"
        "请给出精炼的对抗式挑刺审查（列出具体漏洞与修正要点）："
    )
    return await adapter.call_cloud_node(
        node_id=critic_node_id,
        prompt=critic_prompt,
        system_prompt=critic_system,
        settings=settings,
    )


async def run_minions_funnel_step(
    prompt: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
) -> NodeCallResult:
    """Primitive 4: MINIONS_FUNNEL — forward local dehydration + early sufficiency check."""
    prop_nodes = find_nodes_by_role("propagator", enabled_only=True)
    nid = prop_nodes[0].id if prop_nodes else "local_mlx"
    return await adapter.call_local_mlx(
        prompt=f"请将以下长文本脱水提炼为 5 条高密度核心事实与未解疑点：\n{prompt[:4000]}",
        system_prompt="你是前向脱水压缩助手，只保留关键事实与量化信息，去除冗余修饰。",
        settings=settings,
        max_tokens=512,
        node_id=nid,
    )


async def propagate_forward_compress(
    context_text: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    threshold_chars: int = 2400,
) -> str:
    """Propagator (Forward): compress verbose context via local propagator when exceeding threshold."""
    if len(context_text) <= threshold_chars:
        return context_text
    prop_nodes = find_nodes_by_role("propagator", enabled_only=True)
    nid = prop_nodes[0].id if prop_nodes else "local_mlx"
    res = await adapter.call_local_mlx(
        prompt=f"请将以下上下文高保真压缩至 600 字以内，保留全部关键数据与约束：\n{context_text[:6000]}",
        system_prompt="你是前向信息传播子，负责无损要点压缩。",
        settings=settings,
        max_tokens=600,
        node_id=nid,
    )
    return res.content if res.ok and res.content else context_text[:threshold_chars]


async def propagate_backward_gradient(
    critique_text: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
) -> str:
    """Propagator (Backward): distill adversarial critique into a concise textual gradient."""
    if not critique_text.strip():
        return ""
    prop_nodes = find_nodes_by_role("propagator", enabled_only=True)
    nid = prop_nodes[0].id if prop_nodes else "local_mlx"
    res = await adapter.call_local_mlx(
        prompt=f"请将以下审稿挑刺提炼为 2~3 条极简【文本梯度（必须修正的硬伤）】，总计不超过 120 字：\n{critique_text[:2000]}",
        system_prompt="你是后向文本梯度提炼传播子，输出精炼可执行的修正要点。",
        settings=settings,
        max_tokens=200,
        node_id=nid,
    )
    if res.ok and res.content:
        return res.content
    # Deterministic fallback
    lines = [ln.strip() for ln in critique_text.splitlines() if ln.strip()]
    return " / ".join(lines[:2])[:180]
