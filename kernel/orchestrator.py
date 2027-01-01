"""Dynamic Hybrid Serial/Parallel DAG & Orchestrator/Propagator Engine (v0.2.2).

Supports 1~3 layer hybrid local+cloud Dynamic DAG with two explicit parallel modes:
- `parallel_mode = "isolated"` (`BLIND_PARALLEL`):
  Strict view isolation via `asyncio.gather` (nodes NEVER see peer outputs).
- `parallel_mode = "discussion"` (`DISCUSSION_PARALLEL`):
  Shared temporary blackboard with cross-supplementation / debate across at most
  2 synchronous rounds (hard cap = 2 to prevent loops/budget burn), converged by
  local Gemma 4.

16GB Unified Memory Redline Protection:
- Within any parallel layer:
  * 1 local MLX node + N cloud nodes -> TRUE physical concurrency via `asyncio.gather`.
  * >=2 distinct local MLX models (e.g., Gemma 4 + MedGemma) -> local branch is
    automatically serialized in a sequential queue while cloud nodes still run
    concurrently, preventing macOS 16GB unified memory SSD Swap thrashing.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from kernel.config import KernelSettings
from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
from kernel.registry import find_nodes_by_role, get_node_spec, is_local_mlx_node

PrimitiveName = Literal[
    "SOLO",
    "BLIND_PARALLEL",
    "DISCUSSION_PARALLEL",
    "ADVERSARIAL_CRITIQUE",
    "MINIONS_FUNNEL",
    "LOCAL_DISTILL",
]
ParallelMode = Literal["isolated", "discussion"]
VALID_PRIMITIVES = {
    "SOLO",
    "BLIND_PARALLEL",
    "ISOLATED_PARALLEL",
    "DISCUSSION_PARALLEL",
    "PARALLEL",
    "ADVERSARIAL_CRITIQUE",
    "MINIONS_FUNNEL",
    "LOCAL_DISTILL",
}
MAX_FORMATION_STEPS = 4
MAX_DISCUSSION_ROUNDS = 2

FINAL_DELIVERABLE_SYSTEM_GUARD = (
    "【最终交付铁律（顶刊级精度 · 强制生效）】你是本轮协同流水线面向用户的最后一棒融合终审交付节点。\n"
    "1. 严格守约：严守用户指定的字数红线、标题层级与输出结构，零寒暄废话（严禁“好的/以下是/综上”等客套开场）。\n"
    "2. 干货无损：充分融合上游各路专家的高密度方法学细节与量化证据（如患者/样本级去重与防数据泄漏、校准度/Brier/DCA、自然频数、95% 置信区间、效应量与敏感性分析），绝不得为了压缩篇幅而阉割核心干货。\n"
    "3. 术语与临床安全审计：医学与统计学审稿必须严校核心术语（严格区分假阳性率 FPR = 1 - 特异度 与 报阳误诊比例 FDR = 1 - PPV、区分相关与因果、区分绝对风险与相对风险）；凡涉及临床高危处方（如休克液体复苏、血管活性药、抗凝/溶栓、气道与电解质管理），必须核查血流动力学安全边界、给药通路与绝对禁忌证。\n"
    "4. 独立成品直出：默默修正上游全部事实错误、逻辑漏洞与遗漏，直接输出完整、独立、可直接交付用户的最终成品正文；严禁只输出漏洞点评清单/修改建议，严禁提及“初稿第X点有漏洞”“上游回答存在问题”等内部评审视角用语。"
)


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


MAX_PARALLEL_LAYER_NODES = 4
MAX_LOCAL_NODES_PER_PARALLEL_LAYER = 1


def sanitize_parallel_layer_nodes(
    node_ids: List[str],
    *,
    max_nodes: int = MAX_PARALLEL_LAYER_NODES,
    max_local: int = MAX_LOCAL_NODES_PER_PARALLEL_LAYER,
) -> List[str]:
    """Deduplicate a parallel layer's nodes, cap local MLX nodes to 1, and cap total to 3~4 heterogeneous nodes."""
    cleaned: List[str] = []
    local_count = 0
    for raw in node_ids:
        nid = str(raw or "").strip()
        if not nid or nid in cleaned:
            continue
        if is_local_mlx_node(nid):
            if local_count >= max_local:
                continue
            local_count += 1
        cleaned.append(nid)
        if len(cleaned) >= max_nodes:
            break
    return cleaned


CLOUD_GEN_PRIORITY = (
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

CLOUD_SYNTH_PRIORITY = (
    "cf_astra",
    "cf_opus",
    "vertex_claude_opus",
    "vertex_claude_sonnet",
    "deepseek",
    "kimi",
    "mistral",
    "vertex_gemini",
    "mimo",
    "minimax",
)

FLAGSHIP_CLOUD_NODES = frozenset(
    {"cf_opus", "cf_astra", "vertex_claude_opus", "vertex_claude_sonnet"}
)

STRONG_CLOUD_DELIVERY_NODES = frozenset(
    {
        "cf_astra",
        "cf_opus",
        "vertex_claude_opus",
        "vertex_claude_sonnet",
        "vertex_claude_fable",
        "deepseek",
        "vertex_gemini",
    }
)


def _canonical_cloud_id(node_id: str) -> str:
    low = (node_id or "").strip().lower()
    if low in ("cf_opus", "cf_astra"):
        return low
    spec = get_node_spec(node_id)
    if spec:
        hay = f"{spec.id} {spec.display_name} {spec.model_id}".lower()
        if "astra" in hay or "gpt-6.3" in hay or "gpt6.3" in hay:
            return "cf_astra"
        if ("cloudflare" in hay or low.startswith("cf_")) and "opus" in hay:
            return "cf_opus"
    return node_id


def is_flagship_cloud_node(node_id: str) -> bool:
    """Return True if node is one of the flagship cloud workhorses (cf_opus, cf_astra, Vertex Claude)."""
    if not node_id or is_local_mlx_node(node_id):
        return False
    return _canonical_cloud_id(node_id) in FLAGSHIP_CLOUD_NODES


def is_strong_cloud_delivery_node(node_id: str) -> bool:
    """Return True if node is a strong cloud model capable of direct final_artifact delivery."""
    if not node_id or is_local_mlx_node(node_id):
        return False
    canon = _canonical_cloud_id(node_id)
    if canon in STRONG_CLOUD_DELIVERY_NODES:
        return True
    spec = get_node_spec(node_id)
    if spec and spec.provider_type in ("openai_compat", "vertex_ai"):
        return True
    return False


def should_bypass_local_post_processing(
    final_node_id: str,
    *,
    local_only_locked: bool = False,
) -> bool:
    """When final delivery node is already a strong cloud model (e.g. cf_astra / cf_opus) and not
    in local_only mode, return its output directly as final_artifact and skip trailing local
    distillation & shared-blackboard discussion concatenation.
    """
    if local_only_locked:
        return False
    return is_strong_cloud_delivery_node(final_node_id)


def pick_strongest_cloud_synthesizer(
    cloud_nodes: List[str],
    exclude: Optional[List[str]] = None,
) -> str:
    """Pick the strongest available cloud node for L2 fusion + adversarial final review (cf_astra first)."""
    avail = [n for n in dict.fromkeys(cloud_nodes) if n and not is_local_mlx_node(n)]
    if not avail:
        return "local_mlx"
    ex = set(exclude or [])
    rank_map = {nid: idx for idx, nid in enumerate(CLOUD_SYNTH_PRIORITY)}
    ordered = sorted(
        avail,
        key=lambda nid: (rank_map.get(_canonical_cloud_id(nid), 99), avail.index(nid)),
    )
    # Prefer an unused heterogeneous top cloud model when available; otherwise use the strongest cloud node directly
    fresh = [n for n in ordered if n not in ex]
    return fresh[0] if fresh else ordered[0]


def pick_primary_cloud_generator(
    cloud_nodes: List[str],
    prefer_nodes: Optional[List[str]] = None,
) -> str:
    """Pick the top cloud coding/long-form generator (cf_opus first)."""
    avail = [n for n in dict.fromkeys(cloud_nodes) if n and not is_local_mlx_node(n)]
    if not avail:
        return "local_mlx"
    pref_set = set(prefer_nodes or [])
    rank_map = {nid: idx for idx, nid in enumerate(CLOUD_GEN_PRIORITY)}
    ordered = sorted(
        avail,
        key=lambda nid: (
            0 if nid in pref_set else 1,
            rank_map.get(_canonical_cloud_id(nid), 99),
            avail.index(nid),
        ),
    )
    return ordered[0]


def _build_hybrid_dual_serial_plan(
    cloud_nodes: List[str],
    reason: str = "异构双脑串联（L1 主力生成 → L2 旗舰对抗终审直出）",
    order_directives: Optional[Dict[str, Any]] = None,
    dual_cloud_chain: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Build strict max-2-cloud-node serial `hybrid_dual` plan (`cf_opus` -> `cf_astra`)."""
    directives = order_directives or {}
    avoid = set(directives.get("avoid_nodes") or [])
    avail_cloud = [n for n in dict.fromkeys(cloud_nodes) if n not in avoid and not is_local_mlx_node(n)]
    chain = [n for n in (dual_cloud_chain or []) if n in avail_cloud and not is_local_mlx_node(n)][:2]
    if not chain and avail_cloud:
        gen = pick_primary_cloud_generator(avail_cloud, prefer_nodes=directives.get("prefer_nodes"))
        if len(avail_cloud) >= 2:
            critic = pick_strongest_cloud_synthesizer(avail_cloud, exclude=[gen])
            chain = [gen, critic] if critic != gen else [gen]
        else:
            chain = [gen]

    if not chain:
        return {
            "source": "hybrid_dual_serial",
            "rationale": "无可用云端节点，回退本地单核",
            "steps": [{"layer": 1, "primitive": "SOLO", "nodes": ["local_mlx"], "goal": "本地单核直出"}],
        }

    if len(chain) == 1:
        return {
            "source": "hybrid_dual_serial",
            "rationale": reason,
            "steps": [
                {
                    "layer": 1,
                    "primitive": "SOLO",
                    "nodes": [chain[0]],
                    "goal": "云端主力直出完整成品",
                }
            ],
        }

    return {
        "source": "hybrid_dual_serial",
        "rationale": reason,
        "steps": [
            {
                "layer": 1,
                "primitive": "SOLO",
                "nodes": [chain[0]],
                "goal": "L1 主力节点生成高密度初稿/完整代码",
            },
            {
                "layer": 2,
                "primitive": "ADVERSARIAL_CRITIQUE",
                "nodes": [chain[1]],
                "goal": "L2 旗舰对抗终审并直接输出完整成品",
            },
        ],
    }


def _default_blind_parallel_plan(
    cloud_nodes: List[str],
    reason: str = "2层云端高效会诊（L1 并发 → L2 云端融合终审）",
    local_nodes: Optional[List[str]] = None,
    order_directives: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    directives = order_directives or {}
    avoid = set(directives.get("avoid_nodes") or [])
    prefer = [n for n in dict.fromkeys(directives.get("prefer_nodes") or []) if n not in avoid]
    avail_cloud = [n for n in dict.fromkeys(cloud_nodes) if n not in avoid and not is_local_mlx_node(n)]
    avail_local = [n for n in dict.fromkeys(local_nodes or []) if n not in avoid]

    pmode = directives.get("prefer_parallel_mode") or "isolated"
    prim = "DISCUSSION_PARALLEL" if pmode == "discussion" else "BLIND_PARALLEL"

    # Build a lean 2-node heterogeneous L1 layer prioritizing flagship nodes over backup solo nodes
    gen_rank = {nid: idx for idx, nid in enumerate(CLOUD_GEN_PRIORITY)}
    ranked_cloud = sorted(
        avail_cloud,
        key=lambda nid: (gen_rank.get(_canonical_cloud_id(nid), 99), avail_cloud.index(nid)),
    )
    picked: List[str] = []
    for n in prefer:
        if (n in avail_cloud or n in avail_local) and n not in picked:
            picked.append(n)
    if avail_local and directives.get("force_hybrid_local_cloud"):
        if not any(is_local_mlx_node(n) for n in picked):
            picked.insert(0, avail_local[0])
    for n in ranked_cloud:
        if n not in picked and len(picked) < 2:
            picked.append(n)
    picked = sanitize_parallel_layer_nodes(
        picked,
        max_nodes=MAX_PARALLEL_LAYER_NODES,
        max_local=MAX_LOCAL_NODES_PER_PARALLEL_LAYER,
    )
    if not picked:
        picked = sanitize_parallel_layer_nodes(
            ranked_cloud[:2] or avail_local[:1] or ["cf_opus", "cf_astra"],
            max_nodes=MAX_PARALLEL_LAYER_NODES,
            max_local=MAX_LOCAL_NODES_PER_PARALLEL_LAYER,
        )

    step1: Dict[str, Any] = {
        "layer": 1,
        "primitive": prim if len(picked) >= 2 else "SOLO",
        "nodes": picked,
        "goal": "异构并发独立求解" if len(picked) >= 2 else "单兵直出",
    }
    if len(picked) >= 2:
        step1["parallel_mode"] = pmode
        if pmode == "discussion":
            step1["max_rounds"] = MAX_DISCUSSION_ROUNDS

    steps: List[Dict[str, Any]] = [step1]
    if avail_cloud:
        # 2-layer direct cloud fusion + adversarial final review (strictly ban slow local_mlx L2 distill when cloud is online)
        if len(picked) >= 2 or directives.get("require_critique"):
            synth_cloud = pick_strongest_cloud_synthesizer(avail_cloud, exclude=picked if len(avail_cloud) > len(picked) else None)
            steps.append(
                {
                    "layer": 2,
                    "primitive": "ADVERSARIAL_CRITIQUE",
                    "nodes": [synth_cloud],
                    "goal": "云端多路观点融合 + 对抗挑刺 + 顶刊级终稿一步交付",
                }
            )
        if directives.get("require_local_distill") and not is_flagship_cloud_node(steps[-1]["nodes"][0]):
            distill_node = avail_local[0] if avail_local else "local_mlx"
            steps.append(
                {
                    "layer": len(steps) + 1,
                    "primitive": "LOCAL_DISTILL",
                    "nodes": [distill_node],
                    "goal": "遵循显式医嘱：本地模型蒸馏提纯收口",
                }
            )
    elif directives.get("require_local_distill") or avail_local:
        # Only fall back to local_mlx LOCAL_DISTILL when ALL cloud nodes are offline/unavailable
        if len(picked) >= 2 or directives.get("require_local_distill"):
            distill_node = avail_local[0] if avail_local else "local_mlx"
            steps.append(
                {
                    "layer": len(steps) + 1,
                    "primitive": "LOCAL_DISTILL",
                    "nodes": [distill_node],
                    "goal": "云端离线回退：本地模型蒸馏收口",
                }
            )

    return {
        "source": "fallback",
        "rationale": reason,
        "steps": steps[:MAX_FORMATION_STEPS],
    }


async def _call_cloud_with_optional_history(
    adapter: DoctorsAdapter,
    node_id: str,
    prompt: str,
    system_prompt: str,
    settings: KernelSettings,
    history_messages: Optional[List[Dict[str, str]]] = None,
    images: Optional[List[Dict[str, str]]] = None,
    documents: Optional[List[Dict[str, str]]] = None,
) -> NodeCallResult:
    """Invoke adapter.call_cloud_node passing history_messages, images, and documents when supported."""
    kwargs: Dict[str, Any] = {}
    try:
        sig = inspect.signature(adapter.call_cloud_node)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if history_messages and ("history_messages" in params or has_var_kw):
            kwargs["history_messages"] = history_messages
        if images and ("images" in params or has_var_kw):
            kwargs["images"] = images
        if documents and ("documents" in params or has_var_kw):
            kwargs["documents"] = documents
    except Exception:
        if history_messages:
            kwargs["history_messages"] = history_messages
        if images:
            kwargs["images"] = images
        if documents:
            kwargs["documents"] = documents
    return await adapter.call_cloud_node(
        node_id=node_id,
        prompt=prompt,
        system_prompt=system_prompt,
        settings=settings,
        **kwargs,
    )


async def _call_local_with_optional_history(
    adapter: DoctorsAdapter,
    node_id: str,
    prompt: str,
    system_prompt: str,
    settings: KernelSettings,
    history_messages: Optional[List[Dict[str, str]]] = None,
    max_tokens: int = 1200,
    images: Optional[List[Dict[str, str]]] = None,
) -> NodeCallResult:
    """Invoke adapter.call_local_mlx passing history_messages and images when supported."""
    kwargs: Dict[str, Any] = {"max_tokens": max_tokens, "node_id": node_id}
    try:
        sig = inspect.signature(adapter.call_local_mlx)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if history_messages and ("history_messages" in params or has_var_kw):
            kwargs["history_messages"] = history_messages
        if images and ("images" in params or has_var_kw):
            kwargs["images"] = images
    except Exception:
        if history_messages:
            kwargs["history_messages"] = history_messages
        if images:
            kwargs["images"] = images
    return await adapter.call_local_mlx(
        prompt=prompt,
        system_prompt=system_prompt,
        settings=settings,
        **kwargs,
    )


async def _dispatch_any_node(
    adapter: DoctorsAdapter,
    node_id: str,
    prompt: str,
    system_prompt: str,
    settings: KernelSettings,
    history_messages: Optional[List[Dict[str, str]]] = None,
    images: Optional[List[Dict[str, str]]] = None,
    documents: Optional[List[Dict[str, str]]] = None,
) -> NodeCallResult:
    """Route seamlessly to either a local Apple MLX node or a cloud node."""
    if is_local_mlx_node(node_id):
        return await _call_local_with_optional_history(
            adapter=adapter,
            node_id=node_id,
            prompt=prompt,
            system_prompt=system_prompt,
            settings=settings,
            history_messages=history_messages,
            images=images,
        )
    return await _call_cloud_with_optional_history(
        adapter=adapter,
        node_id=node_id,
        prompt=prompt,
        system_prompt=system_prompt,
        settings=settings,
        history_messages=history_messages,
        images=images,
        documents=documents,
    )


async def _execute_hybrid_parallel(
    node_ids: List[str],
    prompt_by_node: Dict[str, str],
    system_prompt: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    history_messages: Optional[List[Dict[str, str]]] = None,
    images: Optional[List[Dict[str, str]]] = None,
    documents: Optional[List[Dict[str, str]]] = None,
) -> Tuple[List[NodeCallResult], bool]:
    """Execute a hybrid local+cloud parallel layer with 16GB unified memory protection.

    - 1 local MLX node + N cloud nodes: true concurrency via `asyncio.gather`.
    - >=2 local MLX nodes: local nodes automatically queue serially while cloud
      nodes run concurrently alongside the local queue (prevents 16GB Swap thrashing).
    Returns `(ordered_results, memory_guard_serialized_local)`.
    """
    unique_nodes = list(dict.fromkeys(node_ids))
    local_nodes = [n for n in unique_nodes if is_local_mlx_node(n)]
    cloud_nodes = [n for n in unique_nodes if not is_local_mlx_node(n)]
    memory_guard_serialized_local = len(local_nodes) >= 2

    results_map: Dict[str, NodeCallResult] = {}

    async def _safe_call(nid: str) -> NodeCallResult:
        try:
            return await _dispatch_any_node(
                adapter=adapter,
                node_id=nid,
                prompt=prompt_by_node[nid],
                system_prompt=system_prompt,
                settings=settings,
                history_messages=history_messages,
                images=images,
                documents=documents,
            )
        except Exception as exc:
            return NodeCallResult(
                node_id=nid,
                content="",
                latency_ms=0,
                cost_cny=0.0,
                ok=False,
                degraded=True,
                error=f"并发异常: {type(exc).__name__}: {exc}",
            )

    async def _run_local_branch() -> None:
        # 1 local node executes immediately; >=2 local nodes serialize sequentially to protect 16GB RAM
        for lnid in local_nodes:
            results_map[lnid] = await _safe_call(lnid)

    async def _run_cloud_node(cnid: str) -> None:
        results_map[cnid] = await _safe_call(cnid)

    tasks = [_run_cloud_node(cnid) for cnid in cloud_nodes]
    if local_nodes:
        tasks.append(_run_local_branch())

    if tasks:
        await asyncio.gather(*tasks)

    ordered = [results_map[nid] for nid in unique_nodes if nid in results_map]
    return ordered, memory_guard_serialized_local


async def plan_dynamic_formation(
    prompt: str,
    available_cloud_nodes: List[str],
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    playbook_hints: Optional[List[Dict[str, Any]]] = None,
    rolling_summary: str = "",
    recent_turns: Optional[List[Dict[str, Any]]] = None,
    available_local_nodes: Optional[List[str]] = None,
    evolution_hooks_context: str = "",
    physician_orders_block: str = "",
    order_directives: Optional[Dict[str, Any]] = None,
    ward_telemetry_hint: str = "",
    brain_topology: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Use dynamic Conductor brain to plan a 1~4 layer hybrid DAG (with cooldown failover)."""
    bt = brain_topology or {}
    orch_nodes = find_nodes_by_role("orchestrator", enabled_only=True)
    orch_id = str(bt.get("conductor_node") or (orch_nodes[0].id if orch_nodes else "local_mlx"))

    directives = dict(order_directives or {})
    if bt.get("topology_mode") == "council" and not directives.get("prefer_parallel_mode"):
        directives["prefer_parallel_mode"] = "discussion"
        directives["require_critique"] = True

    avoid_set = set(directives.get("avoid_nodes") or [])
    filtered_cloud = [n for n in available_cloud_nodes if n not in avoid_set] or list(available_cloud_nodes)
    local_pool = [n for n in dict.fromkeys(available_local_nodes or []) if n not in avoid_set]
    all_allowed = list(dict.fromkeys(filtered_cloud + local_pool))

    bt_mode = str(bt.get("topology_mode") or "")
    explicit_local_override = bool(
        directives.get("require_local_distill")
        or directives.get("include_local_in_parallel")
        or directives.get("force_hybrid_local_cloud")
        or directives.get("prefer_discussion")
    )

    # Reflex fast path: strictly 1 node, zero planner overhead
    if bt_mode == "reflex" and not explicit_local_override:
        pf_nodes = list((bt.get("regions") or {}).get("prefrontal", {}).get("nodes") or [])
        solo_node = pf_nodes[0] if pf_nodes else (filtered_cloud[0] if filtered_cloud else (local_pool[0] if local_pool else "local_mlx"))
        return {
            "source": "brain_topology:reflex",
            "rationale": str(bt.get("reason") or "单核轻拍直出，最低延迟"),
            "steps": [{"layer": 1, "primitive": "SOLO", "nodes": [solo_node], "goal": "单核轻拍直出"}],
        }

    # Hybrid Dual fast path: when flagship cloud workhorses (cf_opus / cf_astra / Vertex Claude)
    # are active, dispatch directly as strict max-2-cloud-node serial (`cf_opus` -> `cf_astra`),
    # completely eliminating 4~8 node over-consultation and local planner/distill bottlenecks!
    has_flagship_in_pool = any(is_flagship_cloud_node(n) for n in filtered_cloud)
    if bt_mode == "hybrid_dual" and has_flagship_in_pool and not explicit_local_override:
        return _build_hybrid_dual_serial_plan(
            filtered_cloud,
            reason=str(bt.get("reason") or "异构双脑串联（L1 主力生成 → L2 旗舰对抗终审直出）"),
            order_directives=directives,
            dual_cloud_chain=bt.get("dual_cloud_chain"),
        )

    # Fast adaptive failover when local Conductor is in timeout cooldown (avoid another 90s hang!)
    if bt.get("local_in_cooldown") and filtered_cloud:
        non_local_dirs = dict(directives)
        non_local_dirs["require_local_distill"] = False
        non_local_dirs["force_hybrid_local_cloud"] = False
        if bt_mode != "council":
            return _build_hybrid_dual_serial_plan(
                filtered_cloud,
                reason=f"动态大脑已启用超时冷静期自适应接力（{bt.get('cooldown_reason') or '本地超时'}），云端双脑串联直出",
                order_directives=non_local_dirs,
                dual_cloud_chain=bt.get("dual_cloud_chain"),
            )
        return _default_blind_parallel_plan(
            filtered_cloud,
            reason=f"动态大脑已启用超时冷静期自适应接力（{bt.get('cooldown_reason') or '本地超时'}），跳过等待直启云端协奏",
            local_nodes=[],
            order_directives=non_local_dirs,
        )

    hints_block = ""
    if playbook_hints:
        lines = [
            f"- 历史教训({h.get('topic', '')}): 原阵型={h.get('formation')} 错因={h.get('failure_reason')} -> 改进={h.get('improved_strategy')}"
            for h in playbook_hints
        ]
        hints_block = "\n【历史编排避坑策略】\n" + "\n".join(lines)

    orders_section = f"\n{physician_orders_block.strip()}\n" if physician_orders_block and physician_orders_block.strip() else ""
    ward_section = f"\n【实时节点表现画像】\n{ward_telemetry_hint.strip()[:600]}\n" if ward_telemetry_hint and ward_telemetry_hint.strip() else ""
    evo_hook_block = ""
    if evolution_hooks_context and evolution_hooks_context.strip():
        evo_hook_block = f"\n【热挂载进化插件规则】\n{evolution_hooks_context.strip()[:1200]}\n"

    memory_parts: List[str] = []
    if rolling_summary and rolling_summary.strip():
        memory_parts.append(f"【更早对话滚动摘要（≤200字）】\n{rolling_summary.strip()[:200]}")
    if recent_turns:
        turn_lines: List[str] = []
        for idx, t in enumerate(recent_turns[-6:], start=1):
            u = str(t.get("user_message", "")).strip().replace("\n", " ")[:180]
            a = str(t.get("assistant_answer", "")).strip().replace("\n", " ")[:220]
            turn_lines.append(f"第{idx}轮 User: {u}\n第{idx}轮 Assistant: {a}")
        if turn_lines:
            memory_parts.append("【近期对话上下文（最近6轮滑动窗口）】\n" + "\n".join(turn_lines))
    memory_block = ("\n" + "\n".join(memory_parts) + "\n") if memory_parts else ""

    local_desc = (
        f"\n可用本地 MLX 节点（0 成本，强烈鼓励与云端 API 自由混编入并行层或作为蒸馏收口层）：{local_pool}"
        if local_pool
        else ""
    )
    cap_lines: List[str] = []
    for nid in all_allowed:
        spec = get_node_spec(nid)
        if not spec:
            continue
        tags = "/".join(spec.role_tags[:5]) if spec.role_tags else "general"
        if spec.provider_type == "vertex_ai":
            pub_hint = "Vertex AI Claude(深度代码/终审)" if ("claude" in (spec.model_id or "").lower() or spec.vertex_publisher == "anthropic") else "Vertex AI Gemini(原生多模态/图片/PDF/长上下文)"
            cap_lines.append(f"- {nid}: {spec.display_name} [{spec.model_id} · {pub_hint} · 标签:{tags} · ¥{spec.price_in_per_1m:.0f}/{spec.price_out_per_1m:.0f}]")
        elif spec.provider_type == "mlx_local":
            cap_lines.append(f"- {nid}: {spec.display_name} [{spec.model_id} · 本地¥0 · 标签:{tags}]")
        else:
            cap_lines.append(f"- {nid}: {spec.display_name} [{spec.model_id} · 标签:{tags} · ¥{spec.price_in_per_1m:.0f}/{spec.price_out_per_1m:.0f}]")
    capability_block = (
        "\n【可用算力节点能力画像（请结合任务特点精准排兵布阵：图片/PDF/长文档优先调度 Vertex Gemini；复杂代码/深度审校可调度 Vertex Claude 或 DeepSeek）】\n"
        + "\n".join(cap_lines)
        + "\n"
        if cap_lines
        else ""
    )
    sample_cloud = filtered_cloud[0] if filtered_cloud else "deepseek"
    planner_prompt = (
        f"可用云端节点：{filtered_cloud}{local_desc}\n"
        f"{capability_block}"
        f"可选原语：SOLO, BLIND_PARALLEL (parallel_mode='isolated'), DISCUSSION_PARALLEL (parallel_mode='discussion'), ADVERSARIAL_CRITIQUE（云端多路融合+对抗终审一步交付）, MINIONS_FUNNEL, LOCAL_DISTILL（仅全部云端离线时兜底）\n"
        f"2层极速架构铁律：云端节点可用时，严禁将 L2/末层 LOCAL_DISTILL 分配给 local_mlx！标准会诊统一采用 2 层直出：L1 隔离并发（2~3 个云端异构节点）→ L2 云端最强节点（如 Vertex Gemini / Claude / DeepSeek）一步完成融合+对抗挑刺+终稿交付。\n"
        f"并发瘦身与去重铁律：同一并行层严格去重且控制在 2~4 个异构节点，最多只放 1 个本地 MLX 节点（严禁在同一层重复安排多个本地模型或重复节点 ID）。\n"
        f"{orders_section}"
        f"{ward_section}"
        f"{hints_block}"
        f"{evo_hook_block}"
        f"{memory_block}\n"
        f"用户任务：{prompt[:600]}\n\n"
        f'请只输出合法 JSON，示例：{{"rationale": "2层云端异构会诊直出", "steps": ['
        f'{{"primitive": "BLIND_PARALLEL", "parallel_mode": "isolated", "nodes": {json.dumps(filtered_cloud[:2] or ["local_mlx"], ensure_ascii=False)}, "goal": "异构并发独立求解"}}, '
        f'{{"primitive": "ADVERSARIAL_CRITIQUE", "nodes": ["{pick_strongest_cloud_synthesizer(filtered_cloud)}"], "goal": "云端融合多路观点并对抗终审交付"}}]}}'
    )
    planner_call_kwargs: Dict[str, Any] = {"max_tokens": 320, "node_id": orch_id}
    try:
        if "timeout_sec" in inspect.signature(adapter.call_local_mlx).parameters:
            planner_call_kwargs["timeout_sec"] = 20.0
    except Exception:
        pass
    res = await adapter.call_local_mlx(
        prompt=planner_prompt,
        system_prompt="你是多智能体动态编排指挥官（DAG 起搏器），默认采用 2 层云端高效会诊，只输出合法 JSON。",
        settings=settings,
        **planner_call_kwargs,
    )
    if not res.ok:
        return _default_blind_parallel_plan(
            filtered_cloud,
            reason=f"起搏器离线/降级（{res.error or 'unavailable'}），自动启用2层云端高效会诊",
            local_nodes=local_pool,
            order_directives=directives,
        )

    parsed = _extract_json_any(res.content)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("steps"), list) or not parsed["steps"]:
        return _default_blind_parallel_plan(
            filtered_cloud,
            reason="阵型 JSON 解析异常，已优雅降级为2层云端高效会诊",
            local_nodes=local_pool,
            order_directives=directives,
        )

    valid_steps: List[Dict[str, Any]] = []
    avail_set = set(all_allowed)
    for idx, st in enumerate(parsed["steps"][:MAX_FORMATION_STEPS], start=1):
        if not isinstance(st, dict):
            continue
        prim = str(st.get("primitive", "")).upper()
        if prim not in VALID_PRIMITIVES:
            continue

        raw_pmode = str(st.get("parallel_mode") or "").strip().lower()
        if prim == "DISCUSSION_PARALLEL":
            pmode: Optional[str] = "discussion"
        elif prim in ("BLIND_PARALLEL", "ISOLATED_PARALLEL"):
            pmode = "discussion" if raw_pmode == "discussion" else "isolated"
            prim = "DISCUSSION_PARALLEL" if pmode == "discussion" else "BLIND_PARALLEL"
        elif prim == "PARALLEL":
            pmode = "discussion" if raw_pmode == "discussion" else "isolated"
            prim = "DISCUSSION_PARALLEL" if pmode == "discussion" else "BLIND_PARALLEL"
        else:
            pmode = None

        raw_nodes = st.get("nodes") if isinstance(st.get("nodes"), list) else []
        picked = list(dict.fromkeys(str(n) for n in raw_nodes if str(n) in avail_set))
        if not picked:
            if prim == "LOCAL_DISTILL":
                picked = [local_pool[0]] if local_pool else ["local_mlx"]
            else:
                fallback_pool = filtered_cloud or local_pool
                picked = fallback_pool[: (1 if prim in ("SOLO", "ADVERSARIAL_CRITIQUE") else 3)]

        if len(picked) > 1 and pmode is None and prim == "SOLO":
            prim = "DISCUSSION_PARALLEL" if raw_pmode == "discussion" else "BLIND_PARALLEL"
            pmode = "discussion" if prim == "DISCUSSION_PARALLEL" else "isolated"

        if prim in ("BLIND_PARALLEL", "DISCUSSION_PARALLEL"):
            picked = sanitize_parallel_layer_nodes(
                picked,
                max_nodes=MAX_PARALLEL_LAYER_NODES,
                max_local=MAX_LOCAL_NODES_PER_PARALLEL_LAYER,
            )
            if len(picked) == 1:
                prim = "SOLO"
                pmode = None
        else:
            picked = picked[:1]

        step_obj: Dict[str, Any] = {
            "layer": idx,
            "primitive": prim,
            "nodes": picked,
            "goal": str(st.get("goal") or prim)[:120],
        }
        if pmode is not None:
            step_obj["parallel_mode"] = pmode
        if pmode == "discussion":
            raw_rounds = st.get("max_rounds", MAX_DISCUSSION_ROUNDS)
            try:
                step_obj["max_rounds"] = min(MAX_DISCUSSION_ROUNDS, max(1, int(raw_rounds)))
            except Exception:
                step_obj["max_rounds"] = MAX_DISCUSSION_ROUNDS
        valid_steps.append(step_obj)

    if not valid_steps:
        return _default_blind_parallel_plan(
            filtered_cloud,
            reason="无合法阵型步骤，已降级为2层云端高效会诊",
            local_nodes=local_pool,
            order_directives=directives,
        )

    # Hard anti-bottleneck rule: when cloud nodes are available, strictly forbid assigning
    # trailing LOCAL_DISTILL after strong cloud delivery (especially cf_astra / cf_opus);
    # only honor explicit `require_local_distill` when final node is NOT a flagship cloud model.
    if filtered_cloud:
        has_flagship_delivery = any(
            s.get("primitive") in ("SOLO", "ADVERSARIAL_CRITIQUE")
            and s.get("nodes")
            and is_flagship_cloud_node(s["nodes"][0])
            for s in valid_steps
        )
        if (not directives.get("require_local_distill")) or has_flagship_delivery:
            rewritten: List[Dict[str, Any]] = []
            has_cloud_critic = any(
                s.get("primitive") == "ADVERSARIAL_CRITIQUE"
                and s.get("nodes")
                and not is_local_mlx_node(s["nodes"][0])
                for s in valid_steps
            )
            for s in valid_steps:
                if s.get("primitive") == "LOCAL_DISTILL":
                    if not has_cloud_critic:
                        l1_nodes = rewritten[0].get("nodes", []) if rewritten else []
                        synth_cloud = pick_strongest_cloud_synthesizer(
                            filtered_cloud,
                            exclude=l1_nodes if len(filtered_cloud) > len(l1_nodes) else None,
                        )
                        rewritten.append(
                            {
                                "layer": len(rewritten) + 1,
                                "primitive": "ADVERSARIAL_CRITIQUE",
                                "nodes": [synth_cloud],
                                "goal": "云端多路观点融合 + 对抗挑刺 + 顶刊级终稿一步交付",
                            }
                        )
                        has_cloud_critic = True
                    continue
                s_copy = dict(s)
                s_copy["layer"] = len(rewritten) + 1
                rewritten.append(s_copy)
            valid_steps = rewritten or valid_steps

    # Honor explicit standing/session order directive for local distillation only when not already delivered by cloud flagship
    final_step_node = valid_steps[-1]["nodes"][0] if (valid_steps and valid_steps[-1].get("nodes")) else ""
    if (
        directives.get("require_local_distill")
        and len(valid_steps) < MAX_FORMATION_STEPS
        and not is_flagship_cloud_node(final_step_node)
    ):
        if not any(s.get("primitive") == "LOCAL_DISTILL" for s in valid_steps):
            valid_steps.append(
                {
                    "layer": len(valid_steps) + 1,
                    "primitive": "LOCAL_DISTILL",
                    "nodes": [local_pool[0] if local_pool else "local_mlx"],
                    "goal": "遵循医师医嘱：本地模型零成本蒸馏提纯收口",
                }
            )

    return {
        "source": f"orchestrator:{orch_id}",
        "rationale": str(parsed.get("rationale") or "动态串并融合 DAG 规划完成")[:180],
        "steps": valid_steps,
    }


async def run_solo(
    node_id: str,
    prompt: str,
    system_prompt: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    history_messages: Optional[List[Dict[str, str]]] = None,
    images: Optional[List[Dict[str, str]]] = None,
    documents: Optional[List[Dict[str, str]]] = None,
) -> List[NodeCallResult]:
    """Primitive 1: SOLO — single local or cloud worker direct execution."""
    res = await _dispatch_any_node(
        adapter=adapter,
        node_id=node_id,
        prompt=prompt,
        system_prompt=system_prompt,
        settings=settings,
        history_messages=history_messages,
        images=images,
        documents=documents,
    )
    return [res]


async def run_isolated_parallel(
    node_ids: List[str],
    prompt: str,
    system_prompt: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    history_messages: Optional[List[Dict[str, str]]] = None,
    images: Optional[List[Dict[str, str]]] = None,
    documents: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Isolated Parallel (`parallel_mode="isolated"`): strict view isolation + 16GB memory guard."""
    unique_nodes = list(dict.fromkeys(node_ids))
    prompt_map = {nid: prompt for nid in unique_nodes}
    results, serialized_local = await _execute_hybrid_parallel(
        node_ids=unique_nodes,
        prompt_by_node=prompt_map,
        system_prompt=system_prompt,
        adapter=adapter,
        settings=settings,
        history_messages=history_messages,
        images=images,
        documents=documents,
    )
    return {
        "results": results,
        "parallel_mode": "isolated",
        "memory_guard_serialized_local": serialized_local,
    }


async def run_blind_parallel(
    node_ids: List[str],
    prompt: str,
    system_prompt: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    history_messages: Optional[List[Dict[str, str]]] = None,
    images: Optional[List[Dict[str, str]]] = None,
    documents: Optional[List[Dict[str, str]]] = None,
) -> List[NodeCallResult]:
    """Primitive 2: BLIND_PARALLEL — true physical concurrency via asyncio.gather with view isolation."""
    out = await run_isolated_parallel(
        node_ids=node_ids,
        prompt=prompt,
        system_prompt=system_prompt,
        adapter=adapter,
        settings=settings,
        history_messages=history_messages,
        images=images,
        documents=documents,
    )
    return out["results"]


async def run_discussion_parallel(
    node_ids: List[str],
    prompt: str,
    system_prompt: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    history_messages: Optional[List[Dict[str, str]]] = None,
    max_rounds: int = MAX_DISCUSSION_ROUNDS,
    budget_checker: Optional[Callable[[float], None]] = None,
    images: Optional[List[Dict[str, str]]] = None,
    documents: Optional[List[Dict[str, str]]] = None,
    is_final_delivery: bool = False,
    skip_local_synthesis: bool = False,
) -> Dict[str, Any]:
    """Discussion Parallel (`parallel_mode="discussion"`):
    Shared temporary blackboard with cross-supplementation & debate, hard-capped at 2 rounds.
    Skips redundant local blackboard synthesis when a strong cloud model delivers directly.
    """
    unique_nodes = list(dict.fromkeys(node_ids))
    rounds_limit = min(MAX_DISCUSSION_ROUNDS, max(1, int(max_rounds)))

    # Round 1: initial concurrent stances onto the shared blackboard
    r1_prompt_map = {nid: prompt for nid in unique_nodes}
    r1_results, guard_r1 = await _execute_hybrid_parallel(
        node_ids=unique_nodes,
        prompt_by_node=r1_prompt_map,
        system_prompt=system_prompt,
        adapter=adapter,
        settings=settings,
        history_messages=history_messages,
        images=images,
        documents=documents,
    )
    all_results: List[NodeCallResult] = list(r1_results)
    blackboard_rounds: List[Dict[str, Any]] = [
        {
            "round": 1,
            "entries": [
                {"node_id": r.node_id, "ok": r.ok, "excerpt": r.content[:600]}
                for r in r1_results
                if r.ok and r.content.strip()
            ],
        }
    ]
    memory_guard_triggered = guard_r1

    r1_cost = sum(r.cost_cny for r in r1_results)
    if budget_checker is not None:
        budget_checker(r1_cost)

    valid_r1 = [r for r in r1_results if r.ok and r.content.strip()]
    rounds_executed = 1

    # Round 2 (hard cap = 2): cross-supplementation & debate seeing peers' Round 1 blackboard entries
    if rounds_limit >= 2 and len(valid_r1) >= 2:
        r2_prompt_map: Dict[str, str] = {}
        r2_system = (
            f"{system_prompt}\n\n{FINAL_DELIVERABLE_SYSTEM_GUARD}"
            if is_final_delivery
            else system_prompt
        )
        for nid in unique_nodes:
            peer_lines = [
                f"- [{r.node_id} 首轮观点]: {r.content[:1200]}"
                for r in valid_r1
                if r.node_id != nid
            ]
            own = next((r.content[:800] for r in valid_r1 if r.node_id == nid), "")
            board_text = "\n".join(peer_lines)
            tail_instruction = (
                "请吸收同伴的合理证据并默默修正全部盲点与漏洞，直接输出面向用户的**完整、独立、可直接交付的最终成品正文**（严禁只列批注/修改意见，严禁提及“初稿/同伴第X点有漏洞”等内部评审用语）："
                if is_final_delivery
                else "请基于共享黑板展开第 2 轮交叉补充与辩论：吸收同伴合理证据并修正盲点，输出修订后的完整精炼结论："
            )
            r2_prompt_map[nid] = (
                f"【原始任务】\n{prompt}\n\n"
                f"【共享黑板 · 同伴首轮观点】\n{board_text}\n\n"
                + (f"【你的首轮观点】\n{own}\n\n" if own else "")
                + tail_instruction
            )

        r2_results, guard_r2 = await _execute_hybrid_parallel(
            node_ids=unique_nodes,
            prompt_by_node=r2_prompt_map,
            system_prompt=r2_system,
            adapter=adapter,
            settings=settings,
            history_messages=history_messages,
        )
        all_results.extend(r2_results)
        memory_guard_triggered = memory_guard_triggered or guard_r2
        rounds_executed = 2
        blackboard_rounds.append(
            {
                "round": 2,
                "entries": [
                    {"node_id": r.node_id, "ok": r.ok, "excerpt": r.content[:600]}
                    for r in r2_results
                    if r.ok and r.content.strip()
                ],
            }
        )
        r2_cost = sum(r.cost_cny for r in r2_results)
        if budget_checker is not None:
            budget_checker(r2_cost)

    # Local Gemma 4 synthesis of shared blackboard discussion — SKIPPED when cloud flagship delivers directly
    final_entries = blackboard_rounds[-1]["entries"] or blackboard_rounds[0]["entries"]
    has_strong_cloud_final = is_final_delivery and any(
        is_strong_cloud_delivery_node(str(e.get("node_id") or "")) for e in final_entries
    )
    synthesis_text = ""
    if final_entries and not skip_local_synthesis and not has_strong_cloud_final:
        prop_nodes = find_nodes_by_role("orchestrator", enabled_only=True) or find_nodes_by_role("propagator", enabled_only=True)
        synth_id = prop_nodes[0].id if prop_nodes else "local_mlx"
        board_dump = "\n\n".join(
            f"[{e['node_id']}]: {e['excerpt']}" for e in final_entries
        )
        synth_res = await adapter.call_local_mlx(
            prompt=(
                f"任务：{prompt[:400]}\n\n"
                f"多节点 {rounds_executed} 轮共享黑板讨论结果：\n{board_dump[:3200]}\n\n"
                "请汇总收口：提炼共识结论、保留未解决的关键分歧，并给出清晰可执行建议（300字内）："
            ),
            system_prompt="你是本地 Gemma 4 讨论汇总收口助手，客观整合多节点讨论并显式标出分歧。",
            settings=settings,
            max_tokens=480,
            node_id=synth_id,
        )
        if synth_res.ok and synth_res.content.strip():
            synthesis_text = synth_res.content.strip()
        else:
            # Deterministic concise synthesis fallback if local MLX is offline
            synthesis_text = "；".join(
                f"{e['node_id']}: {e['excerpt'].splitlines()[0][:90]}"
                for e in final_entries[:3]
                if e.get("excerpt")
            )

    return {
        "results": all_results,
        "parallel_mode": "discussion",
        "rounds_executed": rounds_executed,
        "blackboard_rounds": blackboard_rounds,
        "discussion_synthesis": synthesis_text,
        "memory_guard_serialized_local": memory_guard_triggered,
    }


async def run_adversarial_critique(
    critic_node_id: str,
    original_prompt: str,
    candidate_answer: str,
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    history_messages: Optional[List[Dict[str, str]]] = None,
    rolling_summary: str = "",
    is_final_delivery: bool = True,
    images: Optional[List[Dict[str, str]]] = None,
    documents: Optional[List[Dict[str, str]]] = None,
    upstream_results: Optional[List[NodeCallResult]] = None,
) -> NodeCallResult:
    """Primitive 3: ADVERSARIAL_CRITIQUE (Cloud Multi-Route Fusion + Final Adversarial Review).

    When `is_final_delivery=True` (default in 2-layer cloud direct / hybrid_dual serial architecture),
    the node absorbs upstream expert draft(s) without truncation, performs internal methodological,
    statistical, clinical-safety, or code-integrity auditing, and directly emits the complete,
    self-contained final deliverable.
    """
    valid_up = [r for r in (upstream_results or []) if r.ok and r.content.strip()]
    if len(valid_up) >= 2:
        material_block = "\n\n".join(
            f"### 上游专家 [{r.node_id}]（耗时 {r.latency_ms}ms）\n{r.content[:16000]}"
            for r in valid_up[:4]
        )
        material_header = f"【上游多路专家原始初稿（共 {len(valid_up)} 路，仅作内部融合素材，用户不可见）】"
    else:
        material_block = candidate_answer[:48000]
        material_header = "【上游初稿（仅作内部参考，用户不可见）】"

    if is_final_delivery:
        critic_system = (
            "你是顶刊级终稿融合与对抗审校专家（L2 Cloud Synthesizer + Critic）。"
            "请同时完成深度审校与终稿交付：保留上游最有价值的高密度方法学证据、量化数据与完整代码逻辑，"
            "静默修复事实错误、统计学误用（如混淆 FPR 与 1-PPV）、临床高危处方安全遗漏、HTML/JS 语法或交互缺陷及逻辑断层；"
            "若任务为 Live Canvas 单文件 HTML/代码生成，必须输出**完整、可独立运行、绝不截断**的最终代码。\n"
            f"{FINAL_DELIVERABLE_SYSTEM_GUARD}"
        )
        if rolling_summary and rolling_summary.strip():
            critic_system += f"\n\n【更早对话滚动摘要】\n{rolling_summary.strip()[:200]}"
        critic_prompt = (
            f"【用户原始需求】\n{original_prompt}\n\n"
            f"{material_header}\n{material_block[:48000]}\n\n"
            "请一步完成「高密度干货保留 + 术语/统计/临床安全/代码完整性对抗审校 + 严守格式与字数红线」，"
            "零寒暄直接输出**完整、独立、可直接交付给用户的最终成品正文**："
        )
    else:
        critic_system = (
            "你是严苛的顶刊同行审稿人。禁止客套赞美或敷衍放行，"
            "必须明确指出至少 1 条实质性证据缺口、统计术语误用（如 FPR vs 1-PPV）、混杂偏倚或临床安全风险，并给出可直接替换原文的修正稿。"
        )
        if rolling_summary and rolling_summary.strip():
            critic_system += f"\n\n【更早对话滚动摘要】\n{rolling_summary.strip()[:200]}"
        critic_prompt = (
            f"原始问题：\n{original_prompt}\n\n"
            f"待审查候选答案：\n{material_block[:12000]}\n\n"
            "请给出精炼的对抗式挑刺审查（列出具体漏洞与可直接替换的修正要点）："
        )
    return await _dispatch_any_node(
        adapter=adapter,
        node_id=critic_node_id,
        prompt=critic_prompt,
        system_prompt=critic_system,
        settings=settings,
        history_messages=history_messages,
        images=images,
        documents=documents,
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


async def run_local_distill(
    node_id: str,
    original_prompt: str,
    upstream_results: List[NodeCallResult],
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    history_messages: Optional[List[Dict[str, str]]] = None,
    rolling_summary: str = "",
    physician_orders_block: str = "",
) -> NodeCallResult:
    """Primitive 5: LOCAL_DISTILL — zero-cost local MLX distillation & synthesis of upstream outputs."""
    valid_upstream = [r for r in upstream_results if r.ok and r.content.strip()]
    if not valid_upstream:
        return await _dispatch_any_node(
            adapter=adapter,
            node_id=node_id or "local_mlx",
            prompt=original_prompt,
            system_prompt=f"你是本地高精度蒸馏综合助手。\n{FINAL_DELIVERABLE_SYSTEM_GUARD}",
            settings=settings,
            history_messages=history_messages,
        )

    sources_dump = "\n\n".join(
        f"### 来源节点 [{r.node_id}]（耗时 {r.latency_ms}ms）\n{r.content[:2400]}"
        for r in valid_upstream[:6]
    )
    sys_parts = [
        "你是本地零成本知识蒸馏与综合收口大脑（LOCAL_DISTILL）。",
        "你的任务是吸收前序多个节点（云端 API 与/或本地专科模型）的并行或审校输出：",
        "1) 去除重复与水词，保留全部关键证据、数据、边界条件与修正后的准确结论；",
        "2) 若节点间存在实质分歧，采用更严谨可靠的结论并在合适位置自然给出边界说明；",
        f"3) {FINAL_DELIVERABLE_SYSTEM_GUARD}",
    ]
    if rolling_summary and rolling_summary.strip():
        sys_parts.append(f"【更早对话滚动摘要】\n{rolling_summary.strip()[:200]}")
    if physician_orders_block and physician_orders_block.strip():
        sys_parts.append(physician_orders_block.strip()[:600])

    distill_prompt = (
        f"【用户原始问题】\n{original_prompt[:1000]}\n\n"
        f"【前序各节点原始产出（共 {len(valid_upstream)} 路，仅作内部素材）】\n{sources_dump[:6400]}\n\n"
        "请完成本地蒸馏融合，直接输出完整、独立、权威且可直接交付给用户的最终成品正文："
    )
    target_id = node_id if is_local_mlx_node(node_id) else "local_mlx"
    call_kwargs: Dict[str, Any] = {}
    if history_messages:
        call_kwargs["history_messages"] = history_messages
    res = await adapter.call_local_mlx(
        prompt=distill_prompt,
        system_prompt="\n".join(sys_parts),
        settings=settings,
        max_tokens=1024,
        node_id=target_id,
        **call_kwargs,
    )
    if res.ok and res.content.strip():
        return res

    # Deterministic graceful fallback if local MLX is temporarily offline
    best = max(valid_upstream, key=lambda r: len(r.content))
    fallback_text = (
        f"{best.content}\n\n"
        f"---\n*（本地蒸馏节点 `{target_id}` 暂离线，已保留最完整上游节点 `{best.node_id}` 输出）*"
    )
    return NodeCallResult(
        node_id=target_id,
        content=fallback_text,
        latency_ms=res.latency_ms,
        cost_cny=0.0,
        ok=True,
        degraded=True,
        error=res.error or "local_distill_fallback",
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


async def compress_session_rolling_summary(
    previous_summary: str,
    older_turns: List[Dict[str, Any]],
    adapter: DoctorsAdapter,
    settings: KernelSettings,
    max_chars: int = 200,
) -> str:
    """Propagator (Working Memory): compress turns older than the sliding window into <=200 chars."""
    if not older_turns:
        return (previous_summary or "").strip()[:max_chars]

    prop_nodes = find_nodes_by_role("propagator", enabled_only=True)
    nid = prop_nodes[0].id if prop_nodes else "local_mlx"

    turn_lines: List[str] = []
    for t in older_turns:
        u = str(t.get("user_message", "")).strip().replace("\n", " ")[:240]
        a = str(t.get("assistant_answer", "")).strip().replace("\n", " ")[:320]
        turn_lines.append(f"User: {u}\nAssistant: {a}")
    turns_block = "\n---\n".join(turn_lines)

    prev_block = f"【已有滚动摘要】\n{previous_summary.strip()}\n\n" if previous_summary and previous_summary.strip() else ""
    prompt = (
        f"{prev_block}"
        f"【待压缩的更早对话轮次】\n{turns_block[:4000]}\n\n"
        f"请将以上更早对话与已有摘要融合压缩为一段高密度中文摘要（严格不超过 {max_chars} 字），"
        "保留核心事实、约束、关键结论与用户偏好，禁止寒暄与冗余描述："
    )
    res = await adapter.call_local_mlx(
        prompt=prompt,
        system_prompt=f"你是工作记忆压缩传播子（Propagator），只输出不超过 {max_chars} 字的精炼滚动摘要。",
        settings=settings,
        max_tokens=260,
        node_id=nid,
    )
    if res.ok and res.content and res.content.strip():
        return res.content.strip()[:max_chars]

    # Deterministic fallback when local Gemma 4 / MLX is offline
    fallback_parts: List[str] = []
    if previous_summary and previous_summary.strip():
        fallback_parts.append(previous_summary.strip())
    for t in older_turns:
        u = str(t.get("user_message", "")).strip().replace("\n", " ")[:36]
        a = str(t.get("assistant_answer", "")).strip().replace("\n", " ")[:48]
        fallback_parts.append(f"问:{u}→答:{a}")
    combined = "；".join(fallback_parts)
    if len(combined) > max_chars:
        combined = combined[: max_chars - 1] + "…"
    return combined
