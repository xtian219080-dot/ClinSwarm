"""Steady-State Swarm Microkernel Router (v0.2).

Enforces non-negotiable engineering redlines in code:
1. BUDGET_LIMIT Hard Fuse: immediately halts cloud calls once spent_cny >= budget_limit_cny.
2. Blood-Brain Barrier (BBB): `mem_private.json` NEVER enters any cloud API payload;
   when ANY active Skill plasmid declares `bbb_scope == "local_only"`, ALL cloud API calls
   are physically blocked in code (100% local MLX closed-loop).
3. Timeout Auto-Degradation + Transparent MLX error reporting.
4. v0.2 Loops: SkillRL auto Top-K plasmid wakeup, Active Dual-RAG pitfall injection,
   MetaGen edge telemetry, Disagreement-First conflict detection, Mid-Flight Steering,
   and Teaching Rounds (`human_growth_log.md`).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from kernel.config import KernelSettings, load_settings
from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
from kernel.evolution import (
    append_human_growth_log,
    create_proposal,
    get_rules,
    record_edge_telemetry,
    retrieve_few_shot,
    retrieve_pitfall_warnings,
    retrieve_playbook_hints,
)
from kernel.memory import build_cloud_context, sanitize_for_cloud
from kernel.orchestrator import (
    plan_dynamic_formation,
    propagate_backward_gradient,
    propagate_forward_compress,
    run_adversarial_critique,
    run_blind_parallel,
    run_minions_funnel_step,
    run_solo,
)
from kernel.plugin_loader import PluginRegistry
from kernel.registry import list_registry_nodes
from kernel.skill_plasmids import SkillPlasmid, SkillPlasmidWorkshop


class BudgetFuseTripped(RuntimeError):
    """Raised when ATP spend reaches or exceeds the hard BUDGET_LIMIT."""

    def __init__(self, spent_cny: float, limit_cny: float) -> None:
        self.spent_cny = spent_cny
        self.limit_cny = limit_cny
        super().__init__(
            f"物理保险丝熔断：当前 ATP 消耗 ¥{spent_cny:.4f} 已触发硬熔断红线 ¥{limit_cny:.4f}，已立即切断后续云端调用。"
        )


def detect_disagreements(
    cloud_results: List[NodeCallResult],
    adapter: DoctorsAdapter,
) -> List[Dict[str, str]]:
    """Disagreement-First detector: surface substantive stance/mechanism conflicts instead of fake consensus."""
    valid = [r for r in cloud_results if r.ok and r.content.strip()]
    if len(valid) < 2:
        return []

    affirmative_markers = ("建议采用", "支持", "有效", "推荐", "显著改善", "因果成立", "可行", "recommend", "supports")
    skeptical_markers = ("不建议", "反对", "局限", "偏倚", "混杂", "伪因果", "缺乏证据", "风险", "慎用", "质疑", "however", "caveat", "not recommend")

    affirmative_nodes: List[NodeCallResult] = []
    skeptical_nodes: List[NodeCallResult] = []

    for r in valid:
        low = r.content.lower()
        aff = sum(1 for m in affirmative_markers if m in low)
        skp = sum(1 for m in skeptical_markers if m in low)
        if skp > aff and skp >= 1:
            skeptical_nodes.append(r)
        elif aff >= 1:
            affirmative_nodes.append(r)

    def _first_claim(text: str) -> str:
        for ln in text.splitlines():
            ln = ln.strip().lstrip("#-*• ")
            if len(ln) >= 12 and not ln.startswith("["):
                return ln[:160]
        return text.strip().replace("\n", " ")[:160]

    disagreements: List[Dict[str, str]] = []
    if affirmative_nodes and skeptical_nodes:
        a = affirmative_nodes[0]
        b = skeptical_nodes[0]
        disagreements.append(
            {
                "topic": "结论倾向与证据强度存在实质分歧",
                "side_a_node": adapter.get_display_name(a.node_id),
                "side_a_claim": _first_claim(a.content),
                "side_b_node": adapter.get_display_name(b.node_id),
                "side_b_claim": _first_claim(b.content),
            }
        )
    else:
        # Check for explicit contradiction keywords inside any peer response
        conflict_hits = [r for r in valid if any(k in r.content for k in ("存在分歧", "相反", "反驳", "矛盾", "未证实", "混杂偏倚"))]
        if conflict_hits and len(valid) >= 2:
            a = conflict_hits[0]
            b = next((r for r in valid if r.node_id != a.node_id), valid[0])
            disagreements.append(
                {
                    "topic": "机制解释或实验偏倚评估存在不同侧重",
                    "side_a_node": adapter.get_display_name(a.node_id),
                    "side_a_claim": _first_claim(a.content),
                    "side_b_node": adapter.get_display_name(b.node_id),
                    "side_b_claim": _first_claim(b.content),
                }
            )
    return disagreements


class SwarmRouter:
    def __init__(
        self,
        adapter: DoctorsAdapter,
        plugins: PluginRegistry,
        skills: Optional[SkillPlasmidWorkshop] = None,
    ) -> None:
        self.adapter = adapter
        self.plugins = plugins
        self.skills = skills or SkillPlasmidWorkshop()

    def check_budget_fuse(self, spent_cny: float, limit_cny: float) -> None:
        """Code-level hard gate for ATP budget."""
        if spent_cny >= limit_cny:
            raise BudgetFuseTripped(spent_cny=spent_cny, limit_cny=limit_cny)

    def _resolve_effective_mode(
        self,
        prompt: str,
        requested_mode: str,
        plugin_id: Optional[str],
        skill_ids: Optional[List[str]] = None,
        human_hypothesis: str = "",
        human_initial_judgment: str = "",
    ) -> str:
        """Auto-route casual greetings/short Q&A to lightweight chat, complex tasks to swarm."""
        if requested_mode in ("chat", "swarm"):
            return requested_mode
        if plugin_id or skill_ids or human_hypothesis.strip() or human_initial_judgment.strip():
            return "swarm"
        text = prompt.strip()
        lower = text.lower()
        casual_exact = {"你好", "您好", "嗨", "哈喽", "在吗", "在么", "hi", "hello", "hey", "早上好", "晚上好", "谢谢", "你是谁"}
        if lower.rstrip("！!？?。. ") in casual_exact:
            return "chat"
        swarm_keywords = (
            "代码", "写一个", "实现", "架构", "重构", "调试", "分析", "对比", "方案", "设计",
            "契约", "插件", "综述", "文献", "病例", "计划", "报告", "总结", "机制", "通路",
            "样本量", "rct", "因果", "偏倚", "code", "implement", "architecture", "debug",
            "refactor", "compare",
        )
        if len(text) >= 45 or any(k in lower for k in swarm_keywords):
            return "swarm"
        return "chat"

    async def plan_steering_contract(
        self,
        prompt: str,
        skill_ids: Optional[List[str]] = None,
        settings_override: Optional[KernelSettings] = None,
    ) -> Dict[str, Any]:
        """Mid-Flight Human Steering preview: lock contract, wake up Skills & pitfalls BEFORE cloud calls."""
        settings = settings_override or load_settings()
        active_skills = self.skills.select_for_task(prompt, explicit_ids=skill_ids, top_k_specialist=2)
        local_only = self.skills.requires_local_only(active_skills)
        pitfalls = retrieve_pitfall_warnings(prompt, k=2)

        local_res = await self.adapter.call_local_mlx(
            prompt=f"请将以下任务拆解为 3 步执行计划与验收边界（150字内）：\n{prompt}",
            system_prompt="你是 Helix • Luma 本地大脑，负责术前契约拆解。",
            settings=settings,
        )
        contract = (
            local_res.content
            if local_res.ok
            else f"1) 明确问题边界与核心指标：{prompt[:100]}\n2) 独立分析并显式列出关键证据与分歧点\n3) 提纯形成结构清晰、可复核的最终结论"
        )
        return {
            "contract": contract,
            "local_mlx_ok": local_res.ok,
            "local_mlx_error": local_res.error,
            "local_only": local_only,
            "active_skills": [s.model_dump() for s in active_skills],
            "pitfall_warnings": pitfalls,
        }

    async def stream_task(
        self,
        prompt: str,
        mode: str = "auto",
        project_id: str = "global",
        plugin_id: Optional[str] = None,
        skill_ids: Optional[List[str]] = None,
        human_hypothesis: str = "",
        approved_contract: str = "",
        human_initial_judgment: str = "",
        settings_override: Optional[KernelSettings] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Execute a Chat or Swarm task and yield real-time SSE telemetry events."""
        settings = settings_override or load_settings()
        rules = get_rules()
        effective_mode = self._resolve_effective_mode(
            prompt, mode, plugin_id, skill_ids, human_hypothesis, human_initial_judgment
        )
        run_id = f"run-{uuid.uuid4().hex[:8]}"
        t_start = time.perf_counter()
        spent_cny = 0.0
        limit_cny = float(settings.budget_limit_cny)

        # SkillRL hierarchical retrieval (explicit + general + Top-K specialists)
        active_skills: List[SkillPlasmid] = self.skills.select_for_task(
            prompt, explicit_ids=skill_ids, top_k_specialist=2
        )
        if active_skills:
            self.skills.record_outcome([s.id for s in active_skills], "invoked")

        # Hard BBB local_only gate: if ANY active skill declares local_only, block ALL cloud API calls!
        local_only_locked = self.skills.requires_local_only(active_skills)

        # Active Dual-RAG: retrieve top 1~2 relevant historical pitfalls from error_kb.jsonl
        pitfalls = retrieve_pitfall_warnings(prompt, k=2) if effective_mode == "swarm" else []

        # BBB sanitization of user prompt before any cloud usage
        safe_user_prompt, redactions = sanitize_for_cloud(prompt, strict_reject=False)
        shared_ctx = build_cloud_context(project_id=project_id)

        yield {
            "event": "run_start",
            "data": {
                "run_id": run_id,
                "mode": effective_mode,
                "requested_mode": mode,
                "project_id": project_id,
                "plugin_id": plugin_id,
                "local_only_locked": local_only_locked,
                "budget_limit_cny": limit_cny,
                "bbb_redactions": redactions,
                "generation": rules.get("generation", 1),
            },
        }
        if active_skills:
            yield {
                "event": "skills_activated",
                "data": {
                    "local_only_locked": local_only_locked,
                    "skills": [
                        {"id": s.id, "name": s.name, "tier": s.tier, "bbb_scope": s.bbb_scope}
                        for s in active_skills
                    ],
                },
            }
        if pitfalls:
            yield {"event": "pitfall_warnings", "data": {"warnings": pitfalls}}

        yield {
            "event": "ecg_state",
            "data": {
                "state": "active",
                "bpm": 76 if local_only_locked else (78 if effective_mode == "chat" else 88),
                "amplitude": 1.15 if effective_mode == "chat" else 1.28,
                "color": "emerald",
                "label": "BBB 本地纯离线闭环" if local_only_locked else ("轻量对话响应中" if effective_mode == "chat" else "刺激接收 · 蜂群激活"),
            },
        }

        # Build Skill + Active Dual-RAG + Human Hypothesis blackboard context
        blackboard_parts: List[str] = []
        if active_skills:
            sk_lines = [f"- [{s.name} ({s.bbb_scope})]: {s.principle}" for s in active_skills]
            blackboard_parts.append("【已唤醒 Skill 质粒策略】\n" + "\n".join(sk_lines))
        if pitfalls:
            pf_lines = [f"- 避坑警示: {p.get('root_cause', '')}" for p in pitfalls]
            blackboard_parts.append("【Active Dual-RAG 历史避坑警示】\n" + "\n".join(pf_lines))
        if human_hypothesis.strip():
            blackboard_parts.append(f"【主治医师注入假设（最高优先级验证）】\n{human_hypothesis.strip()}")
        blackboard_text = "\n\n".join(blackboard_parts)

        # Stage 1: Local Brain (Apple MLX) -> Contract Lock (or 100% local_only execution)
        contract_text = approved_contract.strip()
        local_degraded = False
        local_error_detail: Optional[str] = None
        local_res: Optional[NodeCallResult] = None

        if local_only_locked:
            # --- HARD BBB LOCAL-ONLY CLOSED LOOP (ZERO CLOUD CALLS) ---
            yield {
                "event": "node_update",
                "data": {"node_id": "local_mlx", "status": "running", "stage": "local_only_closed_loop", "latency_ms": 0, "cost_cny": 0.0},
            }
            local_prompt = f"{blackboard_text}\n\n【人类任务（物理断网本地执行）】\n{prompt}"
            local_res = await self.adapter.call_local_mlx(
                prompt=local_prompt,
                system_prompt="你是 Helix • Luma 本地大脑。当前处于 BBB local_only 物理断网闭环，请直接输出严谨、高提纯的最终答案。",
                settings=settings,
                max_tokens=1400,
            )
            local_degraded = local_res.degraded
            local_error_detail = local_res.error
            yield {
                "event": "node_update",
                "data": {
                    "node_id": "local_mlx",
                    "status": "ok" if local_res.ok else "degraded",
                    "stage": "local_only_closed_loop",
                    "latency_ms": local_res.latency_ms,
                    "cost_cny": 0.0,
                    "error": local_res.error,
                    "note": f"BBB local_only 纯本地完成 ({local_res.model_used or 'MLX'})" if local_res.ok else f"本地 MLX 异常: {local_res.error}",
                },
            }
            final_md = (
                local_res.content
                if local_res.ok
                else (
                    "### 🔒 BBB `local_only` 物理拦截生效（严禁上云）\n\n"
                    "当前挂载/唤醒了声明 `bbb_scope = \"local_only\"` 的私密 Skill 质粒，后端已**代码级阻断所有云端 API 调用**。\n\n"
                    f"> ⚠️ **本地 Apple MLX 真实报错**：`{local_res.error or '未启动'}`\n\n"
                    "请先启动本地 MLX 服务（`http://127.0.0.1:8080/v1`）后重试，或在「Skill 质粒工坊」关闭 `local_only` 质粒。"
                )
            )
            total_ms = int((time.perf_counter() - t_start) * 1000)
            yield {
                "event": "diagnostic",
                "data": {
                    "run_id": run_id,
                    "total_ms": total_ms,
                    "spent_cny": 0.0,
                    "limit_cny": limit_cny,
                    "ok_nodes": 1 if local_res.ok else 0,
                    "total_nodes": 1,
                    "strengths": [
                        "🔒 BBB `local_only` 硬拦截生效：100% 物理断网闭环，零云端 API 请求。",
                        "ATP 预算消耗 ¥0.0000。",
                    ],
                    "weaknesses": [f"本地 MLX 报错：{local_error_detail}"] if local_error_detail else [],
                },
            }
            yield {
                "event": "final_artifact",
                "data": {
                    "run_id": run_id,
                    "mode": "local_only",
                    "title": "本地物理断网闭环成品",
                    "markdown": final_md,
                    "contract": contract_text,
                    "disagreements": [],
                    "active_skill_ids": [s.id for s in active_skills],
                    "edges_used": [{"edge": "local_mlx->local_only", "latency_ms": local_res.latency_ms, "cost_cny": 0.0}],
                    "nodes_used": ["local_mlx"],
                    "spent_cny": 0.0,
                    "total_ms": total_ms,
                    "node_count": 1 if local_res.ok else 0,
                },
            }
            yield {
                "event": "ecg_state",
                "data": {"state": "rest", "bpm": 68, "amplitude": 1.0, "color": "emerald" if local_res.ok else "amber", "label": "本地闭环完成"},
            }
            return

        if effective_mode == "swarm" and not contract_text:
            few_shots = retrieve_few_shot(prompt, k=2)
            few_shot_hint = ""
            if few_shots:
                few_shot_hint = "\n【参考教学病例】\n" + "\n".join(
                    f"- 过往成功案例: {c['messages'][1]['content'][:80]} -> 医嘱: {c.get('physician_note', '高提纯交付')}"
                    for c in few_shots
                )

            yield {
                "event": "node_update",
                "data": {"node_id": "local_mlx", "status": "running", "stage": "contract_lock", "latency_ms": 0, "cost_cny": 0.0},
            }

            contract_prompt = (
                f"请将以下人类任务提炼为简洁清晰的【执行契约】（目标、输入输出边界、验收标准，150字内）：\n"
                f"{prompt}{few_shot_hint}"
            )
            local_res = await self.adapter.call_local_mlx(
                prompt=contract_prompt,
                system_prompt="你是 Helix • Luma 本地大脑，负责 0 成本任务拆解与契约锁定。",
                settings=settings,
            )
            local_degraded = local_res.degraded
            local_error_detail = local_res.error
            contract_text = (
                local_res.content
                if local_res.ok
                else f"任务目标：{safe_user_prompt[:140]}。请给出准确、精炼、结构化的专业解答。"
            )

            yield {
                "event": "node_update",
                "data": {
                    "node_id": "local_mlx",
                    "status": "ok" if local_res.ok else "degraded",
                    "stage": "contract_lock",
                    "latency_ms": local_res.latency_ms,
                    "cost_cny": 0.0,
                    "error": local_res.error,
                    "note": f"MLX 本地契约锁定完成 ({local_res.model_used or 'local'})"
                    if local_res.ok
                    else f"MLX 离线/降级: {local_res.error}",
                },
            }
            yield {
                "event": "synapse_edge",
                "data": {
                    "from": "local_mlx",
                    "to": "contract",
                    "weight": rules.get("synapse_weights", {}).get("local_mlx->contract", 0.92),
                    "active": True,
                },
            }

        # Optional legacy Skill Plugin pre-execution
        plugin_payload: Optional[Dict[str, Any]] = None
        if plugin_id and self.plugins.get(plugin_id):
            try:
                plugin_payload = await self.plugins.execute(
                    plugin_id,
                    {"prompt": safe_user_prompt, "contract": contract_text, "project_id": project_id, "mode": effective_mode},
                )
                yield {"event": "plugin_result", "data": {"plugin_id": plugin_id, "output": plugin_payload}}
            except Exception as exc:
                yield {"event": "plugin_result", "data": {"plugin_id": plugin_id, "error": str(exc)}}

        # Select target cloud nodes from Universal Compute Registry + settings + rules
        pruned = set(rules.get("pruned_nodes", []))
        default_nodes: List[str] = rules.get("routing", {}).get("default_swarm_nodes", ["deepseek", "mimo", "kimi"])
        reg_cloud_ids = [n.id for n in list_registry_nodes() if n.provider_type != "mlx_local"]

        active_cloud_nodes = [
            n
            for n in default_nodes
            if settings.enabled_nodes.get(n, False) and n not in pruned and n != "local_mlx"
        ]
        for cid in reg_cloud_ids:
            if cid not in active_cloud_nodes and cid not in pruned and settings.enabled_nodes.get(cid, False):
                if len(active_cloud_nodes) < 3:
                    active_cloud_nodes.append(cid)

        if effective_mode == "chat":
            active_cloud_nodes = active_cloud_nodes[:1]
        if not active_cloud_nodes:
            active_cloud_nodes = [
                n for n, on in settings.enabled_nodes.items() if on and n != "local_mlx" and n not in pruned
            ][: (1 if effective_mode == "chat" else 3)]

        # Stage 2: Dynamic 2x2 Organization Primitives + Hard Budget Fuse
        cloud_results: List[NodeCallResult] = []
        edges_used: List[Dict[str, Any]] = []
        formation_trace: List[Dict[str, Any]] = []
        textual_gradient = ""
        fuse_tripped_msg: Optional[str] = None
        slow_nodes: List[str] = []
        slow_threshold = int(rules.get("routing", {}).get("slow_node_threshold_ms", 4500))

        # Clean cloud prompts (ZERO internal architecture jargon like BBB/single-slide/budget!)
        safe_blackboard, _ = sanitize_for_cloud(blackboard_text, strict_reject=False)
        compressed_blackboard = await propagate_forward_compress(safe_blackboard, self.adapter, settings)
        if effective_mode == "chat":
            cloud_system = (
                "你是一位简洁、自然、友善的智能助手。请用自然语言直接回复用户。"
                + (f"\n{shared_ctx}" if shared_ctx else "")
                + (f"\n{compressed_blackboard}" if compressed_blackboard else "")
            )
            cloud_prompt = safe_user_prompt
            formation_plan = {
                "source": "chat_direct",
                "rationale": "轻量对话直连单节点",
                "steps": [{"primitive": "SOLO", "nodes": active_cloud_nodes[:1], "goal": "自然语言直接回复"}],
            }
        else:
            cloud_system = (
                "你是专业协作助手。请给出准确、精炼、结构化的高质量解答；"
                "若存在证据缺口、混杂偏倚或反例，必须直白指出，切勿迎合。"
                + (f"\n{shared_ctx}" if shared_ctx else "")
                + (f"\n{compressed_blackboard}" if compressed_blackboard else "")
            )
            safe_contract, _ = sanitize_for_cloud(contract_text, strict_reject=False)
            cloud_prompt = (f"{safe_contract}\n\n" if safe_contract else "") + safe_user_prompt

            playbook_hints = retrieve_playbook_hints(prompt, k=2)
            formation_plan = await plan_dynamic_formation(
                prompt=prompt,
                available_cloud_nodes=active_cloud_nodes,
                adapter=self.adapter,
                settings=settings,
                playbook_hints=playbook_hints,
            )

        yield {"event": "formation_plan", "data": formation_plan}

        try:
            for step_idx, step in enumerate(formation_plan.get("steps", [])[:3], start=1):
                self.check_budget_fuse(spent_cny, limit_cny)
                prim = str(step.get("primitive", "BLIND_PARALLEL")).upper()
                step_nodes = list(step.get("nodes") or active_cloud_nodes)
                step_goal = str(step.get("goal") or prim)
                step_t0 = time.perf_counter()

                for nid in step_nodes:
                    yield {
                        "event": "node_update",
                        "data": {"node_id": nid, "status": "running", "stage": prim.lower(), "latency_ms": 0, "cost_cny": 0.0},
                    }
                    yield {
                        "event": "synapse_edge",
                        "data": {
                            "from": "contract",
                            "to": nid,
                            "weight": rules.get("synapse_weights", {}).get(f"contract->{nid}", 0.8),
                            "active": True,
                        },
                    }

                step_results: List[NodeCallResult] = []
                if prim == "SOLO":
                    step_results = await run_solo(step_nodes[0], cloud_prompt, cloud_system, self.adapter, settings)
                elif prim == "BLIND_PARALLEL":
                    step_results = await run_blind_parallel(step_nodes, cloud_prompt, cloud_system, self.adapter, settings)
                elif prim == "ADVERSARIAL_CRITIQUE":
                    valid_prev = [r for r in cloud_results if r.ok and r.content.strip()]
                    candidate = max(valid_prev, key=lambda r: len(r.content)).content if valid_prev else cloud_prompt
                    critic_res = await run_adversarial_critique(
                        step_nodes[0], safe_user_prompt, candidate, self.adapter, settings
                    )
                    step_results = [critic_res]
                    if critic_res.ok and critic_res.content:
                        textual_gradient = await propagate_backward_gradient(critic_res.content, self.adapter, settings)
                elif prim == "MINIONS_FUNNEL":
                    funnel_res = await run_minions_funnel_step(safe_user_prompt, self.adapter, settings)
                    if funnel_res.ok and funnel_res.content:
                        cloud_prompt = f"前向脱水要点：\n{funnel_res.content}\n\n原始问题：\n{safe_user_prompt}"
                    step_results = [funnel_res]
                else:
                    step_results = await run_blind_parallel(step_nodes, cloud_prompt, cloud_system, self.adapter, settings)

                step_node_timings: List[Dict[str, Any]] = []
                for res in step_results:
                    if res.node_id != "local_mlx":
                        cloud_results.append(res)
                    spent_cny = round(spent_cny + res.cost_cny, 6)
                    step_node_timings.append(
                        {"node_id": res.node_id, "latency_ms": res.latency_ms, "ok": res.ok, "cost_cny": res.cost_cny}
                    )

                    edge_key = f"local_mlx->{res.node_id}"
                    edges_used.append({"edge": edge_key, "latency_ms": res.latency_ms, "cost_cny": res.cost_cny})
                    record_edge_telemetry(
                        edge_key=edge_key,
                        latency_ms=res.latency_ms,
                        cost_rmb=res.cost_cny,
                        pass_score=None,
                        lambda_cost=settings.lambda_cost,
                    )

                    is_slow = res.latency_ms >= slow_threshold or (res.degraded and "超时" in (res.error or ""))
                    if is_slow:
                        slow_nodes.append(res.node_id)

                    node_status = "slow" if is_slow else ("ok" if res.ok else "error")
                    yield {
                        "event": "node_update",
                        "data": {
                            "node_id": res.node_id,
                            "status": node_status,
                            "stage": prim.lower(),
                            "latency_ms": res.latency_ms,
                            "cost_cny": res.cost_cny,
                            "tokens_est": res.tokens_est,
                            "error": res.error,
                        },
                    }
                    yield {
                        "event": "budget_update",
                        "data": {
                            "spent_cny": spent_cny,
                            "limit_cny": limit_cny,
                            "ratio": min(1.0, spent_cny / max(limit_cny, 1e-6)),
                        },
                    }
                    if is_slow:
                        yield {
                            "event": "ecg_state",
                            "data": {
                                "state": "slow",
                                "bpm": 96,
                                "amplitude": 1.15,
                                "color": "amber",
                                "label": f"木桶慢节点: {self.adapter.get_display_name(res.node_id)}",
                            },
                        }

                formation_trace.append(
                    {
                        "step": step_idx,
                        "primitive": prim,
                        "goal": step_goal,
                        "wall_ms": int((time.perf_counter() - step_t0) * 1000),
                        "nodes": step_node_timings,
                    }
                )
                self.check_budget_fuse(spent_cny, limit_cny)

        except BudgetFuseTripped as fuse_exc:
            fuse_tripped_msg = str(fuse_exc)
            yield {
                "event": "ecg_state",
                "data": {
                    "state": "alarm",
                    "bpm": 124,
                    "amplitude": 1.45,
                    "color": "coral",
                    "label": "ATP 硬熔断触发",
                },
            }
            yield {
                "event": "fuse_tripped",
                "data": {"message": fuse_tripped_msg, "spent_cny": spent_cny, "limit_cny": limit_cny},
            }

        # Stage 3: Disagreement-First Detection + Single-Slide Synthesis
        yield {"event": "synapse_edge", "data": {"from": "cloud", "to": "verify", "weight": 0.95, "active": True}}

        disagreements = detect_disagreements(cloud_results, self.adapter) if effective_mode == "swarm" else []
        final_markdown = self._synthesize_single_slide(
            prompt=prompt,
            mode=effective_mode,
            contract=contract_text,
            cloud_results=cloud_results,
            plugin_payload=plugin_payload,
            fuse_tripped_msg=fuse_tripped_msg,
            bbb_redactions=redactions,
            local_degraded=local_degraded,
            local_error_detail=local_error_detail,
            active_skills=active_skills,
            pitfalls=pitfalls,
        )
        if textual_gradient:
            final_markdown += f"\n\n#### 🔬 对抗挑刺文本梯度\n> {textual_gradient}"

        growth_logged = False
        if human_initial_judgment.strip():
            delta_note = (
                f"蜂群检测到 {len(disagreements)} 处实质分歧，请对照核查是否存在模型幻觉或自身假设偏倚。"
                if disagreements
                else "蜂群结论与主治医师初判已并列留档，建议标记 👍/👎 完成双向校准。"
            )
            append_human_growth_log(
                prompt=prompt,
                human_hypothesis=human_initial_judgment,
                swarm_summary=final_markdown[:260],
                cognitive_delta=delta_note,
            )
            growth_logged = True

        total_ms = int((time.perf_counter() - t_start) * 1000)
        ok_count = sum(1 for r in cloud_results if r.ok)

        # Stage 4: Diagnostic Health Checkup
        strengths: List[str] = []
        weaknesses: List[str] = []
        if redactions > 0:
            strengths.append(f"血脑屏障（BBB）成功脱敏拦截 {redactions} 处私密指纹，零私密数据出境。")
        else:
            strengths.append("血脑屏障全程锁定，云端请求仅携带脱敏共享上下文。")
        if formation_trace:
            chain_str = " → ".join(f"{s['primitive']}({s['wall_ms']}ms)" for s in formation_trace)
            strengths.append(f"动态 2×2 阵型执行：{chain_str}。")
        if active_skills:
            strengths.append(f"SkillRL 自动唤醒 {len(active_skills)} 颗质粒：{', '.join(s.name for s in active_skills)}。")
        if pitfalls:
            strengths.append(f"Active Dual-RAG 已注入 {len(pitfalls)} 条历史避坑警示。")
        if not fuse_tripped_msg:
            strengths.append(f"ATP 预算受控：本次消耗 ¥{spent_cny:.4f} / ¥{limit_cny:.3f}。")

        if local_degraded:
            weaknesses.append(f"本地 Apple MLX 异常/离线：{local_error_detail or '127.0.0.1:8080 不可达'}，已平滑降级。")
        if slow_nodes:
            weaknesses.append(f"检测到木桶耗时慢节点：{', '.join(slow_nodes)}，建议在突触图谱中修剪或替换。")
        if fuse_tripped_msg:
            weaknesses.append(fuse_tripped_msg)

        proposal_created = None
        if slow_nodes:
            slowest = slow_nodes[0]
            proposal_created = create_proposal(
                title=f"修剪慢节点 {self.adapter.get_display_name(slowest)}",
                rationale=f"在任务 {run_id} 中节点 {slowest} 响应偏慢成为木桶短板，建议降低其突触权重并移出默认并发组。",
                patch={"prune_node": slowest},
                source="system_diagnostic",
                project_id=project_id,
            )
            yield {"event": "proposal_created", "data": proposal_created}

        yield {
            "event": "diagnostic",
            "data": {
                "run_id": run_id,
                "total_ms": total_ms,
                "spent_cny": spent_cny,
                "limit_cny": limit_cny,
                "ok_nodes": ok_count,
                "total_nodes": len(active_cloud_nodes),
                "formation_trace": formation_trace,
                "strengths": strengths,
                "weaknesses": weaknesses,
                "proposal_id": proposal_created["id"] if proposal_created else None,
            },
        }

        yield {
            "event": "final_artifact",
            "data": {
                "run_id": run_id,
                "mode": effective_mode,
                "title": "载玻片提纯成品" if effective_mode == "swarm" else "极简对话回复",
                "markdown": final_markdown,
                "contract": contract_text,
                "plugin_view": plugin_payload,
                "disagreements": disagreements,
                "formation": formation_trace,
                "textual_gradient": textual_gradient,
                "active_skill_ids": [s.id for s in active_skills],
                "pitfall_warnings": pitfalls,
                "edges_used": edges_used,
                "nodes_used": [r.node_id for r in cloud_results],
                "growth_logged": growth_logged,
                "spent_cny": spent_cny,
                "total_ms": total_ms,
                "node_count": ok_count,
            },
        }

        if not fuse_tripped_msg:
            yield {
                "event": "ecg_state",
                "data": {"state": "rest", "bpm": 68, "amplitude": 1.0, "color": "emerald", "label": "窦性平稳 · 交付完成"},
            }

    def _synthesize_single_slide(
        self,
        prompt: str,
        mode: str,
        contract: str,
        cloud_results: List[NodeCallResult],
        plugin_payload: Optional[Dict[str, Any]],
        fuse_tripped_msg: Optional[str],
        bbb_redactions: int,
        local_degraded: bool,
        local_error_detail: Optional[str] = None,
        active_skills: Optional[List[SkillPlasmid]] = None,
        pitfalls: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Purify multi-node outputs into ONE clean deliverable."""
        parts: List[str] = []

        if fuse_tripped_msg:
            parts.append(f"> ⚠️ **物理熔断保护已触发**：{fuse_tripped_msg}\n")

        if plugin_payload and plugin_payload.get("slide_markdown"):
            parts.append(str(plugin_payload["slide_markdown"]))

        valid = [r for r in cloud_results if r.ok and r.content.strip()]
        if valid:
            primary = max(valid, key=lambda r: len(r.content))
            if mode == "chat" or len(valid) == 1:
                parts.append(primary.content.strip())
            else:
                parts.append(f"### 提纯交付方案\n\n{primary.content.strip()}")
                peer_notes = []
                for peer in valid:
                    if peer.node_id == primary.node_id:
                        continue
                    first_line = next(
                        (ln.strip() for ln in peer.content.splitlines() if ln.strip() and not ln.startswith("[")),
                        peer.content.strip()[:120],
                    )
                    label = self.adapter.get_display_name(peer.node_id)
                    peer_notes.append(f"- **{label} 协同校验**：{first_line[:160]}")
                if peer_notes:
                    parts.append("\n#### 蜂群交叉验证要点\n" + "\n".join(peer_notes))
        else:
            parts.append(
                f"### 本地确定性降级交付\n\n未能获取云端节点响应，已依据锁定契约生成基线结论：\n\n{contract}"
            )

        footnotes: List[str] = []
        if bbb_redactions > 0:
            footnotes.append(f"🛡️ BBB 已自动脱敏 {bbb_redactions} 处私密信息")
        if active_skills:
            footnotes.append(f"🧬 Skill 质粒：{' / '.join(s.name for s in active_skills)}")
        if pitfalls:
            footnotes.append(f"⚠️ 已注入 {len(pitfalls)} 条历史避坑警示")
        if local_degraded:
            footnotes.append(f"⚡ 本地 MLX 离线降级（{local_error_detail or '127.0.0.1:8080 未响应'}）")
        if footnotes:
            parts.append("\n---\n" + " · ".join(footnotes))

        return "\n\n".join(parts)
