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
import re
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from kernel.billing import get_session_spent_cny, record_billing_entry
from kernel.brain_topology import load_brain_topology_config, plan_brain_topology
from kernel.config import KernelSettings, load_settings
from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult, is_valid_model_text
from kernel.dual_evolution import record_conductor_sample, record_worker_distillation_sample
from kernel.evolution import (
    append_human_growth_log,
    create_proposal,
    get_rules,
    record_edge_telemetry,
    retrieve_few_shot,
    retrieve_pitfall_warnings,
    retrieve_playbook_hints,
)
from kernel.dual_evolution import build_experience_hints_block
from kernel.extensions import ExtensionBus
from kernel.memory import build_cloud_context, sanitize_for_cloud, update_grand_score_incremental
from kernel.multimodal import prepare_multimodal_context
from kernel.notebook import archive_attachment_for_context, build_notebook_grounded_context
from kernel.orchestrator import (
    is_flagship_cloud_node,
    is_strong_cloud_delivery_node,
    plan_dynamic_formation,
    propagate_backward_gradient,
    propagate_forward_compress,
    run_adversarial_critique,
    run_blind_parallel,
    run_discussion_parallel,
    run_isolated_parallel,
    run_local_distill,
    run_minions_funnel_step,
    run_solo,
    sanitize_parallel_layer_nodes,
    should_bypass_local_post_processing,
)
from kernel.orders import (
    build_dual_layer_orders_injection,
    build_local_ward_status_summary,
    merge_active_order_directives,
)
from kernel.pacemaker_rl import maybe_apply_epsilon_exploration, record_pacemaker_episode
from kernel.plugin_loader import PluginRegistry
from kernel.registry import is_local_mlx_node, list_registry_nodes
from kernel.sessions import (
    SLIDING_WINDOW_TURNS,
    SessionMemoryStore,
    fold_long_code_blocks_for_memory,
)
from kernel.skill_plasmids import SkillPlasmid, SkillPlasmidWorkshop
from kernel.synaptic_evolution import (
    POOL_LABELS,
    classify_neuromodulator_pool,
    classify_task_signature,
    detect_implicit_pain_signals,
    get_pool_weights,
    list_available_rhythms,
    load_synaptic_weights,
    lookup_spinal_reflex,
    run_fast_loop_tuning,
)
from kernel.synaptic_field import SynapticConcentrationDish
from kernel.synaptic_kernel import (
    assess_objective_complexity,
    parse_cortex_blueprint_json,
    select_lightweight_cloud_cortex,
)


class BudgetFuseTripped(RuntimeError):
    """Raised when ATP spend reaches or exceeds the hard BUDGET_LIMIT."""

    def __init__(self, spent_cny: float, limit_cny: float) -> None:
        self.spent_cny = spent_cny
        self.limit_cny = limit_cny
        super().__init__(
            f"物理保险丝熔断：当前轮次 ATP 消耗 ¥{spent_cny:.4f} 已触发单次硬熔断红线 ¥{limit_cny:.4f}，已立即切断后续云端调用。"
        )


_CASUAL_GREETINGS = frozenset({
    "你好", "您好", "嗨", "哈喽", "在吗", "在么", "hi", "hello", "hey",
    "早上好", "中午好", "下午好", "晚上好", "谢谢", "感谢", "你是谁", "测试", "test", "ping",
})


def is_internal_triage_json(text: str) -> bool:
    """Detect internal routing/triage JSON blobs (e.g. 【意图分诊】【路由决策】) that must NEVER leak as user prose."""
    raw = str(text or "").strip()
    if not raw:
        return False
    triage_markers = ("【意图分诊】", "【路由决策】", "【分诊结果】", "【任务路由】", "\"routing_decision\"", "\"thalamus_confidence\"")
    if any(m in raw for m in triage_markers):
        return True
    stripped = raw
    m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", stripped, flags=re.IGNORECASE)
    if m:
        stripped = m.group(1).strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        low = stripped.lower()
        internal_keys = (
            "\"route\"", "\"intent\"", "\"actions\"", "\"spawn_bees\"",
            "\"tracks\"", "\"selected_rhythm\"", "\"primitive\"", "\"steps\"",
            "\"complexity\"", "\"triage\"",
        )
        if sum(1 for k in internal_keys if k in low) >= 2:
            return True
    return False


_LEGACY_SHELL_SECTION_RE = re.compile(
    r"(?:\n|^)\s*#{1,4}\s*(?:蜂群交叉验证要点|💬\s*共享黑板讨论汇总(?:（[^）]*）)?|🔬\s*对抗挑刺文本梯度)[\s\S]*$",
    re.MULTILINE,
)
_LEGACY_SHELL_HEADING_RE = re.compile(
    r"^\s*#{1,4}\s*(?:⚗️\s*|💬\s*|🔬\s*)?(?:提纯交付方案|本地蒸馏提纯交付|本地蒸馏提纯|本地确定性降级交付)\s*\n+",
    re.MULTILINE,
)
_LOCAL_DISTILL_OFFLINE_TAIL_RE = re.compile(
    r"\n*---\s*\n+\*（本地蒸馏节点\s*`?[^）\n]+`?\s*暂离线[^）\n]*）\*\s*$",
    re.MULTILINE,
)
_INTERNAL_PEER_CHATTER_LINE_RE = re.compile(
    r"^\s*(?:>?\s*)?(?:"
    r"(?:我已?|已)收到同伴[\s\S]{0,160}|"
    r"针对同伴首轮(?:的笔误|的观点|初稿)[\s\S]{0,160}|"
    r"同伴(?:首轮|节点|初稿|回答|输出)?(?:存在|有|的笔误|的分诊|的漏洞)[\s\S]{0,160}|"
    r"(?:根据|综合|吸收)?上游(?:节点|专家|初稿)(?:\s*\[?[a-zA-Z0-9_.-]+\]?)?(?:的(?:分诊|笔误|漏洞|初稿|输出))[\s\S]{0,160}|"
    r"初稿第\s*\d+\s*点(?:存在)?漏洞[\s\S]{0,160}|"
    r"【(?:意图分诊|路由决策|分诊结果|本地校验|内部评审)】[\s\S]{0,180}"
    r")$",
    re.MULTILINE,
)


_LEGACY_PLUGIN_BLOCK_RE = re.compile(
    r"(?:^|\n)(?:#{1,6}\s*)?🧬\s*契约写码插件\s*[·・\-]\s*接口边界已锁定[^\n]*(?:\n[ \t]*[-*•]\s*(?:\*\*)?(?:任务刺激|锁定契约|联调自检)[^\n]*){0,5}",
    re.MULTILINE,
)


def _normalize_markdown_headings(text: str) -> str:
    """Ensure Markdown `#`..`####` headings outside fenced code blocks are separated as proper blocks."""
    lines = text.splitlines()
    out: List[str] = []
    in_fence = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence:
            m_h = re.match(r"^(#{1,6})\s*(\S.*)$", stripped)
            if m_h:
                if out and out[-1].strip() != "":
                    out.append("")
                out.append(f"{m_h.group(1)} {m_h.group(2)}")
                continue
        out.append(line)
    return "\n".join(out)


def sanitize_final_deliverable(text: str) -> Tuple[str, List[str]]:
    """Strip legacy concatenated shell headers/footers, leaked plugin blocks, and internal swarm peer-chatter lines
    from final user-facing content, and normalize Markdown heading spacing.

    Returns `(clean_markdown, extracted_internal_notes)` so internal collaboration notes can be
    routed into the collapsible Synaptic ECG panel instead of leaking into the user answer body.
    """
    raw = str(text or "").strip()
    if not raw:
        return "", []
    internal_notes: List[str] = []

    # 0. Strip leaked plugin blocks (e.g. 🧬 契约写码插件 · 接口边界已锁定) so they never pollute body or history
    if _LEGACY_PLUGIN_BLOCK_RE.search(raw):
        internal_notes.append("插件内部验收卡片已隔离至突触心电图")
        raw = _LEGACY_PLUGIN_BLOCK_RE.sub("\n", raw).strip()

    # 1. Cut legacy trailing sections (蜂群交叉验证要点 / 共享黑板讨论汇总 / 对抗挑刺文本梯度)
    m_sec = _LEGACY_SHELL_SECTION_RE.search(raw)
    if m_sec:
        clipped = m_sec.group(0).strip()
        if clipped:
            internal_notes.append(f"已收纳内部交叉验证段落（{len(clipped)} 字）")
        raw = raw[: m_sec.start()].strip()

    # 2. Strip legacy opening shell titles (### 提纯交付方案 / ### ⚗️ 本地蒸馏提纯交付)
    raw = _LEGACY_SHELL_HEADING_RE.sub("", raw).strip()

    # 3. Strip legacy local-distill offline tail notice
    m_tail = _LOCAL_DISTILL_OFFLINE_TAIL_RE.search(raw)
    if m_tail:
        internal_notes.append("本地蒸馏离线尾注已收纳至心电图")
        raw = raw[: m_tail.start()].strip()

    # 4. Filter standalone internal swarm peer-chatter lines (NEVER touch lines inside fenced code blocks!)
    out_lines: List[str] = []
    in_fence = False
    for line in raw.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out_lines.append(line)
            continue
        if not in_fence and _INTERNAL_PEER_CHATTER_LINE_RE.match(line.strip()):
            internal_notes.append(f"内部协作台词已隔离：{line.strip()[:80]}")
            continue
        out_lines.append(line)

    cleaned = "\n".join(out_lines).strip()
    cleaned = _normalize_markdown_headings(cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not is_valid_model_text(cleaned):
        return "", internal_notes
    return cleaned, internal_notes


_EXCERPT_BOILERPLATE_PREFIXES = (
    "好的", "当然", "没问题", "很高兴", "您好", "你好", "以下", "下面", "针对", "根据",
    "作为", "收到", "明白", "明白您", "非常感谢", "感谢您", "这是", "这里",
    "sure", "certainly", "here is", "here are", "below is", "as an ai", "thank you",
)


def _extract_substantive_excerpt(content: str, max_chars: int = 160) -> str:
    """Return the first genuinely substantive argument line, skipping headings, fences, and pleasantries."""
    in_code = False
    fallback = ""
    for raw_ln in (content or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if ln.startswith(("#", "---", "***", "___", "|", ">", "[")):
            continue
        # Strip leading list bullets / numbering
        clean = re.sub(r"^([-*•·]|\d+[.)、])\s*", "", ln).strip()
        clean = re.sub(r"^\*\*(.+?)\*\*[:：]?\s*", r"\1：", clean).strip()
        if len(clean) < 10:
            continue
        if not fallback:
            fallback = clean
        low = clean.lower()
        if any(low.startswith(p) for p in _EXCERPT_BOILERPLATE_PREFIXES) and len(clean) < 48:
            continue
        return clean[:max_chars]
    if fallback:
        return fallback[:max_chars]
    flat = " ".join((content or "").split())
    return flat[:max_chars]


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
        sessions: Optional[SessionMemoryStore] = None,
        extensions: Optional[ExtensionBus] = None,
    ) -> None:
        self.adapter = adapter
        self.plugins = plugins
        self.skills = skills or SkillPlasmidWorkshop()
        self.sessions = sessions or SessionMemoryStore()
        self.extensions = extensions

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
        has_notebook_sources: bool = False,
        has_attachments: bool = False,
        order_directives: Optional[Dict[str, Any]] = None,
        active_rhythm: str = "",
    ) -> str:
        """Synaptic Microkernel Fast-Path Triage:
        - Casual greetings & simple `quick_qa` (快反节律) queries ALWAYS take single-node fast direct output (`chat`),
          even when standing orders or notebook sources exist (preventing legacy 2-layer DAG hijacking).
        - Only trigger swarm deliberation when attachments/complex multi-source tasks or explicit critique/code triggers apply.
        """
        text = (prompt or "").strip()
        lower = text.lower()
        cleaned_greeting = lower.rstrip("！!？?。. ~～呀啊呢吗吧")

        # 1) Pure greetings / ping ALWAYS route to single-node fast direct reply (unless user explicitly locked swarm + no greeting)
        if requested_mode != "swarm" and (cleaned_greeting in _CASUAL_GREETINGS or (len(cleaned_greeting) <= 8 and any(cleaned_greeting.startswith(g) for g in ("你好", "您好", "在吗", "hi ", "hello ")))):
            return "chat"

        if requested_mode in ("chat", "swarm"):
            return requested_mode
        if plugin_id or skill_ids or human_hypothesis.strip() or human_initial_judgment.strip():
            return "swarm"

        explicit_swarm_triggers = (
            # Explicit adversarial review / multi-perspective consultation triggers
            "挑刺", "会诊", "审稿", "多视角", "多模型", "并发", "辩论", "盲跑", "复核", "找茬",
            "交叉验证", "对抗", "群策", "委员会", "头脑风暴", "各抒己见",
            "swarm", "critique", "debate", "council", "peer review", "multi-model", "cross-check",
            # Complex mechanism review & long literature analysis triggers
            "多源", "跨文档", "长文整合", "系统架构", "全面重构", "文献综述", "深度综述", "文献分析",
            "长文献", "循证", "分子机制", "病理生理", "机制审稿", "样本量", "rct", "混杂偏倚", "meta分析",
            # Live Canvas / single-file HTML / interactive code generation triggers
            "live canvas", "canvas", "单文件html", "单文件代码", "单文件应用", "网页应用", "交互演示",
            "仪表盘", "dashboard", "前端页面", "svg动画", "three.js", "echarts",
        )
        has_explicit_swarm = any(k in lower for k in explicit_swarm_triggers)

        # 2) Fast-path alignment: when active rhythm is `quick_qa` (快反节律) and prompt is short without attachments/explicit triggers -> single-node direct!
        if active_rhythm == "quick_qa" and not has_attachments and not has_explicit_swarm and len(text) <= 80:
            return "chat"

        dirs = order_directives or {}
        if (
            dirs.get("require_critique")
            or dirs.get("force_hybrid_local_cloud")
            or dirs.get("prefer_discussion")
            or dirs.get("prefer_isolated")
        ):
            return "swarm"

        if has_notebook_sources or has_attachments:
            return "swarm"

        if has_explicit_swarm:
            return "swarm"

        # Only very long multi-part complex briefs trigger swarm automatically
        if len(text) >= 240:
            return "swarm"

        return "chat"

    async def plan_steering_contract(
        self,
        prompt: str,
        skill_ids: Optional[List[str]] = None,
        settings_override: Optional[KernelSettings] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Mid-Flight Human Steering preview: lock contract, wake up Skills & pitfalls BEFORE cloud calls."""
        settings = settings_override or load_settings()
        active_skills = self.skills.select_for_task(prompt, explicit_ids=skill_ids, top_k_specialist=2)
        local_only = self.skills.requires_local_only(active_skills)
        pitfalls = retrieve_pitfall_warnings(prompt, k=2)

        rolling_summary = ""
        history_messages: List[Dict[str, str]] = []
        if session_id and session_id.strip():
            wm = self.sessions.get_working_memory(session_id.strip(), window_turns=SLIDING_WINDOW_TURNS)
            rolling_summary = wm["rolling_summary"]
            for t in wm["recent_turns"]:
                if t.get("user_message"):
                    history_messages.append({"role": "user", "content": str(t["user_message"])})
                if t.get("assistant_answer"):
                    history_messages.append({"role": "assistant", "content": str(t["assistant_answer"])})

        active_orders, _order_dirs, orders_block = merge_active_order_directives(
            project_id="global",
            session_id=session_id.strip() if session_id and session_id.strip() else None,
        )
        sys_prompt = "你是 Kanade（奏）本地流动大脑，负责任务拆解与核心契约锁定。"
        if orders_block:
            sys_prompt += f"\n\n{orders_block}"
        if rolling_summary:
            sys_prompt += f"\n\n【更早对话滚动摘要】\n{rolling_summary}"

        call_kwargs: Dict[str, Any] = {}
        if history_messages:
            call_kwargs["history_messages"] = history_messages

        local_res = await self.adapter.call_local_mlx(
            prompt=f"请将以下任务拆解为 3 步执行计划与验收边界（150字内）：\n{prompt}",
            system_prompt=sys_prompt,
            settings=settings,
            **call_kwargs,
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
        session_id: Optional[str] = None,
        attachment_ids: Optional[List[str]] = None,
        mounted_project_ids: Optional[List[str]] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Execute a Chat or Swarm task and yield real-time SSE telemetry events."""
        settings = settings_override or load_settings()
        rules = get_rules()
        effective_mode = self._resolve_effective_mode(
            prompt, mode, plugin_id, skill_ids, human_hypothesis, human_initial_judgment
        )
        if attachment_ids and mode == "auto":
            effective_mode = "swarm"
        run_id = f"run-{uuid.uuid4().hex[:8]}"
        # Strict per-turn isolation: cost, token count, and timer ALWAYS start from 0 for every new turn
        spent_cny = 0.0
        turn_tokens = 0
        limit_cny = float(settings.budget_limit_cny)

        # Two-Tier Working Memory (Sliding Window <=6 turns + Async <=200-char Rolling Summary)
        persistent_session_id = (session_id or "").strip()
        prior_session_spent = get_session_spent_cny(persistent_session_id) if persistent_session_id else 0.0
        recent_turns: List[Dict[str, Any]] = []
        rolling_summary = ""
        total_history_turns = 0

        if persistent_session_id:
            self.sessions.ensure_session(persistent_session_id, project_id=project_id)
            await self.sessions.await_pending_compression(persistent_session_id, timeout=3.0)
            wm = self.sessions.get_working_memory(persistent_session_id, window_turns=SLIDING_WINDOW_TURNS)
            if wm["unsummarized_older_turns"]:
                await self.sessions.compress_if_needed(
                    session_id=persistent_session_id,
                    adapter=self.adapter,
                    settings=settings,
                    window_turns=SLIDING_WINDOW_TURNS,
                )
                wm = self.sessions.get_working_memory(persistent_session_id, window_turns=SLIDING_WINDOW_TURNS)
            recent_turns = wm["recent_turns"]
            rolling_summary = wm["rolling_summary"]
            total_history_turns = wm["total_turns"]

        # Anchor turn wall-clock timer AFTER awaiting prior-turn background compression
        t_start = time.perf_counter()

        history_turns_loaded = len(recent_turns)
        has_rolling_summary = bool(rolling_summary.strip())
        if has_rolling_summary:
            working_memory_label = (
                f"已载入历史记忆：{history_turns_loaded} 轮（+ 滚动摘要 {len(rolling_summary)} 字，累计 {total_history_turns} 轮）"
            )
        else:
            working_memory_label = f"已载入历史记忆：{history_turns_loaded} 轮"

        local_history_messages: List[Dict[str, str]] = []
        cloud_history_messages: List[Dict[str, str]] = []
        history_redactions = 0
        for turn in recent_turns:
            u_raw = str(turn.get("user_message", "")).strip()
            a_raw = str(turn.get("assistant_answer", "")).strip()
            if u_raw:
                local_history_messages.append({"role": "user", "content": u_raw})
                u_safe, r_u = sanitize_for_cloud(u_raw, strict_reject=False)
                history_redactions += r_u
                cloud_history_messages.append({"role": "user", "content": u_safe})
            if a_raw:
                # Scrub any legacy plugin blocks / internal chatter from historical turns before folding
                a_clean, _ = sanitize_final_deliverable(a_raw)
                # Fold >40-line HTML/SVG/code blocks in history into compact summaries unless user asks to edit that code
                a_folded = fold_long_code_blocks_for_memory(a_clean or a_raw, current_prompt=prompt)
                local_history_messages.append({"role": "assistant", "content": a_folded})
                a_safe, r_a = sanitize_for_cloud(a_folded, strict_reject=False)
                history_redactions += r_a
                cloud_history_messages.append({"role": "assistant", "content": a_safe})

        safe_rolling_summary, summary_redactions = sanitize_for_cloud(rolling_summary, strict_reject=False)

        # SkillRL hierarchical retrieval (explicit + general + Top-K specialists)
        active_skills: List[SkillPlasmid] = self.skills.select_for_task(
            prompt, explicit_ids=skill_ids, top_k_specialist=2
        )
        if active_skills:
            self.skills.record_outcome([s.id for s in active_skills], "invoked")

        # Hard BBB local_only gate: active skill OR any enabled local_only Notebook/session/mounted source blocks ALL cloud calls!
        notebook_ctx = build_notebook_grounded_context(
            project_id=project_id,
            query=prompt,
            max_chars=24000,
            session_id=persistent_session_id or None,
            mounted_project_ids=mounted_project_ids,
        )
        notebook_text = str(notebook_ctx.get("context_text") or "")
        notebook_sources_used = list(notebook_ctx.get("sources_used") or [])
        local_only_locked = self.skills.requires_local_only(active_skills) or bool(
            notebook_ctx.get("requires_local_only")
        )

        # Dual-Layer Human Orders: top-pin ALL orders to thalamus, and quality/format/redline orders to EVERY bee!
        active_orders, order_directives, orders_block, bee_orders_block = build_dual_layer_orders_injection(
            project_id=project_id,
            session_id=persistent_session_id or None,
        )
        available_rhythms = list_available_rhythms()
        default_rhythm = classify_neuromodulator_pool(prompt)
        hook_rhythm = self.plugins.dispatch_before_rhythm_select(
            project_id=project_id,
            user_prompt=prompt,
            default_rhythm=default_rhythm,
            available_rhythms=available_rhythms,
        )
        active_pool = (
            str(hook_rhythm.get("selected_rhythm") or default_rhythm)
            if isinstance(hook_rhythm, dict)
            else default_rhythm
        )
        pool_weights = get_pool_weights(active_pool)
        rhythm_decision: Dict[str, Any] = {
            "rhythm_id": active_pool,
            "display_name": str(pool_weights.get("label") or POOL_LABELS.get(active_pool, active_pool)),
            "color_hex": str(pool_weights.get("color_hex") or "#3E8E7E"),
            "default_rhythm": default_rhythm,
            "confidence": float(hook_rhythm.get("confidence", 0.85)) if isinstance(hook_rhythm, dict) else 0.85,
            "reason": str(hook_rhythm.get("reason") or "") if isinstance(hook_rhythm, dict) else "",
            "is_cross_rhythm": bool(hook_rhythm.get("is_cross_rhythm", False)) if isinstance(hook_rhythm, dict) else False,
            "plugin_active": isinstance(hook_rhythm, dict),
        }
        turn_dish = SynapticConcentrationDish(
            lam=float(pool_weights["lambda"]),
            alpha=float(pool_weights["alpha"]),
            alpha_cross_vendor=float(pool_weights["alpha_cross_vendor"]),
            alpha_same_model=float(pool_weights["alpha_same_model"]),
            beta=float(pool_weights["beta"]),
            formula_expr=str(pool_weights["formula_expr"]),
        )

        # Re-evaluate Smart Mode (`auto`) with full awareness of active Rhythm (`quick_qa` fast-path), Notebook sources, attachments, and orders
        if mode == "auto":
            effective_mode = self._resolve_effective_mode(
                prompt,
                mode,
                plugin_id,
                skill_ids,
                human_hypothesis,
                human_initial_judgment,
                has_notebook_sources=bool(notebook_sources_used),
                has_attachments=bool(attachment_ids),
                order_directives=order_directives,
                active_rhythm=active_pool,
            )

        # Pre-compute available local/cloud pools using Three-State Node Seats (active / standby / disabled)
        pruned = set(rules.get("pruned_nodes", []))
        avoid_from_orders = set(order_directives.get("avoid_nodes") or [])
        blocked_nodes = pruned | avoid_from_orders
        default_nodes: List[str] = rules.get("routing", {}).get("default_swarm_nodes", ["cf_opus", "cf_astra", "deepseek"])
        reg_nodes = list_registry_nodes()
        reg_cloud_ids = [n.id for n in reg_nodes if n.provider_type != "mlx_local"]
        vertex_adc_ready, _ = self.adapter.vertex_auth.has_local_adc_hint()

        # Check explicit `@node_id` summons in prompt (wakes standby nodes for this turn!)
        prompt_low = prompt.lower()
        explicitly_summoned: set[str] = {
            n.id for n in reg_nodes
            if f"@{n.id.lower()}" in prompt_low or (n.id == "cf_opus" and "@opus" in prompt_low) or (n.id == "cf_astra" and "@astra" in prompt_low)
        }

        def _is_seat_eligible(nid: str, default_on: bool = False, *, allow_standby: bool = False) -> bool:
            seat = settings.get_node_mode(nid, default_enabled=default_on)
            if seat == "active":
                return True
            if seat == "standby":
                return allow_standby or (nid in explicitly_summoned)
            return False

        enabled_vertex_ids = [
            n.id
            for n in reg_nodes
            if n.provider_type == "vertex_ai"
            and _is_seat_eligible(n.id, n.enabled)
            and n.id not in blocked_nodes
        ]
        available_local_nodes = [
            n.id
            for n in reg_nodes
            if n.provider_type == "mlx_local"
            and n.enabled
            and _is_seat_eligible(n.id, n.enabled, allow_standby=local_only_locked)
            and n.id not in blocked_nodes
        ]
        active_cloud_nodes: List[str] = []
        # 0) Explicitly @summoned nodes get first priority
        for sid_n in explicitly_summoned:
            if sid_n != "local_mlx" and sid_n not in blocked_nodes and sid_n not in active_cloud_nodes:
                active_cloud_nodes.append(sid_n)
        # 1) Prioritize active flagship nodes (cf_opus, cf_astra, custom openai_compat flagships)
        for n in reg_nodes:
            if (
                n.provider_type != "mlx_local"
                and n.id not in blocked_nodes
                and _is_seat_eligible(n.id, n.enabled)
                and is_flagship_cloud_node(n.id)
                and n.id not in active_cloud_nodes
            ):
                if n.provider_type != "vertex_ai" or vertex_adc_ready:
                    active_cloud_nodes.append(n.id)
        # 2) Include configured default swarm nodes (e.g. deepseek)
        for n in default_nodes:
            if (
                n not in active_cloud_nodes
                and _is_seat_eligible(n, False)
                and n not in blocked_nodes
                and n != "local_mlx"
            ):
                if n in reg_cloud_ids or n in ("deepseek", "mimo", "kimi", "mistral", "minimax"):
                    active_cloud_nodes.append(n)
        # 3) Include remaining ready Vertex AI & registered cloud nodes (backup / reflex pool)
        if vertex_adc_ready:
            for vid in enabled_vertex_ids:
                if vid not in active_cloud_nodes:
                    active_cloud_nodes.append(vid)
        for cid in reg_cloud_ids:
            if cid not in active_cloud_nodes and cid not in blocked_nodes and _is_seat_eligible(cid, False):
                if len(active_cloud_nodes) < 8:
                    active_cloud_nodes.append(cid)
        if not active_cloud_nodes:
            active_cloud_nodes = [
                n for n, on in settings.enabled_nodes.items() if _is_seat_eligible(n, on) and n != "local_mlx" and n not in blocked_nodes
            ][: (1 if effective_mode == "chat" else 3)]
        # Standby Auto-Failover: if ALL active cloud nodes are unavailable/blocked, wake standby nodes!
        if not active_cloud_nodes and settings.standby_auto_failover:
            active_cloud_nodes = [
                n.id for n in reg_nodes
                if n.provider_type != "mlx_local"
                and settings.get_node_mode(n.id, n.enabled) == "standby"
                and n.id not in blocked_nodes
                and (n.provider_type != "vertex_ai" or vertex_adc_ready)
            ][:2]
        if not active_cloud_nodes:
            active_cloud_nodes = [
                n for n, on in settings.enabled_nodes.items() if on and n != "local_mlx" and n not in pruned
            ][: (1 if effective_mode == "chat" else 3)]

        # Cross-session Episodic Memory Recall via SQLite FTS5
        episodic_hits = self.sessions.search_episodic_memory(
            prompt,
            project_id=project_id,
            exclude_session_id=persistent_session_id or None,
            limit=3,
        )
        episodic_block = ""
        if episodic_hits:
            ep_lines = [
                f"- [历史会话「{h.get('session_title') or h.get('session_id')}」] 问: {str(h.get('user_message', ''))[:100]} -> 答: {str(h.get('assistant_answer', ''))[:180]}"
                for h in episodic_hits
            ]
            episodic_block = "【跨会话情景记忆（FTS5 召回）】\n" + "\n".join(ep_lines)

        shared_ctx = build_cloud_context(project_id=project_id, query=prompt)
        exp_hints = build_experience_hints_block(project_id=project_id, query=prompt, role="all", limit=4)
        if exp_hints:
            shared_ctx = f"{shared_ctx}\n\n{exp_hints}".strip() if shared_ctx else exp_hints

        # Preliminary Dynamic Brain Topology (Brainstem Pacemaker Gate — reads live Rhythm λ/μ/α/β & node_trust)
        live_syn_weights = load_synaptic_weights()
        brain_topo = plan_brain_topology(
            prompt=prompt,
            effective_mode=effective_mode,
            local_only_locked=local_only_locked,
            available_local_nodes=available_local_nodes,
            available_cloud_nodes=active_cloud_nodes,
            order_directives=order_directives,
            has_attachments=bool(attachment_ids),
            has_notebook_sources=bool(notebook_sources_used),
            has_episodic_hits=bool(episodic_hits),
            has_semantic_memory=bool(shared_ctx),
            synaptic_pool_weights=pool_weights,
            node_trust_map=dict(live_syn_weights.get("node_trust") or {}),
        )
        if brain_topo["topology_mode"] == "local_offline":
            local_only_locked = True

        # Multimodal Attachment Ingestion (docs / images / video keyframes / audio)
        mm_ctx = await prepare_multimodal_context(
            attachment_ids=attachment_ids,
            adapter=self.adapter,
            settings=settings,
            local_only_locked=local_only_locked,
            will_use_cloud=not local_only_locked,
            query=prompt,
            skip_local_vlm=bool(brain_topo.get("skip_local_vlm")),
        )
        mm_doc_context = str(mm_ctx.get("doc_context") or "")
        mm_vision_images = list(mm_ctx.get("vision_images") or [])
        mm_pdf_docs = list(mm_ctx.get("pdf_docs") or [])
        mm_summary_label = str(mm_ctx.get("summary_label") or "")
        mm_history_tag = str(mm_ctx.get("history_tag") or "")
        sensory_notes = list(mm_ctx.get("sensory_notes") or [])

        # Auto-archive uploaded PPT/PDF/doc text into Project Notebook (or Session store in daily chat)
        # so Kanade NEVER forgets uploaded files on subsequent turns!
        if attachment_ids and (mm_doc_context.strip() or mm_pdf_docs or mm_vision_images):
            archived_title = mm_history_tag.replace("[附件:", "").replace("]", "").strip() or "上传文档"
            text_to_archive = mm_doc_context.strip() or (
                f"【已归档多模态/扫描件附件：{archived_title}】\n"
                "（该文件为图像/扫描版 PDF，首轮已通过多模态通道读取；若需核对逐字原文请结合原文件查看。）"
            )
            archive_attachment_for_context(
                filename=archived_title,
                extracted_text=text_to_archive,
                project_id=project_id,
                session_id=persistent_session_id,
                bbb_scope="local_only" if local_only_locked else "cloud_sanitized",
                attachment_id=",".join(str(x) for x in attachment_ids[:3]),
            )
            # Refresh notebook context immediately so the full text / skeleton is also visible on turn 1
            notebook_ctx = build_notebook_grounded_context(
                project_id=project_id,
                query=prompt,
                max_chars=24000,
                session_id=persistent_session_id or None,
                mounted_project_ids=mounted_project_ids,
            )
            notebook_text = str(notebook_ctx.get("context_text") or "")
            notebook_sources_used = list(notebook_ctx.get("sources_used") or [])
        elif attachment_ids and not mm_doc_context.strip() and not mm_vision_images and not mm_pdf_docs:
            # Explicit anti-hallucination guard when attachment could not be read
            mm_doc_context = (
                "【系统提示：用户本轮附带了文件，但未能成功解析出可读文本或图像。"
                "请如实告知用户当前未能读到该文件内容，并请用户重新上传或粘贴关键目录，严禁凭空猜测主题或编造内容！】"
            )

        if sensory_notes:
            brain_topo["regions"]["sensory"] = sensory_notes
            brain_topo["path_summary"] = (
                f"感知: {' / '.join(sensory_notes[:2])} → "
                f"海马体: {'+'.join(brain_topo['regions']['hippocampus'])} → "
                f"前额叶[{brain_topo['label']}]: {' + '.join(brain_topo['regions']['prefrontal']['nodes'])}"
            )
        prompt_for_memory = f"{mm_history_tag} {prompt}".strip() if mm_history_tag else prompt

        # Active Dual-RAG: retrieve top 1~2 relevant historical pitfalls from error_kb.jsonl
        pitfalls = retrieve_pitfall_warnings(prompt, k=2) if effective_mode == "swarm" else []

        # BBB sanitization of user prompt + multimodal + notebook + episodic text before any cloud usage
        safe_user_prompt, prompt_redactions = sanitize_for_cloud(prompt, strict_reject=False)
        safe_mm_context, mm_redactions = sanitize_for_cloud(mm_doc_context, strict_reject=False)
        safe_notebook_text, nb_redactions = sanitize_for_cloud(notebook_text, strict_reject=False)
        safe_episodic_block, ep_redactions = sanitize_for_cloud(episodic_block, strict_reject=False)
        redactions = prompt_redactions + history_redactions + summary_redactions + mm_redactions + nb_redactions + ep_redactions

        yield {
            "event": "run_start",
            "data": {
                "run_id": run_id,
                "session_id": persistent_session_id or None,
                "mode": effective_mode,
                "requested_mode": mode,
                "project_id": project_id,
                "plugin_id": plugin_id,
                "local_only_locked": local_only_locked,
                "budget_limit_cny": limit_cny,
                "bbb_redactions": redactions,
                "generation": rules.get("generation", 1),
                "history_turns_loaded": history_turns_loaded,
                "total_history_turns": total_history_turns,
                "has_rolling_summary": has_rolling_summary,
                "working_memory_label": working_memory_label,
                "active_orders_count": len(active_orders),
                "attachments_count": int(mm_ctx.get("count") or 0),
                "multimodal_label": mm_summary_label,
                "notebook_sources_count": len(notebook_sources_used),
                "episodic_hits_count": len(episodic_hits),
                "brain_topology_mode": brain_topo["topology_mode"],
            },
        }
        yield {"event": "brain_topology", "data": brain_topo}
        yield {
            "event": "budget_update",
            "data": {
                "spent_cny": 0.0,
                "turn_spent_cny": 0.0,
                "turn_tokens": 0,
                "session_spent_cny": round(prior_session_spent, 6),
                "limit_cny": limit_cny,
                "ratio": 0.0,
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
                "label": "BBB 本地纯离线闭环" if local_only_locked else f"Kanade · {brain_topo['label']}",
            },
        }

        # Build Skill + Active Dual-RAG + Core Directives + Human Hypothesis blackboard context
        blackboard_parts: List[str] = []
        if orders_block:
            blackboard_parts.append(orders_block)
        if active_skills:
            sk_lines = [f"- [{s.name} ({s.bbb_scope})]: {s.principle}" for s in active_skills]
            blackboard_parts.append("【已唤醒 Skill 质粒策略】\n" + "\n".join(sk_lines))
        if pitfalls:
            pf_lines = [f"- 避坑警示: {p.get('root_cause', '')}" for p in pitfalls]
            blackboard_parts.append("【Active Dual-RAG 历史避坑警示】\n" + "\n".join(pf_lines))
        if human_hypothesis.strip():
            blackboard_parts.append(f"【用户注入假设（最高优先级验证）】\n{human_hypothesis.strip()}")
        blackboard_text = "\n\n".join(blackboard_parts)

        # Stage 1: Dynamic Conductor Brain -> Contract Lock (or 100% local_only execution)
        contract_text = approved_contract.strip()
        local_degraded = False
        local_error_detail: Optional[str] = None
        local_res: Optional[NodeCallResult] = None
        conductor_node_id = str(brain_topo.get("conductor_node") or "local_mlx")

        if local_only_locked:
            # --- HARD BBB LOCAL-ONLY CLOSED LOOP (ZERO CLOUD CALLS) ---
            yield {
                "event": "node_update",
                "data": {"node_id": conductor_node_id, "status": "running", "stage": "local_only_closed_loop", "latency_ms": 0, "cost_cny": 0.0},
            }
            nb_part = f"\n\n{notebook_text}" if notebook_text else ""
            ep_part = f"\n\n{episodic_block}" if episodic_block else ""
            mm_part = f"\n\n【本地多模态附件内容】\n{mm_doc_context}" if mm_doc_context else ""
            local_prompt = f"{blackboard_text}{nb_part}{ep_part}{mm_part}\n\n【用户任务（物理断网本地执行）】\n{prompt}"
            local_sys = "你是 Kanade（奏）本地大脑。当前处于 BBB local_only 物理断网闭环，请严格遵守生效指令并输出严谨、高提纯的最终答案。"
            if rolling_summary:
                local_sys += f"\n\n【更早对话滚动摘要】\n{rolling_summary}"
            local_kwargs: Dict[str, Any] = {"node_id": conductor_node_id}
            if local_history_messages:
                local_kwargs["history_messages"] = local_history_messages
            if mm_vision_images:
                local_kwargs["images"] = mm_vision_images
            local_res = await self.adapter.call_local_mlx(
                prompt=local_prompt,
                system_prompt=local_sys,
                settings=settings,
                max_tokens=1400,
                **local_kwargs,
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
            if persistent_session_id and local_res.ok:
                self.sessions.append_turn(
                    session_id=persistent_session_id,
                    user_message=prompt_for_memory,
                    assistant_answer=final_md,
                    mode="local_only",
                    project_id=project_id,
                )
                self.sessions.schedule_async_compression(
                    session_id=persistent_session_id,
                    adapter=self.adapter,
                    settings=settings,
                    window_turns=SLIDING_WINDOW_TURNS,
                )
            total_ms = int((time.perf_counter() - t_start) * 1000)
            local_strengths = [
                working_memory_label,
                "🔒 BBB `local_only` 硬拦截生效：100% 物理断网闭环，零云端 API 请求。",
                "ATP 预算消耗 ¥0.0000。",
            ]
            if mm_summary_label:
                local_strengths.insert(1, f"📎 {mm_summary_label}（纯本地解析）")
            yield {
                "event": "diagnostic",
                "data": {
                    "run_id": run_id,
                    "session_id": persistent_session_id or None,
                    "total_ms": total_ms,
                    "spent_cny": 0.0,
                    "limit_cny": limit_cny,
                    "ok_nodes": 1 if local_res.ok else 0,
                    "total_nodes": 1,
                    "active_orders_count": len(active_orders),
                    "attachments_count": int(mm_ctx.get("count") or 0),
                    "history_turns_loaded": history_turns_loaded,
                    "total_history_turns": total_history_turns,
                    "has_rolling_summary": has_rolling_summary,
                    "rolling_summary_chars": len(rolling_summary),
                    "working_memory_label": working_memory_label,
                    "strengths": local_strengths,
                    "weaknesses": [f"本地 MLX 报错：{local_error_detail}"] if local_error_detail else [],
                },
            }
            yield {
                "event": "final_artifact",
                "data": {
                    "run_id": run_id,
                    "session_id": persistent_session_id or None,
                    "mode": "local_only",
                    "title": "本地物理断网闭环成品",
                    "markdown": final_md,
                    "contract": contract_text,
                    "disagreements": [],
                    "active_skill_ids": [s.id for s in active_skills],
                    "active_orders_count": len(active_orders),
                    "edges_used": [{"edge": "local_mlx->local_only", "latency_ms": local_res.latency_ms, "cost_cny": 0.0}],
                    "nodes_used": ["local_mlx"],
                    "history_turns_loaded": history_turns_loaded,
                    "has_rolling_summary": has_rolling_summary,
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

        if effective_mode == "swarm" and not contract_text and not brain_topo.get("skip_local_contract_lock"):
            few_shots = retrieve_few_shot(prompt, k=2)
            few_shot_hint = ""
            if few_shots:
                few_shot_hint = "\n【参考过往成功范例】\n" + "\n".join(
                    f"- 案例: {c['messages'][1]['content'][:80]} -> 指令: {c.get('physician_note', '高提纯交付')}"
                    for c in few_shots
                )

            yield {
                "event": "node_update",
                "data": {"node_id": conductor_node_id, "status": "running", "stage": "contract_lock", "latency_ms": 0, "cost_cny": 0.0},
            }

            contract_prompt = (
                f"请将以下任务提炼为简洁清晰的【执行契约】（目标、输入输出边界、验收标准，150字内）：\n"
                f"{prompt}{few_shot_hint}"
            )
            contract_sys = "你是 Kanade（奏）本地流动大脑，负责 0 成本任务拆解与契约锁定。"
            if orders_block:
                contract_sys += f"\n\n{orders_block}"
            if rolling_summary:
                contract_sys += f"\n\n【更早对话滚动摘要】\n{rolling_summary}"
            contract_kwargs: Dict[str, Any] = {"node_id": conductor_node_id}
            if local_history_messages:
                contract_kwargs["history_messages"] = local_history_messages
            local_res = await self.adapter.call_local_mlx(
                prompt=contract_prompt,
                system_prompt=contract_sys,
                settings=settings,
                **contract_kwargs,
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
                    "node_id": conductor_node_id,
                    "status": "ok" if local_res.ok else "degraded",
                    "stage": "contract_lock",
                    "latency_ms": local_res.latency_ms,
                    "cost_cny": 0.0,
                    "error": local_res.error,
                    "note": f"Kanade 本地契约锁定完成 ({local_res.model_used or 'local'})"
                    if local_res.ok
                    else f"本地脑区降级: {local_res.error}",
                },
            }
            yield {
                "event": "synapse_edge",
                "data": {
                    "from": conductor_node_id,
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

        # Live hot-mounted evolution_hook context (instant rollback when mod disabled)
        evo_hooks_ctx = self.extensions.get_active_evolution_context() if self.extensions is not None else ""
        if evo_hooks_ctx:
            blackboard_text = (blackboard_text + "\n\n" if blackboard_text else "") + f"【热挂载进化插件策略】\n{evo_hooks_ctx}"

        # Stage 2: Dynamic Serial/Parallel Hybrid DAG (1~4 layers) + 16GB Guard + Hard Budget Fuse
        cloud_results: List[NodeCallResult] = []
        edges_used: List[Dict[str, Any]] = []
        formation_trace: List[Dict[str, Any]] = []
        textual_gradient = ""
        discussion_synthesis = ""
        distilled_output = ""
        memory_guard_any = False
        fuse_tripped_msg: Optional[str] = None
        slow_nodes: List[str] = []
        slow_threshold = int(rules.get("routing", {}).get("slow_node_threshold_ms", 15000))

        # Clean cloud prompts (skip redundant 90s MLX compressions when chunked retrieval already capped size)
        safe_blackboard, _ = sanitize_for_cloud(blackboard_text, strict_reject=False)
        if brain_topo.get("skip_mlx_compression"):
            compressed_blackboard = safe_blackboard[:3200]
            compressed_mm = safe_mm_context[:11000] if safe_mm_context else ""
        else:
            compressed_blackboard = await propagate_forward_compress(safe_blackboard, self.adapter, settings)
            compressed_mm = (
                await propagate_forward_compress(safe_mm_context, self.adapter, settings, threshold_chars=6000)
                if safe_mm_context
                else ""
            )

        notebook_prompt_block = f"{safe_notebook_text}\n\n" if safe_notebook_text else ""
        episodic_prompt_block = f"{safe_episodic_block}\n\n" if safe_episodic_block else ""
        mm_prompt_block = f"【多模态附件解析内容】\n{compressed_mm}\n\n" if compressed_mm else ""
        summary_block = f"\n【更早对话滚动摘要】\n{safe_rolling_summary}" if safe_rolling_summary else ""
        bee_orders_prefix = f"{bee_orders_block}\n\n" if bee_orders_block else ""
        thalamocortical_meta: Dict[str, Any] = {
            "route": "local_only_bbb" if local_only_locked else "thalamus_fast_path",
            "cortex_used": False,
            "cortex_node": None,
            "cortex_display": None,
            "planning_cost_cny": 0.0,
            "escalation_reasons": [],
            "ecg_header": None,
        }
        if effective_mode == "chat" or brain_topo.get("topology_mode") == "reflex":
            cloud_system = (
                bee_orders_prefix
                + "你是 Kanade（奏），一位清澈、敏锐、善于陪伴学习与探索的智能伙伴。请用自然语言直接回复用户。"
                "若提供了项目知识源或附件，请忠实依据来源作答并注明出处，不编造事实。"
                + (f"\n{shared_ctx}" if shared_ctx else "")
                + summary_block
                + (f"\n{compressed_blackboard}" if compressed_blackboard else "")
            )
            cloud_prompt = f"{notebook_prompt_block}{episodic_prompt_block}{mm_prompt_block}{safe_user_prompt}"
            pf_reflex = list((brain_topo.get("regions") or {}).get("prefrontal", {}).get("nodes") or [])
            spinal_hit = lookup_spinal_reflex(prompt, "reflex")
            spinal_node = str((spinal_hit or {}).get("node_id") or "").strip()
            if order_directives.get("prefer_local_for_simple") and available_local_nodes and not brain_topo.get("local_in_cooldown"):
                chat_target = [conductor_node_id]
                chat_rationale = "遵循核心指令：轻量对话直连本地脑区（¥0）"
            elif spinal_node and spinal_node in active_cloud_nodes and not local_only_locked:
                chat_target = [spinal_node]
                chat_rationale = f"脊髓快反射命中（连胜≥3次）· 直通 {spinal_node}"
            else:
                chat_target = pf_reflex[:1] or active_cloud_nodes[:1] or available_local_nodes[:1]
                chat_rationale = f"突触蜂群 [{brain_topo['label']}] 单核直出"
            formation_plan = {
                "source": "spinal_reflex" if (spinal_node and chat_target == [spinal_node]) else "chat_direct",
                "rationale": chat_rationale,
                "steps": [{"layer": 1, "primitive": "SOLO", "nodes": chat_target, "goal": "自然语言直接回复"}],
            }
        else:
            # Thalamocortical Loop: upward projection to lightweight cloud cortex on complex / escalated tasks
            brain_topo_cfg = load_brain_topology_config()
            cortex_cfg = str(brain_topo_cfg.get("cloud_cortex_node") or "auto")
            obj_cx = assess_objective_complexity(
                safe_user_prompt,
                context_chars=len(safe_notebook_text) + len(safe_mm_context),
            )
            esc_reasons = list(obj_cx.get("reasons") or [])
            if local_degraded:
                esc_reasons.append("本地丘脑异常/降级")
            if not local_only_locked and cortex_cfg != "local_only" and esc_reasons and spent_cny < limit_cny:
                cortex_node = select_lightweight_cloud_cortex(
                    active_cloud_nodes,
                    cloud_cortex_node=cortex_cfg,
                    slow_brain_pool=brain_topo_cfg.get("slow_brain_pool"),
                )
                if cortex_node:
                    cortex_display = self.adapter.get_display_name(cortex_node)
                    cortex_res = await self.adapter.call_cloud_node(
                        node_id=cortex_node,
                        prompt=(
                            f"上行投射原因：{'；'.join(esc_reasons)}\n"
                            f"当前激活节律：{active_pool}\n"
                            f"可用节点：{active_cloud_nodes}\n"
                            f"用户任务：{safe_user_prompt[:2000]}\n\n"
                            "请只输出纯 JSON 调度蓝图（rhythm、tracks、depends_on、spawn_bees），严禁顺带撰写正文回答："
                        ),
                        system_prompt="你是 Kanade 云端轻量协作皮层（复杂拆题参谋），仅输出纯 JSON 调度蓝图，严禁撰写任务正文。",
                        settings=settings,
                        max_tokens=768,
                        temperature=0.1,
                    )
                    plan_cost = round(float(cortex_res.cost_cny or 0.0), 6)
                    if plan_cost > 0 or cortex_res.tokens_est > 0:
                        spent_cny = round(spent_cny + plan_cost, 6)
                        turn_tokens += int(cortex_res.tokens_est or 0)
                        record_billing_entry(
                            node_id=cortex_node,
                            cost_cny=plan_cost,
                            tokens_est=int(cortex_res.tokens_est or 0),
                            source="thalamocortical_plan",
                            run_id=run_id,
                            is_local=False,
                            session_id=persistent_session_id or None,
                        )
                    ok_bp, bp_data, _ = (
                        parse_cortex_blueprint_json(cortex_res.content)
                        if (cortex_res.ok and cortex_res.content.strip())
                        else (False, {}, "")
                    )
                    if ok_bp and bp_data.get("tracks"):
                        turn_dish.register_tracks(bp_data["tracks"])
                    ecg_hdr = f"丘脑初筛 → 云端皮层联合排兵（{cortex_display}）"
                    thalamocortical_meta = {
                        "route": "thalamocortical_joint",
                        "cortex_used": True,
                        "cortex_node": cortex_node,
                        "cortex_display": cortex_display,
                        "planning_cost_cny": plan_cost,
                        "escalation_reasons": esc_reasons,
                        "broken_cycle_edges": list(turn_dish.broken_cycle_edges),
                        "ecg_header": ecg_hdr,
                    }

            cloud_system = (
                bee_orders_prefix
                + "你是 Kanade（奏）的突触蜂群专业微蜂。请给出准确、精炼、结构化的高质量解答；"
                "若存在证据缺口、混杂偏倚或反例，必须直白指出，切勿迎合。"
                "若用户请求可视化/交互演示/小工具，可直接输出完整自包含的 ```html 代码块供右侧 Live Canvas 即时预览运行。"
                + (f"\n{shared_ctx}" if shared_ctx else "")
                + summary_block
                + (f"\n{compressed_blackboard}" if compressed_blackboard else "")
            )
            safe_contract, _ = sanitize_for_cloud(contract_text, strict_reject=False)
            cloud_prompt = (
                (f"{safe_contract}\n\n" if safe_contract else "")
                + notebook_prompt_block
                + episodic_prompt_block
                + mm_prompt_block
                + safe_user_prompt
            )

            playbook_hints = retrieve_playbook_hints(prompt, k=2)
            ward_summary = build_local_ward_status_summary(
                project_id=project_id,
                session_id=persistent_session_id or None,
            )
            formation_plan = await plan_dynamic_formation(
                prompt=prompt,
                available_cloud_nodes=active_cloud_nodes,
                adapter=self.adapter,
                settings=settings,
                playbook_hints=playbook_hints,
                rolling_summary=rolling_summary,
                recent_turns=recent_turns,
                available_local_nodes=available_local_nodes,
                evolution_hooks_context=evo_hooks_ctx,
                physician_orders_block=orders_block,
                order_directives=order_directives,
                ward_telemetry_hint=ward_summary.get("summary_text", ""),
                brain_topology=brain_topo,
            )
            formation_plan = maybe_apply_epsilon_exploration(
                prompt=prompt,
                formation_plan=formation_plan,
                available_cloud_nodes=active_cloud_nodes,
                local_only_locked=local_only_locked,
            )

        yield {"event": "formation_plan", "data": formation_plan}

        turn_plugin_states: Dict[str, Any] = {}
        if not local_only_locked:
            pre_hook = await self.plugins.dispatch_before_cloud_prompt(
                prompt=cloud_prompt,
                history_messages=cloud_history_messages,
                context={
                    "raw_user_prompt": prompt,
                    "project_id": project_id,
                    "session_id": persistent_session_id or "",
                    "rhythm_id": active_pool,
                    "mode": effective_mode,
                    "local_only": local_only_locked,
                },
            )
            cloud_prompt = str(pre_hook.get("prompt") or cloud_prompt)
            cloud_history_messages = list(pre_hook.get("history_messages") or cloud_history_messages)
            turn_plugin_states = dict(pre_hook.get("plugin_states") or {})
            for note in (pre_hook.get("ecg_notes") or [])[:4]:
                turn_dish.ecg_trace.append(
                    {
                        "event": "plugin_pre",
                        "track": "main",
                        "text": note,
                        "concentration": 0.6,
                        "ts": round(time.time(), 3),
                    }
                )

        final_refined_output = ""
        final_delivery_node_id = ""
        formation_steps = list(formation_plan.get("steps", [])[:4])
        try:
            for step_idx, step in enumerate(formation_steps, start=1):
                self.check_budget_fuse(spent_cny, limit_cny)
                prim = str(step.get("primitive", "BLIND_PARALLEL")).upper()
                pmode = step.get("parallel_mode")
                if prim == "DISCUSSION_PARALLEL" or pmode == "discussion":
                    prim = "DISCUSSION_PARALLEL"
                    pmode = "discussion"
                elif prim in ("BLIND_PARALLEL", "ISOLATED_PARALLEL", "PARALLEL"):
                    prim = "BLIND_PARALLEL"
                    pmode = "isolated"
                step_nodes = list(step.get("nodes") or active_cloud_nodes or available_local_nodes or [conductor_node_id])
                node_replacements = rules.get("node_replacements") if isinstance(rules.get("node_replacements"), dict) else {}
                if node_replacements and not local_only_locked:
                    step_nodes = [
                        str(node_replacements.get(n) or n)
                        for n in step_nodes
                    ]
                if prim in ("BLIND_PARALLEL", "DISCUSSION_PARALLEL"):
                    max_par = 4 if brain_topo.get("topology_mode") == "council" else 2
                    step_nodes = sanitize_parallel_layer_nodes(step_nodes, max_nodes=max_par, max_local=1)
                else:
                    step_nodes = list(dict.fromkeys(step_nodes))[:1]
                if not step_nodes:
                    step_nodes = [conductor_node_id]
                if not local_only_locked and prim != "LOCAL_DISTILL":
                    node_hook = self.plugins.dispatch_before_node_dispatch(
                        candidate_nodes=step_nodes,
                        available_cloud_nodes=active_cloud_nodes,
                        context={
                            "project_id": project_id,
                            "rhythm_id": active_pool,
                            "primitive": prim,
                            "spent_cny": spent_cny,
                        },
                    )
                    if node_hook.get("nodes"):
                        step_nodes = list(node_hook["nodes"])
                    for note in (node_hook.get("ecg_notes") or [])[:2]:
                        turn_dish.ecg_trace.append(
                            {
                                "event": "plugin_dispatch",
                                "track": "main",
                                "text": note,
                                "concentration": 0.55,
                                "ts": round(time.time(), 3),
                            }
                        )
                step_goal = str(step.get("goal") or prim)
                step_t0 = time.perf_counter()

                # Non-offline anti-tail guard: once cloud nodes completed cleanly, NEVER drag local MLX in for
                # trailing verification unless the human explicitly issued a `require_local_distill` standing
                # order AND no cloud flagship already delivered.
                has_clean_cloud_output = bool(final_refined_output) or any(
                    r.ok and r.content.strip() and not is_local_mlx_node(r.node_id) and not is_internal_triage_json(r.content)
                    for r in cloud_results
                )
                explicit_local_distill_order = bool(order_directives.get("require_local_distill")) and not is_flagship_cloud_node(final_delivery_node_id)
                if prim == "LOCAL_DISTILL" and not local_only_locked and has_clean_cloud_output and not explicit_local_distill_order:
                    continue

                remaining_steps = formation_steps[step_idx:]
                is_final_delivery_step = (step_idx == len(formation_steps)) or (
                    bool(remaining_steps)
                    and all(str(s.get("primitive", "")).upper() == "LOCAL_DISTILL" for s in remaining_steps)
                    and not local_only_locked
                    and not explicit_local_distill_order
                )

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
                step_mem_guard = False
                step_discussion_rounds = 0

                if prim == "SOLO":
                    step_results = await run_solo(
                        step_nodes[0],
                        cloud_prompt,
                        cloud_system,
                        self.adapter,
                        settings,
                        history_messages=cloud_history_messages or None,
                        images=mm_vision_images or None,
                        documents=mm_pdf_docs or None,
                    )
                    if (
                        is_final_delivery_step
                        and step_results
                        and step_results[0].ok
                        and step_results[0].content.strip()
                        and should_bypass_local_post_processing(step_results[0].node_id, local_only_locked=local_only_locked)
                    ):
                        final_refined_output = step_results[0].content.strip()
                        final_delivery_node_id = step_results[0].node_id
                elif prim == "BLIND_PARALLEL":
                    iso_out = await run_isolated_parallel(
                        step_nodes,
                        cloud_prompt,
                        cloud_system,
                        self.adapter,
                        settings,
                        history_messages=cloud_history_messages or None,
                        images=mm_vision_images or None,
                        documents=mm_pdf_docs or None,
                    )
                    step_results = iso_out["results"]
                    step_mem_guard = bool(iso_out.get("memory_guard_serialized_local"))
                elif prim == "DISCUSSION_PARALLEL":
                    max_r = int(step.get("max_rounds") or 2)
                    def _mid_budget_check(delta_cny: float) -> None:
                        self.check_budget_fuse(round(spent_cny + delta_cny, 6), limit_cny)

                    skip_disc_local_synth = not local_only_locked
                    disc_out = await run_discussion_parallel(
                        step_nodes,
                        cloud_prompt,
                        cloud_system,
                        self.adapter,
                        settings,
                        history_messages=cloud_history_messages or None,
                        max_rounds=max_r,
                        budget_checker=_mid_budget_check,
                        images=mm_vision_images or None,
                        documents=mm_pdf_docs or None,
                        is_final_delivery=is_final_delivery_step,
                        skip_local_synthesis=skip_disc_local_synth,
                    )
                    step_results = disc_out["results"]
                    step_mem_guard = bool(disc_out.get("memory_guard_serialized_local"))
                    step_discussion_rounds = int(disc_out.get("rounds_executed") or 1)
                    if disc_out.get("discussion_synthesis") and not skip_disc_local_synth:
                        discussion_synthesis = str(disc_out["discussion_synthesis"])
                    if is_final_delivery_step:
                        strong_ok = [
                            r for r in step_results
                            if r.ok and r.content.strip() and should_bypass_local_post_processing(r.node_id, local_only_locked=local_only_locked)
                        ]
                        if strong_ok:
                            best_strong = max(strong_ok, key=lambda r: len(r.content))
                            final_refined_output = best_strong.content.strip()
                            final_delivery_node_id = best_strong.node_id
                            discussion_synthesis = ""
                elif prim == "ADVERSARIAL_CRITIQUE":
                    valid_prev = [
                        r for r in cloud_results
                        if r.ok and is_valid_model_text(r.content) and not is_internal_triage_json(r.content)
                    ]
                    candidate = max(valid_prev, key=lambda r: len(r.content)).content if valid_prev else cloud_prompt
                    critic_prompt = (
                        f"{notebook_prompt_block}\n【用户原问题】\n{safe_user_prompt}"
                        if notebook_prompt_block
                        else safe_user_prompt
                    )
                    critic_res = await run_adversarial_critique(
                        step_nodes[0],
                        critic_prompt,
                        candidate,
                        self.adapter,
                        settings,
                        history_messages=cloud_history_messages or None,
                        rolling_summary=safe_rolling_summary,
                        is_final_delivery=is_final_delivery_step,
                        images=mm_vision_images or None,
                        documents=mm_pdf_docs or None,
                        upstream_results=valid_prev,
                    )
                    step_results = [critic_res]
                    if critic_res.ok and is_valid_model_text(critic_res.content):
                        if is_final_delivery_step:
                            # Final step outputs the self-contained repaired deliverable directly to the user
                            final_refined_output = critic_res.content.strip()
                            final_delivery_node_id = critic_res.node_id
                            if should_bypass_local_post_processing(critic_res.node_id, local_only_locked=local_only_locked):
                                discussion_synthesis = ""
                                distilled_output = ""
                                textual_gradient = ""
                        elif brain_topo.get("local_in_cooldown"):
                            lines = [ln.strip() for ln in critic_res.content.splitlines() if ln.strip()]
                            textual_gradient = " / ".join(lines[:2])[:180]
                        else:
                            textual_gradient = await propagate_backward_gradient(critic_res.content, self.adapter, settings)
                    elif is_final_delivery_step:
                        # One-shot automatic flagship failover (respects standing order `fallback_map`, e.g. cf_opus -> cf_astra/GPT)
                        err_reason = str(critic_res.error or "返回空/无效内容")[:140]
                        fb_map = dict(order_directives.get("fallback_map") or {})
                        alt_critic: Optional[str] = fb_map.get(critic_res.node_id)
                        if not alt_critic:
                            # Default L2 failover preference: mistral / kimi / cf_astra (GPT) / cf_opus, then any other healthy cloud node
                            preferred_alts = [
                                n for n in (["mistral", "kimi", "cf_astra", "cf_opus", "vertex_gemini"] + active_cloud_nodes)
                                if n != critic_res.node_id and n not in blocked_nodes and settings.get_node_mode(n, True) != "disabled"
                            ]
                            alt_critic = preferred_alts[0] if preferred_alts else None

                        failover_succeeded = False
                        if alt_critic and not local_only_locked:
                            alt_res = await run_adversarial_critique(
                                alt_critic,
                                safe_user_prompt,
                                candidate,
                                self.adapter,
                                settings,
                                history_messages=cloud_history_messages or None,
                                rolling_summary=safe_rolling_summary,
                                is_final_delivery=True,
                                images=mm_vision_images or None,
                                documents=mm_pdf_docs or None,
                                upstream_results=valid_prev,
                            )
                            step_results.append(alt_res)
                            if alt_res.ok and is_valid_model_text(alt_res.content):
                                final_refined_output = alt_res.content.strip()
                                final_delivery_node_id = alt_res.node_id
                                failover_succeeded = True
                                if should_bypass_local_post_processing(alt_res.node_id, local_only_locked=local_only_locked):
                                    discussion_synthesis = ""
                                    distilled_output = ""
                                    textual_gradient = ""
                                turn_dish.ecg_trace.append(
                                    {
                                        "event": "failover",
                                        "track": "main",
                                        "text": f"终审节点 {critic_res.node_id} 失败（{err_reason}）→ 已自动切换 {alt_res.node_id} 完成终审交付",
                                        "concentration": 0.82,
                                        "ts": round(time.time(), 2),
                                    }
                                )

                        if not failover_succeeded and valid_prev:
                            # Final-review & failover both unavailable: NEVER overwrite valid upstream output!
                            fallback_node = max(valid_prev, key=lambda r: (not is_local_mlx_node(r.node_id), len(r.content.strip())))
                            final_refined_output = fallback_node.content.strip()
                            final_delivery_node_id = fallback_node.node_id
                            turn_dish.ecg_trace.append(
                                {
                                    "event": "fallback",
                                    "track": "main",
                                    "text": f"终审节点 {critic_res.node_id} 失败回退（{err_reason}）→ 已自动交付上游节点 {fallback_node.node_id} 的完整有效输出",
                                    "concentration": 0.65,
                                    "ts": round(time.time(), 2),
                                }
                            )
                elif prim == "LOCAL_DISTILL":
                    hands_target = step_nodes[0] if step_nodes else str(brain_topo.get("hands_node") or "local_mlx")
                    distill_res = await run_local_distill(
                        node_id=hands_target,
                        original_prompt=safe_user_prompt,
                        upstream_results=cloud_results,
                        adapter=self.adapter,
                        settings=settings,
                        history_messages=local_history_messages or None,
                        rolling_summary=rolling_summary,
                        physician_orders_block=orders_block,
                    )
                    step_results = [distill_res]
                    if distill_res.ok and distill_res.content.strip():
                        distilled_output = distill_res.content.strip()
                elif prim == "MINIONS_FUNNEL":
                    funnel_res = await run_minions_funnel_step(safe_user_prompt, self.adapter, settings)
                    if funnel_res.ok and funnel_res.content:
                        cloud_prompt = f"前向脱水要点：\n{funnel_res.content}\n\n{notebook_prompt_block}{mm_prompt_block}原始问题：\n{safe_user_prompt}"
                    step_results = [funnel_res]
                else:
                    iso_out = await run_isolated_parallel(
                        step_nodes,
                        cloud_prompt,
                        cloud_system,
                        self.adapter,
                        settings,
                        history_messages=cloud_history_messages or None,
                        images=mm_vision_images or None,
                        documents=mm_pdf_docs or None,
                    )
                    step_results = iso_out["results"]
                    step_mem_guard = bool(iso_out.get("memory_guard_serialized_local"))

                if step_mem_guard:
                    memory_guard_any = True

                step_timings_by_node: Dict[str, Dict[str, Any]] = {}
                for res in step_results:
                    if not res.ok:
                        turn_dish.ecg_trace.append(
                            {
                                "event": "node_error",
                                "track": "main",
                                "text": f"⚠️ 节点 {res.node_id} 异常（{res.latency_ms}ms）：{str(res.error or '未知错误')[:280]}",
                                "concentration": 0.2,
                                "ts": round(time.time(), 2),
                            }
                        )
                    elif getattr(res, "truncated", False) or str(getattr(res, "finish_reason", "")).lower() in ("length", "max_tokens", "max_output_tokens"):
                        turn_dish.ecg_trace.append(
                            {
                                "event": "truncated",
                                "track": "main",
                                "text": f"⚠️ 节点 {res.node_id} 已触及 max_tokens 上限被截断（finish_reason={getattr(res, 'finish_reason', 'length')}）",
                                "concentration": 0.55,
                                "ts": round(time.time(), 2),
                            }
                        )
                    if prim not in ("MINIONS_FUNNEL", "LOCAL_DISTILL"):
                        # Deduplicate by node_id so the same node's verification is never appended twice
                        existing_idx = next((i for i, prev in enumerate(cloud_results) if prev.node_id == res.node_id), None)
                        if existing_idx is not None:
                            if res.ok and is_valid_model_text(res.content):
                                cloud_results[existing_idx] = res
                        else:
                            cloud_results.append(res)
                    elif prim == "LOCAL_DISTILL" and not cloud_results:
                        cloud_results.append(res)
                    spent_cny = round(spent_cny + res.cost_cny, 6)
                    turn_tokens += max(0, int(res.tokens_est or 0))
                    node_is_local = is_local_mlx_node(res.node_id)
                    record_billing_entry(
                        node_id=res.node_id,
                        cost_cny=res.cost_cny,
                        tokens_est=res.tokens_est,
                        source=f"swarm:{prim.lower()}",
                        run_id=run_id,
                        is_local=node_is_local,
                        session_id=persistent_session_id or None,
                    )
                    prev_entry = step_timings_by_node.get(res.node_id)
                    if prev_entry is None:
                        step_timings_by_node[res.node_id] = {
                            "node_id": res.node_id,
                            "latency_ms": res.latency_ms,
                            "ok": res.ok,
                            "cost_cny": res.cost_cny,
                            "is_local": node_is_local,
                            "error": res.error or "",
                            "model_used": res.model_used or "",
                            "rounds": 1,
                        }
                    else:
                        prev_entry["latency_ms"] = int(prev_entry["latency_ms"]) + int(res.latency_ms)
                        prev_entry["cost_cny"] = round(float(prev_entry["cost_cny"]) + float(res.cost_cny), 6)
                        prev_entry["ok"] = bool(res.ok)
                        if res.error:
                            prev_entry["error"] = res.error
                        if res.model_used:
                            prev_entry["model_used"] = res.model_used
                        prev_entry["rounds"] = int(prev_entry.get("rounds", 1)) + 1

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
                            "model_used": res.model_used or "",
                        },
                    }
                    yield {
                        "event": "budget_update",
                        "data": {
                            "spent_cny": spent_cny,
                            "turn_spent_cny": spent_cny,
                            "turn_tokens": turn_tokens,
                            "session_spent_cny": round(prior_session_spent + spent_cny, 6),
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

                step_node_timings = list(step_timings_by_node.values())
                formation_trace.append(
                    {
                        "step": step_idx,
                        "layer": step_idx,
                        "primitive": prim,
                        "parallel_mode": pmode or "serial",
                        "rounds_executed": step_discussion_rounds or 1,
                        "memory_guard_serialized_local": step_mem_guard,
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

        bypass_local_post = bool(
            final_refined_output
            and should_bypass_local_post_processing(final_delivery_node_id, local_only_locked=local_only_locked)
        )
        if bypass_local_post:
            distilled_output = ""
            discussion_synthesis = ""
            textual_gradient = ""

        disagreements = detect_disagreements(cloud_results, self.adapter) if effective_mode == "swarm" else []
        sanitized_ecg_notes: List[str] = []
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
            distilled_output=distilled_output,
            final_refined_output=final_refined_output,
            ecg_notes_out=sanitized_ecg_notes,
        )
        for note in sanitized_ecg_notes[:3]:
            turn_dish.ecg_trace.append(
                {
                    "event": "sanitize",
                    "track": "main",
                    "text": note,
                    "concentration": 0.5,
                    "ts": round(time.time(), 3),
                }
            )
        post_hook = self.plugins.dispatch_after_final_response(
            text=final_markdown,
            context={
                "raw_user_prompt": prompt,
                "project_id": project_id,
                "rhythm_id": active_pool,
                "turn_plugin_states": turn_plugin_states,
            },
        )
        if isinstance(post_hook.get("text"), str) and post_hook["text"].strip():
            final_markdown = post_hook["text"]
        for note in (post_hook.get("ecg_notes") or [])[:3]:
            turn_dish.ecg_trace.append(
                {
                    "event": "plugin_post",
                    "track": "main",
                    "text": note,
                    "concentration": 0.55,
                    "ts": round(time.time(), 3),
                }
            )
        delivery_label = (
            "本地闭环"
            if effective_mode == "local_only"
            else (
                "极简直出"
                if effective_mode == "chat"
                else ("本地蒸馏" if (distilled_output and not final_refined_output and not bypass_local_post) else "蜂群终审")
            )
        )

        # Persist ONLY (user_message, final_assistant_answer) into SQLite & trigger async compression if >6 turns
        if persistent_session_id:
            self.sessions.append_turn(
                session_id=persistent_session_id,
                user_message=prompt_for_memory,
                assistant_answer=final_markdown,
                mode=effective_mode,
                project_id=project_id,
            )
            self.sessions.schedule_async_compression(
                session_id=persistent_session_id,
                adapter=self.adapter,
                settings=settings,
                window_turns=SLIDING_WINDOW_TURNS,
            )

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

        # Record Pacemaker Offline RL Episode (`data/pacemaker_rl_episodes.jsonl`)
        episode = record_pacemaker_episode(
            prompt=prompt,
            session_id=persistent_session_id or None,
            project_id=project_id,
            mode=effective_mode,
            history_turns_loaded=history_turns_loaded,
            has_rolling_summary=has_rolling_summary,
            local_only_locked=local_only_locked,
            formation_plan=formation_plan,
            formation_trace=formation_trace,
            total_ms=total_ms,
            spent_cny=spent_cny,
            ok_nodes=ok_count,
            disagreement_count=len(disagreements),
        )

        # Record Dual-Track Local Evolution samples:
        # Track A (Conductor): fluid brain orchestration & task-linkage experience
        try:
            linked_desc = " / ".join(
                [f"来源:{s['title']}" for s in notebook_sources_used[:3]]
                + ([f"跨会话回忆:{len(episodic_hits)}条"] if episodic_hits else [])
            )
            record_conductor_sample(
                task_prompt=prompt,
                topology_mode=brain_topo["topology_mode"],
                formation_steps=formation_plan.get("steps") or [],
                active_orders=[o.get("content", "") for o in active_orders],
                linked_context=linked_desc,
                outcome_ok=ok_count > 0,
                cost_cny=spent_cny,
                total_ms=total_ms,
                lesson=brain_topo.get("reason", ""),
                source="swarm_conductor" if effective_mode == "swarm" else "chat_conductor",
            )
        except Exception:
            pass

        # Track B (Hands): cloud Teacher -> local Hands distillation sample
        try:
            valid_cloud_teachers = [
                r for r in cloud_results if r.ok and r.content.strip() and not is_local_mlx_node(r.node_id)
            ]
            if valid_cloud_teachers:
                best_teacher = max(valid_cloud_teachers, key=lambda r: len(r.content))
                subtask = "distill_synthesis" if distilled_output else (
                    "source_grounded_qa" if (notebook_sources_used or mm_doc_context) else "structured_response"
                )
                record_worker_distillation_sample(
                    subtask_type=subtask,
                    raw_input=f"{prompt[:600]}\n{(safe_notebook_text or safe_mm_context)[:1200]}",
                    teacher_output=best_teacher.content[:2600],
                    teacher_node=best_teacher.node_id,
                    student_output=distilled_output[:1600],
                    quality_score=0.9 if ok_count >= 2 else 0.82,
                )
        except Exception:
            pass

        # Stage 4: Diagnostic Health Checkup
        strengths: List[str] = [working_memory_label, f"🧠 动态大脑路径：{brain_topo['path_summary']}"]
        weaknesses: List[str] = []
        if notebook_sources_used:
            strengths.append(
                f"📚 Notebook 知识源锚定：已精准引用 {len(notebook_sources_used)} 份项目资料（{', '.join(s['title'] for s in notebook_sources_used[:3])}）。"
            )
        if episodic_hits:
            strengths.append(f"🕰️ FTS5 跨会话情景记忆：已自动关联 {len(episodic_hits)} 条过往对话线索。")
        if mm_summary_label:
            strengths.append(f"📎 {mm_summary_label}（已安全注入分析链路）。")
        if active_orders:
            strengths.append(f"🧭 已全链路注入 {len(active_orders)} 条生效核心指令（所有脑区 100% 可见）。")
        if redactions > 0:
            strengths.append(f"血脑屏障（BBB）成功脱敏拦截 {redactions} 处私密指纹，零私密数据出境。")
        else:
            strengths.append("血脑屏障全程锁定，云端请求仅携带脱敏共享上下文。")
        if formation_trace:
            chain_parts = []
            for s in formation_trace:
                pm = s.get("parallel_mode")
                tag = f"[{pm}]" if pm and pm != "serial" else ""
                chain_parts.append(f"L{s['step']}:{s['primitive']}{tag}({s['wall_ms']}ms)")
            strengths.append(f"动态串并融合 DAG：{' → '.join(chain_parts)}。")
        if distilled_output:
            strengths.append("⚗️ 本地免费下手（Hands）蒸馏收口完成（¥0 融合前序多路结论）。")
        if memory_guard_any:
            strengths.append("🛡️ 16GB 统一内存保护生效：检测到 ≥2 个本地 MLX 模型，本地分支已自动串行排队防 Swap。")
        if formation_plan.get("exploration_forced"):
            strengths.append("🎲 ε-greedy 探索锁触发：本次已执行 10% 云端抽检盲跑以防起搏器策略退化。")
        if evo_hooks_ctx:
            strengths.append("🧩 热挂载 evolution_hook 进化插件已实时生效。")
        if active_skills:
            strengths.append(f"SkillRL 自动唤醒 {len(active_skills)} 颗质粒：{', '.join(s.name for s in active_skills)}。")
        if pitfalls:
            strengths.append(f"Active Dual-RAG 已注入 {len(pitfalls)} 条历史避坑警示。")
        if not fuse_tripped_msg:
            strengths.append(f"ATP 预算受控：本次消耗 ¥{spent_cny:.4f} / ¥{limit_cny:.3f}。")

        if local_degraded:
            weaknesses.append(f"本地 Apple MLX 异常/离线：{local_error_detail or '127.0.0.1:8080 不可达'}，已平滑降级。")
        if brain_topo.get("failover_used"):
            weaknesses.append(f"⚡ 动态大脑已启用冷静期自适应接力：{brain_topo.get('cooldown_reason', '本地超时')}。")
        if slow_nodes:
            weaknesses.append(f"检测到木桶耗时慢节点：{', '.join(slow_nodes)}，建议在突触图谱中修剪或替换。")
        if fuse_tripped_msg:
            weaknesses.append(fuse_tripped_msg)

        proposal_created = None
        if slow_nodes:
            slowest = slow_nodes[0]
            proposal_created = create_proposal(
                title=f"修剪慢节点 {self.adapter.get_display_name(slowest)}",
                rationale=f"在任务 {run_id} 中节点 {slowest} 响应偏慢（阈值 {slow_threshold}ms）成为木桶短板，建议降低其突触权重并移出默认并发组。",
                patch={"prune_node": slowest},
                source="system_diagnostic",
                project_id=project_id,
            )
            yield {"event": "proposal_created", "data": proposal_created}

        session_spent_cny = round(prior_session_spent + spent_cny, 6)
        upstream_sources: List[Dict[str, Any]] = []
        seen_src_ids = set()
        for r in cloud_results:
            if r.ok and r.content.strip() and r.node_id not in seen_src_ids:
                seen_src_ids.add(r.node_id)
                upstream_sources.append(
                    {
                        "node_id": r.node_id,
                        "label": self.adapter.get_display_name(r.node_id),
                        "latency_ms": r.latency_ms,
                        "cost_cny": r.cost_cny,
                        "excerpt": _extract_substantive_excerpt(r.content, max_chars=180),
                        "full_text": r.content.strip()[:6000],
                    }
                )

        # Synaptic Concentration Dish recording + 0-token pure-Python Fast-Loop tuning
        ok_results = [r for r in cloud_results if r.ok and r.content.strip()]
        primary_card = None
        for idx_r, r in enumerate(ok_results):
            excerpt_payload = _extract_substantive_excerpt(r.content, max_chars=260) or r.content.strip()[:260]
            art_id = turn_dish.store_artifact(
                r.content.strip(),
                node_id=r.node_id,
                bee_id=f"{r.node_id}#bee_{idx_r + 1}",
                track="main",
                stance="explore" if idx_r == 0 else "verify",
                latency_ms=r.latency_ms,
                cost_cny=r.cost_cny,
            )
            if idx_r == 0:
                primary_card = turn_dish.emit_card(
                    card_type="hypothesis",
                    payload=excerpt_payload,
                    concentration=0.48,
                    artifact_id=art_id,
                    bee_id=f"{r.node_id}#bee_1",
                    model_id=r.node_id,
                    track="main",
                )
            elif primary_card is not None:
                turn_dish.update_field(
                    primary_card["id"],
                    "confirm",
                    reason=f"{self.adapter.get_display_name(r.node_id)} 复核确认",
                    actor_bee_id=f"{r.node_id}#bee_{idx_r + 1}",
                    actor_model_id=r.node_id,
                    actor_stance="verify",
                )
        if not ok_results and final_markdown.strip():
            local_art_id = turn_dish.store_artifact(
                final_markdown.strip(),
                node_id="local_mlx",
                bee_id="local_mlx#bee_1",
                track="main",
                stance="synthesize",
            )
            turn_dish.emit_card(
                card_type="hypothesis",
                payload=_extract_substantive_excerpt(final_markdown, max_chars=260) or final_markdown.strip()[:260],
                concentration=0.45,
                artifact_id=local_art_id,
                bee_id="local_mlx#bee_1",
                model_id="local_mlx",
                track="main",
            )
        elif primary_card is not None and len(ok_results) >= 2:
            turn_dish.apply_lateral_inhibition(primary_card["id"], reason="高置信主线胜出")

        prev_user_prompt = str(recent_turns[-1].get("user_message") or "") if recent_turns else ""
        had_node_error = any(not r.ok for r in cloud_results)
        implicit_pain = detect_implicit_pain_signals(
            prompt=prompt,
            final_markdown=final_markdown,
            had_node_error=had_node_error,
            spent_cny=spent_cny,
            budget_limit_cny=limit_cny,
            previous_user_prompt=prev_user_prompt,
        )
        metabolic_mode_used = str(brain_topo.get("mode") or "emergent")
        if metabolic_mode_used in ("auto", "hybrid_dual", "council"):
            metabolic_mode_used = "emergent"
        synaptic_tune = run_fast_loop_tuning(
            prompt=prompt,
            nodes_used=[r.node_id for r in ok_results] or [r.node_id for r in cloud_results],
            metabolic_mode=metabolic_mode_used,
            pool_name=active_pool,
            explicit_rating=None,
            implicit_signals=implicit_pain,
            spent_cny=spent_cny,
            total_ms=total_ms,
            complete_delivery=bool(final_markdown.strip()) and ("implicit_code_truncation" not in implicit_pain),
            card_events=[
                {
                    "type": c.get("type", "hypothesis"),
                    "track": c.get("track", "main"),
                    "concentration": float(c.get("concentration", 0.0)),
                    "cross_confirmed": len(turn_dish._source_models.get(cid, set())) >= 2,
                }
                for cid, c in turn_dish.cards.items()
            ],
        )
        # Standard Microkernel Hook 2: push read-only post-turn telemetry to enabled plugins
        turn_pain_score = min(1.0, 0.35 * len(implicit_pain) + (0.25 if had_node_error else 0.0))
        self.plugins.dispatch_after_turn_feedback(
            {
                "turn_id": run_id,
                "rhythm_id": active_pool,
                "project_id": project_id,
                "routing_confidence": float(rhythm_decision.get("confidence", 0.85)),
                "pain_score": round(turn_pain_score, 4),
                "delta_beta": float(synaptic_tune.get("delta_beta", 0.0)),
                "delta_lambda": float(synaptic_tune.get("delta_lambda", 0.0)),
                "task_tags": [classify_task_signature(prompt)],
                "spent_cny": round(float(spent_cny), 6),
                "total_ms": int(total_ms),
                "node_metrics": [
                    {
                        "node_id": str(r.node_id),
                        "model_used": str(r.model_used or r.node_id),
                        "ok": bool(r.ok),
                        "latency_ms": int(r.latency_ms or 0),
                        "cost_cny": round(float(r.cost_cny or 0.0), 6),
                        "tokens_est": int(r.tokens_est or 0),
                    }
                    for r in cloud_results
                ],
            }
        )

        rhythm_display = rhythm_decision["display_name"]
        synaptic_ecg_lines = [
            str(entry.get("text") or "")
            for entry in turn_dish.get_compact_ecg_lines(max_lines=5)
            if isinstance(entry, dict) and entry.get("text")
        ]
        if thalamocortical_meta.get("ecg_header"):
            hdr = str(thalamocortical_meta["ecg_header"])
            synaptic_ecg_lines = [hdr, *[ln for ln in synaptic_ecg_lines if ln != hdr]][:5]
        if not synaptic_ecg_lines:
            synaptic_ecg_lines = [
                f"⚡ 节律 [{rhythm_display}] · 节点 {ok_count}/{max(1, len(cloud_results))} 完成收口"
            ]
        synaptic_snapshot = {
            "pool": active_pool,
            "pool_label": rhythm_display,
            "rhythm": rhythm_decision,
            "thalamocortical": thalamocortical_meta,
            "generation": int(synaptic_tune.get("generation", pool_weights.get("generation", 1))),
            "lambda": synaptic_tune.get("lambda", pool_weights["lambda"]),
            "alpha": synaptic_tune.get("alpha", pool_weights["alpha"]),
            "beta": synaptic_tune.get("beta", pool_weights["beta"]),
            "implicit_pain": implicit_pain,
            "rolled_back": bool((synaptic_tune.get("rollback_event") or {}).get("rolled_back")),
            "lines": synaptic_ecg_lines,
        }
        yield {"event": "synaptic_ecg", "data": synaptic_snapshot}

        yield {
            "event": "diagnostic",
            "data": {
                "run_id": run_id,
                "episode_id": episode["episode_id"],
                "pacemaker_reward": episode["reward"],
                "exploration_forced": bool(formation_plan.get("exploration_forced", False)),
                "memory_guard_triggered": memory_guard_any,
                "session_id": persistent_session_id or None,
                "total_ms": total_ms,
                "spent_cny": spent_cny,
                "turn_spent_cny": spent_cny,
                "turn_tokens": turn_tokens,
                "session_spent_cny": session_spent_cny,
                "limit_cny": limit_cny,
                "ok_nodes": ok_count,
                "total_nodes": len(active_cloud_nodes),
                "active_orders_count": len(active_orders),
                "history_turns_loaded": history_turns_loaded,
                "total_history_turns": total_history_turns,
                "has_rolling_summary": has_rolling_summary,
                "rolling_summary_chars": len(rolling_summary),
                "working_memory_label": working_memory_label,
                "formation_trace": formation_trace,
                "brain_topology": brain_topo,
                "synaptic_pool": active_pool,
                "rhythm": rhythm_decision,
                "thalamocortical": thalamocortical_meta,
                "synaptic_generation": synaptic_snapshot["generation"],
                "synaptic_ecg": synaptic_ecg_lines,
                "notebook_sources_used": notebook_sources_used,
                "episodic_hits_count": len(episodic_hits),
                "strengths": strengths,
                "weaknesses": weaknesses,
                "proposal_id": proposal_created["id"] if proposal_created else None,
            },
        }

        yield {
            "event": "final_artifact",
            "data": {
                "run_id": run_id,
                "episode_id": episode["episode_id"],
                "pacemaker_reward": episode["reward"],
                "session_id": persistent_session_id or None,
                "mode": effective_mode,
                "delivery_label": delivery_label,
                "title": "Kanade 提纯协奏交付" if effective_mode == "swarm" else "Kanade 轻量回复",
                "markdown": final_markdown,
                "contract": contract_text,
                "plugin_view": plugin_payload,
                "disagreements": disagreements,
                "formation": formation_trace,
                "formation_plan": formation_plan,
                "brain_topology": brain_topo,
                "synaptic_pool": active_pool,
                "rhythm": rhythm_decision,
                "synaptic_generation": synaptic_snapshot["generation"],
                "synaptic_ecg": synaptic_ecg_lines,
                "notebook_sources_used": notebook_sources_used,
                "episodic_hits_count": len(episodic_hits),
                "textual_gradient": textual_gradient,
                "active_skill_ids": [s.id for s in active_skills],
                "active_orders_count": len(active_orders),
                "pitfall_warnings": pitfalls,
                "edges_used": edges_used,
                "nodes_used": [r.node_id for r in cloud_results],
                "upstream_sources": upstream_sources,
                "growth_logged": growth_logged,
                "history_turns_loaded": history_turns_loaded,
                "has_rolling_summary": has_rolling_summary,
                "spent_cny": spent_cny,
                "turn_spent_cny": spent_cny,
                "turn_tokens": turn_tokens,
                "session_spent_cny": session_spent_cny,
                "total_ms": total_ms,
                "node_count": ok_count,
            },
        }

        if not fuse_tripped_msg:
            yield {
                "event": "ecg_state",
                "data": {"state": "rest", "bpm": 68, "amplitude": 1.0, "color": "emerald", "label": "窦性平稳 · 交付完成"},
            }

    @staticmethod
    def _strip_meta_delivery_headings(text: str) -> str:
        """Strip legacy system-explanatory headings/footers and internal swarm peer chatter."""
        cleaned, _ = sanitize_final_deliverable(text)
        return cleaned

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
        distilled_output: str = "",
        final_refined_output: str = "",
        ecg_notes_out: Optional[List[str]] = None,
    ) -> str:
        """Purify multi-node outputs into ONE clean deliverable without meta shells or peer chatter."""
        parts: List[str] = []

        if fuse_tripped_msg:
            parts.append(f"> ⚠️ **物理熔断保护已触发**：{fuse_tripped_msg}\n")

        if plugin_payload:
            p_note = str(plugin_payload.get("ecg_markdown") or plugin_payload.get("slide_markdown") or "").strip()
            if p_note and ecg_notes_out is not None:
                ecg_notes_out.append(p_note)

        all_ok = [r for r in cloud_results if r.ok and is_valid_model_text(r.content)]
        valid = [r for r in all_ok if not is_internal_triage_json(r.content)]

        def _clean(raw_text: str) -> str:
            body, notes = sanitize_final_deliverable(raw_text)
            if notes and ecg_notes_out is not None:
                ecg_notes_out.extend(notes)
            return body

        clean_distilled = (
            _clean(distilled_output)
            if (is_valid_model_text(distilled_output) and not is_internal_triage_json(distilled_output))
            else ""
        )
        clean_refined = (
            _clean(final_refined_output)
            if (is_valid_model_text(final_refined_output) and not is_internal_triage_json(final_refined_output))
            else ""
        )

        if clean_refined:
            # Final pipeline node already absorbed & repaired upstream drafts into a standalone deliverable
            parts.append(clean_refined)
        elif clean_distilled:
            parts.append(clean_distilled)
        elif valid:
            # Prefer natural-language cloud deliverable over local fallback when selecting primary answer
            primary = max(valid, key=lambda r: (not is_local_mlx_node(r.node_id), len(r.content.strip())))
            if final_refined_output and not is_valid_model_text(final_refined_output) and ecg_notes_out is not None:
                ecg_notes_out.append(f"终审节点返回无效文本，已自动回退至上游节点 {primary.node_id} 的有效输出")
            parts.append(_clean(primary.content))
        else:
            parts.append(
                f"> 暂未获取到模型正文响应，以下为当前基线参考：\n\n{contract}"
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
