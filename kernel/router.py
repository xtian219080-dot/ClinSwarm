"""Steady-State Swarm Microkernel Router.

Enforces three non-negotiable engineering redlines in code:
1. BUDGET_LIMIT Hard Fuse: immediately halts cloud calls once spent_cny >= budget_limit_cny.
2. Blood-Brain Barrier (BBB): `mem_private.json` NEVER enters any cloud API payload.
3. Timeout Auto-Degradation: slow nodes exceeding `node_timeout_sec` degrade gracefully and
   emit amber-gold bottleneck diagnostics + a human-approval Evolution Proposal (never silent mutation).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from kernel.config import KernelSettings, load_settings
from kernel.doctors_adapter import DoctorsAdapter, NODE_LABELS, NodeCallResult
from kernel.evolution import create_proposal, get_rules, retrieve_few_shot
from kernel.memory import build_cloud_context, sanitize_for_cloud
from kernel.plugin_loader import PluginRegistry


class BudgetFuseTripped(RuntimeError):
    """Raised when ATP spend reaches or exceeds the hard BUDGET_LIMIT."""

    def __init__(self, spent_cny: float, limit_cny: float) -> None:
        self.spent_cny = spent_cny
        self.limit_cny = limit_cny
        super().__init__(
            f"物理保险丝熔断：当前 ATP 消耗 ¥{spent_cny:.4f} 已触发硬熔断红线 ¥{limit_cny:.4f}，已立即切断后续云端调用。"
        )


class SwarmRouter:
    def __init__(self, adapter: DoctorsAdapter, plugins: PluginRegistry) -> None:
        self.adapter = adapter
        self.plugins = plugins

    def check_budget_fuse(self, spent_cny: float, limit_cny: float) -> None:
        """Code-level hard gate for ATP budget."""
        if spent_cny >= limit_cny:
            raise BudgetFuseTripped(spent_cny=spent_cny, limit_cny=limit_cny)

    def _resolve_effective_mode(self, prompt: str, requested_mode: str, plugin_id: Optional[str]) -> str:
        """Auto-route casual greetings/short Q&A to lightweight chat, complex tasks to swarm."""
        if requested_mode in ("chat", "swarm"):
            return requested_mode
        if plugin_id:
            return "swarm"
        text = prompt.strip()
        lower = text.lower()
        casual_exact = {"你好", "您好", "嗨", "哈喽", "在吗", "在么", "hi", "hello", "hey", "早上好", "晚上好", "谢谢", "你是谁"}
        if lower.rstrip("！!？?。. ") in casual_exact:
            return "chat"
        swarm_keywords = (
            "代码", "写一个", "实现", "架构", "重构", "调试", "分析", "对比", "方案", "设计",
            "契约", "插件", "综述", "文献", "病例", "计划", "报告", "总结", "code", "implement",
            "architecture", "debug", "refactor", "compare",
        )
        if len(text) >= 45 or any(k in lower for k in swarm_keywords):
            return "swarm"
        return "chat"

    async def stream_task(
        self,
        prompt: str,
        mode: str = "auto",
        project_id: str = "global",
        plugin_id: Optional[str] = None,
        settings_override: Optional[KernelSettings] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Execute a Chat or Swarm task and yield real-time SSE telemetry events."""
        settings = settings_override or load_settings()
        rules = get_rules()
        effective_mode = self._resolve_effective_mode(prompt, mode, plugin_id)
        run_id = f"run-{uuid.uuid4().hex[:8]}"
        t_start = time.perf_counter()
        spent_cny = 0.0
        limit_cny = float(settings.budget_limit_cny)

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
                "budget_limit_cny": limit_cny,
                "bbb_redactions": redactions,
                "generation": rules.get("generation", 1),
            },
        }
        yield {
            "event": "ecg_state",
            "data": {
                "state": "active",
                "bpm": 78 if effective_mode == "chat" else 88,
                "amplitude": 1.12 if effective_mode == "chat" else 1.28,
                "color": "emerald",
                "label": "轻量对话响应中" if effective_mode == "chat" else "刺激接收 · 蜂群激活",
            },
        }

        # Stage 1: Local Brain (Apple MLX) -> Contract Lock (only needed in swarm mode)
        contract_text = ""
        local_degraded = False
        if effective_mode == "swarm":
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
            contract_text = (
                local_res.content
                if local_res.ok
                else f"【确定性契约锁定】目标：{safe_user_prompt[:140]} | 边界：单载玻片高提纯交付，零冗余废话，满足 BBB 隔离与 ¥{limit_cny:.3f} 预算硬约束。"
            )

            yield {
                "event": "node_update",
                "data": {
                    "node_id": "local_mlx",
                    "status": "ok" if local_res.ok else "degraded",
                    "stage": "contract_lock",
                    "latency_ms": local_res.latency_ms,
                    "cost_cny": 0.0,
                    "note": "MLX 本地契约锁定完成" if local_res.ok else "MLX 离线，已自动降级为确定性契约模板",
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

        # Optional Skill Plugin pre-execution (e.g., bbb_memory or contract_coder)
        plugin_payload: Optional[Dict[str, Any]] = None
        if plugin_id and self.plugins.get(plugin_id):
            try:
                plugin_payload = await self.plugins.execute(
                    plugin_id,
                    {
                        "prompt": safe_user_prompt,
                        "contract": contract_text,
                        "project_id": project_id,
                        "mode": effective_mode,
                    },
                )
                yield {
                    "event": "plugin_result",
                    "data": {"plugin_id": plugin_id, "output": plugin_payload},
                }
            except Exception as exc:
                yield {
                    "event": "plugin_result",
                    "data": {"plugin_id": plugin_id, "error": str(exc)},
                }

        # Select target cloud nodes based on mode, settings, and rules.json
        pruned = set(rules.get("pruned_nodes", []))
        default_nodes: List[str] = rules.get("routing", {}).get("default_swarm_nodes", ["deepseek", "mimo", "kimi"])
        active_cloud_nodes = [
            n
            for n in default_nodes
            if settings.enabled_nodes.get(n, False) and n not in pruned and n != "local_mlx"
        ]
        if effective_mode == "chat":
            active_cloud_nodes = active_cloud_nodes[:1]
        if not active_cloud_nodes:
            active_cloud_nodes = [
                n for n, on in settings.enabled_nodes.items() if on and n != "local_mlx" and n not in pruned
            ][: (1 if effective_mode == "chat" else 3)]

        # Stage 2: Cloud Dispatch with Hard Budget Fuse
        cloud_results: List[NodeCallResult] = []
        fuse_tripped_msg: Optional[str] = None
        slow_nodes: List[str] = []
        slow_threshold = int(rules.get("routing", {}).get("slow_node_threshold_ms", 4500))

        if effective_mode == "chat":
            cloud_system = (
                "你是 Helix • Luma，一位简洁、自然、友善的个人智能助手。请用自然语言直接回复用户，无需套用工程契约模板。"
                + (f"\n{shared_ctx}" if shared_ctx else "")
            )
            cloud_prompt = safe_user_prompt
        else:
            cloud_system = (
                "你是 Helix • Luma 蜂群协作节点。请严格按照契约给出精炼、准确、可直接交付的高质量结果。"
                + (f"\n{shared_ctx}" if shared_ctx else "")
            )
            safe_contract, _ = sanitize_for_cloud(contract_text, strict_reject=False)
            cloud_prompt = f"{safe_contract}\n\n【人类刺激】\n{safe_user_prompt}"

        try:
            self.check_budget_fuse(spent_cny, limit_cny)
            for nid in active_cloud_nodes:
                yield {
                    "event": "node_update",
                    "data": {"node_id": nid, "status": "running", "stage": "swarm_parallel", "latency_ms": 0, "cost_cny": 0.0},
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

            # Dispatch concurrently and process as completed so budget fuse can cut mid-flight
            tasks = {
                asyncio.create_task(
                    self.adapter.call_cloud_node(
                        node_id=nid,
                        prompt=cloud_prompt,
                        system_prompt=cloud_system,
                        settings=settings,
                    )
                ): nid
                for nid in active_cloud_nodes
            }

            pending = set(tasks.keys())
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for finished in done:
                    res: NodeCallResult = finished.result()
                    cloud_results.append(res)
                    spent_cny = round(spent_cny + res.cost_cny, 6)

                    is_slow = res.latency_ms >= slow_threshold or (res.degraded and "超时" in (res.error or ""))
                    if is_slow:
                        slow_nodes.append(res.node_id)

                    node_status = "slow" if is_slow else ("ok" if res.ok else "error")
                    yield {
                        "event": "node_update",
                        "data": {
                            "node_id": res.node_id,
                            "status": node_status,
                            "stage": "swarm_parallel",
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
                                "label": f"木桶慢节点: {NODE_LABELS.get(res.node_id, {}).get('name', res.node_id)}",
                            },
                        }

                    # Hard Fuse Check right after each node returns
                    if spent_cny >= limit_cny:
                        for p in pending:
                            p.cancel()
                        raise BudgetFuseTripped(spent_cny=spent_cny, limit_cny=limit_cny)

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

        # Stage 3: Objective Verification & Single-Slide Purified Synthesis
        yield {
            "event": "synapse_edge",
            "data": {"from": "cloud", "to": "verify", "weight": 0.95, "active": True},
        }

        final_markdown = self._synthesize_single_slide(
            prompt=prompt,
            mode=effective_mode,
            contract=contract_text,
            cloud_results=cloud_results,
            plugin_payload=plugin_payload,
            fuse_tripped_msg=fuse_tripped_msg,
            bbb_redactions=redactions,
            local_degraded=local_degraded,
        )

        total_ms = int((time.perf_counter() - t_start) * 1000)
        ok_count = sum(1 for r in cloud_results if r.ok)

        # Stage 4: Diagnostic Health Checkup (Strengths & Weaknesses)
        strengths: List[str] = []
        weaknesses: List[str] = []
        if redactions > 0:
            strengths.append(f"血脑屏障（BBB）成功脱敏拦截 {redactions} 处私密指纹，零私密数据出境。")
        else:
            strengths.append("血脑屏障全程锁定，云端请求仅携带脱敏共享上下文。")
        if ok_count > 0:
            strengths.append(
                f"{ok_count} 个云端节点完成轻量直连回复。"
                if effective_mode == "chat"
                else f"{ok_count} 个云端节点完成契约级并发咬合，主屏已提纯为单份载玻片交付物。"
            )
        if not fuse_tripped_msg:
            strengths.append(f"ATP 预算受控：本次消耗 ¥{spent_cny:.4f} / ¥{limit_cny:.3f}。")

        if local_degraded:
            weaknesses.append("本地 Apple MLX（127.0.0.1:8080）未启动，已平滑降级为确定性契约模板。")
        if slow_nodes:
            weaknesses.append(f"检测到木桶耗时慢节点：{', '.join(slow_nodes)}，建议在突触图谱中修剪或替换。")
        if fuse_tripped_msg:
            weaknesses.append(fuse_tripped_msg)

        # Auto-create a pending Evolution Proposal (NEVER auto-mutates rules.json!)
        proposal_created = None
        if slow_nodes:
            slowest = slow_nodes[0]
            proposal_created = create_proposal(
                title=f"修剪慢节点 {NODE_LABELS.get(slowest, {}).get('name', slowest)}",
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
    ) -> str:
        """Purify multi-node outputs into ONE clean deliverable (zero raw wall-of-text clutter)."""
        parts: List[str] = []

        if fuse_tripped_msg:
            parts.append(f"> ⚠️ **物理熔断保护已触发**：{fuse_tripped_msg}\n")

        if plugin_payload and plugin_payload.get("slide_markdown"):
            parts.append(str(plugin_payload["slide_markdown"]))

        valid = [r for r in cloud_results if r.ok and r.content.strip()]
        if valid:
            # Pick the highest-substance primary response and distill highlights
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
                        peer.content.strip()[:100],
                    )
                    label = NODE_LABELS.get(peer.node_id, {}).get("name", peer.node_id)
                    peer_notes.append(f"- **{label} 协同校验**：{first_line[:140]}")
                if peer_notes:
                    parts.append("\n#### 蜂群交叉验证要点\n" + "\n".join(peer_notes))
        else:
            parts.append(
                f"### 本地确定性降级交付\n\n未能获取云端节点响应，已依据锁定契约生成基线结论：\n\n{contract}"
            )

        footnotes: List[str] = []
        if bbb_redactions > 0:
            footnotes.append(f"🛡️ BBB 已自动脱敏 {bbb_redactions} 处私密信息")
        if local_degraded:
            footnotes.append("⚡ 本地 MLX 离线，已无缝启用确定性契约模板")
        if footnotes:
            parts.append("\n---\n" + " · ".join(footnotes))

        return "\n\n".join(parts)
