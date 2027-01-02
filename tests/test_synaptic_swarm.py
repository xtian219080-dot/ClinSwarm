"""Comprehensive unit tests for Kanade Synaptic Swarm Microkernel + Patch 1 + Patch 2.

Covers:
1. Two-layer card epitope vs artifact_store separation, effect-first payload preservation (no rigid 80-char cutoff), unlimited tracks.
2. Fault-tolerant local thalamus JSON repair + 2-strike cloud System-2 takeover.
3. Same-model cloning (`bee_id`, isolated `messages`, stance-differentiated temperatures):
   - Cloud same-model clones execute via true physical `asyncio.gather` concurrency.
   - Local MLX same-model clones share 1 instance via single-concurrency time-sliced serial switching.
4. Single-bee cap (<=0.5), cross-vendor (`alpha_cross_vendor`) vs same-model adversarial clone (`alpha_same_model < alpha_cross_vendor`), firing threshold (>=0.8).
5. Track-scoped lateral inhibition (same track only; other tracks untouched), natural lambda evaporation,
   `depends_on` upstream evidence card injection, multi-track clean assembly, single-track backward compat,
   and slow-brain pure-JSON track decomposition.
6. AST-whitelisted formula evaluator blocking code injection (`__import__`, `eval`, `open`, attribute access).
7. Immutable Brainstem Constitution hard locks: budget fuse (¥0.50), max 5 bees/turn, BBB physical cloud block,
   and Direct Delivery Gate skipping trailing local distill & blackboard concatenation.
8. Human orders: frictionless supersede-on-conflict (`status="superseded"`), `orders.json` mirror, dual-layer top injection.
9. Pure-Python Fast-Loop (0 tokens) + 4 isolated neuromodulator pools (zero cross-pool contamination)
   + Spinal Reflex Memory (3 consecutive reflex adoptions) + Homeostatic Trust Rebound (floor >= 0.30 & idle rebound toward 1.0).
10. Slow-Loop 3 safety valves (AST, offline replay with sovereignty > metabolic > completeness, Gen N canary 5-turn silent auto-rollback)
    + freeze & 1-click rollback.
11. ResNet residual intent anchor mandatory injection, DAG cycle breaker (automatic latest-edge disconnect + log),
    and per-track falsification refractory period blacklist propagation.
12. FastAPI endpoints (`/api/synaptic/state`, `/api/synaptic/freeze`, `/api/synaptic/rollback`, `/api/brain/topology`)
    and frontend UI verification in `static/index.html` (preserving Notebook & Live Canvas).
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

import kernel.orders as orders_mod
import kernel.synaptic_evolution as evo_mod
from kernel.config import KernelSettings
from kernel.doctors_adapter import NodeCallResult
from kernel.orchestrator import should_bypass_local_post_processing
from kernel.synaptic_field import (
    SINGLE_BEE_CONCENTRATION_CAP,
    SynapticConcentrationDish,
    UnsafeFormulaError,
    clean_evidence_payload,
    safe_eval_synaptic_formula,
    validate_formula_expression,
)
from kernel.synaptic_kernel import (
    BBBNetworkBlockedError,
    BRAINSTEM_CONSTITUTION,
    BrainstemFuseError,
    SynapticSwarmKernel,
    decompose_tracks_with_slow_brain,
    parse_thalamus_tool_commands,
    resolve_stance_temperature,
)


class MockSwarmAdapter:
    """Deterministic async mock adapter tracking concurrency, temperature, prompts, and local/cloud calls."""

    def __init__(self, *, cloud_delay: float = 0.04, local_delay: float = 0.03) -> None:
        self.cloud_delay = cloud_delay
        self.local_delay = local_delay
        self.calls: List[Dict[str, Any]] = []
        self.active_cloud = 0
        self.max_cloud_concurrent = 0
        self.active_local = 0
        self.max_local_concurrent = 0
        self.canned_local_responses: List[str] = []
        self.canned_cloud_responses: Dict[str, List[str]] = {}

    def get_display_name(self, node_id: str) -> str:
        return f"Mock[{node_id}]"

    async def call_cloud_node(
        self,
        node_id: str,
        prompt: str,
        system_prompt: str,
        settings: KernelSettings,
        max_tokens: int = 16384,
        history_messages: Optional[List[Dict[str, str]]] = None,
        attachments: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
    ) -> NodeCallResult:
        self.active_cloud += 1
        self.max_cloud_concurrent = max(self.max_cloud_concurrent, self.active_cloud)
        try:
            self.calls.append(
                {
                    "kind": "cloud",
                    "node_id": node_id,
                    "prompt": prompt,
                    "system_prompt": system_prompt,
                    "max_tokens": max_tokens,
                    "history_messages": list(history_messages or []),
                    "temperature": temperature,
                }
            )
            await asyncio.sleep(self.cloud_delay)
            q = self.canned_cloud_responses.get(node_id)
            if q:
                content = q.pop(0)
            else:
                content = (
                    f"完整专业交付报告（由 {node_id} 产出，temp={temperature}）：\n"
                    "包含关键前提、定量阈值（95% CI 1.12-1.84）与临床禁忌校验。\n"
                    '```json\n{"type": "hypothesis", "payload": "完整最小证据单元：阈值1.12-1.84，排除禁忌症。", "concentration": 0.48, "self_fit": {"capable": true, "gap": ""}}\n```'
                )
            return NodeCallResult(
                node_id=node_id,
                ok=True,
                content=content,
                latency_ms=42,
                cost_cny=0.05,
                model_used=node_id,
            )
        finally:
            self.active_cloud -= 1

    async def call_local_mlx(
        self,
        prompt: str,
        system_prompt: str,
        settings: KernelSettings,
        max_tokens: int = 1024,
        history_messages: Optional[List[Dict[str, str]]] = None,
        node_id: str = "local_mlx",
        enable_thinking: Optional[bool] = False,
        temperature: Optional[float] = None,
    ) -> NodeCallResult:
        self.active_local += 1
        self.max_local_concurrent = max(self.max_local_concurrent, self.active_local)
        try:
            self.calls.append(
                {
                    "kind": "local",
                    "node_id": node_id,
                    "prompt": prompt,
                    "system_prompt": system_prompt,
                    "max_tokens": max_tokens,
                    "history_messages": list(history_messages or []),
                    "temperature": temperature,
                }
            )
            await asyncio.sleep(self.local_delay)
            if self.canned_local_responses:
                content = self.canned_local_responses.pop(0)
            else:
                content = (
                    f"本地模型 {node_id} 独立输出（temp={temperature}）\n"
                    '```json\n{"type": "hypothesis", "payload": "本地最小完整证据单元", "concentration": 0.45, "self_fit": {"capable": true, "gap": ""}}\n```'
                )
            return NodeCallResult(
                node_id=node_id,
                ok=True,
                content=content,
                latency_ms=30,
                cost_cny=0.0,
                model_used=node_id,
            )
        finally:
            self.active_local -= 1


@pytest.fixture()
def isolated_synaptic_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(evo_mod, "SYNAPTIC_WEIGHTS_PATH", tmp_path / "synaptic_weights.json")
    monkeypatch.setattr(evo_mod, "SYNAPTIC_TRAJECTORIES_PATH", tmp_path / "synaptic_trajectories.jsonl")
    monkeypatch.setattr(orders_mod, "ORDERS_PATH", tmp_path / "physician_orders.json")
    monkeypatch.setattr(orders_mod, "ORDERS_JSON_PATH", tmp_path / "orders.json")
    monkeypatch.setattr(orders_mod, "BRAIN_SPECIALIZATION_PATH", tmp_path / "brain_org_specialization.jsonl")
    evo_mod.ensure_synaptic_files()
    orders_mod.ensure_order_files()
    return tmp_path


# ---------------------------------------------------------------------------
# 1. Two-layer Epitope / Artifact Drawer + Effect-First Loosening
# ---------------------------------------------------------------------------

def test_epitope_drawer_separation_and_effect_first_loosening() -> None:
    dish = SynapticConcentrationDish()
    long_html = "<!doctype html><html><body><h1>Live Dashboard</h1>" + ("x" * 5000) + "</body></html>"
    art_id = dish.store_artifact(long_html, node_id="cf_opus", bee_id="cf_opus#exp1", track="code")

    # Payload > 80 chars MUST NOT be truncated to 80 chars (effect-first loosening!)
    detailed_payload = (
        "核心结论：在脓毒症休克早期复苏中，平衡晶体液 30mL/kg 为一线首选（95% CI: 0.78-0.94），"
        "合并心源性肺水肿或严重高钾血症为明确禁忌，需配合动态脉压变异度（PPV > 13%）实时滴定。"
    )
    assert len(detailed_payload) > 95
    card = dish.emit_card(
        card_type="hypothesis",
        payload=detailed_payload,
        concentration=0.92,  # Attempt over-confident single-bee score -> MUST be capped at <= 0.5
        artifact_id=art_id,
        bee_id="cf_opus#exp1",
        model_id="cf_opus",
        track="code",
    )

    assert card["concentration"] <= SINGLE_BEE_CONCENTRATION_CAP
    assert len(card["payload"]) == len(clean_evidence_payload(detailed_payload))
    assert "95% CI: 0.78-0.94" in card["payload"]
    assert "PPV > 13%" in card["payload"]

    # Epitope list strictly omits full HTML content
    epitopes = dish.list_epitopes()
    assert len(epitopes) == 1
    assert "content" not in epitopes[0]
    assert epitopes[0]["artifact_id"] == art_id
    assert dish.get_artifact(art_id)["content"] == long_html

    # Unlimited tracks (>3 tracks allowed without artificial cap)
    dish.register_tracks(
        [
            {"track": "clinical_safety", "goal": "禁忌核查"},
            {"track": "biostats", "goal": "统计学验证"},
            {"track": "code_impl", "goal": "交互可视化"},
            {"track": "exec_summary", "goal": "结论汇总", "depends_on": ["clinical_safety", "biostats"]},
            {"track": "appendix", "goal": "参考文献核对"},
        ]
    )
    assert len(dish.tracks) >= 5


# ---------------------------------------------------------------------------
# 2. Single-bee Cap, Cross-Vendor vs Same-Model Adversarial Confirmation, Track-Scoped Lateral Inhibition & Evaporation
# ---------------------------------------------------------------------------

def test_single_bee_cap_cross_vs_same_model_weights_and_track_scoped_inhibition() -> None:
    dish = SynapticConcentrationDish(lam=0.80, alpha=0.35, alpha_cross_vendor=0.38, alpha_same_model=0.24, beta=0.60)
    art_a1 = dish.store_artifact("Track A 完整正文", node_id="deepseek", track="track_a")
    art_a2 = dish.store_artifact("Track A 竞争正文", node_id="deepseek", track="track_a")
    art_b1 = dish.store_artifact("Track B 完整正文", node_id="cf_opus", track="track_b")

    # Track A: two competing hypotheses
    c_a1 = dish.emit_card(card_type="hypothesis", payload="Track A 方案 1", concentration=0.50, artifact_id=art_a1, bee_id="ds#exp1", model_id="deepseek", track="track_a")
    c_a2 = dish.emit_card(card_type="hypothesis", payload="Track A 方案 2", concentration=0.46, artifact_id=art_a2, bee_id="ds#exp2", model_id="deepseek", track="track_a")
    # Track B: complementary track (must NOT be harmed by Track A's lateral inhibition!)
    c_b1 = dish.emit_card(card_type="hypothesis", payload="Track B 独立互补方案", concentration=0.48, artifact_id=art_b1, bee_id="opus#exp1", model_id="cf_opus", track="track_b")

    # Same bee self-confirm stays locked <= 0.50
    res_self = dish.update_field(c_a1["id"], "confirm", actor_bee_id="ds#exp1", actor_model_id="deepseek", actor_stance="explore")
    assert res_self["concentration"] <= 0.50

    # Same-model adversarial/verify clone lifts cap using alpha_same_model (0.24): 0.5*0.8 + 0.24 = 0.64
    res_same = dish.update_field(c_a1["id"], "confirm", actor_bee_id="ds#verify_2", actor_model_id="deepseek", actor_stance="verify")
    assert res_same["concentration"] > 0.50
    assert abs(res_same["concentration"] - 0.64) < 0.02

    # Cross-vendor confirmation lifts further using alpha_cross_vendor (0.38 > 0.24): 0.64*0.8 + 0.38 = 0.892 -> fires (>=0.80)
    res_cross = dish.update_field(c_a1["id"], "confirm", actor_bee_id="astra#verify_1", actor_model_id="cf_astra", actor_stance="verify")
    assert res_cross["concentration"] >= 0.80
    assert dish.get_firing_card(track="track_a")["id"] == c_a1["id"]

    # Track-scoped lateral inhibition weakened c_a2 (same track), while c_b1 (different track) is 100% UNTOUCHED!
    assert dish.cards[c_a2["id"]]["concentration"] < 0.46
    assert dish.cards[c_b1["id"]]["concentration"] == 0.48

    # Natural evaporation decays unreinforced cards by lambda
    dish._reinforced_this_round.clear()
    dish._reinforced_this_round.add(c_a1["id"])
    evaporated = dish.evaporate_unreinforced()
    assert c_b1["id"] in evaporated
    assert abs(dish.cards[c_b1["id"]]["concentration"] - round(0.48 * 0.80, 4)) < 1e-4


# ---------------------------------------------------------------------------
# 3. Same-Model Cloning Concurrency (Cloud asyncio.gather vs Local Time-Sliced Serial Lock)
#    + Differentiated Stance/Temperature + ResNet Residual Anchor + Refractory Blacklist
# ---------------------------------------------------------------------------

def test_same_model_cloning_cloud_parallel_local_serial_residual_and_refractory(isolated_synaptic_paths: Path) -> None:
    adapter = MockSwarmAdapter(cloud_delay=0.04, local_delay=0.03)
    settings = KernelSettings(budget_limit_cny=0.50)

    kernel = SynapticSwarmKernel(
        adapter=adapter,
        settings=settings,
        original_prompt="请给出心源性休克安全补液与血管活性药策略，严格限制 500 字内",
        available_cloud_nodes=["deepseek", "cf_opus", "cf_astra"],
        available_local_nodes=["local_mlx"],
        slow_brain_pool=["cf_opus", "cf_astra", "deepseek"],
        bee_orders_block="【人类医嘱】严禁省略临床禁忌。",
    )
    # Seed a confirmed veto on track "clinical" so refractory blacklist is active
    kernel.dish.emit_card(
        card_type="veto",
        payload="禁忌：禁止在心源性休克中盲目快速补液 30mL/kg",
        bee_id="astra#veto",
        model_id="cf_astra",
        track="clinical",
    )

    async def _run() -> None:
        # Cloud same-model clones MUST run physically concurrently via asyncio.gather
        cloud_specs = [
            {"bee_id": "deepseek#explore_1", "model_id": "deepseek", "track": "clinical", "role_slice": "探索正方", "info_slice": "片段A", "stance": "explore"},
            {"bee_id": "deepseek#falsify_2", "model_id": "deepseek", "track": "clinical", "role_slice": "红队证伪", "info_slice": "片段B", "stance": "falsify"},
        ]
        res_cloud = await kernel.spawn_bees_parallel(cloud_specs)
        assert len(res_cloud) == 2
        assert adapter.max_cloud_concurrent == 2

        # Verify differentiated temperatures (explore ~0.7, falsify ~0.1) & isolated messages
        cloud_calls = [c for c in adapter.calls if c["kind"] == "cloud"]
        assert cloud_calls[0]["temperature"] == resolve_stance_temperature("explore") == 0.7
        assert cloud_calls[1]["temperature"] == resolve_stance_temperature("falsify") == 0.1
        assert cloud_calls[0]["history_messages"] == []
        assert cloud_calls[1]["history_messages"] == []

        # Verify ResNet residual intent anchor AND refractory blacklist AND human orders are injected into EVERY bee!
        for call in cloud_calls:
            assert "原始意图残差锚点" in call["prompt"]
            assert "心源性休克安全补液" in call["prompt"]
            assert "不应期黑名单" in call["prompt"]
            assert "禁止在心源性休克中盲目快速补液" in call["prompt"]
            assert "严禁省略临床禁忌" in call["system_prompt"]

        # Local MLX same-model clones MUST share 1 instance & run time-sliced serially (max_local_concurrent == 1)
        local_specs = [
            {"bee_id": "local_mlx#exp_1", "model_id": "local_mlx", "track": "clinical", "role_slice": "本地初筛1", "info_slice": "片段1", "stance": "explore"},
            {"bee_id": "local_mlx#ver_2", "model_id": "local_mlx", "track": "clinical", "role_slice": "本地核验2", "info_slice": "片段2", "stance": "verify"},
        ]
        res_local = await kernel.spawn_bees_parallel(local_specs)
        assert len(res_local) == 2
        assert adapter.max_local_concurrent == 1
        local_calls = [c for c in adapter.calls if c["kind"] == "local"]
        assert local_calls[0]["history_messages"] == []
        assert local_calls[1]["history_messages"] == []
        assert local_calls[0]["temperature"] == 0.7
        assert local_calls[1]["temperature"] == 0.1

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Fault-Tolerant Thalamus JSON Repair + 2-Strike Cloud Takeover
# ---------------------------------------------------------------------------

def test_thalamus_json_repair_and_two_strike_cloud_takeover(isolated_synaptic_paths: Path) -> None:
    # Malformed markdown-wrapped JSON with trailing comma & missing closing bracket
    messy = '```json\n{"commands": [{"tool": "spawn_bee", "model_id": "cf_opus", "role_slice": "写代码",},]}\n```'
    ok, cmds, err = parse_thalamus_tool_commands(messy)
    assert ok is True
    assert err == ""
    assert len(cmds) == 1
    assert cmds[0]["tool"] == "spawn_bee"
    assert cmds[0]["args"]["model_id"] == "cf_opus"

    # 2 consecutive unparseable local thalamus outputs -> automatic cloud outer-brain takeover!
    adapter = MockSwarmAdapter(cloud_delay=0.01, local_delay=0.01)
    adapter.canned_local_responses = ["我不知道怎么输出JSON哈哈", "还是乱码{{{"]
    kernel = SynapticSwarmKernel(
        adapter=adapter,
        settings=KernelSettings(budget_limit_cny=0.50),
        original_prompt="设计一个双盲试验样本量计算器",
        available_cloud_nodes=["cf_opus", "cf_astra"],
        available_local_nodes=["local_mlx"],
        slow_brain_pool=["cf_opus", "cf_astra"],
    )

    cmds_out, source = asyncio.run(kernel.consult_thalamus_for_commands(prompt="请拆解并发执行", round_num=1))
    assert source == "cloud_takeover:cf_opus"
    assert kernel.cloud_takeover_used is True
    assert cmds_out[0]["tool"] == "spawn_bee"
    assert cmds_out[0]["args"]["model_id"] == "cf_opus"


# ---------------------------------------------------------------------------
# 5. Track `depends_on` Injection, Multi-Track Assembly, Single-Track Backward Compat, DAG Cycle Breaker & Slow-Brain Decomposition
# ---------------------------------------------------------------------------

def test_dag_cycle_breaker_depends_on_assembly_and_slow_brain_decomp() -> None:
    dish = SynapticConcentrationDish()
    # Register tracks containing a deliberate cycle A <-> B (B declared later -> B's edge to A broken!)
    dish.register_tracks(
        [
            {"track": "track_a", "goal": "赛道A", "depends_on": ["track_b"]},
            {"track": "track_b", "goal": "赛道B", "depends_on": ["track_a"]},
            {"track": "track_c", "goal": "汇总赛道C", "depends_on": ["track_a", "track_b"]},
        ]
    )
    assert len(dish.broken_cycle_edges) >= 1
    # Verify cycle is broken: at least one of track_a/track_b is now ready with no unsatisfied dep!
    ready = dish.get_ready_tracks(completed_tracks=set())
    ready_names = {t["track"] for t in ready}
    assert len(ready_names) >= 1
    assert "track_c" not in ready_names

    # Populate upstream tracks with artifacts & confirmed high-concentration cards
    a_art = dish.store_artifact("赛道 A 完整分析正文", node_id="cf_opus", track="track_a")
    b_art = dish.store_artifact("赛道 B 完整验证正文", node_id="cf_astra", track="track_b")
    ca = dish.emit_card(card_type="evidence", payload="赛道A证据：样本量 N=240", concentration=0.5, artifact_id=a_art, bee_id="opus#1", model_id="cf_opus", track="track_a")
    dish.update_field(ca["id"], "confirm", actor_bee_id="astra#1", actor_model_id="cf_astra", actor_stance="verify")
    cb = dish.emit_card(card_type="evidence", payload="赛道B证据：校准斜率 0.98", concentration=0.5, artifact_id=b_art, bee_id="astra#1", model_id="cf_astra", track="track_b")
    dish.update_field(cb["id"], "confirm", actor_bee_id="opus#2", actor_model_id="cf_opus", actor_stance="verify")

    # Downstream track_c receives ONLY concise upstream epitope cards (never unrelated full text)
    upstream_cards = dish.get_upstream_evidence_cards(["track_a", "track_b"], min_concentration=0.5)
    assert len(upstream_cards) == 2
    assert all("content" not in c for c in upstream_cards)

    # Multi-track clean assembly
    c_art = dish.store_artifact("赛道 C 终审集成结论", node_id="cf_astra", track="track_c")
    cc = dish.emit_card(card_type="hypothesis", payload="赛道C结论", concentration=0.5, artifact_id=c_art, bee_id="astra#2", model_id="cf_astra", track="track_c")
    dish.update_field(cc["id"], "confirm", actor_bee_id="opus#3", actor_model_id="cf_opus", actor_stance="verify")

    assembled, manifest = dish.assemble_track_deliverables()
    assert "赛道 A 完整分析正文" in assembled
    assert "赛道 B 完整验证正文" in assembled
    assert "赛道 C 终审集成结论" in assembled
    assert len(manifest) == 3

    # Single-track default ("main") backward compatibility: delivers raw content without extra section header
    single_dish = SynapticConcentrationDish()
    m_art = single_dish.store_artifact("纯单赛道干净交付正文", node_id="cf_astra", track="main")
    cm = single_dish.emit_card(card_type="hypothesis", payload="单赛道结论", concentration=0.5, artifact_id=m_art, bee_id="astra#1", model_id="cf_astra", track="main")
    single_dish.update_field(cm["id"], "confirm", actor_bee_id="opus#1", actor_model_id="cf_opus", actor_stance="verify")
    single_out, _ = single_dish.assemble_track_deliverables()
    assert single_out == "纯单赛道干净交付正文"

    # Slow-brain pure-JSON track decomposition helper
    adapter = MockSwarmAdapter(cloud_delay=0.01)
    adapter.canned_cloud_responses["cf_opus"] = [
        '```json\n{"tracks": [{"track": "literature", "goal": "文献证据提取", "depends_on": []}, {"track": "visualization", "goal": "HTML交互图表", "depends_on": ["literature"]}]}\n```'
    ]
    tracks = asyncio.run(
        decompose_tracks_with_slow_brain(
            adapter=adapter,
            settings=KernelSettings(),
            slow_brain_node="cf_opus",
            prompt="提取文献证据并构建交互式 HTML 图表",
        )
    )
    assert [t["track"] for t in tracks] == ["literature", "visualization"]
    assert tracks[1]["depends_on"] == ["literature"]


# ---------------------------------------------------------------------------
# 6. AST-Whitelisted Formula Security + Brainstem Constitution Locks (Budget, Max Bees, BBB, Direct Delivery)
# ---------------------------------------------------------------------------

def test_ast_formula_security_and_brainstem_constitution(isolated_synaptic_paths: Path) -> None:
    # Valid mathematical expression succeeds
    validate_formula_expression("clamp(c * lam + alpha * confirm - beta * veto, 0.0, 1.0)")
    val = safe_eval_synaptic_formula("clamp(c * lam + alpha * confirm - beta * veto, 0.0, 1.0)", c=0.5, lam=0.8, alpha=0.38, beta=0.6, confirm=1.0, veto=0.0)
    assert abs(val - 0.78) < 1e-4

    # Malicious injection payloads MUST be rejected
    for evil in [
        "__import__('os').system('echo pwn')",
        "eval('1+1')",
        "open('/etc/passwd').read()",
        "(lambda x: x)(1)",
        "c.__class__.__bases__",
    ]:
        with pytest.raises(UnsafeFormulaError):
            validate_formula_expression(evil)

    # Constitution defaults check
    assert BRAINSTEM_CONSTITUTION.default_turn_budget_cny == 0.50
    assert BRAINSTEM_CONSTITUTION.max_bees_per_turn == 5
    assert BRAINSTEM_CONSTITUTION.max_evolution_rounds == 3
    assert BRAINSTEM_CONSTITUTION.cloud_max_tokens == 16384
    assert BRAINSTEM_CONSTITUTION.cloud_read_timeout_sec == 120.0

    # BBB hard network block in local_offline / local_only
    adapter = MockSwarmAdapter(cloud_delay=0.01)
    k_bbb = SynapticSwarmKernel(
        adapter=adapter,
        settings=KernelSettings(budget_limit_cny=0.50),
        original_prompt="隐私病历分析",
        local_only_locked=True,
    )
    with pytest.raises(BBBNetworkBlockedError):
        asyncio.run(k_bbb.spawn_bee(bee_id="opus#1", model_id="cf_opus", role_slice="分析"))
    assert len(adapter.calls) == 0

    # Budget fuse & max-5-bees-per-turn hard lock
    k_fuse = SynapticSwarmKernel(
        adapter=adapter,
        settings=KernelSettings(budget_limit_cny=0.08),
        original_prompt="预算熔断测试",
        budget_limit_cny=0.08,
    )
    k_fuse.spent_cny = 0.08
    with pytest.raises(BrainstemFuseError):
        asyncio.run(k_fuse.spawn_bee(bee_id="opus#1", model_id="cf_opus", role_slice="超预算"))

    k_max = SynapticSwarmKernel(
        adapter=adapter,
        settings=KernelSettings(budget_limit_cny=5.0),
        original_prompt="蜂数上限测试",
        budget_limit_cny=5.0,
    )
    k_max.bees_spawned = 5
    with pytest.raises(BrainstemFuseError):
        asyncio.run(k_max.spawn_bee(bee_id="opus#6", model_id="cf_opus", role_slice="第6只蜂"))

    # Direct Delivery Gate skips trailing local distill & blackboard concatenation for cloud flagships
    assert should_bypass_local_post_processing(final_node_id="cf_astra", local_only_locked=False) is True
    assert should_bypass_local_post_processing(final_node_id="cf_opus", local_only_locked=False) is True
    assert should_bypass_local_post_processing(final_node_id="cf_astra", local_only_locked=True) is False


# ---------------------------------------------------------------------------
# 7. Human Orders: Supersede-on-Conflict, `orders.json` Mirror, Dual-Layer Top Injection
# ---------------------------------------------------------------------------

def test_human_orders_supersede_on_conflict_and_dual_layer_injection(isolated_synaptic_paths: Path) -> None:
    old = orders_mod.issue_physician_order(content="以后所有回答优先使用 DeepSeek，并且回答严格控制在 300 字内")
    assert old["status"] == "active"
    assert (isolated_synaptic_paths / "orders.json").exists()

    # Issue conflicting order -> silently supersedes old order with ZERO confirmation popup!
    new = orders_mod.issue_physician_order(content="禁用 DeepSeek，改用 cf_opus，并严格控制在 500 字内且严禁寒暄")
    assert new["status"] == "active"
    assert old["id"] in (new.get("superseded_ids") or [])

    active = orders_mod.list_physician_orders(active_only=True)
    active_ids = [o["id"] for o in active]
    assert new["id"] in active_ids
    assert old["id"] not in active_ids

    all_orders = orders_mod.list_physician_orders(active_only=False)
    old_rec = next(o for o in all_orders if o["id"] == old["id"])
    assert old_rec["status"] == "superseded"
    assert old_rec["active"] is False

    # Dual-layer injection delivers thalamus block + bee prompt block
    active2, merged, thalamus_block, bee_block = orders_mod.build_dual_layer_orders_injection()
    assert len(active2) == 1
    assert "生效医嘱" in thalamus_block
    assert "严禁寒暄" in bee_block
    assert "deepseek" in merged.get("avoid_nodes", [])


# ---------------------------------------------------------------------------
# 8. Pure-Python Fast Loop, 4 Isolated Neuromodulator Pools, Spinal Reflex & Homeostatic Trust Rebound
# ---------------------------------------------------------------------------

def test_neuromodulator_pools_isolation_spinal_reflex_and_homeostatic_rebound(isolated_synaptic_paths: Path) -> None:
    w0 = evo_mod.load_synaptic_weights()
    open_before = dict(w0["neuromodulator_pools"]["open_explore"])
    eng_before = dict(w0["neuromodulator_pools"]["engineering_build"])
    qa_before = dict(w0["neuromodulator_pools"]["quick_qa"])
    clin_beta_before = w0["neuromodulator_pools"]["clinical_rigor"]["beta"]

    # Negative feedback in clinical_rigor tunes ONLY clinical_rigor — zero cross-pool pollution!
    res = evo_mod.run_fast_loop_tuning(
        prompt="请核查休克患者血管活性药临床禁忌与假阳性率",
        nodes_used=["cf_opus"],
        metabolic_mode="emergent",
        explicit_rating="negative",
        implicit_signals=["implicit_node_error"],
        complete_delivery=False,
    )
    assert res["active_pool"] == "clinical_rigor"
    w1 = evo_mod.load_synaptic_weights()
    assert w1["neuromodulator_pools"]["clinical_rigor"]["beta"] >= clin_beta_before
    assert w1["neuromodulator_pools"]["open_explore"] == open_before
    assert w1["neuromodulator_pools"]["engineering_build"] == eng_before
    assert w1["neuromodulator_pools"]["quick_qa"] == qa_before

    # Spinal Reflex Memory activates after 3 consecutive positive adoptions in reflex mode
    for _ in range(3):
        evo_mod.run_fast_loop_tuning(
            prompt="什么是贝叶斯定理？简要定义即可",
            nodes_used=["deepseek"],
            metabolic_mode="reflex",
            explicit_rating="positive",
            spent_cny=0.002,
            total_ms=900,
        )
    cached = evo_mod.lookup_spinal_reflex("什么是贝叶斯定理？简要定义即可", "reflex")
    assert cached is not None
    assert cached["streak"] >= 3
    assert cached["node_id"] == "deepseek"

    # Anti-Dead-ReLU Trust Floor (>= 0.30) + Homeostatic Idle Rebound toward 1.0
    trust_map = {"deepseek": 0.10, "cf_opus": 0.90}
    idle_map = {"deepseek": 2, "cf_opus": 0}
    next_trust, next_idle, rebounded = evo_mod.apply_homeostatic_trust_rebound(
        trust_map,
        idle_map,
        called_nodes=["cf_opus"],
        rebound_interval=3,
        rebound_rate=0.05,
    )
    # 0.10 is first clamped to floor 0.30, then rebounds 5% toward 1.0 -> 0.30 + (1.0-0.30)*0.05 = 0.335
    assert next_trust["deepseek"] >= 0.30
    assert "deepseek" in rebounded
    assert abs(next_trust["deepseek"] - 0.335) < 1e-4
    assert next_idle["deepseek"] == 0


# ---------------------------------------------------------------------------
# 9. Slow Loop 3 Safety Valves: AST, Offline Replay Exam, Canary 5-Turn Auto-Rollback + Freeze/Rollback
# ---------------------------------------------------------------------------

def test_slow_loop_three_safety_valves_canary_rollback_and_freeze(isolated_synaptic_paths: Path) -> None:
    # Seed 12 historical trajectories so offline replay exam can score candidates
    for i in range(12):
        evo_mod.append_synaptic_trajectory(
            {
                "ts": time.time() - i,
                "task_sig": "clinical_review",
                "pool": "clinical_rigor",
                "metabolic_mode": "emergent",
                "nodes_used": ["cf_opus", "cf_astra"],
                "explicit_rating": "positive" if i % 3 != 0 else "negative",
                "implicit_signals": [] if i % 3 != 0 else ["implicit_followup_rewrite"],
                "spent_cny": 0.04,
                "total_ms": 4000,
                "complete_delivery": True,
                "card_events": [
                    {"type": "hypothesis", "concentration": 0.48, "cross_confirmed": True},
                    {"type": "veto", "concentration": 0.60, "cross_confirmed": False},
                ],
            }
        )

    # Valve 1 rejects unsafe injection formula
    bad = evo_mod.validate_and_promote_formula_candidate("__import__('os').system('ls')", rationale="evil")
    assert bad["promoted"] is False

    # Force-promote a valid Gen 2 formula (passing Valve 1 + Valve 2) to test Valve 3 canary observation rollback
    w = evo_mod.load_synaptic_weights()
    trajs = evo_mod.list_synaptic_trajectories(limit=20)
    old_eval = evo_mod.evaluate_formula_offline_replay(w["formula_expr"], trajs, lam=w["lambda"], alpha=w["alpha"], beta=w["beta"])
    assert "total_score" in old_eval

    # Simulate Gen 2 active in canary observation window
    w["generation"] = 2
    w["formula_expr"] = "clamp(c * lam + alpha * confirm - beta * veto * 1.1, 0.0, 1.0)"
    w["formula_history"].append(
        {
            "generation": 2,
            "formula_expr": w["formula_expr"],
            "lambda": w["lambda"],
            "alpha": w["alpha"],
            "beta": w["beta"],
            "rationale": "Gen 2 canary",
            "timestamp": time.time(),
        }
    )
    w["observation_window"] = {
        "active": True,
        "generation": 2,
        "remaining_turns": 5,
        "pain_hits": 0,
        "baseline_pain_rate": 0.25,
        "prev_snapshot": {
            "generation": 1,
            "formula_expr": evo_mod.DEFAULT_FORMULA_EXPR,
            "lambda": 0.80,
            "alpha": 0.35,
            "beta": 0.60,
        },
    }
    evo_mod.save_synaptic_weights(w)

    # Rising implicit pain during canary window triggers automatic silent rollback to Gen 1!
    rb_res = None
    for _ in range(3):
        rb_res = evo_mod.run_fast_loop_tuning(
            prompt="重写刚才的代码，截断了",
            nodes_used=["cf_opus"],
            implicit_signals=["implicit_code_truncation"],
            complete_delivery=False,
        )
    assert rb_res is not None
    w_after = evo_mod.load_synaptic_weights()
    assert w_after["generation"] == 1
    assert w_after["last_rollback_event"]["rolled_back"] is True

    # Human Sovereignty Freeze blocks fast-loop parameter changes
    evo_mod.set_synaptic_evolution_frozen(True)
    lam_frozen = evo_mod.load_synaptic_weights()["neuromodulator_pools"]["engineering_build"]["lambda"]
    fr_res = evo_mod.run_fast_loop_tuning(
        prompt="写一个 Python API",
        nodes_used=["cf_opus"],
        explicit_rating="negative",
    )
    assert fr_res["frozen"] is True
    assert evo_mod.load_synaptic_weights()["neuromodulator_pools"]["engineering_build"]["lambda"] == lam_frozen
    evo_mod.set_synaptic_evolution_frozen(False)

    # 1-click manual rollback works cleanly
    w_gen2 = evo_mod.load_synaptic_weights()
    w_gen2["generation"] = 2
    evo_mod.save_synaptic_weights(w_gen2)
    rolled = evo_mod.rollback_synaptic_generation(target_generation=1)
    assert rolled["generation"] == 1


# ---------------------------------------------------------------------------
# 10. FastAPI Synaptic Endpoints & Frontend UI Contract Check (Notebook & Live Canvas Intact)
# ---------------------------------------------------------------------------

def test_fastapi_synaptic_endpoints_and_ui_tokens(isolated_synaptic_paths: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import kernel.brain_topology as topo_mod
    import studio_app

    monkeypatch.setattr(topo_mod, "BRAIN_TOPOLOGY_CONFIG_PATH", isolated_synaptic_paths / "brain_topology.json")
    client = TestClient(studio_app.app)

    r_state = client.get("/api/synaptic/state")
    assert r_state.status_code == 200
    body = r_state.json()
    assert set(body["neuromodulator_pools"].keys()) == {"clinical_rigor", "engineering_build", "open_explore", "quick_qa"}

    r_freeze = client.post("/api/synaptic/freeze", json={"frozen": True})
    assert r_freeze.status_code == 200
    assert r_freeze.json()["frozen"] is True

    r_unfreeze = client.post("/api/synaptic/freeze", json={"frozen": False})
    assert r_unfreeze.status_code == 200
    assert r_unfreeze.json()["frozen"] is False

    r_rb = client.post("/api/synaptic/rollback", json={"generation": 1})
    assert r_rb.status_code == 200
    assert r_rb.json()["rolled_back"] is True

    r_topo = client.put(
        "/api/brain/topology",
        json={"mode": "emergent", "thalamus_node": "local_mlx", "slow_brain_pool": ["cf_opus", "cf_astra"]},
    )
    assert r_topo.status_code == 200
    assert r_topo.json()["config"]["mode"] == "emergent"
    assert r_topo.json()["config"]["slow_brain_pool"] == ["cf_opus", "cf_astra"]

    # Frontend UI verification: new Synaptic Swarm UI elements present & Notebook / Live Canvas preserved
    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    for token in (
        "突触蜂群",
        "突触心电图",
        "节能反射",
        "自由涌现",
        "纯本地离线",
        "本地丘脑节点",
        "慢思考外脑池",
        "突触可塑性与主权面板",
        "冻结进化",
        "一键回滚",
        "clinical_rigor",
        "engineering_build",
        "open_explore",
        "quick_qa",
        # Preserved Notebook & Live Canvas
        "notebookModal",
        "nbSourceCountBadge",
        "liveCanvasToggleBtn",
        "资料舱",
        "画布",
    ):
        assert token in html, f"Missing expected UI token: {token}"
