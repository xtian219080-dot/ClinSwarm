"""Comprehensive unit tests for:
1. Thalamocortical Loop (混合丘脑：本地 4B 丘脑 + 云端轻量皮层联合调度)
2. Production Hotfixes (reasoning model temperature HTTP 400 retry, triage JSON filter, quick_qa fast-path)
3. Final Microkernel Polish:
   - 3-tag pain feedback deterministic Rhythm parameter updates, bounds clamping, frozen guard,
     1-click rollback snapshot, and next-turn scheduler consumption
   - Multi-turn memory folding of >40-line HTML/SVG/code blocks
   - Pure deliverable sanitization (no legacy shells, no duplicate local tail, no peer chatter)
   - Frontend UI layout assertions (unified vital-pill Rhythm, bottom footer bar, 3s receipt)
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest

import kernel.brain_topology as bt
import kernel.synaptic_evolution as se
from kernel.brain_topology import (
    load_brain_topology_config,
    plan_brain_topology,
    save_brain_topology_config,
)
from kernel.config import KernelSettings
from kernel.doctors_adapter import (
    DoctorsAdapter,
    NodeCallResult,
    _NO_TEMPERATURE_MODELS,
    _is_temperature_unsupported_error,
    model_disallows_temperature,
)
from kernel.plugin_loader import PluginRegistry
from kernel.registry import ComputeNodeSpec
from kernel.router import SwarmRouter, is_internal_triage_json, sanitize_final_deliverable
from kernel.sessions import fold_long_code_blocks_for_memory
from kernel.synaptic_evolution import (
    ALPHA_BOUNDS,
    BETA_BOUNDS,
    LAMBDA_BOUNDS,
    RESIDUAL_ANCHOR_BOUNDS,
    TRUST_BOUNDS,
    load_synaptic_weights,
    rollback_synaptic_generation,
    run_fast_loop_tuning,
    set_synaptic_evolution_frozen,
)
from kernel.synaptic_kernel import (
    SynapticSwarmKernel,
    assess_objective_complexity,
)


# ---------------------------------------------------------------------------
# 1. Thalamocortical Loop (混合丘脑：本地 4B 丘脑 + 云端轻量皮层联合调度)
# ---------------------------------------------------------------------------


class _FakeThalamoAdapter:
    def __init__(self, responses: Dict[str, List[NodeCallResult]]):
        self.responses = {k: list(v) for k, v in responses.items()}
        self.calls: List[str] = []

    def get_display_name(self, node_id: str) -> str:
        mapping = {
            "local_mlx": "本地 Qwen 4B",
            "deepseek": "DeepSeek",
            "cf_opus": "Cloudflare Opus 5.6",
            "cf_astra": "Cloudflare GPT-6.3 Astra",
        }
        return mapping.get(node_id, node_id)

    async def call_local_mlx(self, prompt: str, **kwargs: Any) -> NodeCallResult:
        nid = str(kwargs.get("node_id") or "local_mlx")
        self.calls.append(nid)
        q = self.responses.get(nid, [])
        if q:
            return q.pop(0)
        return NodeCallResult(node_id=nid, ok=True, content="{}", latency_ms=40, cost_cny=0.0)

    async def call_cloud_node(self, node_id: str, prompt: str, **kwargs: Any) -> NodeCallResult:
        self.calls.append(node_id)
        q = self.responses.get(node_id, [])
        if q:
            return q.pop(0)
        return NodeCallResult(node_id=node_id, ok=True, content="{}", latency_ms=120, cost_cny=0.001)


def test_thalamocortical_bbb_offline_blocks_cloud_cortex():
    adapter = _FakeThalamoAdapter(
        {
            "local_mlx": [
                NodeCallResult(
                    node_id="local_mlx",
                    ok=True,
                    content=json.dumps(
                        {
                            "rhythm": "clinical_rigor",
                            "complexity": "complex",
                            "thalamus_confidence": 0.35,
                            "needs_cortex_help": True,
                            "tracks": [{"id": "main", "depends_on": []}],
                        }
                    ),
                    latency_ms=110,
                    cost_cny=0.0,
                )
            ]
        }
    )
    kernel = SynapticSwarmKernel(
        adapter=adapter,  # type: ignore[arg-type]
        settings=KernelSettings(),
        thalamus_node="local_mlx",
        cloud_cortex_node="auto",
        available_cloud_nodes=["deepseek", "cf_opus", "cf_astra"],
        available_local_nodes=["local_mlx"],
        local_only_locked=True,
    )
    res = asyncio.run(
        kernel.run_thalamocortical_planning(
            prompt="1. 设计败血症抗菌药物剂量策略\n2. 写出完整 HTML/JS 交互式仪表板代码",
            default_rhythm="clinical_rigor",
        )
    )
    assert res["route"] == "local_only_bbb"
    assert res["cortex_used"] is False
    assert adapter.calls == ["local_mlx"]
    assert kernel.spent_cny == 0.0
    assert not any("云端皮层联合排兵" in line for line in kernel.dish.get_compact_ecg_lines())


def test_thalamocortical_local_only_config_blocks_cloud_cortex():
    adapter = _FakeThalamoAdapter(
        {
            "local_mlx": [
                NodeCallResult(
                    node_id="local_mlx",
                    ok=True,
                    content='{"rhythm": "engineering_build", "complexity": "complex", "thalamus_confidence": 0.4}',
                    latency_ms=80,
                    cost_cny=0.0,
                )
            ]
        }
    )
    kernel = SynapticSwarmKernel(
        adapter=adapter,  # type: ignore[arg-type]
        settings=KernelSettings(),
        thalamus_node="local_mlx",
        cloud_cortex_node="local_only",
        available_cloud_nodes=["deepseek", "cf_opus"],
        available_local_nodes=["local_mlx"],
        local_only_locked=False,
    )
    res = asyncio.run(
        kernel.run_thalamocortical_planning(
            prompt="1. 实现 SQLite 持久化层\n2. 编写前端 HTML 画布",
            default_rhythm="engineering_build",
        )
    )
    assert res["route"] == "local_only_config"
    assert res["cortex_used"] is False
    assert adapter.calls == ["local_mlx"]


def test_thalamocortical_simple_task_uses_local_fast_path():
    adapter = _FakeThalamoAdapter(
        {
            "local_mlx": [
                NodeCallResult(
                    node_id="local_mlx",
                    ok=True,
                    content=json.dumps(
                        {
                            "rhythm": "quick_qa",
                            "complexity": "simple",
                            "thalamus_confidence": 0.88,
                            "needs_cortex_help": False,
                            "tracks": [{"id": "main", "depends_on": []}],
                        }
                    ),
                    latency_ms=65,
                    cost_cny=0.0,
                )
            ]
        }
    )
    kernel = SynapticSwarmKernel(
        adapter=adapter,  # type: ignore[arg-type]
        settings=KernelSettings(),
        thalamus_node="local_mlx",
        cloud_cortex_node="auto",
        available_cloud_nodes=["deepseek", "cf_opus"],
        available_local_nodes=["local_mlx"],
        local_only_locked=False,
    )
    res = asyncio.run(
        kernel.run_thalamocortical_planning(
            prompt="什么是 p 值？请用两句话解释。",
            default_rhythm="quick_qa",
        )
    )
    assert res["route"] == "thalamus_fast_path"
    assert res["cortex_used"] is False
    assert res["planning_cost_cny"] == 0.0
    assert adapter.calls == ["local_mlx"]
    assert kernel.spent_cny == 0.0


def test_thalamocortical_complex_task_projects_to_cloud_cortex_dag_and_cost():
    obj = assess_objective_complexity(
        "1. 根据 KDIGO 指南梳理急性肾损伤临床分期与补液禁忌\n2. 编写完整单文件 HTML/JS 交互式分期计算器"
    )
    assert obj["is_complex"] is True
    assert obj["signals"]["cross_domain"] is True
    assert obj["signals"]["multi_deliverable"] is True

    # Deliberate cycle A <-> B in cloud blueprint to verify Brainstem DAG cycle breaker!
    blueprint = {
        "rhythm": "clinical_rigor",
        "tracks": [
            {"id": "clinical", "depends_on": ["frontend"]},
            {"id": "frontend", "depends_on": ["clinical"]},
        ],
        "spawn_bees": [
            {"bee_id": "cf_opus#clinical", "model_id": "cf_opus", "track": "clinical", "role_slice": "临床证据", "info_slice": "KDIGO 分期", "stance": "explore"},
            {"bee_id": "cf_astra#frontend", "model_id": "cf_astra", "track": "frontend", "role_slice": "交互页面", "info_slice": "单文件 HTML", "stance": "synthesize"},
        ],
    }
    adapter = _FakeThalamoAdapter(
        {
            "deepseek": [
                NodeCallResult(
                    node_id="deepseek",
                    ok=True,
                    content=json.dumps(blueprint, ensure_ascii=False),
                    latency_ms=420,
                    cost_cny=0.0018,
                    tokens_est=500,
                )
            ]
        }
    )
    kernel = SynapticSwarmKernel(
        adapter=adapter,  # type: ignore[arg-type]
        settings=KernelSettings(),
        thalamus_node="local_mlx",
        cloud_cortex_node="auto",
        available_cloud_nodes=["deepseek", "cf_opus", "cf_astra"],
        available_local_nodes=["local_mlx"],
        local_only_locked=False,
    )
    res = asyncio.run(
        kernel.run_thalamocortical_planning(
            prompt="1. 根据 KDIGO 指南梳理急性肾损伤临床分期与补液禁忌\n2. 编写完整单文件 HTML/JS 交互式分期计算器",
            default_rhythm="clinical_rigor",
        )
    )
    assert res["route"] == "thalamocortical_joint"
    assert res["cortex_used"] is True
    assert res["cortex_node"] == "deepseek"
    assert adapter.calls == ["deepseek"]
    assert res["planning_cost_cny"] == pytest.approx(0.0018, rel=1e-4)
    assert kernel.spent_cny == pytest.approx(0.0018, rel=1e-4)
    assert len(res["broken_cycle_edges"]) >= 1
    assert {t.get("track") or t.get("id") for t in res["blueprint"]["tracks"]} == {"clinical", "frontend"}
    ecg_lines = kernel.dish.get_compact_ecg_lines()
    assert str(ecg_lines[0].get("text", "")).startswith("丘脑初筛 → 云端皮层联合排兵（DeepSeek）")


def test_thalamocortical_low_confidence_and_single_strike_error_escalate_immediately():
    # Case A: Local 4B returns broken JSON -> single-strike immediate escalation (1 local call, NOT 2!)
    adapter_err = _FakeThalamoAdapter(
        {
            "local_mlx": [
                NodeCallResult(node_id="local_mlx", ok=True, content="NOT VALID JSON {{{", latency_ms=90, cost_cny=0.0)
            ],
            "deepseek": [
                NodeCallResult(
                    node_id="deepseek",
                    ok=True,
                    content=json.dumps(
                        {
                            "rhythm": "engineering_build",
                            "tracks": [{"id": "main", "depends_on": []}],
                            "spawn_bees": [{"bee_id": "cf_opus#main", "model_id": "cf_opus", "track": "main", "role_slice": "主程", "info_slice": "核心逻辑", "stance": "explore"}],
                        }
                    ),
                    latency_ms=310,
                    cost_cny=0.0011,
                )
            ],
        }
    )
    kernel_err = SynapticSwarmKernel(
        adapter=adapter_err,  # type: ignore[arg-type]
        settings=KernelSettings(),
        thalamus_node="local_mlx",
        cloud_cortex_node="auto",
        available_cloud_nodes=["deepseek", "cf_opus"],
        available_local_nodes=["local_mlx"],
    )
    res_err = asyncio.run(
        kernel_err.run_thalamocortical_planning(
            prompt="帮我重构这段异步调度模块",
            default_rhythm="engineering_build",
        )
    )
    assert adapter_err.calls == ["local_mlx", "deepseek"]
    assert res_err["cortex_used"] is True
    assert res_err["route"] == "thalamocortical_joint"

    # Case B: Local 4B returns low confidence (< 0.65) -> immediate escalation
    adapter_low = _FakeThalamoAdapter(
        {
            "local_mlx": [
                NodeCallResult(
                    node_id="local_mlx",
                    ok=True,
                    content='{"rhythm": "open_explore", "complexity": "medium", "thalamus_confidence": 0.42}',
                    latency_ms=70,
                    cost_cny=0.0,
                )
            ],
            "deepseek": [
                NodeCallResult(
                    node_id="deepseek",
                    ok=True,
                    content='{"rhythm": "open_explore", "tracks": [{"id": "main", "depends_on": []}], "spawn_bees": []}',
                    latency_ms=260,
                    cost_cny=0.0009,
                )
            ],
        }
    )
    kernel_low = SynapticSwarmKernel(
        adapter=adapter_low,  # type: ignore[arg-type]
        settings=KernelSettings(),
        thalamus_node="local_mlx",
        cloud_cortex_node="auto",
        available_cloud_nodes=["deepseek", "cf_opus"],
        available_local_nodes=["local_mlx"],
    )
    res_low = asyncio.run(
        kernel_low.run_thalamocortical_planning(
            prompt="如何设计一个跨学科的生物启发调度实验？",
            default_rhythm="open_explore",
        )
    )
    assert adapter_low.calls == ["local_mlx", "deepseek"]
    assert res_low["cortex_used"] is True
    assert res_low["thalamus_confidence"] == pytest.approx(0.42)


def test_brain_topology_persists_cloud_cortex_node(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(bt, "BRAIN_TOPOLOGY_CONFIG_PATH", tmp_path / "brain_topology.json")
    save_brain_topology_config({"cloud_cortex_node": "deepseek"})
    assert load_brain_topology_config()["cloud_cortex_node"] == "deepseek"
    save_brain_topology_config({"cloud_cortex_node": "local_only"})
    assert load_brain_topology_config()["cloud_cortex_node"] == "local_only"


# ---------------------------------------------------------------------------
# 2. Hotfix 1: Reasoning model HTTP 400 (code 7003) temperature strip & retry
# ---------------------------------------------------------------------------


def test_proactive_and_reactive_temperature_400_auto_strip_retry(monkeypatch):
    assert model_disallows_temperature("gpt-6.3-astra", "cf_astra") is True
    assert model_disallows_temperature("o3-mini", "openai") is True
    assert model_disallows_temperature("deepseek-chat", "deepseek") is False
    assert _is_temperature_unsupported_error(
        '{"error":{"code":7003,"message":"Unsupported parameter: \'temperature\' is not supported with this model."}}'
    ) is True

    _NO_TEMPERATURE_MODELS.discard("custom-reasoner-x1")
    _NO_TEMPERATURE_MODELS.discard("node:custom_x1")
    monkeypatch.setenv("CUSTOM_X1_TEST_KEY", "sk-test")
    sent_payloads: List[Dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, status_code: int, body: Dict[str, Any]):
            self.status_code = status_code
            self._body = body
            self.text = json.dumps(body)

        def json(self) -> Dict[str, Any]:
            return self._body

    class _FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any):
            return False

        async def post(self, url: str, headers: Dict[str, str], json: Dict[str, Any]):
            sent_payloads.append(dict(json))
            if "temperature" in json:
                return _FakeResp(
                    400,
                    {
                        "error": {
                            "code": 7003,
                            "message": "Unsupported parameter: 'temperature' is not supported with this model.",
                        }
                    },
                )
            return _FakeResp(
                200,
                {
                    "choices": [{"message": {"content": "推理模型正常回复成功"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 12},
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)

    adapter = DoctorsAdapter()
    spec = ComputeNodeSpec(
        id="custom_x1",
        display_name="Custom Reasoner X1",
        provider_type="openai_compat",
        base_url="https://api.example.com/v1",
        model_id="custom-reasoner-x1",
        api_key_env="CUSTOM_X1_TEST_KEY",
        enabled=True,
    )

    res1 = asyncio.run(adapter._call_openai_compat(spec, "你好", "你是助手", 15.0, temperature=0.3))
    assert res1.ok is True
    assert "推理模型正常回复成功" in res1.content
    assert len(sent_payloads) == 2
    assert "temperature" in sent_payloads[0]
    assert "temperature" not in sent_payloads[1]
    assert model_disallows_temperature("custom-reasoner-x1", "custom_x1") is True

    res2 = asyncio.run(adapter._call_openai_compat(spec, "再问一次", "你是助手", 15.0, temperature=0.7))
    assert res2.ok is True
    assert len(sent_payloads) == 3
    assert "temperature" not in sent_payloads[2]


# ---------------------------------------------------------------------------
# 3. Hotfix 2 & 3 + Item 3: Pure Deliverable Sanitization & quick_qa Fast-Path
# ---------------------------------------------------------------------------


def test_triage_json_filtered_and_legacy_shells_and_peer_chatter_scrubbed():
    triage_leak = (
        '【意图分诊】\n```json\n'
        '{"intent": "greeting", "route_decision": "chat", "thalamus_confidence": 0.92}\n'
        '```'
    )
    assert is_internal_triage_json(triage_leak) is True
    assert is_internal_triage_json("你好！有什么临床或代码问题我可以帮你？") is False

    polluted_output = (
        "### 提纯交付方案\n\n"
        "我已收到同伴 local_mlx 的分诊，并修正了同伴首轮的笔误。\n"
        "高钾血症（血钾 > 6.5 mmol/L 伴心电图改变）首要急救措施为静注 10% 葡萄糖酸钙 10 mL 稳定心肌细胞膜。\n\n"
        "```html\n<div>保留代码内容</div>\n```\n\n"
        "---\n*（本地蒸馏节点 `local_mlx` 暂离线，已保留最完整上游节点 `cf_astra` 输出）*\n\n"
        "#### 蜂群交叉验证要点\n- cf_opus: 同意钙剂优先"
    )
    clean_body, notes = sanitize_final_deliverable(polluted_output)
    assert "高钾血症" in clean_body
    assert "<div>保留代码内容</div>" in clean_body
    assert "提纯交付方案" not in clean_body
    assert "本地蒸馏提纯交付" not in clean_body
    assert "蜂群交叉验证要点" not in clean_body
    assert "我已收到同伴" not in clean_body
    assert "同伴首轮的笔误" not in clean_body
    assert "本地蒸馏节点" not in clean_body
    assert len(notes) >= 2  # routed cleanly to ECG notes

    router = SwarmRouter(adapter=DoctorsAdapter(), plugins=PluginRegistry())
    cloud_results = [
        NodeCallResult(node_id="local_mlx", ok=True, content=triage_leak, latency_ms=120, cost_cny=0.0),
        NodeCallResult(node_id="cf_astra", ok=True, content=polluted_output, latency_ms=480, cost_cny=0.002),
    ]
    ecg_notes: List[str] = []
    out = router._synthesize_single_slide(
        prompt="高钾血症急救",
        mode="swarm",
        contract="直接回复",
        cloud_results=cloud_results,
        plugin_payload=None,
        fuse_tripped_msg=None,
        bbb_redactions=0,
        local_degraded=False,
        distilled_output=triage_leak,
        final_refined_output="",
        ecg_notes_out=ecg_notes,
    )
    assert "葡萄糖酸钙" in out
    assert "意图分诊" not in out
    assert "提纯交付方案" not in out
    assert "蜂群交叉验证要点" not in out
    assert "同伴首轮" not in out
    assert len(ecg_notes) >= 2


def test_casual_greeting_and_quick_qa_take_direct_chat_fast_path():
    router = SwarmRouter(adapter=DoctorsAdapter(), plugins=PluginRegistry())
    mode_hi = router._resolve_effective_mode(
        prompt="你好",
        requested_mode="auto",
        plugin_id=None,
        skill_ids=[],
        human_hypothesis="",
        human_initial_judgment="",
        has_notebook_sources=True,
        has_attachments=False,
        order_directives={"require_adversarial": True},
        active_rhythm="quick_qa",
    )
    assert mode_hi == "chat"

    mode_short_qa = router._resolve_effective_mode(
        prompt="p 值小于 0.05 是什么意思？",
        requested_mode="auto",
        plugin_id=None,
        skill_ids=[],
        human_hypothesis="",
        human_initial_judgment="",
        has_notebook_sources=False,
        has_attachments=False,
        order_directives={},
        active_rhythm="quick_qa",
    )
    assert mode_short_qa == "chat"

    mode_critique = router._resolve_effective_mode(
        prompt="请多视角会诊并挑刺这份实验设计方案",
        requested_mode="auto",
        plugin_id=None,
        skill_ids=[],
        human_hypothesis="",
        human_initial_judgment="",
        has_notebook_sources=False,
        has_attachments=False,
        order_directives={},
        active_rhythm="clinical_rigor",
    )
    assert mode_critique == "swarm"


# ---------------------------------------------------------------------------
# 4. Final Polish Item 1: Exact 3-Tag Pain Backprop, Clamping, Freeze & Rollback
# ---------------------------------------------------------------------------


def test_three_pain_tags_exact_deltas_clamping_freeze_rollback_and_next_turn_scheduler(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(se, "SYNAPTIC_WEIGHTS_PATH", tmp_path / "synaptic_weights.json")
    monkeypatch.setattr(se, "SYNAPTIC_TRAJECTORIES_PATH", tmp_path / "synaptic_trajectories.jsonl")

    # 1) overkill_cost: λ +0.08, α -0.06, slowest/redundant node -0.12
    w0 = load_synaptic_weights()
    eng0 = w0["neuromodulator_pools"]["engineering_build"]
    local0 = w0["node_trust"]["local_mlx"]

    r_over = run_fast_loop_tuning(
        prompt="写一个按钮组件",
        nodes_used=["cf_opus", "cf_astra", "local_mlx"],
        redundant_nodes=["local_mlx"],
        pool_name="engineering_build",
        explicit_rating="negative",
        pain_tag="overkill_cost",
        pacemaker_reward=-1.5,
    )
    assert r_over["delta_lambda"] == pytest.approx(0.08, abs=1e-4)
    assert r_over["delta_alpha"] == pytest.approx(-0.06, abs=1e-4)
    assert r_over["node_weight_deltas"]["local_mlx"] == pytest.approx(-0.12, abs=1e-4)
    assert "工程节律已微调" in r_over["param_summary"]
    w1 = load_synaptic_weights()
    assert w1["neuromodulator_pools"]["engineering_build"]["lambda"] == pytest.approx(eng0["lambda"] + 0.08, abs=1e-4)
    assert w1["neuromodulator_pools"]["engineering_build"]["alpha"] == pytest.approx(eng0["alpha"] - 0.06, abs=1e-4)
    assert w1["node_trust"]["local_mlx"] == pytest.approx(local0 - 0.12, abs=1e-4)

    # Next-turn scheduler MUST consume updated λ/α & lowered node trust to trim bloated council down to lean 2-node dual
    topo_next = plan_brain_topology(
        prompt="设计一个临床风险评分模块的接口",
        effective_mode="swarm",
        local_only_locked=False,
        available_local_nodes=["local_mlx"],
        available_cloud_nodes=["cf_opus", "cf_astra", "deepseek"],
        config_override={"mode": "council"},
        synaptic_pool_weights=w1["neuromodulator_pools"]["engineering_build"],
        node_trust_map=w1["node_trust"],
    )
    pref_nodes = topo_next["regions"]["prefrontal"]["nodes"]
    assert len(pref_nodes) == 2
    assert "local_mlx" not in pref_nodes

    # 1-Click Rollback MUST restore pre-tuning snapshot (both pool params & node_trust!)
    rolled = rollback_synaptic_generation()
    assert rolled["neuromodulator_pools"]["engineering_build"]["lambda"] == pytest.approx(eng0["lambda"], abs=1e-4)
    assert rolled["neuromodulator_pools"]["engineering_build"]["alpha"] == pytest.approx(eng0["alpha"], abs=1e-4)
    assert rolled["node_trust"]["local_mlx"] == pytest.approx(local0, abs=1e-4)

    # 2) missed_hallucination: β +0.10, λ -0.03, primary node trust -0.15
    w_pre_hal = load_synaptic_weights()
    clin0 = w_pre_hal["neuromodulator_pools"]["clinical_rigor"]
    ds0 = w_pre_hal["node_trust"]["deepseek"]
    r_hal = run_fast_loop_tuning(
        prompt="急性休克补液禁忌是什么",
        nodes_used=["deepseek"],
        pool_name="clinical_rigor",
        explicit_rating="negative",
        pain_tag="missed_hallucination",
        pacemaker_reward=-10.0,
    )
    assert r_hal["delta_beta"] == pytest.approx(0.10, abs=1e-4)
    assert r_hal["delta_lambda"] == pytest.approx(-0.03, abs=1e-4)
    assert r_hal["node_weight_deltas"]["deepseek"] == pytest.approx(-0.15, abs=1e-4)
    w_post_hal = load_synaptic_weights()
    assert w_post_hal["neuromodulator_pools"]["clinical_rigor"]["beta"] == pytest.approx(clin0["beta"] + 0.10, abs=1e-4)
    assert w_post_hal["node_trust"]["deepseek"] == pytest.approx(ds0 - 0.15, abs=1e-4)

    # 3) context_drift: residual_anchor_weight +0.15, β +0.03
    r_drift = run_fast_loop_tuning(
        prompt="总结这份文献",
        nodes_used=["cf_opus"],
        pool_name="open_explore",
        explicit_rating="negative",
        pain_tag="context_drift",
        pacemaker_reward=-1.0,
    )
    assert r_drift["delta_residual_anchor"] == pytest.approx(0.15, abs=1e-4)
    assert r_drift["delta_beta"] == pytest.approx(0.03, abs=1e-4)
    assert load_synaptic_weights()["neuromodulator_pools"]["open_explore"]["residual_anchor_weight"] == pytest.approx(1.15, abs=1e-4)

    # 4) Clamping test: repeated calls MUST stay strictly inside physical bounds
    for _ in range(15):
        run_fast_loop_tuning(
            prompt="写页面",
            nodes_used=["local_mlx"],
            redundant_nodes=["local_mlx"],
            pool_name="engineering_build",
            explicit_rating="negative",
            pain_tag="overkill_cost",
        )
        run_fast_loop_tuning(
            prompt="临床病例",
            nodes_used=["deepseek"],
            pool_name="clinical_rigor",
            explicit_rating="negative",
            pain_tag="missed_hallucination",
        )
        run_fast_loop_tuning(
            prompt="发散探索",
            nodes_used=["cf_opus"],
            pool_name="open_explore",
            explicit_rating="negative",
            pain_tag="context_drift",
        )
    w_clamped = load_synaptic_weights()
    assert LAMBDA_BOUNDS[0] <= w_clamped["neuromodulator_pools"]["engineering_build"]["lambda"] <= LAMBDA_BOUNDS[1]
    assert ALPHA_BOUNDS[0] <= w_clamped["neuromodulator_pools"]["engineering_build"]["alpha"] <= ALPHA_BOUNDS[1]
    assert BETA_BOUNDS[0] <= w_clamped["neuromodulator_pools"]["clinical_rigor"]["beta"] <= BETA_BOUNDS[1]
    assert RESIDUAL_ANCHOR_BOUNDS[0] <= w_clamped["neuromodulator_pools"]["open_explore"]["residual_anchor_weight"] <= RESIDUAL_ANCHOR_BOUNDS[1]
    assert w_clamped["node_trust"]["local_mlx"] >= TRUST_BOUNDS[0]
    assert w_clamped["node_trust"]["deepseek"] >= TRUST_BOUNDS[0]

    # 5) Frozen evolution guard: when frozen=True, NO parameters or node_trust may change
    set_synaptic_evolution_frozen(True)
    snap_frozen = load_synaptic_weights()
    r_frozen = run_fast_loop_tuning(
        prompt="急性休克",
        nodes_used=["cf_opus"],
        pool_name="clinical_rigor",
        explicit_rating="negative",
        pain_tag="missed_hallucination",
    )
    assert r_frozen["tuned"] is False
    assert r_frozen["frozen"] is True
    assert load_synaptic_weights()["neuromodulator_pools"] == snap_frozen["neuromodulator_pools"]
    assert load_synaptic_weights()["node_trust"] == snap_frozen["node_trust"]


# ---------------------------------------------------------------------------
# 5. Final Polish Item 2: Multi-turn Memory Long Code Block Folding
# ---------------------------------------------------------------------------


def test_memory_folds_long_html_code_blocks_and_expands_on_explicit_code_followup():
    body_lines = "\n".join(f"  <div>step {i}</div>" for i in range(1, 145))
    long_html_answer = (
        "已为你构建交互式模拟器如下：\n\n"
        "```html\n"
        "<!DOCTYPE html>\n<html>\n<head><title>高钾血症急救模拟器</title></head>\n<body>\n"
        f"{body_lines}\n"
        "</body>\n</html>\n"
        "```\n\n可直接点击运行预览。"
    )

    # Regular follow-up question -> >40-line HTML block MUST fold into compact summary
    folded = fold_long_code_blocks_for_memory(long_html_answer, current_prompt="高钾血症的补液原则是什么？")
    assert "[已生成交互式 HTML：高钾血症急救模拟器，约" in folded
    assert "<div>step 100</div>" not in folded
    assert len(folded) < 200

    # Explicit code-edit follow-up -> full HTML preserved on demand
    unfolded = fold_long_code_blocks_for_memory(long_html_answer, current_prompt="帮我修改代码里的 finish() 按钮样式")
    assert "<div>step 100</div>" in unfolded

    # Short snippet (<= 40 lines) -> never folded
    short_code = "```python\nx = 1\nprint(x)\n```"
    assert fold_long_code_blocks_for_memory(short_code, current_prompt="下一个问题") == short_code


# ---------------------------------------------------------------------------
# 6. Frontend UI structure checks (unified vital-pill, footer, receipt, cortex)
# ---------------------------------------------------------------------------


def test_frontend_ui_topbar_rhythm_cloud_cortex_footer_and_receipt():
    html = Path("static/index.html").read_text(encoding="utf-8")
    assert 'id="cloudCortexNodeSelect"' in html
    assert "云端协作皮层" in html
    assert "cloud_cortex_node: ccNode" in html

    # Topbar Rhythm capsule cleanly nested inside #vitalPill (no overlapping .vital-rhythm-cluster)
    assert 'class="vital-rhythm-cluster"' not in html
    vital_start = html.index('id="vitalPill"')
    vital_snippet = html[vital_start : vital_start + 1200]
    assert 'id="rhythmMicroCapsule"' in vital_snippet
    assert 'id="atpSpentLabel"' in vital_snippet

    # Action bar placed in bottom .slide-footer after #slideBody, legacy titles converted to eyebrow
    assert 'class="slide-footer' in html
    assert 'class="slide-meta-eyebrow"' in html
    assert html.index('id="activeSlideFooter"') > html.index('id="slideBody"')

    # Upgraded Reward CTA, parameter preview, and 3s auto-fading receipt pill
    assert 'class="pain-submit-btn"' in html
    assert 'id="painParamPreview"' in html
    assert 'PAIN_PARAM_HINTS' in html
    assert 'showPainReceipt' in html
    assert 'pain-receipt-pill' in html
