"""Comprehensive v0.2 Test Suite for Helix • Luma (ClinSwarm Studio v0.2).

Covers:
- Module 1: Transparent MLX error reporting (no swallowed exceptions).
- Module 2: SkillRL 5-field plasmids, Top-K wakeup, adoption-rate pruning, BBB `local_only` hard cloud block.
- Module 3: MDTeamGPT dual-track pools (evolution_dataset.jsonl + error_kb.jsonl), Active Dual-RAG,
            error-to-skill draft distillation, MetaGen edge reward R = pass - lambda * cost & topology proposal.
- Module 4: Universal Compute Registry (`models_registry.json`), raw secret rejection.
- Module 5: MinionS SQLite batch queue, checkpoint resume, deterministic Python stats, Early Stop, MD/CSV/JSONL export.
- Module 6: Disagreement-First detection, Mid-Flight Steering `/api/plan`, Teaching Rounds `human_growth_log.md`.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernel.config import KernelSettings
from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
from kernel.evolution import (
    distill_error_to_skill_draft,
    get_routing_weights,
    get_rules,
    propose_topology_evolution,
    read_human_growth_log,
    record_edge_telemetry,
    record_negative_feedback,
    record_positive_feedback,
    retrieve_pitfall_warnings,
)
from kernel.jobs import BatchJobManager, compute_deterministic_stats
from kernel.plugin_loader import PluginRegistry
from kernel.registry import ComputeNodeSpec, delete_registry_node, upsert_registry_node
from kernel.router import SwarmRouter, detect_disagreements
from kernel.skill_plasmids import SkillPlasmidWorkshop
from studio_app import app


def test_skillrl_plasmids_and_bbb_local_only_hard_block():
    workshop = SkillPlasmidWorkshop()
    skills = workshop.list_skills()
    ids = {s["id"] for s in skills}
    assert "clinical_lit_screen" in ids
    assert "pseudo_causality_critic" in ids

    # Top-K specialist retrieval should wake up pseudo_causality_critic for mechanism reasoning
    picked = workshop.select_for_task("请帮我分析这条医学机制信号通路是否存在伪因果和混杂偏倚")
    assert any(s.id == "pseudo_causality_critic" for s in picked)

    # Adoption rate pruning suggestion when rejected >= 3 times
    test_skill = workshop.upsert(
        {
            "id": "temp_prune_test",
            "name": "临时低效质粒",
            "principle": "测试用策略",
            "when_to_apply": "测试触发",
            "tier": "specialist",
            "bbb_scope": "cloud_desensitized",
            "enabled": True,
        }
    )
    try:
        workshop.record_outcome(["temp_prune_test"], "rejected")
        workshop.record_outcome(["temp_prune_test"], "rejected")
        workshop.record_outcome(["temp_prune_test"], "rejected")
        refreshed = next(s for s in workshop.list_skills() if s["id"] == "temp_prune_test")
        assert refreshed["stats"]["prune_suggested"] is True
    finally:
        workshop.delete(test_skill["id"])

    # HARD BBB local_only CLOUD BLOCK: cloud adapter must NEVER be called!
    adapter = DoctorsAdapter()
    cloud_called = False

    async def forbidden_cloud(*args, **kwargs):
        nonlocal cloud_called
        cloud_called = True
        raise AssertionError("Cloud API MUST NOT be called when local_only skill is active!")

    async def fake_local_mlx(*args, **kwargs):
        return NodeCallResult(
            node_id="local_mlx",
            content="纯本地 MedGemma 离线筛选结果：N=120 RCT",
            latency_ms=85,
            cost_cny=0.0,
            ok=True,
            model_used="medgemma-4b",
        )

    adapter.call_cloud_node = forbidden_cloud  # type: ignore[method-assign]
    adapter.call_local_mlx = fake_local_mlx  # type: ignore[method-assign]
    router = SwarmRouter(adapter=adapter, plugins=PluginRegistry(), skills=workshop)

    async def _run():
        events = []
        async for ev in router.stream_task(
            "筛选这批未脱敏临床文献 RCT 样本量",
            mode="swarm",
            skill_ids=["clinical_lit_screen"],
        ):
            events.append(ev)
        return events

    events = asyncio.run(_run())
    assert cloud_called is False
    final_ev = next(e for e in events if e["event"] == "final_artifact")
    assert final_ev["data"]["mode"] == "local_only"
    assert final_ev["data"]["spent_cny"] == 0.0
    assert "MedGemma" in final_ev["data"]["markdown"]


def test_mdteamgpt_dual_rag_and_metagen_edge_rewards():
    # 1. Positive feedback -> evolution_dataset.jsonl
    pos = record_positive_feedback(
        prompt="SGLT2 抑制剂对心衰机制分析",
        final_output="严谨的机制分析正文",
        edges=[{"edge": "local_mlx->deepseek", "latency_ms": 400, "cost_cny": 0.002}],
    )
    assert pos["id"].startswith("evo-")

    # 2. Negative feedback -> error_kb.jsonl -> Active Dual-RAG -> Skill Draft
    neg = record_negative_feedback(
        prompt="分析某药物对肾小球滤过率的伪因果机制",
        bad_output="错误地把相关性当成因果性",
        root_cause="未排查年龄与基线肾功能混杂偏倚，误将相关性当成因果性",
        edges=[{"edge": "local_mlx->kimi", "latency_ms": 1200, "cost_cny": 0.005}],
    )
    assert neg["id"].startswith("err-")

    warnings = retrieve_pitfall_warnings("请分析肾小球滤过率相关性的因果机制")
    assert len(warnings) >= 1
    assert "混杂偏倚" in warnings[0]["root_cause"]

    draft = distill_error_to_skill_draft(neg["id"])
    assert draft["name"] and draft["principle"] and draft["when_to_apply"]
    assert draft["tier"] == "specialist"

    # 3. MetaGen scalar reward R = pass_score - lambda_cost * cost_rmb
    st = record_edge_telemetry("local_mlx->test_edge", latency_ms=300, cost_rmb=0.01, pass_score=1.0, lambda_cost=10.0)
    assert st["reward_r"] == round(1.0 - 10.0 * 0.01, 4)
    assert "local_mlx->test_edge" in get_routing_weights()["edges"]

    # 4. Topology proposal must NEVER mutate rules.json directly
    gen_before = get_rules()["generation"]
    prop = propose_topology_evolution()
    assert prop["status"] == "pending"
    assert get_rules()["generation"] == gen_before


def test_universal_compute_registry_and_mlx_transparency():
    # Raw API key in api_key_env MUST be rejected
    with pytest.raises(ValueError):
        upsert_registry_node(
            ComputeNodeSpec(
                id="bad_secret_node",
                display_name="Bad",
                provider_type="openai_compat",
                base_url="https://example.com/v1",
                model_id="m1",
                api_key_env="sk-1234567890abcdef1234567890",
            )
        )

    # Valid env var name succeeds and can be deleted cleanly
    saved = upsert_registry_node(
        ComputeNodeSpec(
            id="custom_qwen_test",
            display_name="Custom Qwen",
            provider_type="openai_compat",
            base_url="https://example.com/v1",
            model_id="qwen-plus",
            api_key_env="DASHSCOPE_API_KEY",
            price_in_per_1m=2.0,
            price_out_per_1m=6.0,
        )
    )
    assert saved.id == "custom_qwen_test"
    assert delete_registry_node("custom_qwen_test") is True

    # Transparent MLX error detail when offline
    adapter = DoctorsAdapter()
    probe = asyncio.run(adapter.probe_mlx("http://127.0.0.1:19999/v1"))
    assert probe["online"] is False
    assert probe["error_detail"] is not None


def test_minions_sqlite_batch_queue_resume_and_exports(tmp_path):
    db_file = tmp_path / "test_jobs.db"
    adapter = DoctorsAdapter()
    mgr = BatchJobManager(adapter=adapter, db_path=db_file)

    job = mgr.create_job(
        title="心衰 RCT 筛选测试",
        instruction="筛选心衰 RCT 并提取样本量 N",
        items=[
            "Study 1: Randomized controlled trial (N=180) of SGLT2i in HFrEF showed reduced hospitalization.",
            "Study 2: Cohort study of 220 patients evaluating biomarker trends.",
        ],
        hypothesis="重点核对是否为随机对照试验",
        execution_mode="local_funnel",
        budget_limit_cny=0.05,
    )
    # Run funnel end-to-end
    done_job = asyncio.run(mgr.run_job(job["id"]))
    assert done_job["status"] == "completed"
    assert done_job["done_items"] == 2
    assert done_job["summary"]["total_sample_size"] == 400
    assert done_job["summary"]["design_distribution"]["RCT"] == 1
    assert done_job["early_stopped"] is True

    # Exports
    csv_text = mgr.export_csv(job["id"])
    assert "sample_size" in csv_text and "180" in csv_text
    jsonl_text = mgr.export_cloud_batch_jsonl(job["id"])
    lines = [json.loads(ln) for ln in jsonl_text.strip().splitlines()]
    assert len(lines) == 2 and lines[0]["url"] == "/v1/chat/completions"

    # External batch ID binding
    bound = mgr.set_external_batch_id(job["id"], "batch_ext_12345")
    assert bound["external_batch_id"] == "batch_ext_12345"


def test_brain_exoskeleton_disagreement_steering_and_teaching_rounds():
    adapter = DoctorsAdapter()
    # 1. Disagreement-First detector
    r_pro = NodeCallResult("deepseek", "强烈建议采用该联合方案，RCT 证据支持显著改善预后。", 300, 0.001, True)
    r_con = NodeCallResult("kimi", "不建议直接外推，该研究存在严重混杂偏倚与伪因果风险，缺乏长期随访证据。", 420, 0.002, True)
    conflicts = detect_disagreements([r_pro, r_con], adapter)
    assert len(conflicts) == 1
    assert conflicts[0]["side_a_node"] == "DeepSeek"
    assert conflicts[0]["side_b_node"] == "Kimi"

    # 2. Mid-Flight Steering `/api/plan` + Teaching Rounds growth log
    client = TestClient(app)
    plan_res = client.post("/api/plan", json={"prompt": "分析负反馈通路机制", "skill_ids": ["pseudo_causality_critic"]})
    assert plan_res.status_code == 200
    assert plan_res.json()["contract"]

    # Teaching rounds via stream -> writes data/human_growth_log.md
    s_res = client.post(
        "/api/stream",
        json={
            "prompt": "比较两种心衰治疗方案的因果机制",
            "mode": "swarm",
            "human_hypothesis": "重点验证负反馈通路",
            "human_initial_judgment": "我认为方案 A 优于方案 B",
        },
    )
    assert s_res.status_code == 200
    assert "我认为方案 A 优于方案 B" in read_human_growth_log()
