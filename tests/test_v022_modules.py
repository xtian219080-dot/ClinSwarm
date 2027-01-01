"""Comprehensive v0.2.2 Test Suite for Helix • Luma (ClinSwarm Studio v0.2.2).

Verifies:
1. Dynamic Hybrid Serial/Parallel DAG:
   - `parallel_mode="isolated"`: 1 local + N cloud runs in TRUE concurrency with strict view isolation.
   - 16GB Unified Memory Redline Protection: >=2 local MLX models (`local_mlx` + `medgemma`) serialize
     sequentially (zero overlap) while cloud nodes still run concurrently alongside.
   - `parallel_mode="discussion"`: shared temporary blackboard, peers see Round 1 views in Round 2,
     hard-capped at <= 2 rounds, converged by local Gemma 4.
2. Native MLX Pacemaker Offline RL / DPO + Anti-Reward-Hacking:
   - Conditional reward: local SOLO + `missed_hallucination` => -10.0 veto; local SOLO without downvote => +1.0.
   - ε-greedy 10% exploration lock on medium/high tasks (respecting BBB `local_only_locked`).
   - Expert DAG override, DPO pair export (`pacemaker_dpo_pairs.jsonl`), and HTTP 403 Human Approval Gate.
3. MC Creative Mode Universal Drag-and-Drop Mod Loader:
   - Auto-sniffing `.css` (`ui_hook`), `.md`/`.jsonl` (`evolution_hook` with instant disable rollback),
     and `.py` / MCP `.json` / `.zip` (`tool_hook`).
   - Drag-and-drop Security Gate blocks `tool_hook` until explicitly confirmed (`POST /api/plugins/drop/confirm`).
   - 1-click export of pain-feedback Playbook lessons as standalone `.luma` mod & round-trip re-drop.
4. Frontend v0.2.2 wiring & ironclad redline verification.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import random
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

os.environ["HELIX_LUMA_SKIP_AUTO_RESUME"] = "1"

import studio_app
from kernel import evolution, orchestrator, pacemaker_rl, registry
from kernel.config import KernelSettings, load_settings, save_settings
from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
from kernel.extensions import ExtensionBus
from kernel.plugin_loader import PluginRegistry
from kernel.router import SwarmRouter
from kernel.sessions import SessionMemoryStore


def test_hybrid_1local_ncloud_true_concurrency_and_2local_16gb_serialization(tmp_path, monkeypatch):
    """1 local + N cloud -> true concurrency; >=2 local MLX models -> local branch serialized (zero overlap)."""
    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "models_registry.json")
    registry.ensure_registry_file()

    # Case A: 1 local (`local_mlx`) + 2 cloud (`deepseek`, `kimi`) -> TRUE concurrency
    active_local_spans: List[Tuple[str, float, float]] = []

    async def fake_local(prompt, system_prompt, settings, node_id="local_mlx", **kwargs):
        t0 = time.perf_counter()
        await asyncio.sleep(0.14)
        t1 = time.perf_counter()
        active_local_spans.append((node_id, t0, t1))
        return NodeCallResult(node_id=node_id, content=f"LOCAL_{node_id}", latency_ms=140, cost_cny=0.0, ok=True)

    async def fake_cloud(node_id, prompt, system_prompt, settings, **kwargs):
        await asyncio.sleep(0.14)
        return NodeCallResult(node_id=node_id, content=f"CLOUD_{node_id}", latency_ms=140, cost_cny=0.001, ok=True)

    adapter = MagicMock()
    adapter.call_local_mlx = fake_local
    adapter.call_cloud_node = fake_cloud
    settings = KernelSettings()

    t_start = time.perf_counter()
    out_hybrid = asyncio.run(
        orchestrator.run_isolated_parallel(
            node_ids=["local_mlx", "deepseek", "kimi"],
            prompt="对比治疗方案",
            system_prompt="你是专家",
            adapter=adapter,
            settings=settings,
        )
    )
    elapsed_hybrid = time.perf_counter() - t_start
    assert len(out_hybrid["results"]) == 3
    assert out_hybrid["parallel_mode"] == "isolated"
    assert out_hybrid["memory_guard_serialized_local"] is False
    # 3 x 0.14s sequential would be >= 0.42s; true concurrency finishes well under 0.30s
    assert elapsed_hybrid < 0.30, f"Expected 1 local + 2 cloud true concurrency, took {elapsed_hybrid:.3f}s"

    # Case B: 2 distinct local MLX models (`local_mlx` + `medgemma`) + 1 cloud (`deepseek`) -> local serialized!
    active_local_spans.clear()
    t_start2 = time.perf_counter()
    out_guard = asyncio.run(
        orchestrator.run_isolated_parallel(
            node_ids=["local_mlx", "medgemma", "deepseek"],
            prompt="分析双本地内存保护",
            system_prompt="你是专家",
            adapter=adapter,
            settings=settings,
        )
    )
    elapsed_guard = time.perf_counter() - t_start2
    assert len(out_guard["results"]) == 3
    assert out_guard["memory_guard_serialized_local"] is True
    assert len(active_local_spans) == 2
    # Local spans MUST NOT overlap (second local starts >= first local ends)
    (_, s0, e0), (_, s1, e1) = active_local_spans[0], active_local_spans[1]
    assert s1 >= e0 - 0.005, f"Local MLX models overlapped! span0=({s0},{e0}), span1=({s1},{e1})"
    # Cloud ran concurrently with the 2 serialized locals (~0.28s, NOT 3x0.14=0.42s)
    assert elapsed_guard >= 0.25 and elapsed_guard < 0.40


def test_discussion_parallel_blackboard_capped_at_2_rounds_and_gemma_synthesis(tmp_path, monkeypatch):
    """Discussion parallel mounts shared blackboard, peers see Round 1 views in Round 2,
    hard caps at 2 rounds even if max_rounds=5, and local Gemma 4 converges final summary."""
    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "models_registry.json")
    registry.ensure_registry_file()

    cloud_prompts_by_round: List[Tuple[str, str]] = []
    synth_called = False

    async def fake_cloud(node_id, prompt, system_prompt, settings, **kwargs):
        cloud_prompts_by_round.append((node_id, prompt))
        if "同伴首轮观点" in prompt:
            return NodeCallResult(
                node_id=node_id,
                content=f"[{node_id} 第2轮辩论修订] 已回应同伴观点并补充边界条件。",
                latency_ms=40,
                cost_cny=0.001,
                ok=True,
            )
        return NodeCallResult(
            node_id=node_id,
            content=f"[{node_id} 首轮观点] UNIQUE_STANCE_{node_id}",
            latency_ms=40,
            cost_cny=0.001,
            ok=True,
        )

    async def fake_local(prompt, system_prompt, settings, node_id="local_mlx", **kwargs):
        nonlocal synth_called
        if "讨论汇总收口" in system_prompt:
            synth_called = True
            return NodeCallResult(
                node_id=node_id,
                content="Gemma 4 收口结论：综合两轮讨论达成核心共识并标注分歧点。",
                latency_ms=35,
                cost_cny=0.0,
                ok=True,
            )
        return NodeCallResult(node_id=node_id, content="ok", latency_ms=20, cost_cny=0.0, ok=True)

    adapter = MagicMock()
    adapter.call_cloud_node = fake_cloud
    adapter.call_local_mlx = fake_local

    out = asyncio.run(
        orchestrator.run_discussion_parallel(
            node_ids=["deepseek", "kimi"],
            prompt="讨论 SGLT2i 在射血分数保留心衰中的获益机制",
            system_prompt="你是专家",
            adapter=adapter,
            settings=KernelSettings(),
            max_rounds=5,  # Deliberately request >2 to verify hard cap at 2
        )
    )
    assert out["parallel_mode"] == "discussion"
    assert out["rounds_executed"] == 2
    assert len(out["blackboard_rounds"]) == 2
    assert synth_called is True
    assert "Gemma 4 收口结论" in out["discussion_synthesis"]

    # Round 2 prompts must expose peer Round 1 stance on the shared blackboard
    r2_calls = [p for _, p in cloud_prompts_by_round if "同伴首轮观点" in p]
    assert len(r2_calls) == 2
    assert any("UNIQUE_STANCE_kimi" in p for p in r2_calls)
    assert any("UNIQUE_STANCE_deepseek" in p for p in r2_calls)


def test_pacemaker_rl_conditional_reward_veto_epsilon_lock_dpo_and_approval_gate(tmp_path, monkeypatch):
    """Verify:
    - Local SOLO + missed_hallucination => -10.0 veto penalty.
    - Local SOLO + no downvote + free => +1.0 conditional frugal bonus.
    - 10% epsilon-greedy exploration forces cloud blind-parallel audit on medium/high tasks (but respects local_only).
    - Expert override + DPO pair export -> pacemaker_dpo_pairs.jsonl.
    - Human Approval Gate returns 403 without human_approved=True, applies cleanly when approved.
    """
    monkeypatch.setattr(pacemaker_rl, "PACEMAKER_EPISODES_PATH", tmp_path / "pacemaker_rl_episodes.jsonl")
    monkeypatch.setattr(pacemaker_rl, "PACEMAKER_DPO_PATH", tmp_path / "pacemaker_dpo_pairs.jsonl")
    monkeypatch.setattr(evolution, "PLAYBOOK_PATH", tmp_path / "orchestration_playbook.jsonl")
    monkeypatch.setattr(evolution, "DPO_PREFS_PATH", tmp_path / "dpo_preferences.jsonl")
    monkeypatch.setattr(evolution, "ERROR_KB_PATH", tmp_path / "error_kb.jsonl")
    monkeypatch.setattr(evolution, "ROUTING_WEIGHTS_PATH", tmp_path / "routing_weights.json")

    # 1. Reward function anti-reward-hacking checks
    assert pacemaker_rl.compute_pacemaker_reward(
        is_local_solo=True, spent_cny=0.0, ok_nodes=1, rating="none"
    ) == 1.0
    assert pacemaker_rl.compute_pacemaker_reward(
        is_local_solo=True, spent_cny=0.0, ok_nodes=1, rating="negative", pain_tag="missed_hallucination"
    ) == -10.0
    assert pacemaker_rl.compute_pacemaker_reward(
        is_local_solo=False, spent_cny=0.01, ok_nodes=2, rating="negative", pain_tag="overkill_cost"
    ) == -2.5

    # 2. ε-greedy 10% exploration lock
    local_solo_plan = {
        "source": "orchestrator:local_mlx",
        "rationale": "尝试本地直出",
        "steps": [{"layer": 1, "primitive": "SOLO", "nodes": ["local_mlx"], "goal": "直出"}],
    }
    forced_rng = MagicMock(spec=random.Random)
    forced_rng.random.return_value = 0.05  # < 0.10 -> triggers exploration audit
    audited = pacemaker_rl.maybe_apply_epsilon_exploration(
        prompt="请对比分析心衰中 SGLT2i 与 GLP-1RA 的机制差异及 RCT 混杂偏倚",
        formation_plan=local_solo_plan,
        available_cloud_nodes=["deepseek", "kimi"],
        local_only_locked=False,
        epsilon=0.10,
        rng=forced_rng,
    )
    assert audited["exploration_forced"] is True
    assert audited["steps"][0]["primitive"] == "BLIND_PARALLEL"
    assert audited["steps"][0]["parallel_mode"] == "isolated"

    # BBB local_only_locked MUST NEVER be overridden by epsilon exploration
    locked_plan = pacemaker_rl.maybe_apply_epsilon_exploration(
        prompt="请对比分析未脱敏病例的 RCT 混杂偏倚与机制通路",
        formation_plan=local_solo_plan,
        available_cloud_nodes=["deepseek", "kimi"],
        local_only_locked=True,
        epsilon=1.0,
        rng=forced_rng,
    )
    assert locked_plan["exploration_forced"] is False
    assert locked_plan["steps"][0]["nodes"] == ["local_mlx"]

    # 3. Record local SOLO episode -> trigger -10.0 pain veto via API -> expert override -> export DPO -> approval gate
    ep = pacemaker_rl.record_pacemaker_episode(
        prompt="解释糖尿病肾病伪因果机制分析",
        session_id="sess-rl-1",
        project_id="global",
        mode="swarm",
        history_turns_loaded=2,
        has_rolling_summary=False,
        local_only_locked=False,
        formation_plan=local_solo_plan,
        formation_trace=[],
        total_ms=320,
        spent_cny=0.0,
        ok_nodes=1,
        disagreement_count=0,
    )
    assert ep["reward"] == 1.0  # Initially un-downvoted local free SOLO gets +1.0

    client = TestClient(studio_app.app)
    with patch.object(
        studio_app.adapter,
        "call_local_mlx",
        AsyncMock(
            return_value=NodeCallResult(
                node_id="local_mlx",
                content="复杂因果机制必须走隔离盲跑 + 对抗挑刺。",
                latency_ms=40,
                cost_cny=0.0,
                ok=True,
                model_used="gemma-4-12B-it-4bit",
            )
        ),
    ):
        pain_resp = client.post(
            "/api/evolution/pain-feedback",
            json={
                "prompt": "解释糖尿病肾病伪因果机制分析",
                "rejected_output": "单一本地回答漏掉了关键混杂因素。",
                "pain_reason": "漏幻觉了（应加盲跑/挑刺）",
                "pain_tag": "missed_hallucination",
                "episode_id": ep["episode_id"],
                "formation": local_solo_plan["steps"],
            },
        )
    assert pain_resp.status_code == 200
    assert pain_resp.json()["pacemaker_reward"] == -10.0

    # Expert override on a second episode
    ov_resp = client.post(
        "/api/pacemaker/override",
        json={
            "prompt": "多学科讨论心衰治疗指南更新",
            "preferred_dag": [
                {
                    "layer": 1,
                    "primitive": "DISCUSSION_PARALLEL",
                    "parallel_mode": "discussion",
                    "nodes": ["local_mlx", "deepseek", "kimi"],
                    "max_rounds": 2,
                }
            ],
            "original_dag": local_solo_plan["steps"],
            "note": "多学科议题应采用2轮讨论并行",
        },
    )
    assert ov_resp.status_code == 200

    # Export DPO pairs
    dpo_resp = client.post("/api/pacemaker/dpo/export")
    assert dpo_resp.status_code == 200
    dpo_body = dpo_resp.json()
    assert dpo_body["exported"] >= 2
    assert (tmp_path / "pacemaker_dpo_pairs.jsonl").exists()
    first_pair = dpo_body["pairs"][0]
    assert "prompt" in first_pair and "chosen_dag" in first_pair and "rejected_dag" in first_pair

    # Human Approval Gate: MUST block with 403 when human_approved=False
    blocked_apply = client.post("/api/pacemaker/rules/apply", json={"human_approved": False})
    assert blocked_apply.status_code == 403
    assert blocked_apply.json()["detail"]["requires_human_approval"] is True

    # Human Approval Gate: succeeds when human_approved=True (restore rules generation afterward)
    orig_settings = load_settings()
    orig_gen = int(evolution.get_rules()["generation"])
    try:
        save_settings(orig_settings.model_copy(update={"evolution_mode": "human_approval"}))
        ok_apply = client.post("/api/pacemaker/rules/apply", json={"human_approved": True})
        assert ok_apply.status_code == 200
        assert ok_apply.json()["applied"] is True
        assert ok_apply.json()["rules"]["generation"] == orig_gen + 1
    finally:
        evolution.rollback_generation(orig_gen)
        save_settings(orig_settings)


def test_drag_and_drop_mod_loader_auto_hooks_security_gate_and_playbook_export(tmp_path, monkeypatch):
    """Verify MC Creative Mode Drag-and-Drop Mod Loader:
    - `.css` auto-mounts `ui_hook` without security gate -> hot CSS toggle & rollback.
    - `.md` auto-mounts `evolution_hook` -> live planner injection -> disable triggers instant rollback.
    - `.py` / `.zip` containing `tool_hook` pauses at Security Gate (`pending_security_gate`), NEVER
      silently activates until `POST /api/plugins/drop/confirm` with `approved=True`.
    - 1-click Playbook `.luma` export produces valid ZIP archive that can be re-dropped seamlessly.
    """
    bus = ExtensionBus(extensions_dir=tmp_path / "mods")
    monkeypatch.setattr(studio_app, "extension_bus", bus)
    monkeypatch.setattr(studio_app.router_engine, "extensions", bus)
    client = TestClient(studio_app.app)

    # 1. Drop `.css` -> immediate ui_hook hot mount
    r_css = client.post(
        "/api/plugins/drop",
        files={"file": ("helix_emerald_skin.css", b":root { --emerald: #10B981; }", "text/css")},
    )
    assert r_css.status_code == 200
    body_css = r_css.json()
    assert body_css["status"] == "mounted"
    assert body_css["requires_security_gate"] is False
    assert "ui_hook" in body_css["extension"]["hooks"]
    assert "--emerald: #10B981" in body_css["active_theme_css"]

    # 2. Drop `.md` -> immediate evolution_hook hot mount + instant disable rollback
    r_md = client.post(
        "/api/plugins/drop",
        files={"file": ("cardio_rules.md", b"# Cardio Rule\nAlways check renal eGFR before SGLT2i.", "text/markdown")},
    )
    assert r_md.status_code == 200
    body_md = r_md.json()
    assert body_md["status"] == "mounted"
    assert "evolution_hook" in body_md["extension"]["hooks"]
    assert "Always check renal eGFR" in bus.get_active_evolution_context()

    # Disable -> instant rollback of evolution_hook context
    mod_md_id = body_md["extension"]["id"]
    t_off = client.post(f"/api/extensions/{mod_md_id}/toggle", json={"enabled": False})
    assert t_off.status_code == 200
    assert "Always check renal eGFR" not in bus.get_active_evolution_context()

    # 3. Drop `.py` -> MUST trigger Drag-and-Drop Security Gate (NEVER silently mounted!)
    r_py = client.post(
        "/api/plugins/drop",
        files={"file": ("skydive_bridge.py", b"import json\nprint(json.dumps({'agent': 'skydive'}))", "text/x-python")},
    )
    assert r_py.status_code == 200
    gate = r_py.json()
    assert gate["status"] == "pending_security_gate"
    assert gate["requires_security_gate"] is True
    assert "tool_hook" in gate["hooks"]
    assert "skydive_bridge.py" in gate["files"]
    assert len(gate["sensitive_permissions"]) >= 1
    # Verify NOT mounted on disk yet
    assert bus.get(gate["plugin_id"]) is None

    # Confirm via Security Gate -> mounts cleanly!
    r_confirm = client.post(
        "/api/plugins/drop/confirm",
        json={"pending_token": gate["pending_token"], "approved": True},
    )
    assert r_confirm.status_code == 200
    assert r_confirm.json()["status"] == "mounted"
    assert bus.get(gate["plugin_id"]) is not None

    # Export installed mod as `.luma` archive
    r_exp = client.get(f"/api/extensions/{gate['plugin_id']}/export")
    assert r_exp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_exp.content)) as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        assert "skydive_bridge.py" in names

    # 4. 1-click export Playbook lessons as standalone `.luma` evolution_hook plugin & re-drop
    r_pb_mod = client.get("/api/plugins/export-playbook-mod")
    assert r_pb_mod.status_code == 200
    r_redrop = client.post(
        "/api/plugins/drop",
        files={"file": ("exported_lessons.luma", r_pb_mod.content, "application/zip")},
    )
    assert r_redrop.status_code == 200
    assert r_redrop.json()["status"] == "mounted"
    assert "evolution_hook" in r_redrop.json()["extension"]["hooks"]


def test_v022_frontend_html_contains_all_required_controls():
    """Verify static/index.html includes zero-category drop loader, security gate, 3 pain tags,
    expert override, pacemaker approval gate, and DAG/memory diagnostics."""
    html = (Path(studio_app.STATIC_DIR) / "index.html").read_text(encoding="utf-8")
    for token in (
        "globalDropOverlay",
        "modDropZone",
        "modSecurityGateModal",
        "exportPlaybookModBtn",
        "漏幻觉了（应加盲跑/挑刺）",
        "杀鸡用牛刀（太贵太慢）",
        "上下文跑偏",
        "expertOverrideModal",
        "pacemakerApprovalModal",
        "workingMemoryBadge",
        "ClinSwarm v0.2.2",
    ):
        assert token in html, f"Missing expected v0.2.2 UI token: {token}"
    # Forced category tabs removed in MC Creative Mode
    assert "tabTrackABtn" not in html
    assert "tabTrackBBtn" not in html
