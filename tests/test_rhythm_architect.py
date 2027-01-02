"""Comprehensive unit tests for Kanade's pluggable `rhythm_architect` plugin.

Covers all acceptance criteria:
1. Plugin disabled -> microkernel & 4 base rhythms operate 100% cleanly without error.
2. Two-stage auto-classification & single-turn cross-rhythm switch (without mutating project default).
3. User manual micro-capsule override feedback improves routing for subsequent similar tasks.
4. Signal A: Parameter oscillation detection (>=4 sign flips in beta/lambda + pain) -> proposal only (ZERO autonomous write to synaptic_weights.json).
5. Signal B: Low-confidence edge-task cluster (routing_confidence < 0.6 + pain) -> proposal only.
6. Hard ceiling: <= 8 total rhythms stops new proposal generation and surfaces capacity notice.
7. Explicit Human Approval API supports custom renaming & deep-copies parent rhythm params into `synaptic_weights.json`.
8. Dismissal API enforces 30-turn silent cooldown for that trigger source.
9. REST endpoints & Frontend UI aesthetic tokens (`节律`, Morandi palette, micro-capsule, amber breathing glow, Compose Card).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import kernel.synaptic_evolution as evo_mod
import plugins.rhythm_architect.engine as ra_engine_mod
from kernel.plugin_loader import PluginRegistry
from plugins.rhythm_architect.engine import (
    COOLDOWN_TURNS,
    RhythmArchitectEngine,
)


@pytest.fixture()
def isolated_rhythm_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(evo_mod, "SYNAPTIC_WEIGHTS_PATH", tmp_path / "synaptic_weights.json")
    monkeypatch.setattr(evo_mod, "SYNAPTIC_TRAJECTORIES_PATH", tmp_path / "synaptic_trajectories.jsonl")
    monkeypatch.setattr(ra_engine_mod, "STATE_PATH", tmp_path / "rhythm_architect_state.json")
    evo_mod.ensure_synaptic_files()
    eng = RhythmArchitectEngine()
    return tmp_path, eng


# ---------------------------------------------------------------------------
# 1. Disabled Plugin Zero-Regression Guarantee
# ---------------------------------------------------------------------------

def test_disabled_plugin_falls_back_cleanly_to_microkernel(isolated_rhythm_env) -> None:
    _, eng = isolated_rhythm_env
    registry = PluginRegistry()
    inst = registry.get_instance("rhythm_architect")
    assert inst is not None

    # Disable plugin
    registry.set_enabled("rhythm_architect", False)
    assert registry.is_enabled("rhythm_architect") is False

    # Hook 1 returns None -> seamless fallback to microkernel default
    res = registry.dispatch_before_rhythm_select(
        project_id="proj-medical-lit",
        user_prompt="请帮我写一个单文件 HTML 交互式仪表盘网页",
        default_rhythm="engineering_build",
        available_rhythms=evo_mod.list_available_rhythms(),
    )
    assert res is None

    # Hook 2 is a no-op while disabled
    before_turns = eng.load_state()["turn_counter"]
    registry.dispatch_after_turn_feedback(
        {
            "turn_id": "t-disabled",
            "rhythm_id": "engineering_build",
            "project_id": "proj-medical-lit",
            "routing_confidence": 0.4,
            "pain_score": 0.9,
            "delta_beta": 0.02,
            "delta_lambda": -0.02,
            "task_tags": ["code_canvas"],
        }
    )
    assert eng.load_state()["turn_counter"] == before_turns

    # Microkernel's 4 base rhythms & Fast-Loop still work normally
    tune = evo_mod.run_fast_loop_tuning(
        prompt="核查脓毒症休克临床禁忌与置信区间",
        nodes_used=["cf_opus"],
        explicit_rating="positive",
    )
    assert tune["active_pool"] == "clinical_rigor"
    assert len(evo_mod.list_available_rhythms()) == 4


# ---------------------------------------------------------------------------
# 2. Two-Stage Triage & Single-Turn Cross-Rhythm Switch (Project Default Preserved)
# ---------------------------------------------------------------------------

def test_two_stage_triage_and_single_turn_cross_rhythm_preserves_project_default(isolated_rhythm_env) -> None:
    _, eng = isolated_rhythm_env
    eng.set_project_default("proj-medical-lit", "clinical_rigor")
    available = evo_mod.list_available_rhythms()

    # In-domain task -> stays on project default, is_cross_rhythm=False
    in_domain = eng.on_before_rhythm_select(
        project_id="proj-medical-lit",
        user_prompt="请分析这篇 RCT 临床文献的混杂偏倚与 95% 置信区间",
        default_rhythm="clinical_rigor",
        available_rhythms=available,
    )
    assert in_domain is not None
    assert in_domain["selected_rhythm"] == "clinical_rigor"
    assert in_domain["is_cross_rhythm"] is False

    # Cross-mode task inside medical project -> temporary switch ONLY for this turn!
    cross = eng.on_before_rhythm_select(
        project_id="proj-medical-lit",
        user_prompt="请用 HTML 和 JavaScript 写一个单文件前端交互页面仪表盘",
        default_rhythm="engineering_build",
        available_rhythms=available,
    )
    assert cross is not None
    assert cross["selected_rhythm"] == "engineering_build"
    assert cross["is_cross_rhythm"] is True
    assert 0.65 <= cross["confidence"] <= 1.0
    assert cross["reason"]

    # Project default MUST remain strictly untouched (`clinical_rigor`)!
    assert eng.get_project_defaults()["proj-medical-lit"] == "clinical_rigor"


# ---------------------------------------------------------------------------
# 3. User Manual Micro-Capsule Override Feedback Learning
# ---------------------------------------------------------------------------

def test_user_manual_override_feedback_guides_subsequent_routing(isolated_rhythm_env) -> None:
    _, eng = isolated_rhythm_env
    eng.set_project_default("proj-custom", "engineering_build")
    available = evo_mod.list_available_rhythms()

    # User overrides an ambiguous domain prompt to `open_explore` twice
    rec1 = eng.record_override(
        turn_id="t-1",
        project_id="proj-custom",
        prompt="围绕星际叙事世界观推演三条平行线",
        from_rhythm="engineering_build",
        to_rhythm="open_explore",
    )
    assert rec1["to_rhythm"] == "open_explore"
    assert len(rec1["tokens_learned"]) >= 1

    eng.record_override(
        turn_id="t-2",
        project_id="proj-custom",
        prompt="围绕星际叙事世界观拓展角色命运线",
        from_rhythm="engineering_build",
        to_rhythm="open_explore",
    )

    # Subsequent similar prompt automatically routes to `open_explore`!
    decision = eng.on_before_rhythm_select(
        project_id="proj-custom",
        user_prompt="继续围绕星际叙事世界观构想新章节",
        default_rhythm="quick_qa",
        available_rhythms=available,
    )
    assert decision is not None
    assert decision["selected_rhythm"] == "open_explore"
    assert decision["is_cross_rhythm"] is True


# ---------------------------------------------------------------------------
# 4. Signal A: Parameter Oscillation Detection (>= 4 Sign Flips + High Pain)
# ---------------------------------------------------------------------------

def test_signal_a_parameter_oscillation_triggers_proposal_without_mutating_weights(isolated_rhythm_env) -> None:
    _, eng = isolated_rhythm_env
    weights_before = evo_mod.load_synaptic_weights()

    # Feed 6 turns with alternating +/- delta_beta -> 5 sign flips (>= 4) + elevated pain
    alternating = [0.02, -0.005, 0.02, -0.005, 0.02, -0.005]
    created = None
    for i, db in enumerate(alternating):
        res = eng.on_after_turn_feedback(
            {
                "turn_id": f"osc-{i}",
                "rhythm_id": "engineering_build",
                "project_id": "proj-clinswarm-core",
                "routing_confidence": 0.85,
                "pain_score": 0.65 if db > 0 else 0.25,
                "delta_beta": db,
                "delta_lambda": 0.0,
                "task_tags": ["code_canvas"],
            }
        )
        if res:
            created = res

    assert created is not None
    assert created["trigger_type"] == "parameter_oscillation"
    assert created["parent_rhythm_id"] == "engineering_build"
    assert created["status"] == "pending"
    assert created["color_hex"].startswith("#")
    assert "beta" not in created["insight_text"].lower()  # Natural human insight, zero formula jargon!

    # Human Sovereignty Redline: sentinel NEVER autonomously modifies `synaptic_weights.json`!
    assert len(evo_mod.load_synaptic_weights()["neuromodulator_pools"]) == len(weights_before["neuromodulator_pools"]) == 4


# ---------------------------------------------------------------------------
# 5. Signal B: Low-Confidence Edge-Task Cluster Trigger
# ---------------------------------------------------------------------------

def test_signal_b_low_confidence_cluster_triggers_proposal(isolated_rhythm_env) -> None:
    _, eng = isolated_rhythm_env
    created = None
    for i in range(3):
        res = eng.on_after_turn_feedback(
            {
                "turn_id": f"lc-{i}",
                "rhythm_id": "quick_qa",
                "project_id": "proj-clinswarm-core",
                "routing_confidence": 0.42,  # < 0.6
                "pain_score": 0.60,          # explicit/implicit pain present
                "delta_beta": 0.02,
                "delta_lambda": 0.0,
                "task_tags": ["grant_writing"],
            }
        )
        if res:
            created = res

    assert created is not None
    assert created["trigger_type"] == "low_confidence_cluster"
    assert created["parent_rhythm_id"] == "quick_qa"
    assert created["status"] == "pending"
    assert len(evo_mod.list_available_rhythms()) == 4


# ---------------------------------------------------------------------------
# 6. Hard Cap: <= 8 Total Rhythms Blocks New Proposals & Writes
# ---------------------------------------------------------------------------

def test_eight_rhythm_hard_cap_blocks_proposals_and_additions(isolated_rhythm_env) -> None:
    _, eng = isolated_rhythm_env
    # Add 4 custom rhythms via approval helper -> reach hard cap 8 (4 built-in + 4 custom)
    for i in range(4):
        evo_mod.add_custom_rhythm_pool(
            rhythm_id=f"custom_r_{i}",
            display_name=f"自定义节律 {i}",
            parent_rhythm_id="engineering_build",
        )
    assert len(evo_mod.list_available_rhythms()) == 8

    # Adding a 9th rhythm MUST fail
    with pytest.raises(ValueError, match="上限"):
        evo_mod.add_custom_rhythm_pool(
            rhythm_id="custom_r_overflow",
            display_name="超限节律",
            parent_rhythm_id="engineering_build",
        )

    # Sentinel stops generating proposals at cap 8 and surfaces a calm capacity_notice
    for i in range(6):
        res = eng.on_after_turn_feedback(
            {
                "turn_id": f"cap-{i}",
                "rhythm_id": "engineering_build",
                "project_id": "global",
                "routing_confidence": 0.35,
                "pain_score": 0.80,
                "delta_beta": 0.02 if i % 2 == 0 else -0.02,
                "delta_lambda": 0.0,
                "task_tags": ["overflow"],
            }
        )
        assert res is None

    status = eng.get_status_summary()
    assert status["pending_count"] == 0
    assert status["capacity_notice"] and "8" in status["capacity_notice"]


# ---------------------------------------------------------------------------
# 7. Approval API: Custom Renaming + Deep-Copy Parent Params into synaptic_weights.json
# ---------------------------------------------------------------------------

def test_approval_clones_parent_params_and_supports_custom_rename(isolated_rhythm_env) -> None:
    _, eng = isolated_rhythm_env

    # Tune parent (`clinical_rigor`) slightly so we verify exact deep-copy of CURRENT parent params
    w = evo_mod.load_synaptic_weights()
    w["neuromodulator_pools"]["clinical_rigor"]["beta"] = 0.86
    w["neuromodulator_pools"]["clinical_rigor"]["lambda"] = 0.84
    evo_mod.save_synaptic_weights(w)

    # Trigger a proposal under `clinical_rigor`
    prop = None
    for i in range(3):
        prop = eng.on_after_turn_feedback(
            {
                "turn_id": f"ap-{i}",
                "rhythm_id": "clinical_rigor",
                "project_id": "proj-medical-lit",
                "routing_confidence": 0.45,
                "pain_score": 0.70,
                "delta_beta": 0.02,
                "delta_lambda": 0.0,
                "task_tags": ["epidemiology"],
            }
        )
    assert prop is not None

    approved = eng.approve_proposal(
        prop["proposal_id"],
        display_name="流病精算节律",
        color_hex="#6E8199",
        bind_to_project_id="proj-medical-lit",
    )
    assert approved["approved"] is True
    new_rid = approved["rhythm_id"]

    w_after = evo_mod.load_synaptic_weights()
    assert new_rid in w_after["neuromodulator_pools"]
    new_bucket = w_after["neuromodulator_pools"][new_rid]
    assert new_bucket["label"] == "流病精算节律"
    assert new_bucket["color_hex"] == "#6E8199"
    assert new_bucket["beta"] == 0.86
    assert new_bucket["lambda"] == 0.84
    assert eng.get_project_defaults()["proj-medical-lit"] == new_rid

    # Modifying the new custom rhythm via Fast-Loop MUST NOT mutate parent `clinical_rigor`!
    evo_mod.run_fast_loop_tuning(
        prompt="流病队列计算",
        nodes_used=["cf_opus"],
        pool_name=new_rid,
        explicit_rating="negative",
    )
    w_tuned = evo_mod.load_synaptic_weights()
    assert w_tuned["neuromodulator_pools"][new_rid]["beta"] > 0.86
    assert w_tuned["neuromodulator_pools"]["clinical_rigor"]["beta"] == 0.86


# ---------------------------------------------------------------------------
# 8. Dismissal API: 30-Turn Silent Cooldown Verification
# ---------------------------------------------------------------------------

def test_dismiss_enforces_thirty_turn_silent_cooldown(isolated_rhythm_env) -> None:
    _, eng = isolated_rhythm_env

    # Trigger Signal B proposal
    prop = None
    for i in range(3):
        prop = eng.on_after_turn_feedback(
            {
                "turn_id": f"cd-init-{i}",
                "rhythm_id": "open_explore",
                "project_id": "global",
                "routing_confidence": 0.40,
                "pain_score": 0.70,
                "delta_beta": 0.0,
                "delta_lambda": 0.0,
                "task_tags": ["poetry"],
            }
        )
    assert prop is not None
    dismiss_res = eng.dismiss_proposal(prop["proposal_id"])
    assert dismiss_res["dismissed"] is True
    assert dismiss_res["cooldown_turns"] == COOLDOWN_TURNS == 30

    # Next 29 turns with identical low-confidence + pain MUST produce ZERO proposals!
    for i in range(COOLDOWN_TURNS - 1):
        res = eng.on_after_turn_feedback(
            {
                "turn_id": f"cd-quiet-{i}",
                "rhythm_id": "open_explore",
                "project_id": "global",
                "routing_confidence": 0.38,
                "pain_score": 0.75,
                "delta_beta": 0.0,
                "delta_lambda": 0.0,
                "task_tags": ["poetry"],
            }
        )
        assert res is None, f"Proposal should be suppressed during 30-turn cooldown (step {i})"

    # Turn 30 after dismissal -> cooldown expired -> allowed to propose again!
    res_after = eng.on_after_turn_feedback(
        {
            "turn_id": "cd-reopen",
            "rhythm_id": "open_explore",
            "project_id": "global",
            "routing_confidence": 0.38,
            "pain_score": 0.75,
            "delta_beta": 0.0,
            "delta_lambda": 0.0,
            "task_tags": ["poetry"],
        }
    )
    assert res_after is not None
    assert res_after["trigger_type"] == "low_confidence_cluster"


# ---------------------------------------------------------------------------
# 9. REST Endpoints & Frontend Aesthetic / Terminology Contract
# ---------------------------------------------------------------------------

def test_rhythm_architect_rest_endpoints_and_frontend_contract(isolated_rhythm_env) -> None:
    import studio_app

    client = TestClient(studio_app.app)

    r_status = client.get("/api/plugins/rhythm_architect/status")
    assert r_status.status_code == 200
    assert r_status.json()["plugin_id"] == "rhythm_architect"

    r_def_put = client.put(
        "/api/plugins/rhythm_architect/project-defaults",
        json={"project_id": "proj-medical-lit", "preferred_rhythm": "clinical_rigor"},
    )
    assert r_def_put.status_code == 200
    assert r_def_put.json()["defaults"]["proj-medical-lit"] == "clinical_rigor"

    r_def_get = client.get("/api/plugins/rhythm_architect/project-defaults")
    assert r_def_get.status_code == 200
    assert r_def_get.json()["defaults"]["proj-medical-lit"] == "clinical_rigor"

    r_ovr = client.post(
        "/api/plugins/rhythm_architect/override",
        json={
            "turn_id": "api-t1",
            "project_id": "proj-medical-lit",
            "prompt": "写一个交互页面可视化图表",
            "from_rhythm": "clinical_rigor",
            "to_rhythm": "engineering_build",
        },
    )
    assert r_ovr.status_code == 200
    assert r_ovr.json()["saved"] is True

    # Trigger proposal via plugin engine then approve via REST with custom name
    eng = studio_app.plugins.get_instance("rhythm_architect").engine
    prop = None
    for i in range(3):
        prop = eng.on_after_turn_feedback(
            {
                "turn_id": f"rest-{i}",
                "rhythm_id": "engineering_build",
                "project_id": "proj-clinswarm-core",
                "routing_confidence": 0.41,
                "pain_score": 0.65,
                "delta_beta": 0.02,
                "delta_lambda": 0.0,
                "task_tags": ["canvas"],
            }
        )
    assert prop is not None

    r_props = client.get("/api/plugins/rhythm_architect/proposals")
    assert r_props.status_code == 200
    assert any(p["proposal_id"] == prop["proposal_id"] for p in r_props.json()["proposals"])

    r_approve = client.post(
        f"/api/plugins/rhythm_architect/proposals/{prop['proposal_id']}/approve",
        json={"display_name": "前端画布节律"},
    )
    assert r_approve.status_code == 200
    assert r_approve.json()["rhythm"]["label"] == "前端画布节律"

    # Toggle off & back on via REST
    r_off = client.post("/api/plugins/rhythm_architect/toggle", json={"enabled": False})
    assert r_off.status_code == 200
    assert r_off.json()["enabled"] is False
    r_on = client.post("/api/plugins/rhythm_architect/toggle", json={"enabled": True})
    assert r_on.status_code == 200
    assert r_on.json()["enabled"] is True

    # Frontend UI verification: Morandi palette, micro-capsule, breathing glow, Compose Card, unified 节律 wording
    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    for token in (
        "#4A5D8F",
        "#3E8E7E",
        "#C88A4B",
        "#8C96A6",
        "rhythmMicroCapsule",
        "rhythmOverrideMenu",
        "rhythmComposeCard",
        "rhythmAmberBreath",
        "谱入新节律",
        "先不用（安静 30 轮）",
        "节律调谐器",
        "rhythm_architect",
        "严谨节律",
        "工程节律",
        "探索节律",
        "快反节律",
    ):
        assert token in html, f"Missing expected Rhythm UI token: {token}"
    assert "调质池" not in html
