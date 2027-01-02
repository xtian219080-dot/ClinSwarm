"""Comprehensive tests for Kanade v0.4 upgrades:
1. Three-State Node Seats (active / standby / disabled) & role tier inference
2. Decoupled Evolution (mu vs rho, Bandit dual-role trust, Equation A utility, local Squad attribution, lossless migration)
3. Experience Distillation store (deduplication, merge, delete, prompt hint injection)
4. Deliverable Purity (contract_coder skips non-code & never pollutes body, heading normalization)
5. PPT/PDF Document Skeleton + Auto-Archiving (Project vs Session) + Promote + Cross-Project @Notebook mount
6. Grand Score (总谱) & Global Personal Preferences isolation
7. Rhythm Architect `auto` mode
8. Recursive Squad Tree (1 / 2 / 3+ levels, Plan Gate, Live Baton, Human Anchor Lock immutability)
"""

from __future__ import annotations

import asyncio
import json

import pytest

from kernel.config import KernelSettings
from kernel.dual_evolution import (
    build_experience_hints_block,
    delete_experience_rule,
    distill_experience_rule,
    list_experience_rules,
)
from kernel.memory import (
    build_cloud_context,
    read_global_preferences,
    read_grand_score,
    update_grand_score_incremental,
    write_global_preferences,
)
from kernel.notebook import (
    archive_attachment_for_context,
    build_notebook_grounded_context,
    extract_document_skeleton,
    list_session_attachments,
    promote_session_attachment_to_project,
)
from kernel.router import sanitize_final_deliverable
from kernel.symphony import (
    apply_squad_baton,
    approve_symphony_plan,
    choose_workers_for_squad,
    execute_squad_recursive,
    plan_symphony_tree,
    resolve_target_depth,
)
from kernel.synaptic_evolution import (
    get_pool_weights,
    get_role_trust_score,
    get_standby_suggestions,
    load_synaptic_weights,
    record_squad_attribution,
    score_formation_utility,
    update_rhythm_pool_params,
)
from plugins.contract_coder.plugin import ContractCoderPlugin
from plugins.rhythm_architect.engine import RhythmArchitectEngine


def test_three_state_node_seats_and_roles():
    s = KernelSettings()
    assert s.get_node_mode("deepseek") == "active"
    s.set_node_mode("cf_opus", "standby")
    assert s.get_node_mode("cf_opus") == "standby"
    assert s.enabled_nodes["cf_opus"] is False  # Never auto-enabled in legacy bool map
    s.set_node_mode("minimax", "disabled")
    assert s.get_node_mode("minimax") == "disabled"
    assert s.get_node_role("cf_opus") == "commander"
    assert s.get_node_role("deepseek") == "worker"
    s.node_roles["deepseek"] = "commander"
    assert s.get_node_role("deepseek") == "commander"


def test_lossless_weights_migration_and_equation_a(tmp_path, monkeypatch):
    import kernel.synaptic_evolution as se

    w_path = tmp_path / "synaptic_weights.json"
    t_path = tmp_path / "synaptic_trajectories.jsonl"
    monkeypatch.setattr(se, "SYNAPTIC_WEIGHTS_PATH", w_path)
    monkeypatch.setattr(se, "SYNAPTIC_TRAJECTORIES_PATH", t_path)

    # Write legacy v0.3 schema (no mu, rho, role_trust, depth_bias)
    legacy = {
        "generation": 2,
        "active_pool": "engineering_build",
        "node_trust": {"cf_opus": 0.92, "deepseek": 0.85, "minimax": 0.45},
        "neuromodulator_pools": {
            "engineering_build": {"lambda": 0.77, "alpha": 0.35, "beta": 0.62},
        },
    }
    w_path.write_text(json.dumps(legacy), encoding="utf-8")

    loaded = load_synaptic_weights()
    assert loaded["schema_version"] == 4
    pool = get_pool_weights("engineering_build", loaded)
    assert pool["rho"] == 0.77  # Migrated cleanly from legacy lambda
    assert 0.10 <= pool["mu"] <= 0.95
    assert "cf_opus" in loaded["role_trust"]
    cmd_q, _ = get_role_trust_score(loaded, "cf_opus", role="commander")
    wrk_q, _ = get_role_trust_score(loaded, "deepseek", role="worker")
    assert cmd_q > 0.7 and wrk_q > 0.7

    # Equation A favors same-model clones on parallel_subtasks when alpha_same_model is high
    pool["alpha_same_model"] = 0.55
    same_u = score_formation_utility(
        commander_node="cf_opus",
        worker_nodes=["deepseek", "deepseek"],
        pool_weights=pool,
        weights_data=loaded,
        depth=2,
        mode="parallel_subtasks",
        estimated_cost_norm=0.20,
    )
    cross_u = score_formation_utility(
        commander_node="cf_opus",
        worker_nodes=["deepseek", "kimi"],
        pool_weights=pool,
        weights_data=loaded,
        depth=2,
        mode="parallel_subtasks",
        estimated_cost_norm=0.35,
    )
    assert same_u["utility"] > cross_u["utility"]

    # Local attribution updates ONLY target squad & distills rule
    res = record_squad_attribution(
        squad_id="ui_flow",
        commander_node="cf_opus",
        worker_nodes=["deepseek"],
        outcome="pin_positive",
        pool_name="engineering_build",
        project_id="proj_test",
    )
    assert res["updated"] is True
    assert "cf_opus:commander" in res["deltas"]

    # Standby suggestion flags chronically low-trust active node
    sugs = get_standby_suggestions({"minimax": "active", "cf_opus": "active"}, load_synaptic_weights())
    assert any(x["node_id"] == "minimax" and x["recommended_mode"] == "standby" for x in sugs)

    # Manual pool tuning
    tuned = update_rhythm_pool_params("engineering_build", {"mu": 0.62, "depth_bias": 2.6, "human_gate": "milestone"})
    assert tuned["weights"]["mu"] == 0.62
    assert tuned["weights"]["depth_bias"] == 2.6
    assert tuned["weights"]["human_gate"] == "milestone"


def test_experience_distillation_dedup_and_injection(tmp_path, monkeypatch):
    import kernel.dual_evolution as de

    monkeypatch.setattr(de, "EXPERIENCE_RULES_PATH", tmp_path / "experience_rules.json")
    r1 = distill_experience_rule(
        rule_text="UI 反馈优先使用底部 3 秒淡出轻提示，禁止阻断式弹窗",
        category="worker_pitfall",
        project_id="proj_ui",
        source="human_baton",
    )
    # Near-duplicate updates in place instead of duplicating
    r2 = distill_experience_rule(
        rule_text="UI 反馈优先使用底部 3 秒淡出轻提示，严禁阻断式弹窗",
        category="worker_pitfall",
        project_id="proj_ui",
        source="human_baton",
    )
    assert r1["id"] == r2["id"]
    assert r2["hits"] == 2
    rules = list_experience_rules(project_id="proj_ui")
    assert len(rules) == 1

    block = build_experience_hints_block(project_id="proj_ui", query="写一个 UI 反馈提示", role="worker")
    assert "底部 3 秒淡出轻提示" in block
    assert delete_experience_rule(r1["id"]) is True
    assert list_experience_rules(project_id="proj_ui") == []


def test_contract_coder_isolation_and_deliverable_purity():
    plugin = ContractCoderPlugin()
    # Non-code study review task -> skipped completely
    out_study = asyncio.run(plugin.run({"prompt": "我专题2已经差不多跟着gemini复习完了，帮我出几道背诵题"}))
    assert out_study["skipped"] is True
    assert out_study["slide_markdown"] == ""

    # Code task -> self-check goes to ecg_markdown, NEVER slide_markdown
    out_code = asyncio.run(plugin.run({"prompt": "用 Python 写一个快速排序函数", "code": "def f(x):\n    return x\n"}))
    assert out_code["skipped"] is False
    assert out_code["slide_markdown"] == ""
    assert "契约写码自检" in out_code["ecg_markdown"]

    # sanitize_final_deliverable scrubs legacy leaked plugin blocks & fixes `#` headings
    polluted = (
        "#### 🧬 契约写码插件 · 接口边界已锁定\n"
        "- **任务刺激**：专题三背诵\n"
        "- **锁定契约**：单入口最小实现\n"
        "- **联调自检**：✅ 未附带待检代码片段\n"
        "前导句\n"
        "# 专题 2：用闭卷检测收尾\n"
        "##一、闭卷写\n"
        "合上资料写关键词。"
    )
    clean, notes = sanitize_final_deliverable(polluted)
    assert "契约写码插件" not in clean
    assert "任务刺激" not in clean
    assert "\n\n# 专题 2：用闭卷检测收尾" in clean
    assert "\n\n## 一、闭卷写" in clean
    assert notes


def test_ppt_skeleton_archiving_and_grand_score(tmp_path, monkeypatch):
    import kernel.notebook as nb
    import kernel.memory as mem

    monkeypatch.setattr(nb, "NOTEBOOKS_DIR", tmp_path / "notebooks")
    monkeypatch.setattr(mem, "SEMANTIC_MEMORY_ROOT", tmp_path / "semantic_memory")
    monkeypatch.setattr(mem, "GLOBAL_PREFS_PATH", tmp_path / "semantic_memory" / "_global_preferences.md")

    ppt_text = (
        "[Slide 1]\n军事理论总复习目录\n"
        "[Slide 2]\n专题一：中国国防概述\n国防的主体与目的。\n"
        "[Slide 3]\n专题二：国家安全战略\n总体国家安全观的核心要义。\n"
        "[Slide 4]\n专题三：军事思想与信息化战争\n精确制导与体系对抗。\n"
    )
    skel = extract_document_skeleton(ppt_text, title="军事理论.pptx")
    assert "专题三：军事思想与信息化战争" in skel

    # Daily chat upload -> session-scoped persistence -> never forgotten on turn 2+
    archived = archive_attachment_for_context(
        filename="军事理论.pptx",
        extracted_text=ppt_text,
        project_id="global",
        session_id="sess-exam-01",
    )
    assert archived is not None
    assert len(list_session_attachments("sess-exam-01")) == 1

    ctx = build_notebook_grounded_context(
        project_id="global",
        query="你还记得专题三是什么吗？",
        session_id="sess-exam-01",
    )
    assert "专题三：军事思想与信息化战争" in ctx["context_text"]
    assert "目录骨架" in ctx["context_text"]

    # Promote to a dedicated project and mount from daily chat via mounted_project_ids
    promoted = promote_session_attachment_to_project("sess-exam-01", archived["id"], "proj-exam")
    assert promoted["project_id"] == "proj-exam"
    mounted_ctx = build_notebook_grounded_context(
        project_id="global",
        query="专题三",
        mounted_project_ids=["proj-exam"],
    )
    assert "专题三：军事思想与信息化战争" in mounted_ctx["context_text"]

    # Grand Score & Global Preferences stay clean and isolated
    write_global_preferences("# 个人全局偏好\n- 极简回答，直接给结论")
    assert "极简回答" in read_global_preferences()
    update_grand_score_incremental("proj-exam", topic="军事理论期末复习", status_line="正在背诵专题 3")
    update_grand_score_incremental("proj-exam", status_line="已完成专题 3，进入专题 4")
    gs = read_grand_score("proj-exam")
    assert "专题 4" in gs and "正在背诵专题 3" not in gs  # Incremental replace, no stale duplication
    cloud_ctx = build_cloud_context(project_id="proj-exam", query="复习")
    assert "极简回答" in cloud_ctx
    assert "当前项目总谱" in cloud_ctx


def test_rhythm_architect_auto_mode(tmp_path):
    eng = RhythmArchitectEngine(state_path=tmp_path / "ra.json")
    eng.set_project_default("proj-auto", "auto")
    avail = [
        {"id": "quick_qa", "label": "快反节律"},
        {"id": "engineering_build", "label": "工程节律"},
        {"id": "clinical_rigor", "label": "严谨节律"},
        {"id": "open_explore", "label": "探索节律"},
    ]
    dec = eng.on_before_rhythm_select(
        project_id="proj-auto",
        user_prompt="请帮我重构这个 FastAPI 后端接口并写 pytest 单测",
        default_rhythm="quick_qa",
        available_rhythms=avail,
    )
    assert dec is not None
    assert dec["auto_mode"] is True
    assert dec["selected_rhythm"] == "engineering_build"


def test_recursive_symphony_tree_plan_gate_baton_and_lock(tmp_path, monkeypatch):
    import kernel.synaptic_evolution as se
    import kernel.dual_evolution as de

    monkeypatch.setattr(se, "SYNAPTIC_WEIGHTS_PATH", tmp_path / "sw.json")
    monkeypatch.setattr(se, "SYNAPTIC_TRAJECTORIES_PATH", tmp_path / "st.jsonl")
    monkeypatch.setattr(de, "EXPERIENCE_RULES_PATH", tmp_path / "exp.json")

    settings = KernelSettings()
    # Dynamic depth expands to 3+ on high complexity + low mu, brakes to 1 on high mu + low complexity
    assert resolve_target_depth(complexity_score=0.95, pool_weights={"mu": 0.25, "depth_bias": 2.2}) >= 3
    assert resolve_target_depth(complexity_score=0.20, pool_weights={"mu": 0.85, "depth_bias": 1.0}) == 1

    sym = plan_symphony_tree(
        prompt="构建一个包含前后端与测试的复杂医工协作 App",
        project_id="proj-app",
        available_nodes=["cf_opus", "cf_astra", "deepseek", "kimi"],
        settings=settings,
        pool_name="engineering_build",
        complexity_score=0.92,
        explicit_depth=3,
    )
    assert sym.approved is False  # Paused at Plan Gate
    assert len(sym.root.children) == 3
    assert len(sym.root.children[0].children) == 2  # Recursive depth-3 sub-squads created!

    # Approve & patch blueprint
    first_sq_id = sym.root.children[0].squad_id
    approve_symphony_plan(
        sym.symphony_id,
        patches=[{"squad_id": first_sq_id, "commander_node": "cf_astra"}],
        shared_contract_append="所有 UI 保持 Kanade 极简毛玻璃风",
    )
    assert sym.approved is True
    assert sym.root.children[0].commander_node == "cf_astra"
    assert "Kanade 极简毛玻璃风" in sym.shared_contract

    # Lock a leaf squad -> must remain immutable during execution!
    leaf = sym.root.children[0].children[0]
    leaf.output = "PINNED_HUMAN_PERFECT_CODE"
    baton_lock = apply_squad_baton(sym.symphony_id, leaf.squad_id, "lock")
    assert baton_lock["ok"] is True
    assert leaf.locked is True

    # Attempting to steer a locked squad is blocked cleanly
    blocked = apply_squad_baton(sym.symphony_id, leaf.squad_id, "steer", directive="改掉")
    assert blocked["ok"] is False

    # Execute recursively: locked leaf must NOT be overwritten
    calls = []

    async def _fake_call(node_id: str, p: str) -> str:
        calls.append(node_id)
        return f"OUT[{node_id}]"

    final = asyncio.run(execute_squad_recursive(sym.root, symphony=sym, call_node_fn=_fake_call))
    assert final
    assert leaf.output == "PINNED_HUMAN_PERFECT_CODE"
    assert len(calls) >= 2


def test_extract_openai_message_text_and_none_guard():
    from kernel.doctors_adapter import extract_openai_message_text, is_valid_model_text

    assert is_valid_model_text("有效正文") is True
    for bad in (None, "", "   ", "None", "none", "null", "NULL", "undefined"):
        assert is_valid_model_text(bad) is False

    # content: None + reasoning_content -> NEVER turns into literal "None"
    txt, hint = extract_openai_message_text(
        {"choices": [{"message": {"role": "assistant", "content": None, "reasoning_content": "internal thought"}}]},
        node_id="cf_opus",
    )
    assert txt == ""
    assert "reasoning_only" in hint

    # Anthropic/multimodal list blocks -> joins text blocks and skips thinking blocks
    txt_blocks, _ = extract_openai_message_text(
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "thinking", "text": "secret"},
                            {"type": "text", "text": "第一段"},
                            {"type": "text", "text": "第二段"},
                        ]
                    }
                }
            ]
        },
        node_id="cf_opus",
    )
    assert txt_blocks == "第一段\n第二段"


def test_openai_compat_null_content_returns_ok_false_with_raw_json(monkeypatch):
    import httpx
    from kernel.doctors_adapter import DoctorsAdapter
    from kernel.registry import ComputeNodeSpec

    class _FakeResp:
        status_code = 200
        text = '{"id":"chatcmpl-1","choices":[{"message":{"role":"assistant","content":null,"reasoning_content":"hmm"}}]}'

        def json(self):
            return json.loads(self.text)

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, *a, **kw):
            return _FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)
    monkeypatch.setenv("TEST_CF_OPUS_KEY", "sk-test")

    spec = ComputeNodeSpec(
        id="cf_opus",
        display_name="Cloudflare Opus",
        provider_type="openai_compat",
        model_id="claude-opus",
        base_url="https://example.com/v1",
        api_key_env="TEST_CF_OPUS_KEY",
    )
    adapter = DoctorsAdapter()
    res = asyncio.run(
        adapter._call_openai_compat(
            spec=spec,
            prompt="hello",
            system_prompt="sys",
            timeout=10.0,
            history_messages=None,
            images=None,
            max_tokens=512,
        )
    )
    assert res.ok is False
    assert res.content == ""
    assert "HTTP 200" in (res.error or "")
    assert "reasoning_only" in (res.error or "")
    assert '"content":null' in (res.error or "")


def test_final_review_none_falls_back_to_upstream_deepseek():
    from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
    from kernel.extensions import ExtensionBus
    from kernel.plugin_loader import PluginRegistry
    from kernel.router import SwarmRouter

    router = SwarmRouter(
        adapter=DoctorsAdapter(),
        plugins=PluginRegistry(),
        extensions=ExtensionBus(),
    )
    ds_res = NodeCallResult(
        node_id="deepseek",
        content="这是 DeepSeek 给出的完整且有效的终极方案。",
        latency_ms=1200,
        cost_cny=0.002,
        ok=True,
    )
    opus_bad = NodeCallResult(
        node_id="cf_opus",
        content="None",
        latency_ms=6500,
        cost_cny=0.0,
        ok=True,
    )
    ecg_notes: list[str] = []
    slide = router._synthesize_single_slide(
        prompt="测试终审失败回退",
        mode="swarm",
        contract="",
        cloud_results=[ds_res, opus_bad],
        plugin_payload=None,
        fuse_tripped_msg=None,
        bbb_redactions=0,
        local_degraded=False,
        final_refined_output="None",
        ecg_notes_out=ecg_notes,
    )
    assert "DeepSeek 给出的完整且有效的终极方案" in slide
    assert slide.strip() != "None"
    assert any("回退" in n and "deepseek" in n for n in ecg_notes)


def test_failover_order_parsing():
    from kernel.orders import parse_order_directives

    d = parse_order_directives("平时优先用 claude，如果 opus 用不了就切换 gpt")
    assert d["fallback_map"].get("cf_opus") == "cf_astra"
    assert "cf_opus" not in d["avoid_nodes"]
    assert "cf_opus" in d["prefer_nodes"]


def test_safe_cloud_max_tokens_and_length_truncation_visibility(monkeypatch):
    import httpx
    from kernel.doctors_adapter import DoctorsAdapter, resolve_safe_cloud_max_tokens
    from kernel.registry import ComputeNodeSpec

    # DeepSeek / Kimi / MiMo / MiniMax strictly <= 8192 to prevent HTTP 400
    assert resolve_safe_cloud_max_tokens("deepseek", "deepseek-chat") == 8192
    assert resolve_safe_cloud_max_tokens("deepseek", "deepseek-chat", requested=16384) == 8192
    assert resolve_safe_cloud_max_tokens("kimi", "moonshot-v1-8k") == 8192
    # Mistral / Claude / GPT flagships support 16384
    assert resolve_safe_cloud_max_tokens("mistral", "mistral-large-latest") == 16384
    assert resolve_safe_cloud_max_tokens("cf_opus", "claude-opus-5-6") == 16384
    assert resolve_safe_cloud_max_tokens("cf_astra", "gpt-6.3") == 16384

    # finish_reason == "length" surfaces explicit truncation notice while keeping ok=True
    class _TruncResp:
        status_code = 200
        text = '{"choices":[{"message":{"role":"assistant","content":"<html>partial..."},"finish_reason":"length"}]}'

        def json(self):
            return json.loads(self.text)

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, *a, **kw):
            return _TruncResp()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)
    monkeypatch.setenv("TEST_MISTRAL_KEY", "sk-test")
    spec = ComputeNodeSpec(
        id="mistral",
        display_name="Mistral",
        provider_type="openai_compat",
        model_id="mistral-large-latest",
        base_url="https://api.mistral.ai/v1",
        api_key_env="TEST_MISTRAL_KEY",
    )
    adapter = DoctorsAdapter()
    res = asyncio.run(
        adapter._call_openai_compat(
            spec=spec,
            prompt="生成完整 HTML",
            system_prompt="sys",
            timeout=10.0,
            history_messages=None,
            images=None,
        )
    )
    assert res.ok is True
    assert res.truncated is True
    assert res.finish_reason == "length"
    assert "已触及 max_tokens" in (res.error or "")



