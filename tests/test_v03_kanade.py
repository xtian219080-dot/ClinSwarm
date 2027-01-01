"""Kanade (奏) v0.3 Comprehensive Verification Suite:
1. Orders Visibility Bug Fixes (`summary_text`, untruncated `active_orders` in consult, contract injection)
2. Dynamic Brain Topology & Brainstem Pacemaker (reflex / hybrid_dual / council / local_offline + timeout cooldown failover)
3. Dual-Track Local Evolution (`Conductor` Fluid Brain vs `Hands` Free Cloud-Assistant + LoRA JSONL export)
4. NotebookLM Project Sources + ChatGPT/Claude/Kanade Conversation Import + Per-Source BBB + Note->Source Flywheel
5. 3-Tier Frontier Memory (SQLite FTS5 CJK Cross-Session Episodic Recall + Editable `MEMORY.md` + BBB scrubbing)
6. Sensory Cortex Long-Document Chunk Retrieval + Vision Image Passthrough + Kanade Live Canvas UI tokens
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import studio_app
from kernel import brain_topology, dual_evolution, memory, multimodal, notebook, orders
from kernel.config import KernelSettings
from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
from kernel.plugin_loader import PluginRegistry
from kernel.router import SwarmRouter
from kernel.sessions import SessionMemoryStore


def test_orders_visibility_fixes_and_no_truncation(monkeypatch):
    """Verify the 3 orders bugs are fixed:
    1) `build_local_ward_status_summary` includes non-empty `summary_text` and puts `active_orders` first.
    2) `consult_on_physician_order` injects ALL active orders in a dedicated untruncated block.
    3) `plan_steering_contract` injects active orders into the local brain prompt.
    """
    orders.ensure_order_files()
    sentinel = "KANADE_ORDER_SENTINEL_严禁编造外部教材"
    ord_rec = orders.issue_physician_order(content=sentinel, scope="standing", project_id="global")
    try:
        ward = orders.build_local_ward_status_summary(project_id="global")
        assert "summary_text" in ward and ward["summary_text"].strip()
        assert sentinel in ward["summary_text"] or any(o["content"] == sentinel for o in ward["active_orders"])

        captured_prompts: List[str] = []
        captured_sys: List[str] = []
        adapter = DoctorsAdapter()

        async def fake_local(prompt, system_prompt, settings, **kwargs):
            captured_prompts.append(prompt)
            captured_sys.append(system_prompt)
            return NodeCallResult(
                node_id="local_mlx",
                content=json.dumps({"reply": "我清楚记得你的指令。", "draft_order": {"content": sentinel, "scope": "standing"}}, ensure_ascii=False),
                latency_ms=12,
                cost_cny=0.0,
                ok=True,
            )

        monkeypatch.setattr(adapter, "call_local_mlx", fake_local)
        settings = KernelSettings()

        res = asyncio.run(
            orders.consult_on_physician_order(
                message="你知道我刚才下了什么医嘱吗？",
                conversation=[],
                adapter=adapter,
                settings=settings,
                consult_cloud=False,
            )
        )
        assert res["local_mlx_ok"] is True
        assert any(sentinel in p for p in captured_prompts), "active_orders must NOT be truncated in consult prompt!"

        router = SwarmRouter(adapter=adapter, plugins=PluginRegistry(), sessions=SessionMemoryStore())
        asyncio.run(router.plan_steering_contract(prompt="帮我规划军事理论复习", settings_override=settings))
        assert any(sentinel in s for s in captured_sys), "plan_steering_contract must inject active orders!"
    finally:
        orders.delete_physician_order(ord_rec["id"])


def test_dynamic_brain_topology_and_timeout_cooldown_failover():
    """Verify Brainstem Pacemaker selects reflex/hybrid_dual/council/local_offline and fails over on timeout."""
    brain_topology.reset_node_health()
    # 1) Normal hybrid_dual
    topo = brain_topology.plan_brain_topology(
        prompt="结合我的资料总结重点",
        effective_mode="swarm",
        local_only_locked=False,
        available_local_nodes=["local_mlx"],
        available_cloud_nodes=["deepseek", "kimi"],
        has_notebook_sources=True,
        config_override={"mode": "auto"},
    )
    assert topo["topology_mode"] == "hybrid_dual"
    assert topo["failover_used"] is False
    assert topo["regions"]["prefrontal"]["nodes"] == ["deepseek", "kimi"]
    assert len(topo["regions"]["prefrontal"]["nodes"]) <= 2

    # 2) Simulate 90s timeout on local_mlx -> immediate cooldown failover (no second 90s hang!)
    brain_topology.record_node_health(
        "local_mlx", ok=False, latency_ms=90500, error="本地 MLX 推理超时 (>90s, model=gemma-4-12B-it-4bit)"
    )
    in_cd, reason = brain_topology.is_node_in_cooldown("local_mlx")
    assert in_cd is True and "超时" in reason

    topo_failover = brain_topology.plan_brain_topology(
        prompt="继续分析这份 PDF 资料",
        effective_mode="swarm",
        local_only_locked=False,
        available_local_nodes=["local_mlx"],
        available_cloud_nodes=["deepseek", "kimi"],
        has_attachments=True,
        config_override={"mode": "auto"},
    )
    assert topo_failover["failover_used"] is True
    assert topo_failover["skip_local_contract_lock"] is True
    assert topo_failover["skip_local_vlm"] is True
    assert "deepseek" in topo_failover["regions"]["prefrontal"]["nodes"]

    # 3) Council mode
    topo_council = brain_topology.plan_brain_topology(
        prompt="帮我设计一个复杂多智能体架构方案",
        effective_mode="swarm",
        local_only_locked=False,
        available_local_nodes=["local_mlx"],
        available_cloud_nodes=["deepseek", "kimi"],
        config_override={"mode": "council"},
    )
    assert topo_council["topology_mode"] == "council"

    # 4) BBB local_only ALWAYS forces local_offline even during cooldown
    topo_bbb = brain_topology.plan_brain_topology(
        prompt="私密病历分析",
        effective_mode="swarm",
        local_only_locked=True,
        available_local_nodes=["local_mlx"],
        available_cloud_nodes=["deepseek"],
    )
    assert topo_bbb["topology_mode"] == "local_offline"
    brain_topology.reset_node_health()


def test_dual_track_local_evolution_and_export():
    """Verify physically separated Conductor (Track A) and Hands (Track B) evolution & LoRA export."""
    dual_evolution.ensure_dual_evolution_files()
    c_sample = dual_evolution.record_conductor_sample(
        task_prompt="对比队列研究并串联上周笔记",
        topology_mode="hybrid_dual",
        formation_steps=[{"primitive": "BLIND_PARALLEL", "nodes": ["deepseek", "kimi"]}],
        active_orders=["严禁编造外部材料"],
        linked_context="来源:军事理论.pdf",
        outcome_ok=True,
        cost_cny=0.002,
        total_ms=1200,
    )
    w_sample = dual_evolution.record_worker_distillation_sample(
        subtask_type="flashcard_batch",
        raw_input="专题一：国防法规核心条目……",
        teacher_output="卡片1：国防法确立的基本原则……",
        teacher_node="deepseek",
    )
    assert c_sample["track"] == "conductor"
    assert w_sample["track"] == "worker"

    summary = dual_evolution.get_dual_evolution_summary()
    assert summary["conductor"]["count"] >= 1
    assert summary["worker"]["count"] >= 1

    fname_c, jsonl_c = dual_evolution.export_dual_track_jsonl("conductor")
    fname_w, jsonl_w = dual_evolution.export_dual_track_jsonl("worker")
    assert fname_c.startswith("kanade_conductor_lora_") and jsonl_c.strip()
    assert fname_w.startswith("kanade_worker_lora_") and jsonl_w.strip()
    parsed_line = json.loads(jsonl_w.strip().splitlines()[-1])
    assert "messages" in parsed_line and len(parsed_line["messages"]) == 3


def test_notebook_sources_conversation_import_notes_and_bbb():
    """Verify NotebookLM sources, ChatGPT conversations.json import, Note->Source flywheel, and local_only BBB."""
    pid = "proj-test-kanade-nb"
    # 1) ChatGPT conversations.json import
    chatgpt_export = [
        {
            "title": "军事理论重点讨论",
            "mapping": {
                "n1": {
                    "message": {
                        "author": {"role": "user"},
                        "create_time": 100.0,
                        "content": {"parts": ["请问国防动员的核心分类是什么？"]},
                    }
                },
                "n2": {
                    "message": {
                        "author": {"role": "assistant"},
                        "create_time": 101.0,
                        "content": {"parts": ["依据材料，国防动员分为武装力量动员、国民经济动员、人民防空动员与交通战备动员。"]},
                    }
                },
            },
        }
    ]
    src_conv = notebook.add_file_source_to_notebook(
        project_id=pid,
        filename="conversations.json",
        raw_bytes=json.dumps(chatgpt_export, ensure_ascii=False).encode("utf-8"),
        as_conversation=False,  # Should auto-detect ChatGPT export!
    )
    assert src_conv["kind"] == "conversation"
    assert src_conv["origin"] == "chatgpt_export"
    assert src_conv["chars"] > 30

    # 2) Note -> Source flywheel
    note = notebook.save_notebook_note(pid, "易混概念速记", "战略威慑与实战能力互为依托，闭卷论述需分四段展开。")
    src_note = notebook.promote_note_to_source(pid, note["id"])
    assert src_note["kind"] == "note"

    # 3) Grounded retrieval with citations
    ctx = notebook.build_notebook_grounded_context(project_id=pid, query="国防动员分为哪几类")
    assert ctx["total_enabled"] >= 2
    assert "国民经济动员" in ctx["context_text"]
    assert "[来源:" in ctx["context_text"]
    assert ctx["requires_local_only"] is False

    # 4) Toggle one source to local_only -> forces requires_local_only=True
    notebook.update_notebook_source(pid, src_conv["id"], bbb_scope="local_only")
    ctx_local = notebook.build_notebook_grounded_context(project_id=pid, query="国防动员")
    assert ctx_local["requires_local_only"] is True

    # Cleanup
    notebook.delete_notebook_source(pid, src_conv["id"])
    notebook.delete_notebook_source(pid, src_note["id"])
    notebook.delete_notebook_note(pid, note["id"])


def test_fts5_episodic_memory_and_semantic_memory_md(tmp_path):
    """Verify SQLite FTS5 CJK cross-session recall and human-editable MEMORY.md with BBB redaction."""
    db_file = tmp_path / "test_kanade_sessions.db"
    store = SessionMemoryStore(db_path=db_file)
    store.append_turn(
        session_id="sess-old-1",
        user_message="请帮我总结 Angel Beats 心跳共鸣设计思路",
        assistant_answer="可以将界面核心波形命名为 Kanade（奏），采用动态拓扑大脑与双轨本地进化。",
        mode="chat",
        project_id="proj-kanade",
    )
    hits = store.search_episodic_memory(
        "Kanade 动态拓扑 心跳",
        project_id="proj-kanade",
        exclude_session_id="sess-new-2",
        limit=3,
    )
    assert len(hits) == 1
    assert hits[0]["session_id"] == "sess-old-1"

    # Semantic MEMORY.md + BBB scrubbing
    pid = "proj-test-mem-md"
    secret = "PRIVATE_ID_CARD_88776655"
    memory.add_memory("private", "id_card", secret)
    memory.write_semantic_memory_md(
        pid,
        f"# Kanade 记忆\n## 已掌握与关键结论\n- 偏好交互式 HTML 可视化学习\n- 误写入私密 {secret}\n",
    )
    ctx = memory.build_cloud_context(project_id=pid, query="交互式可视化")
    assert "偏好交互式 HTML 可视化学习" in ctx
    assert secret not in ctx  # BBB strictly redacts private secrets even inside MEMORY.md!


def test_long_document_chunk_retrieval_and_kanade_ui_tokens():
    """Verify long documents (>10k chars) retrieve query-relevant later sections instead of blind truncation."""
    filler = "\n\n".join(f"[第 {i} 页]\n" + ("这是第 {i} 页的常规背景综述内容。" * 50) for i in range(1, 16))
    target_page = "\n\n[第 16 页]\n核心考点：高超音速导弹防御体系包含预警卫星、中段拦截与末端反导三层架构。"
    full_doc = filler + target_page
    assert len(full_doc) > 10000

    recalled = multimodal.retrieve_relevant_chunks(full_doc, query="高超音速导弹防御体系三层架构", max_chars=4000)
    assert "高超音速导弹防御体系" in recalled
    assert "第16页" in recalled

    html = (Path(studio_app.STATIC_DIR) / "index.html").read_text(encoding="utf-8")
    for token in (
        "Kanade · 奏",
        "notebookModal",
        "brainTopoModal",
        "liveCanvasDrawer",
        "liveCanvasFrame",
        "nbMemoryMdEditor",
        "episodicSearchInput",
        "dualConductorCount",
        "dualWorkerCount",
        "brainPathBanner",
        "vertexQuickHealthBtn",
        "setVertexProxy",
        "cnProviderType",
    ):
        assert token in html, f"Missing Kanade v0.3 UI token: {token}"


def test_vertex_adc_token_cache_and_gcloud_fallback(monkeypatch):
    """Verify VertexTokenManager caches ADC tokens for 50 min and falls back to gcloud CLI when google-auth fails."""
    from types import SimpleNamespace
    from kernel import doctors_adapter as da

    mgr = da.VertexTokenManager(ttl_sec=3000)
    calls = {"google": 0, "gcloud": 0}

    def fail_google():
        calls["google"] += 1
        raise ImportError("google-auth not installed")

    def fake_run(cmd, **kwargs):
        calls["gcloud"] += 1
        assert cmd[0] == "/opt/homebrew/bin/gcloud"
        assert cmd[1:] == ["auth", "application-default", "print-access-token"]
        return SimpleNamespace(returncode=0, stdout=f"ya29.mock_token_{calls['gcloud']}\n", stderr="")

    monkeypatch.setattr(mgr, "_fetch_via_google_auth", fail_google)
    monkeypatch.setattr(da, "find_gcloud_binary", lambda: "/opt/homebrew/bin/gcloud")
    monkeypatch.setattr(da.subprocess, "run", fake_run)

    # First call hits gcloud fallback and caches for 50 min
    tok1, src1 = asyncio.run(mgr.get_token())
    assert tok1 == "ya29.mock_token_1"
    assert src1 == "gcloud-cli"
    assert calls["gcloud"] == 1

    # Second call uses 50-minute in-memory cache (zero extra subprocess calls)
    tok2, src2 = asyncio.run(mgr.get_token())
    assert tok2 == "ya29.mock_token_1"
    assert src2 == "gcloud-cli"
    assert calls["gcloud"] == 1

    # Force refresh triggers renewal
    tok3, src3 = asyncio.run(mgr.get_token(force_refresh=True))
    assert tok3 == "ya29.mock_token_2"
    assert src3 == "gcloud-cli"
    assert calls["gcloud"] == 2


def test_vertex_gemini_and_claude_dual_protocol_multimodal_and_topology(monkeypatch):
    """Verify native vertex_ai Gemini (generateContent) & Claude (rawPredict) payloads, proxy trust_env, usage billing, and topology."""
    import httpx
    from kernel import doctors_adapter as da
    from kernel.registry import ComputeNodeSpec, DEFAULT_VERTEX_LOCATION, DEFAULT_VERTEX_PROJECT

    # 1) Endpoint URL rules: global vs regional, Gemini vs Claude
    assert (
        da.build_vertex_endpoint_url(DEFAULT_VERTEX_PROJECT, "global", "google", "gemini-helium")
        == "https://aiplatform.googleapis.com/v1/projects/gen-lang-client-0420090509/locations/global/publishers/google/models/gemini-helium:generateContent"
    )
    assert (
        da.build_vertex_endpoint_url(DEFAULT_VERTEX_PROJECT, "us-east5", "anthropic", "claude-sonnet-4-5@20250929")
        == "https://us-east5-aiplatform.googleapis.com/v1/projects/gen-lang-client-0420090509/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-5@20250929:rawPredict"
    )

    # 2) Mock httpx.AsyncClient to capture exact Gemini & Claude requests + verify trust_env=True & proxy
    captured_requests: List[Dict[str, Any]] = []

    class FakeResp:
        def __init__(self, status_code: int, payload: Dict[str, Any]):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload, ensure_ascii=False)

        def json(self):
            return self._payload

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured_requests.append({"url": url, "headers": headers, "json": json, "client_kwargs": self.init_kwargs})
            if ":generateContent" in url:
                return FakeResp(
                    200,
                    {
                        "candidates": [{"content": {"parts": [{"text": "Gemini Helium 解析完成。"}]}}],
                        "usageMetadata": {
                            "promptTokenCount": 1200,
                            "candidatesTokenCount": 400,
                            "thoughtsTokenCount": 100,
                            "totalTokenCount": 1700,
                        },
                    },
                )
            return FakeResp(
                200,
                {
                    "content": [{"type": "text", "text": "Claude Vertex 终审完成。"}],
                    "usage": {"input_tokens": 1000, "output_tokens": 500},
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    adapter = DoctorsAdapter()
    async def fake_get_token(force_refresh: bool = False):
        return ("ya29.test_bearer", "google-auth")
    monkeypatch.setattr(adapter.vertex_auth, "get_token", fake_get_token)

    settings = KernelSettings(vertex_proxy_url="http://127.0.0.1:7890")
    img_item = {"filename": "chart.png", "data_url": "data:image/png;base64,iVBORw0KGgo="}
    pdf_item = {"filename": "notes.pdf", "data_url": "data:application/pdf;base64,JVBERi0xLjQ="}

    gemini_spec = ComputeNodeSpec(
        id="vertex_gemini",
        display_name="Vertex Gemini (Helium)",
        provider_type="vertex_ai",
        model_id="gemini-helium",
        vertex_project=DEFAULT_VERTEX_PROJECT,
        vertex_location=DEFAULT_VERTEX_LOCATION,
        vertex_publisher="google",
        price_in_per_1m=10.0,
        price_out_per_1m=40.0,
        role_tags=["vertex", "gemini", "multimodal"],
    )
    claude_spec = ComputeNodeSpec(
        id="vertex_claude_sonnet",
        display_name="Vertex Claude Sonnet",
        provider_type="vertex_ai",
        model_id="claude-sonnet-4-5@20250929",
        vertex_project=DEFAULT_VERTEX_PROJECT,
        vertex_location="global",
        vertex_publisher="anthropic",
        price_in_per_1m=20.0,
        price_out_per_1m=100.0,
        role_tags=["vertex", "claude"],
    )

    spec_map = {"vertex_gemini": gemini_spec, "vertex_claude_sonnet": claude_spec}
    monkeypatch.setattr(da, "get_node_spec", lambda nid: spec_map.get(nid))

    # Call Gemini with image + PDF
    res_g = asyncio.run(
        adapter.call_cloud_node(
            "vertex_gemini",
            "请分析图表与 PDF",
            "你是多模态专家",
            settings,
            images=[img_item],
            documents=[pdf_item],
        )
    )
    assert res_g.ok is True
    assert "Gemini Helium" in res_g.content
    assert res_g.tokens_est == 1700
    # 1200/1M * 10 + 500/1M * 40 = 0.012 + 0.020 = 0.032
    assert abs(res_g.cost_cny - 0.032) < 1e-6

    req_g = captured_requests[0]
    assert req_g["client_kwargs"]["trust_env"] is True
    assert req_g["client_kwargs"]["proxy"] == "http://127.0.0.1:7890"
    assert req_g["headers"]["Authorization"] == "Bearer ya29.test_bearer"
    parts_g = req_g["json"]["contents"][-1]["parts"]
    inline_mimes = [p["inlineData"]["mimeType"] for p in parts_g if "inlineData" in p]
    assert "image/png" in inline_mimes and "application/pdf" in inline_mimes

    # Call Claude with image
    res_c = asyncio.run(
        adapter.call_cloud_node(
            "vertex_claude_sonnet",
            "请审核代码与截图",
            "你是架构师",
            settings,
            images=[img_item],
        )
    )
    assert res_c.ok is True
    assert "Claude Vertex" in res_c.content
    assert res_c.tokens_est == 1500
    # 1000/1M * 20 + 500/1M * 100 = 0.020 + 0.050 = 0.070
    assert abs(res_c.cost_cny - 0.070) < 1e-6

    req_c = captured_requests[1]
    assert req_c["json"]["anthropic_version"] == "vertex-2023-10-16"
    blocks_c = req_c["json"]["messages"][-1]["content"]
    assert any(b.get("type") == "image" and b["source"]["media_type"] == "image/png" for b in blocks_c)

    # Connectivity health check endpoint logic
    hc = asyncio.run(adapter.test_node_connectivity("vertex_gemini", settings))
    assert hc["ok"] is True
    assert hc["auth_source"] == "google-auth"
    assert hc["project"] == DEFAULT_VERTEX_PROJECT

    # Brain topology schedules Vertex AI nodes properly (prioritizing multimodal Vertex node when attachments exist)
    brain_topology.reset_node_health()
    topo = brain_topology.plan_brain_topology(
        prompt="结合这张图表深入分析机制",
        effective_mode="swarm",
        local_only_locked=False,
        available_local_nodes=["local_mlx"],
        available_cloud_nodes=["deepseek", "vertex_gemini"],
        has_attachments=True,
        config_override={"mode": "hybrid_dual"},
    )
    assert "vertex_gemini" in topo["regions"]["prefrontal"]["nodes"]


def test_two_node_critic_final_delivery_self_contained_no_leak(monkeypatch):
    """Regression test: in 2-node Draft -> Critic/Refine (especially when local MLX is offline),
    Node 2 must receive the strict self-contained final deliverable constraint and its output
    must be delivered cleanly without leaking critique-only checklists."""
    from kernel import orchestrator

    captured_calls: List[Dict[str, Any]] = []
    adapter = DoctorsAdapter()

    async def fake_local_offline(*args, **kwargs):
        return NodeCallResult(
            node_id="local_mlx",
            content="",
            latency_ms=5,
            cost_cny=0.0,
            ok=False,
            degraded=True,
            error="本地 MLX 未启动",
        )

    async def fake_cloud(node_id, prompt, system_prompt, settings, **kwargs):
        captured_calls.append({"node_id": node_id, "prompt": prompt, "system_prompt": system_prompt})
        if len(captured_calls) == 1:
            return NodeCallResult(
                node_id=node_id,
                content="初稿正文：军事理论三大核心模块……（存在少量疏漏）",
                latency_ms=100,
                cost_cny=0.001,
                ok=True,
            )
        return NodeCallResult(
            node_id=node_id,
            content="【完整修订终稿】军事理论复习总览：\n1. 国防法规核心原则……\n2. 现代国防动员体系……",
            latency_ms=120,
            cost_cny=0.001,
            ok=True,
        )

    monkeypatch.setattr(adapter, "call_local_mlx", fake_local_offline)
    monkeypatch.setattr(adapter, "call_cloud_node", fake_cloud)

    # 1) Direct unit check on run_adversarial_critique(is_final_delivery=True)
    res = asyncio.run(
        orchestrator.run_adversarial_critique(
            critic_node_id="kimi",
            original_prompt="帮我整理完整复习笔记",
            candidate_answer="初稿内容",
            adapter=adapter,
            settings=KernelSettings(),
            is_final_delivery=True,
        )
    )
    assert res.ok is True
    sys_used = captured_calls[-1]["system_prompt"]
    prompt_used = captured_calls[-1]["prompt"]
    assert "严禁只输出漏洞点评清单" in sys_used
    assert "初稿第X点有漏洞" in sys_used
    assert "最终成品正文" in prompt_used

    # 2) End-to-end 2-node SwarmRouter check when local MLX is offline (BLIND_PARALLEL -> ADVERSARIAL_CRITIQUE)
    captured_calls.clear()
    brain_topology.reset_node_health()
    router = SwarmRouter(adapter=adapter, plugins=PluginRegistry(), sessions=SessionMemoryStore())

    async def fake_plan(**kwargs):
        return {
            "source": "test_two_node",
            "rationale": "2 节点协同：初稿 + 终稿提纯",
            "steps": [
                {"layer": 1, "primitive": "SOLO", "nodes": ["deepseek"], "goal": "生成完整初稿"},
                {"layer": 2, "primitive": "ADVERSARIAL_CRITIQUE", "nodes": ["kimi"], "goal": "审校并输出最终成品"},
            ],
        }

    monkeypatch.setattr("kernel.router.plan_dynamic_formation", fake_plan)
    monkeypatch.setattr("kernel.router.maybe_apply_epsilon_exploration", lambda **kw: kw["formation_plan"])

    async def _collect():
        evts = []
        async for ev in router.stream_task(
            prompt="帮我写一份完整的复习提纲",
            mode="swarm",
            settings_override=KernelSettings(enabled_nodes={"local_mlx": False, "deepseek": True, "kimi": True}),
        ):
            evts.append(ev)
        return evts

    events = asyncio.run(_collect())
    assert len(captured_calls) == 2
    assert "严禁只输出漏洞点评清单" in captured_calls[1]["system_prompt"]
    final_evts = [e["data"] for e in events if e.get("event") == "final_artifact"]
    assert len(final_evts) == 1
    md = final_evts[0]["markdown"]
    assert "【完整修订终稿】" in md
    assert "对抗挑刺文本梯度" not in md


def test_vertex_gemini_thinking_parts_and_orchestrator_awareness(monkeypatch):
    """Verify Gemini thinking-model maxOutputTokens>=512, non-thought multi-part parsing,
    finishReason empty-text diagnostics, and all 3 orchestrator Vertex awareness fixes."""
    import httpx
    from kernel import doctors_adapter as da, orchestrator
    from kernel.registry import ComputeNodeSpec, DEFAULT_VERTEX_LOCATION, DEFAULT_VERTEX_PROJECT

    # 1) maxOutputTokens floor >= 512 even if caller passes tiny max_tokens=16
    payload_hc = da.DoctorsAdapter._build_vertex_gemini_payload(
        prompt="Reply OK",
        system_prompt="Reply only OK.",
        max_tokens=16,
    )
    assert payload_hc["generationConfig"]["maxOutputTokens"] >= 512

    # 2) Multi-part response with thought=True must skip thought and join all visible parts
    vis_text, usage = da.DoctorsAdapter._parse_vertex_gemini_response(
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"thought": True, "text": "内部思考草稿不应该暴露"},
                            {"text": "第一段正文。"},
                            {"text": "第二段正文。"},
                        ]
                    },
                }
            ],
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20, "thoughtsTokenCount": 80},
        }
    )
    assert "内部思考草稿" not in vis_text
    assert vis_text == "第一段正文。\n第二段正文。"
    assert usage["completion_tokens"] == 100

    # 3) Empty visible text (e.g. thought ate all tokens -> MAX_TOKENS) surfaces finishReason + JSON snippet
    class EmptyThoughtResp:
        status_code = 200
        def json(self):
            return {
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS",
                        "content": {"parts": [{"thought": True, "text": "still thinking..."}]},
                    }
                ],
                "usageMetadata": {"promptTokenCount": 10, "thoughtsTokenCount": 512},
            }
        @property
        def text(self):
            return json.dumps(self.json())

    class FakeClientEmpty:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, headers=None, json=None):
            assert json["generationConfig"]["maxOutputTokens"] >= 512
            return EmptyThoughtResp()

    monkeypatch.setattr(httpx, "AsyncClient", FakeClientEmpty)
    adapter = DoctorsAdapter()
    async def fake_tok(force_refresh: bool = False):
        return ("ya29.ok", "gcloud-cli")
    monkeypatch.setattr(adapter.vertex_auth, "get_token", fake_tok)
    spec = ComputeNodeSpec(
        id="vertex_gemini",
        display_name="Vertex Gemini (Helium)",
        provider_type="vertex_ai",
        model_id="gemini-helium",
        vertex_project=DEFAULT_VERTEX_PROJECT,
        vertex_location=DEFAULT_VERTEX_LOCATION,
        vertex_publisher="google",
    )
    monkeypatch.setattr(da, "get_node_spec", lambda nid: spec if nid == "vertex_gemini" else None)
    hc = asyncio.run(adapter.test_node_connectivity("vertex_gemini", KernelSettings()))
    assert hc["ok"] is False
    assert "finishReason=MAX_TOKENS" in (hc["error_detail"] or "")
    assert "still thinking" in (hc["error_detail"] or "")

    # 4) Orchestrator planner prompt injects Vertex node capability profile
    captured_planner: List[str] = []
    async def fake_mlx_planner(prompt, system_prompt, settings, **kwargs):
        captured_planner.append(prompt)
        return NodeCallResult(
            node_id="local_mlx",
            content='{"rationale": "用 Vertex Gemini 解析 PDF", "steps": [{"primitive": "SOLO", "nodes": ["vertex_gemini"], "goal": "解析 PDF"}]}',
            latency_ms=10,
            cost_cny=0.0,
            ok=True,
        )
    monkeypatch.setattr(adapter, "call_local_mlx", fake_mlx_planner)
    plan = asyncio.run(
        orchestrator.plan_dynamic_formation(
            prompt="分析这份带图表的 PDF",
            available_cloud_nodes=["vertex_gemini", "deepseek"],
            adapter=adapter,
            settings=KernelSettings(),
            available_local_nodes=["local_mlx"],
        )
    )
    assert plan["steps"][0]["nodes"] == ["vertex_gemini"]
    assert "可用算力节点能力画像" in captured_planner[0]
    assert "gemini-helium" in captured_planner[0]

    # 5) Physician order parser recognizes Gemini / Claude Sonnet / Opus aliases
    d = orders.parse_order_directives("优先用 Gemini 读 PDF，让 Claude Sonnet 审稿，不用 Opus")
    assert "vertex_gemini" in d["prefer_nodes"]
    assert "vertex_claude_sonnet" in d["prefer_nodes"]
    assert "vertex_claude_opus" in d["avoid_nodes"]

    # 6) Ward summary reflects live settings.enabled_nodes dynamically
    monkeypatch.setattr(
        orders,
        "load_settings",
        lambda: KernelSettings(enabled_nodes={"local_mlx": True, "vertex_gemini": True, "vertex_claude_sonnet": True}),
    )
    ward = orders.build_local_ward_status_summary()
    sonnet_prof = next((n for n in ward["nodes"] if n["id"] == "vertex_claude_sonnet"), None)
    assert sonnet_prof is not None and sonnet_prof["enabled"] is True
    assert "vertex_claude_sonnet" in ward["summary_text"]


def test_vertex_claude_56_rawpredict_mlx_speed_triage_and_l1_dedupe(monkeypatch, tmp_path):
    import kernel.doctors_adapter as da
    import kernel.orchestrator as orchestrator
    import kernel.registry as reg
    from kernel.config import KernelSettings
    from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
    from kernel.plugin_loader import PluginRegistry
    from kernel.registry import ComputeNodeSpec, DEFAULT_VERTEX_NODES, DEFAULT_VERTEX_PROJECT
    from kernel.router import SwarmRouter

    # 1) Default Vertex Claude Model IDs aligned to claude-sonnet-5-6 & claude-opus-5-6
    by_id = {n["id"]: n for n in DEFAULT_VERTEX_NODES}
    assert by_id["vertex_claude_sonnet"]["model_id"] == "claude-sonnet-5-6"
    assert by_id["vertex_claude_opus"]["model_id"] == "claude-opus-5-6"

    # Legacy registry auto-migration upgrades untouched old defaults while keeping custom IDs
    reg_file = tmp_path / "models_registry.json"
    reg_file.write_text(
        '[{"id":"vertex_claude_sonnet","display_name":"Vertex Claude Sonnet","provider_type":"vertex_ai","model_id":"claude-sonnet-4-5@20250929","vertex_publisher":"anthropic"},'
        '{"id":"vertex_claude_opus","display_name":"Vertex Claude Opus","provider_type":"vertex_ai","model_id":"claude-opus-4-5@20251101","vertex_publisher":"anthropic"}]',
        encoding="utf-8",
    )
    monkeypatch.setattr(reg, "REGISTRY_PATH", reg_file)
    migrated = reg.list_registry_nodes()
    mig_map = {n.id: n.model_id for n in migrated}
    assert mig_map["vertex_claude_sonnet"] == "claude-sonnet-5-6"
    assert mig_map["vertex_claude_opus"] == "claude-opus-5-6"

    # 2) Vertex global vs regional endpoint URL assembly (NEVER global-aiplatform.googleapis.com)
    u_global = da.build_vertex_endpoint_url(DEFAULT_VERTEX_PROJECT, "global", "anthropic", "claude-sonnet-5-6")
    assert u_global == (
        f"https://aiplatform.googleapis.com/v1/projects/{DEFAULT_VERTEX_PROJECT}"
        "/locations/global/publishers/anthropic/models/claude-sonnet-5-6:rawPredict"
    )
    assert "global-aiplatform" not in u_global
    u_global_upper = da.build_vertex_endpoint_url(DEFAULT_VERTEX_PROJECT, "GLOBAL", "anthropic", "claude-opus-5-6")
    assert u_global_upper.startswith("https://aiplatform.googleapis.com/v1/")
    u_regional = da.build_vertex_endpoint_url(DEFAULT_VERTEX_PROJECT, "us-east5", "anthropic", "claude-sonnet-5-6")
    assert u_regional.startswith("https://us-east5-aiplatform.googleapis.com/v1/")
    assert ":rawPredict" in u_regional

    # 3) Vertex Claude rawPredict JSON body: has anthropic_version + max_tokens, NO 'model', and surfaces HTTP status + body on error
    adapter = DoctorsAdapter()
    async def fake_token(force_refresh=False):
        return ("tok-v", "mock")
    monkeypatch.setattr(adapter.vertex_auth, "get_token", fake_token)

    captured_vertex = []
    class FakeVertexResp:
        def __init__(self, status_code, text_body):
            self.status_code = status_code
            self.text = text_body
        def json(self):
            import json as _j
            return _j.loads(self.text)

    class FakeVertexClient:
        def __init__(self, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, exc_type, exc, tb):
            return False
        async def post(self, url, headers=None, json=None):
            captured_vertex.append((url, json))
            return FakeVertexResp(404, '{"error":{"code":404,"message":"Publisher Model not found"}}')

    monkeypatch.setattr(da.httpx, "AsyncClient", FakeVertexClient)
    spec_sonnet = ComputeNodeSpec(
        id="vertex_claude_sonnet",
        display_name="Vertex Claude Sonnet",
        provider_type="vertex_ai",
        model_id="claude-sonnet-5-6",
        vertex_project=DEFAULT_VERTEX_PROJECT,
        vertex_location="global",
        vertex_publisher="anthropic",
    )
    err_res = asyncio.run(
        adapter._call_vertex_ai(
            spec=spec_sonnet,
            prompt="请挑刺",
            system_prompt="严苛审稿人",
            settings=KernelSettings(),
            timeout=10.0,
        )
    )
    assert len(captured_vertex) == 1
    req_url, req_body = captured_vertex[0]
    assert req_url.startswith("https://aiplatform.googleapis.com/v1/")
    assert req_body["anthropic_version"] == "vertex-2023-10-16"
    assert isinstance(req_body["max_tokens"], int) and req_body["max_tokens"] >= 256
    assert "model" not in req_body
    assert err_res.ok is False
    assert "404" in (err_res.error or "")
    assert "Publisher Model not found" in (err_res.error or "")

    # 4) Local MLX: sends chat_template_kwargs.enable_thinking=False, caps max_tokens, and enforces concurrency=1
    mlx_payloads = []
    inflight = {"cur": 0, "max": 0}

    async def fake_probe(base):
        return {"online": True, "latency_ms": 5, "models": ["gemma-4-12B-it-4bit"], "message": "ok"}

    monkeypatch.setattr(adapter, "probe_mlx", fake_probe)

    class FakeMlxClient:
        def __init__(self, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, exc_type, exc, tb):
            return False
        async def post(self, url, json=None):
            mlx_payloads.append(json)
            inflight["cur"] += 1
            inflight["max"] = max(inflight["max"], inflight["cur"])
            await asyncio.sleep(0.05)
            inflight["cur"] -= 1
            return FakeVertexResp(
                200,
                '{"choices":[{"message":{"content":"快速直答"}}],"usage":{"total_tokens":32}}',
            )

    monkeypatch.setattr(da.httpx, "AsyncClient", FakeMlxClient)

    async def _run_two_mlx():
        return await asyncio.gather(
            adapter.call_local_mlx("问1", "sys", KernelSettings(), max_tokens=2048),
            adapter.call_local_mlx("问2", "sys", KernelSettings(), max_tokens=512),
        )

    mlx_r1, mlx_r2 = asyncio.run(_run_two_mlx())
    assert mlx_r1.ok and mlx_r2.ok
    assert inflight["max"] == 1  # Strict single-concurrency lock on 127.0.0.1:8080
    assert len(mlx_payloads) == 2
    for p in mlx_payloads:
        assert p.get("chat_template_kwargs") == {"enable_thinking": False}
        assert p["max_tokens"] <= 1024

    # 5) Tightened Smart Mode triage: short Q&A / rewrite / small script -> chat (SOLO); PDF/Notebook/review -> swarm
    router = SwarmRouter(adapter=adapter, plugins=PluginRegistry())
    assert router._resolve_effective_mode("什么是线性回归？", "auto", None) == "chat"
    assert router._resolve_effective_mode("帮我把这段通知改写得更礼貌一点：明天下午三点开会。", "auto", None) == "chat"
    assert router._resolve_effective_mode("写一个 Python 小脚本把 CSV 转成 JSON", "auto", None) == "chat"
    assert router._resolve_effective_mode("总结一下这份材料", "auto", None, has_notebook_sources=True) == "swarm"
    assert router._resolve_effective_mode("读一下附件 PDF", "auto", None, has_attachments=True) == "swarm"
    assert router._resolve_effective_mode("请帮我挑刺并多视角会诊这份方案", "auto", None) == "swarm"
    assert router._resolve_effective_mode("请严格审稿找出逻辑漏洞", "auto", None) == "swarm"

    # 6) L1 parallel node deduplication: removes duplicates, caps local MLX to 1, caps total to 4
    sanitized = orchestrator.sanitize_parallel_layer_nodes(
        ["local_mlx", "medgemma", "vertex_gemini", "deepseek", "vertex_gemini", "vertex_claude_sonnet", "kimi", "mimo"]
    )
    assert sanitized == ["local_mlx", "vertex_gemini", "deepseek", "vertex_claude_sonnet"]
    assert sum(1 for n in sanitized if reg.is_local_mlx_node(n)) == 1
    assert len(sanitized) == len(set(sanitized)) <= 4


def test_cloud_l2_forbids_local_mlx_and_per_turn_billing_isolation(monkeypatch, tmp_path):
    """Verify:
    1) When cloud nodes are available, L2 NEVER uses local_mlx LOCAL_DISTILL — it runs
       2-layer cloud direct (L1 BLIND_PARALLEL -> L2 cloud ADVERSARIAL_CRITIQUE fusion).
    2) When all cloud nodes are offline, L2 falls back to local_mlx LOCAL_DISTILL.
    3) L2 fusion passes ALL L1 drafts and injects top-journal audit guardrails.
    4) Per-turn billing/tokens/timer strictly zero out on each new turn, while session
       cumulative spend tracks Turn 1 + Turn 2 accurately without cross-talk.
    5) _extract_substantive_excerpt skips bare Markdown headings and boilerplate pleasantries.
    """
    import pytest
    import kernel.billing as billing
    import kernel.brain_topology as brain_topology
    import kernel.orchestrator as orchestrator
    import kernel.router as router_mod
    from kernel.config import KernelSettings
    from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
    from kernel.plugin_loader import PluginRegistry
    from kernel.router import SwarmRouter, _extract_substantive_excerpt
    from kernel.sessions import SessionMemoryStore

    # 1) Default blind parallel plan with cloud online -> 2 layers, NO local_mlx LOCAL_DISTILL
    plan_online = orchestrator._default_blind_parallel_plan(
        cloud_nodes=["vertex_gemini", "deepseek"],
        local_nodes=["local_mlx"],
    )
    assert len(plan_online["steps"]) == 2
    assert plan_online["steps"][0]["primitive"] == "BLIND_PARALLEL"
    assert plan_online["steps"][1]["primitive"] == "ADVERSARIAL_CRITIQUE"
    assert plan_online["steps"][1]["nodes"] == ["deepseek"]
    assert all(s["primitive"] != "LOCAL_DISTILL" for s in plan_online["steps"])
    assert "local_mlx" not in plan_online["steps"][1]["nodes"]

    # Planner trying to schedule LOCAL_DISTILL on local_mlx while cloud is online gets auto-upgraded to cloud L2
    adapter = DoctorsAdapter()
    async def fake_planner_distill(prompt, system_prompt, settings, **kwargs):
        return NodeCallResult(
            node_id="local_mlx",
            content=(
                '{"rationale":"3层方案","steps":['
                '{"primitive":"BLIND_PARALLEL","nodes":["vertex_gemini","deepseek"],"goal":"并发初稿"},'
                '{"primitive":"LOCAL_DISTILL","nodes":["local_mlx"],"goal":"本地蒸馏"},'
                '{"primitive":"ADVERSARIAL_CRITIQUE","nodes":["deepseek"],"goal":"终审"}'
                ']}'
            ),
            latency_ms=12,
            cost_cny=0.0,
            ok=True,
        )
    monkeypatch.setattr(adapter, "call_local_mlx", fake_planner_distill)
    upgraded = asyncio.run(
        orchestrator.plan_dynamic_formation(
            prompt="请多视角审稿并评估休克补液方案和假阳性率",
            available_cloud_nodes=["vertex_gemini", "deepseek"],
            adapter=adapter,
            settings=KernelSettings(),
            available_local_nodes=["local_mlx"],
        )
    )
    assert all(s["primitive"] != "LOCAL_DISTILL" for s in upgraded["steps"])
    assert upgraded["steps"][-1]["primitive"] == "ADVERSARIAL_CRITIQUE"
    assert "local_mlx" not in upgraded["steps"][-1]["nodes"]

    # 2) Cloud offline -> cleanly falls back to local_mlx (and allows LOCAL_DISTILL)
    plan_offline = orchestrator._default_blind_parallel_plan(
        cloud_nodes=[],
        local_nodes=["local_mlx"],
    )
    assert any("local_mlx" in s["nodes"] for s in plan_offline["steps"])
    plan_offline_distill = asyncio.run(
        orchestrator.plan_dynamic_formation(
            prompt="无云端时本地脱敏蒸馏",
            available_cloud_nodes=[],
            adapter=adapter,
            settings=KernelSettings(),
            available_local_nodes=["local_mlx"],
        )
    )
    assert any(
        s["primitive"] == "LOCAL_DISTILL" and "local_mlx" in s["nodes"]
        for s in plan_offline_distill["steps"]
    )

    # 3) run_adversarial_critique receives ALL L1 upstream_results + top-journal guard terms
    captured_critique = {}
    async def fake_call_cloud(node_id, prompt, system_prompt, settings, **kwargs):
        captured_critique["node_id"] = node_id
        captured_critique["prompt"] = prompt
        captured_critique["system_prompt"] = system_prompt
        return NodeCallResult(node_id=node_id, content="最终顶刊交付终稿", latency_ms=20, cost_cny=0.01, ok=True)

    monkeypatch.setattr(adapter, "call_cloud_node", fake_call_cloud)
    l1_results = [
        NodeCallResult(node_id="vertex_gemini", content="患者级去重与校准度Brier评分分析", latency_ms=10, cost_cny=0.01, ok=True),
        NodeCallResult(node_id="deepseek", content="自然频数95%CI与休克补液禁忌核查", latency_ms=12, cost_cny=0.005, ok=True),
    ]
    crit_res = asyncio.run(
        orchestrator.run_adversarial_critique(
            critic_node_id="vertex_gemini",
            original_prompt="请审稿这篇研究",
            candidate_answer=l1_results[0].content,
            adapter=adapter,
            settings=KernelSettings(),
            upstream_results=l1_results,
        )
    )
    assert crit_res.ok
    assert "患者级去重与校准度Brier评分分析" in captured_critique["prompt"]
    assert "自然频数95%CI与休克补液禁忌核查" in captured_critique["prompt"]
    assert "1-PPV" in captured_critique["system_prompt"]
    assert "血流动力学" in captured_critique["system_prompt"]

    # 4) Brain topology skips slow local contract_lock when cloud nodes are online
    topo = brain_topology.plan_brain_topology(
        prompt="深度对比两个方案",
        effective_mode="swarm",
        local_only_locked=False,
        available_cloud_nodes=["vertex_gemini", "deepseek"],
        available_local_nodes=["local_mlx"],
    )
    assert topo["skip_local_contract_lock"] is True

    # 5) Strict per-turn cost/token isolation & session cumulative total across 2 turns
    monkeypatch.setattr(billing, "BILLING_LEDGER_PATH", tmp_path / "billing_ledger.jsonl")
    sess_store = SessionMemoryStore(db_path=tmp_path / "sessions.db")

    router_adapter = DoctorsAdapter()
    async def fake_probe_mlx(base_url):
        return {"online": True, "latency_ms": 5, "models": ["gemma-4-12B-it-4bit"], "message": "ok"}
    monkeypatch.setattr(router_adapter, "probe_mlx", fake_probe_mlx)

    turn_costs = [0.0123, 0.0045]
    turn_tokens_seq = [300, 120]
    call_idx = {"n": 0}
    async def fake_solo_call(node_id, prompt, system_prompt, settings, **kwargs):
        i = call_idx["n"]
        call_idx["n"] += 1
        return NodeCallResult(
            node_id=node_id,
            content=f"第 {i + 1} 轮独立回答内容。",
            latency_ms=15,
            tokens_est=turn_tokens_seq[i],
            cost_cny=turn_costs[i],
            ok=True,
        )
    monkeypatch.setattr(router_adapter, "call_cloud_node", fake_solo_call)
    monkeypatch.setattr(
        router_adapter,
        "call_local_mlx",
        lambda prompt, system_prompt, settings, **kwargs: fake_solo_call("local_mlx", prompt, system_prompt, settings, **kwargs),
    )

    r = SwarmRouter(adapter=router_adapter, plugins=PluginRegistry(), sessions=sess_store)
    sid = "sess_isolation_test_01"

    async def _run_turn(prompt_text: str):
        evts = []
        async for ev in r.stream_task(
            prompt=prompt_text,
            mode="chat",
            settings_override=KernelSettings(
                enabled_nodes={"vertex_gemini": True, "deepseek": True, "local_mlx": True},
                budget_limit_cny=5.0,
            ),
            session_id=sid,
        ):
            evts.append(ev)
        return evts

    ev1 = asyncio.run(_run_turn("第一轮短问答"))
    ev2 = asyncio.run(_run_turn("第二轮短问答"))

    fin1 = next(e["data"] for e in ev1 if e["event"] == "final_artifact")
    fin2 = next(e["data"] for e in ev2 if e["event"] == "final_artifact")
    # Turn 1: single turn == 0.0123, session == 0.0123
    assert fin1["spent_cny"] == pytest.approx(0.0123, abs=1e-5)
    assert fin1["turn_spent_cny"] == pytest.approx(0.0123, abs=1e-5)
    assert fin1["session_spent_cny"] == pytest.approx(0.0123, abs=1e-5)
    assert fin1["turn_tokens"] == 300
    # Turn 2: single turn == 0.0045 ONLY (zero cross-talk from Turn 1!), session == 0.0123 + 0.0045
    assert fin2["spent_cny"] == pytest.approx(0.0045, abs=1e-5)
    assert fin2["turn_spent_cny"] == pytest.approx(0.0045, abs=1e-5)
    assert fin2["session_spent_cny"] == pytest.approx(0.0168, abs=1e-5)
    assert fin2["turn_tokens"] == 120

    # 6) _extract_substantive_excerpt skips headings & pleasantries
    raw_doc = (
        "## 一、方法学与统计学核心审稿意见\n\n"
        "好的，以下是为您整理的深度临床审稿报告：\n"
        "---\n"
        "1. **患者级去重缺失**：训练集与测试集按切片而非患者划分，导致 AUC 虚高 0.08。\n"
        "2. 需补充校准曲线与 Brier 评分。"
    )
    excerpt = _extract_substantive_excerpt(raw_doc)
    assert not excerpt.startswith("#")
    assert "好的，以下" not in excerpt
    assert "患者级去重缺失" in excerpt


def test_flagship_dual_brain_limits_and_bypass_local_post_processing(monkeypatch, tmp_path):
    """Verify the 3 surgical upgrades:
    1) Dynamic brain triage:
       - Ordinary Q&A / short rewrite / basic concept -> `reflex` (1 node, deepseek / vertex_gemini).
       - Complex mechanism review / long literature / Live Canvas HTML -> `hybrid_dual`
         (strictly max 2 serial cloud nodes: cf_opus -> cf_astra; backup nodes vertex_gemini/minimax not pulled in).
       - Smart mode (`auto`) NEVER auto-triggers `council`; only explicit top-panel lock enters `council`.
    2) Flagship routing weights & limits:
       - DEFAULT_RULES prioritizes cf_opus (coding/long-form) & cf_astra (L2 critic), demotes vertex_gemini & minimax.
       - Default cloud max_tokens == 16384 and default read timeout == 120s across openai_compat & Vertex.
    3) Bypass redundant local distillation & shared-blackboard concatenation after strong cloud delivery.
    """
    import kernel.billing as billing
    import kernel.brain_topology as bt
    import kernel.doctors_adapter as da
    import kernel.evolution as evo
    import kernel.orchestrator as orch
    import kernel.registry as reg
    from kernel.config import KernelSettings
    from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
    from kernel.plugin_loader import PluginRegistry
    from kernel.registry import ComputeNodeSpec
    from kernel.router import SwarmRouter
    from kernel.sessions import SessionMemoryStore

    bt.reset_node_health()
    full_cloud_pool = ["vertex_gemini", "minimax", "deepseek", "cf_opus", "cf_astra", "kimi", "mimo", "mistral"]

    # 1a) Ordinary Q&A / short rewrite / basic concept -> reflex (strictly 1 node, e.g. deepseek)
    for simple_q in (
        "什么是贝叶斯定理？",
        "帮我把这段通知改写得更礼貌一些：明天两点开会。",
        "简述线粒体的核心功能",
    ):
        topo_r = bt.plan_brain_topology(
            prompt=simple_q,
            effective_mode="auto",
            local_only_locked=False,
            available_local_nodes=["local_mlx"],
            available_cloud_nodes=full_cloud_pool,
            config_override={"mode": "auto"},
        )
        assert topo_r["topology_mode"] == "reflex", f"Expected reflex for {simple_q}"
        assert len(topo_r["regions"]["prefrontal"]["nodes"]) == 1
        assert topo_r["regions"]["prefrontal"]["nodes"][0] in ("deepseek", "vertex_gemini")

    # 1b) Complex mechanism review / long literature / Live Canvas HTML -> hybrid_dual (cf_opus -> cf_astra)
    for complex_q in (
        "请对这篇 PD-1/PD-L1 免疫逃逸分子机制进行深度审稿并指出实验漏洞",
        "请对挂载的长文献进行系统综述和统计偏倚分析",
        "用 Live Canvas 生成一个单文件 HTML 交互式心电图监测仪表盘",
    ):
        topo_h = bt.plan_brain_topology(
            prompt=complex_q,
            effective_mode="swarm",
            local_only_locked=False,
            available_local_nodes=["local_mlx"],
            available_cloud_nodes=full_cloud_pool,
            config_override={"mode": "auto"},
        )
        assert topo_h["topology_mode"] == "hybrid_dual", f"Expected hybrid_dual (not council!) for {complex_q}"
        assert topo_h["dual_cloud_chain"] == ["cf_opus", "cf_astra"]
        assert topo_h["regions"]["prefrontal"]["nodes"] == ["cf_opus", "cf_astra"]
        assert "vertex_gemini" not in topo_h["regions"]["prefrontal"]["nodes"]
        assert "minimax" not in topo_h["regions"]["prefrontal"]["nodes"]

    # 1c) Smart mode NEVER auto-triggers council even on very long multi-keyword prompts; explicit lock does
    topo_no_auto_council = bt.plan_brain_topology(
        prompt="请多视角会诊、挑刺、辩论、全面重构系统架构并进行跨文档循证综述：" + "A" * 300,
        effective_mode="swarm",
        local_only_locked=False,
        available_local_nodes=["local_mlx"],
        available_cloud_nodes=full_cloud_pool,
        has_attachments=True,
        has_notebook_sources=True,
        config_override={"mode": "auto"},
    )
    assert topo_no_auto_council["topology_mode"] == "hybrid_dual"
    assert len(topo_no_auto_council["regions"]["prefrontal"]["nodes"]) == 2

    topo_locked_council = bt.plan_brain_topology(
        prompt="深度多脑区讨论",
        effective_mode="swarm",
        local_only_locked=False,
        available_local_nodes=["local_mlx"],
        available_cloud_nodes=full_cloud_pool,
        config_override={"mode": "council"},
    )
    assert topo_locked_council["topology_mode"] == "council"

    # 2a) Default routing weights prioritize cf_opus & cf_astra, demote vertex_gemini & minimax
    sw = evo.DEFAULT_RULES["synapse_weights"]
    assert sw["contract->cf_opus"] > sw["contract->deepseek"] > sw["contract->vertex_gemini"] > sw["contract->minimax"]
    assert sw["contract->cf_astra"] > sw["contract->vertex_gemini"]
    assert KernelSettings().node_timeout_sec == 120.0

    # 2b) Cloud nodes default to max_tokens=16384 and read timeout=120s (even with legacy 60s settings for cf_opus/cf_astra)
    assert da.DEFAULT_CLOUD_MAX_TOKENS == 16384
    assert da.DEFAULT_CLOUD_TIMEOUT_SEC == 120.0
    assert da.DoctorsAdapter._build_vertex_gemini_payload("hi", "sys")["generationConfig"]["maxOutputTokens"] == 16384
    assert da.DoctorsAdapter._build_vertex_claude_payload("hi", "sys")["max_tokens"] == 16384

    captured_oai = {}
    class FakeOaiResp:
        status_code = 200
        text = '{"choices":[{"message":{"content":"<html>ok</html>"}}],"usage":{"total_tokens":42}}'
        def json(self):
            return json.loads(self.text)

    class FakeOaiClient:
        def __init__(self, **kwargs):
            captured_oai["timeout"] = kwargs.get("timeout")
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, headers=None, json=None):
            captured_oai["url"] = url
            captured_oai["json"] = json
            return FakeOaiResp()

    cf_opus_spec = ComputeNodeSpec(
        id="cf_opus",
        display_name="Cloudflare Opus 5.6",
        provider_type="openai_compat",
        base_url="https://cf.example.com/v1",
        model_id="claude-opus-5-6",
        api_key_env="CF_TEST_KEY",
    )
    cf_astra_spec = ComputeNodeSpec(
        id="cf_astra",
        display_name="Cloudflare GPT-6.3 Astra",
        provider_type="openai_compat",
        base_url="https://cf.example.com/v1",
        model_id="gpt-6.3-astra",
        api_key_env="CF_TEST_KEY",
    )
    monkeypatch.setenv("CF_TEST_KEY", "dummy-cf-key")
    monkeypatch.setattr(da, "get_node_spec", lambda nid: cf_opus_spec if nid == "cf_opus" else (cf_astra_spec if nid == "cf_astra" else None))
    monkeypatch.setattr(da.httpx, "AsyncClient", FakeOaiClient)

    adapter = DoctorsAdapter()
    oai_res = asyncio.run(
        adapter.call_cloud_node(
            node_id="cf_opus",
            prompt="生成单文件 HTML",
            system_prompt="sys",
            settings=KernelSettings(node_timeout_sec=60.0),  # legacy 60s still upgraded to 120s for cf_opus
        )
    )
    assert oai_res.ok
    assert captured_oai["json"]["max_tokens"] == 16384
    assert captured_oai["timeout"].read == 120.0

    # 3) End-to-end hybrid_dual cf_opus -> cf_astra skips trailing local distill & blackboard concatenation
    monkeypatch.setattr(billing, "BILLING_LEDGER_PATH", tmp_path / "billing_ledger.jsonl")
    monkeypatch.setattr(orch, "get_node_spec", lambda nid: cf_opus_spec if nid == "cf_opus" else (cf_astra_spec if nid == "cf_astra" else None))
    monkeypatch.setattr(
        reg,
        "list_registry_nodes",
        lambda: [
            ComputeNodeSpec(id="local_mlx", display_name="MLX", provider_type="mlx_local", model_id="gemma-4"),
            cf_opus_spec,
            cf_astra_spec,
            ComputeNodeSpec(id="deepseek", display_name="DeepSeek", provider_type="doctors_py", model_id="deepseek-chat"),
            ComputeNodeSpec(id="vertex_gemini", display_name="Vertex Gemini", provider_type="vertex_ai", model_id="gemini-helium"),
            ComputeNodeSpec(id="minimax", display_name="MiniMax", provider_type="doctors_py", model_id="MiniMax-Text-01"),
        ],
    )
    monkeypatch.setattr(
        "kernel.router.list_registry_nodes",
        lambda: [
            ComputeNodeSpec(id="local_mlx", display_name="MLX", provider_type="mlx_local", model_id="gemma-4"),
            cf_opus_spec,
            cf_astra_spec,
            ComputeNodeSpec(id="deepseek", display_name="DeepSeek", provider_type="doctors_py", model_id="deepseek-chat"),
            ComputeNodeSpec(id="vertex_gemini", display_name="Vertex Gemini", provider_type="vertex_ai", model_id="gemini-helium"),
            ComputeNodeSpec(id="minimax", display_name="MiniMax", provider_type="doctors_py", model_id="MiniMax-Text-01"),
        ],
    )

    e2e_adapter = DoctorsAdapter()
    local_called = {"count": 0}
    cloud_seq: List[str] = []

    async def fail_if_local_called(*args, **kwargs):
        local_called["count"] += 1
        return NodeCallResult(node_id="local_mlx", content="不应被调用的本地蒸馏", latency_ms=10, cost_cny=0.0, ok=True)

    async def fake_flagship_cloud(node_id, prompt, system_prompt, settings, **kwargs):
        cloud_seq.append(node_id)
        if node_id == "cf_opus":
            return NodeCallResult(
                node_id="cf_opus",
                content="```html\n<!doctype html><html><body>Opus初稿</body></html>\n```",
                latency_ms=30,
                tokens_est=400,
                cost_cny=0.01,
                ok=True,
            )
        return NodeCallResult(
            node_id=node_id,
            content="```html\n<!doctype html><html><body>Astra终审完整成品</body></html>\n```",
            latency_ms=35,
            tokens_est=420,
            cost_cny=0.01,
            ok=True,
        )

    monkeypatch.setattr(e2e_adapter, "call_local_mlx", fail_if_local_called)
    monkeypatch.setattr(e2e_adapter, "call_cloud_node", fake_flagship_cloud)

    r_e2e = SwarmRouter(
        adapter=e2e_adapter,
        plugins=PluginRegistry(),
        sessions=SessionMemoryStore(db_path=tmp_path / "e2e_sessions.db"),
    )

    async def _run_e2e():
        evts = []
        async for ev in r_e2e.stream_task(
            prompt="用 Live Canvas 帮我写一个单文件 HTML 心电监测仪",
            mode="auto",
            settings_override=KernelSettings(
                enabled_nodes={
                    "local_mlx": True,
                    "cf_opus": True,
                    "cf_astra": True,
                    "deepseek": True,
                    "vertex_gemini": True,
                    "minimax": True,
                }
            ),
            session_id="sess_flagship_e2e",
        ):
            evts.append(ev)
        return evts

    evts = asyncio.run(_run_e2e())
    assert cloud_seq == ["cf_opus", "cf_astra"]  # Strictly 2-node serial cf_opus -> cf_astra!
    assert local_called["count"] == 0  # Zero redundant local distill or blackboard synthesis!
    fin = next(e["data"] for e in evts if e["event"] == "final_artifact")
    assert "Astra终审完整成品" in fin["markdown"]
    assert "本地蒸馏提纯" not in fin["markdown"]
    assert "共享黑板讨论汇总" not in fin["markdown"]


