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
    assert "local_mlx" in topo["regions"]["prefrontal"]["nodes"]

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
    ):
        assert token in html, f"Missing Kanade v0.3 UI token: {token}"
