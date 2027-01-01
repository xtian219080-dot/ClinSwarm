"""Comprehensive pytest verification for Helix • Luma Multi-Turn Working Memory.

Covers:
1. SQLite session persistence (`data/sessions.db`): persists ONLY `(user_message, final_assistant_answer)`
   per `session_id` (no verbose intermediate swarm drafts stored), plus `/api/sessions` CRUD & isolation
   across different `session_id`s.
2. Two-tier context injection (anti-token-explosion):
   - Sliding window of the most recent 6 turns (`SLIDING_WINDOW_TURNS = 6`).
   - When history exceeds 6 turns, local Gemma 4 (`propagator`) asynchronously compresses older turns
     into `rolling_summary` (strictly <= 200 chars) persisted in session metadata.
   - Dual injection into:
     a) Local brain (Gemma 4) dynamic formation planning prompt (`plan_dynamic_formation`),
     b) Cloud parallel (`BLIND_PARALLEL`), `SOLO`, and `ADVERSARIAL_CRITIQUE` nodes' standard
        `user`/`assistant` `messages` history + `rolling_summary`.
3. BBB redline enforcement on session history & rolling summary before leaving for cloud APIs.
4. Synapse Health Checkup (`diagnostic` SSE event) displays loaded historical rounds
   (e.g., `"已载入历史记忆：3 轮"`) and frontend HTML contains `session_id` binding,
   「新建对话」 reset, and `#workingMemoryBadge`.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

os.environ["HELIX_LUMA_SKIP_AUTO_RESUME"] = "1"

import studio_app
from kernel import orchestrator, registry
from kernel.config import KernelSettings
from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
from kernel.memory import add_memory, delete_memory
from kernel.plugin_loader import PluginRegistry
from kernel.router import SwarmRouter
from kernel.sessions import ROLLING_SUMMARY_MAX_CHARS, SLIDING_WINDOW_TURNS, SessionMemoryStore


def _parse_sse(raw_text: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for chunk in raw_text.split("\n\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        ev_name = "message"
        data_lines: List[str] = []
        for ln in chunk.splitlines():
            if ln.startswith("event:"):
                ev_name = ln[6:].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[5:].strip())
        if not data_lines:
            continue
        try:
            payload = json.loads("".join(data_lines))
        except Exception:
            payload = {}
        events.append({"event": ev_name, "data": payload})
    return events


def test_sqlite_session_persistence_stores_final_answer_only_and_isolates_sessions(tmp_path):
    """Persist only (user_message, final_assistant_answer); never intermediate drafts; isolate sessions."""
    store = SessionMemoryStore(db_path=tmp_path / "sessions.db")
    adapter = DoctorsAdapter()

    # Track calls to verify session isolation and intermediate draft exclusion
    async def fake_local_mlx(prompt, system_prompt, settings, **kwargs):
        if "动态编排指挥官" in system_prompt:
            return NodeCallResult(
                node_id="local_mlx",
                content='{"rationale": "双节点盲跑", "steps": [{"primitive": "BLIND_PARALLEL", "nodes": ["deepseek", "mimo"], "goal": "并发求解"}]}',
                latency_ms=40,
                cost_cny=0.0,
                ok=True,
                model_used="gemma-4-12B-it-4bit",
            )
        return NodeCallResult(
            node_id="local_mlx",
            content="锁定契约：回答准确简洁。",
            latency_ms=30,
            cost_cny=0.0,
            ok=True,
            model_used="gemma-4-12B-it-4bit",
        )

    async def fake_cloud(node_id, prompt, system_prompt, settings, timeout_sec=None, history_messages=None):
        if node_id == "deepseek":
            return NodeCallResult(
                node_id=node_id,
                content="这是最终采纳的主方案答案，包含结构化结论与剂量建议。" + ("完整临床循证依据说明。" * 20),
                latency_ms=60,
                cost_cny=0.001,
                ok=True,
            )
        # Shorter peer draft whose second line is verbose intermediate draft text not included in final answer
        verbose_draft = "PEER_HEAD_SUMMARY_LINE\nRAW_INTERMEDIATE_SWARM_DRAFT_BODY_ONLY"
        return NodeCallResult(
            node_id=node_id,
            content=verbose_draft,
            latency_ms=55,
            cost_cny=0.001,
            ok=True,
        )

    adapter.call_local_mlx = fake_local_mlx  # type: ignore[method-assign]
    adapter.call_cloud_node = fake_cloud  # type: ignore[method-assign]
    router = SwarmRouter(adapter=adapter, plugins=PluginRegistry(), sessions=store)

    async def _run(prompt: str, sid: str, mode: str = "swarm"):
        evs = []
        async for ev in router.stream_task(prompt, mode=mode, session_id=sid):
            evs.append(ev)
        return evs

    # Turn 1 on session A
    evs1 = asyncio.run(_run("请分析高血压一线用药对比方案", sid="sess-alpha"))
    diag1 = next(e["data"] for e in evs1 if e["event"] == "diagnostic")
    final1 = next(e["data"] for e in evs1 if e["event"] == "final_artifact")
    assert diag1["history_turns_loaded"] == 0
    assert "已载入历史记忆：0 轮" in diag1["working_memory_label"]
    assert any("已载入历史记忆：0 轮" in s for s in diag1["strengths"])

    # Verify SQLite persisted ONLY user_message + final_markdown (not raw verbose peer draft)
    sess_a = store.get_session("sess-alpha")
    assert sess_a is not None
    assert sess_a["turn_count"] == 1
    assert sess_a["turns"][0]["user_message"] == "请分析高血压一线用药对比方案"
    assert sess_a["turns"][0]["assistant_answer"] == final1["markdown"]
    assert "RAW_INTERMEDIATE_SWARM_DRAFT_BODY_ONLY" not in sess_a["turns"][0]["assistant_answer"]

    # Turn 1 on session B (new session) must be completely isolated (0 rounds loaded)
    evs_b = asyncio.run(_run("全新独立问题", sid="sess-beta", mode="chat"))
    diag_b = next(e["data"] for e in evs_b if e["event"] == "diagnostic")
    assert diag_b["history_turns_loaded"] == 0
    assert "已载入历史记忆：0 轮" in diag_b["working_memory_label"]

    # Turn 2 on session A must load 1 round of history
    evs2 = asyncio.run(_run("继续对比肾保护作用", sid="sess-alpha", mode="chat"))
    diag2 = next(e["data"] for e in evs2 if e["event"] == "diagnostic")
    assert diag2["history_turns_loaded"] == 1
    assert "已载入历史记忆：1 轮" in diag2["working_memory_label"]


def test_sliding_window_six_turns_and_async_propagator_rolling_summary_dual_injection(tmp_path):
    """When history > 6 turns:
    - Only latest 6 turns enter sliding window messages (`len == 12` user/assistant entries).
    - Earlier turns are compressed by local Gemma 4 (`propagator`) into <=200-char `rolling_summary`.
    - Both `rolling_summary` and recent 6 turns are injected into:
      (a) Gemma 4 `plan_dynamic_formation` prompt,
      (b) Cloud parallel (`BLIND_PARALLEL`) and `ADVERSARIAL_CRITIQUE` nodes' `messages` history.
    """
    store = SessionMemoryStore(db_path=tmp_path / "sessions_over6.db")
    sid = "sess-long-8"
    # Seed 8 completed turns (so turns 1..2 are older than the 6-turn sliding window, turns 3..8 are recent 6)
    for i in range(1, 9):
        store.append_turn(
            session_id=sid,
            user_message=f"历史问题第{i}轮：关键参数PARAM_{i}",
            assistant_answer=f"历史回答第{i}轮：结论RESULT_{i}",
            mode="swarm",
        )

    adapter = DoctorsAdapter()
    captured_planner_prompts: List[str] = []
    captured_propagator_prompts: List[str] = []
    captured_cloud_calls: List[Dict[str, Any]] = []

    async def fake_local_mlx(prompt, system_prompt, settings, **kwargs):
        if "工作记忆压缩传播子" in system_prompt:
            captured_propagator_prompts.append(prompt)
            # Deliberately return > 200 chars to verify hard <= 200 char truncation
            long_summary = "【摘要】前两轮已确定PARAM_1与PARAM_2核心基线结论RESULT_1与RESULT_2。" + ("补充细节" * 60)
            return NodeCallResult(
                node_id="local_mlx",
                content=long_summary,
                latency_ms=45,
                cost_cny=0.0,
                ok=True,
                model_used="gemma-4-12B-it-4bit",
            )
        if "动态编排指挥官" in system_prompt:
            captured_planner_prompts.append(prompt)
            return NodeCallResult(
                node_id="local_mlx",
                content=json.dumps(
                    {
                        "rationale": "并发求解后对抗挑刺",
                        "steps": [
                            {"primitive": "BLIND_PARALLEL", "nodes": ["deepseek", "mimo"], "goal": "并发求解"},
                            {"primitive": "ADVERSARIAL_CRITIQUE", "nodes": ["kimi"], "goal": "对抗审查"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                latency_ms=50,
                cost_cny=0.0,
                ok=True,
                model_used="gemma-4-12B-it-4bit",
            )
        return NodeCallResult(
            node_id="local_mlx",
            content="执行契约：基于上下文完成第9轮分析。",
            latency_ms=25,
            cost_cny=0.0,
            ok=True,
            model_used="gemma-4-12B-it-4bit",
        )

    async def fake_cloud(node_id, prompt, system_prompt, settings, timeout_sec=None, history_messages=None):
        captured_cloud_calls.append(
            {
                "node_id": node_id,
                "prompt": prompt,
                "system_prompt": system_prompt,
                "history_messages": list(history_messages or []),
            }
        )
        return NodeCallResult(
            node_id=node_id,
            content=f"[{node_id}] 第9轮专业结论：已衔接历史上下文与滚动摘要。",
            latency_ms=65,
            cost_cny=0.001,
            ok=True,
        )

    adapter.call_local_mlx = fake_local_mlx  # type: ignore[method-assign]
    adapter.call_cloud_node = fake_cloud  # type: ignore[method-assign]
    router = SwarmRouter(adapter=adapter, plugins=PluginRegistry(), sessions=store)

    async def _run_turn_9():
        evs = []
        async for ev in router.stream_task("第9轮追问：基于前面全部结论给出最终方案", mode="swarm", session_id=sid):
            evs.append(ev)
        # Wait for the post-turn async compression task (turn 3 aging out after turn 9 is persisted)
        await store.await_pending_compression(sid, timeout=3.0)
        return evs

    events = asyncio.run(_run_turn_9())

    # 1. Propagator compressed older turns into <= 200-char rolling_summary persisted in SQLite metadata
    assert len(captured_propagator_prompts) >= 1
    assert "PARAM_1" in captured_propagator_prompts[0]
    assert "PARAM_2" in captured_propagator_prompts[0]
    sess_meta = store.get_session(sid)
    assert sess_meta is not None
    assert sess_meta["turn_count"] == 9
    assert 0 < len(sess_meta["rolling_summary"]) <= ROLLING_SUMMARY_MAX_CHARS

    # 2. (a) Local brain (Gemma 4) dynamic formation planner received rolling_summary + recent 6 turns (3..8)
    assert len(captured_planner_prompts) == 1
    planner_p = captured_planner_prompts[0]
    assert "更早对话滚动摘要" in planner_p
    assert "PARAM_1" in planner_p  # via rolling_summary
    assert "PARAM_3" in planner_p and "PARAM_8" in planner_p  # recent 6 turns
    assert "历史问题第1轮" not in planner_p  # raw turn 1 not dumped into sliding window

    # 3. (b) Cloud parallel (deepseek, mimo) AND adversarial critic (kimi) received standard user/assistant history
    assert len(captured_cloud_calls) == 3
    called_nodes = {c["node_id"] for c in captured_cloud_calls}
    assert called_nodes == {"deepseek", "mimo", "kimi"}
    for call in captured_cloud_calls:
        hist = call["history_messages"]
        assert len(hist) == SLIDING_WINDOW_TURNS * 2  # exactly 6 turns = 12 user/assistant messages
        roles = [m["role"] for m in hist]
        assert roles == ["user", "assistant"] * SLIDING_WINDOW_TURNS
        assert "PARAM_3" in hist[0]["content"]
        assert "RESULT_8" in hist[-1]["content"]
        # Raw turn 1/2 must NOT be in sliding window messages (anti-token-explosion)
        assert all("历史问题第1轮" not in m["content"] for m in hist)
        assert all("历史问题第2轮" not in m["content"] for m in hist)
        # Rolling summary injected into system_prompt for both parallel workers and critic
        assert "更早对话滚动摘要" in call["system_prompt"]
        assert "PARAM_1" in call["system_prompt"]

    # 4. Diagnostic Health Checkup reports 6 rounds loaded + rolling summary
    diag = next(e["data"] for e in events if e["event"] == "diagnostic")
    assert diag["history_turns_loaded"] == 6
    assert diag["total_history_turns"] == 8
    assert diag["has_rolling_summary"] is True
    assert 0 < diag["rolling_summary_chars"] <= ROLLING_SUMMARY_MAX_CHARS
    assert "已载入历史记忆：6 轮" in diag["working_memory_label"]
    assert any("已载入历史记忆：6 轮" in s for s in diag["strengths"])


def test_openai_compat_adapter_sends_standard_messages_array_with_bbb_scrubbing(tmp_path, monkeypatch):
    """Cloud openai_compat node receives standard [system, user, assistant, ..., user] messages and scrubs BBB secrets."""
    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "models_registry.json")
    registry.ensure_registry_file()
    registry.upsert_registry_node(
        registry.ComputeNodeSpec(
            id="compat_mem_test",
            display_name="Compat Mem Test",
            provider_type="openai_compat",
            base_url="https://api.example.com/v1",
            model_id="test-model-1",
            api_key_env="COMPAT_TEST_KEY",
        )
    )
    monkeypatch.setenv("COMPAT_TEST_KEY", "dummy-valid-token")

    secret = "BBB_TOP_SECRET_PATIENT_776655"
    mem_entry = add_memory("private", "patient_id", secret, project_id="global")
    captured_payload: Dict[str, Any] = {}

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None, json=None):
            captured_payload["url"] = url
            captured_payload["json"] = json
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "choices": [{"message": {"content": "收到多轮上下文回复"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }
            return resp

    try:
        adapter = DoctorsAdapter()
        with patch("kernel.doctors_adapter.httpx.AsyncClient", FakeClient):
            res = asyncio.run(
                adapter.call_cloud_node(
                    node_id="compat_mem_test",
                    prompt="第三轮问题",
                    system_prompt="你是助手",
                    settings=KernelSettings(),
                    history_messages=[
                        {"role": "user", "content": f"第一轮提到 {secret}"},
                        {"role": "assistant", "content": "第一轮回答"},
                        {"role": "user", "content": "第二轮问题"},
                        {"role": "assistant", "content": "第二轮回答"},
                    ],
                )
            )
        assert res.ok is True
        msgs = captured_payload["json"]["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
        assert msgs[-1]["content"] == "第三轮问题"
        # BBB redline: private secret from history MUST be redacted before leaving process
        assert secret not in json.dumps(msgs, ensure_ascii=False)
        assert "[BBB_REDACTED]" in msgs[1]["content"]
    finally:
        delete_memory("private", mem_entry["id"])


def test_fastapi_stream_session_endpoints_and_frontend_html_wiring(tmp_path, monkeypatch):
    """Verify /api/stream with session_id across 4 rounds -> diagnostic shows 3 rounds loaded,
    /api/sessions CRUD works, and static/index.html wires session_id + 新建对话 + 突触体检 badge."""
    isolated_store = SessionMemoryStore(db_path=tmp_path / "api_sessions.db")
    monkeypatch.setattr(studio_app, "session_store", isolated_store)
    monkeypatch.setattr(studio_app.router_engine, "sessions", isolated_store)

    client = TestClient(studio_app.app)
    sid = "sess-api-test-01"

    # Run 4 turns on the same session_id; turn 4 must report "已载入历史记忆：3 轮"
    last_diag = None
    for turn in range(1, 5):
        resp = client.post(
            "/api/stream",
            json={"prompt": f"你好，这是第{turn}轮", "mode": "chat", "session_id": sid},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        diag = next(e["data"] for e in events if e["event"] == "diagnostic")
        assert diag["history_turns_loaded"] == turn - 1
        assert f"已载入历史记忆：{turn - 1} 轮" in diag["working_memory_label"]
        last_diag = diag

    assert last_diag is not None
    assert "已载入历史记忆：3 轮" in last_diag["working_memory_label"]

    # Sessions REST API checks
    listed = client.get("/api/sessions").json()
    assert any(s["session_id"] == sid and s["turn_count"] == 4 for s in listed)

    detail = client.get(f"/api/sessions/{sid}").json()
    assert detail["turn_count"] == 4
    assert len(detail["turns"]) == 4

    renamed = client.put(f"/api/sessions/{sid}", json={"title": "工作记忆验证会话"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "工作记忆验证会话"

    boot = client.get("/api/bootstrap").json()
    assert any(s["session_id"] == sid for s in boot["sessions"])

    deleted = client.delete(f"/api/sessions/{sid}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

    # Frontend HTML checks: session_id binding, 新建对话 button, workingMemoryBadge
    html = (Path(studio_app.STATIC_DIR) / "index.html").read_text(encoding="utf-8")
    assert "createSessionId" in html
    assert "session_id: activeSessionId" in html
    assert "新建对话" in html
    assert "workingMemoryBadge" in html
    assert "已载入历史记忆" in html
