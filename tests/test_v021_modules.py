"""Unit & integration tests for Helix • Luma v0.2.1 upgrades.

Covers:
1. Morning fixes: MLX 90s timeout + trust_env=False, clean cloud prompts (zero internal jargon).
2. Multi-tag role_tags registry lookup (orchestrator, propagator, medical_worker, worker).
3. Dynamic 2x2 organization primitives: BLIND_PARALLEL true concurrency + view isolation,
   plan_dynamic_formation JSON parsing & graceful fallback.
4. Pain-driven preference evolution: /api/evolution/pain-feedback -> Playbook + DPO JSONL + Active Playbook RAG.
5. Dual-Track Extension Bus: ui_theme hot CSS toggle, external_tool sensitive permission 403 guardrail & human approval.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import time
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

os.environ["HELIX_LUMA_SKIP_AUTO_RESUME"] = "1"

import studio_app
from kernel import evolution, orchestrator, registry, router
from kernel.config import KernelSettings
from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
from kernel.extensions import ExtensionBus


def test_mlx_proxy_bypass_and_90s_timeout():
    """probe_mlx and call_local_mlx must enforce trust_env=False and 90s inference timeout."""
    adapter = DoctorsAdapter()
    settings = KernelSettings()
    captured_kwargs: List[Dict[str, Any]] = []

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            captured_kwargs.append(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"data": [{"id": "gemma-4-12B-it-4bit"}]}
            return resp

        async def post(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
            return resp

    with patch("kernel.doctors_adapter.httpx.AsyncClient", FakeAsyncClient):
        asyncio.run(adapter.probe_mlx(settings.mlx_base_url))
        res = asyncio.run(adapter.call_local_mlx("hello", "sys", settings))

    assert res.ok is True
    assert len(captured_kwargs) >= 2
    assert all(kw.get("trust_env") is False for kw in captured_kwargs)
    assert captured_kwargs[-1].get("timeout", 0) >= 90.0


def test_cloud_prompts_free_of_internal_jargon():
    """Cloud router prompts must not leak BBB/单载玻片/¥0.05 internal architecture jargon."""
    src = inspect.getsource(router.SwarmRouter)
    for banned in ("单载玻片交付", "BBB 隔离", "¥0.050 预算"):
        assert banned not in src


def test_multitag_role_registry_lookup(tmp_path, monkeypatch):
    """local_mlx has orchestrator/propagator/worker; medgemma has medical_worker/worker."""
    reg_file = tmp_path / "models_registry.json"
    monkeypatch.setattr(registry, "REGISTRY_PATH", reg_file)
    registry.ensure_registry_file()

    orch = registry.find_nodes_by_role("orchestrator")
    prop = registry.find_nodes_by_role("propagator")
    med = registry.find_nodes_by_role("medical_worker")
    workers = registry.find_nodes_by_role("worker")

    assert any(n.id == "local_mlx" and "gemma-4" in n.model_id for n in orch)
    assert any(n.id == "local_mlx" for n in prop)
    assert any(n.id == "medgemma" for n in med)
    assert any(n.id == "local_mlx" for n in workers)
    assert any(n.id == "medgemma" for n in workers)


def test_blind_parallel_true_concurrency_and_view_isolation():
    """BLIND_PARALLEL must run nodes concurrently via asyncio.gather with isolated prompts."""
    seen_prompts: Dict[str, str] = {}

    async def fake_cloud(node_id, prompt, system_prompt, settings, max_tokens=1600):
        seen_prompts[node_id] = prompt
        await asyncio.sleep(0.15)
        return NodeCallResult(
            node_id=node_id,
            content=f"SECRET_OUTPUT_FROM_{node_id}",
            latency_ms=150,
            cost_cny=0.001,
            ok=True,
        )

    fake_adapter = MagicMock()
    fake_adapter.call_cloud_node = fake_cloud
    settings = KernelSettings()

    t0 = time.perf_counter()
    results = asyncio.run(
        orchestrator.run_blind_parallel(
            node_ids=["deepseek", "kimi", "mimo"],
            prompt="分析负反馈机制",
            system_prompt="你是专家",
            adapter=fake_adapter,
            settings=settings,
        )
    )
    elapsed = time.perf_counter() - t0

    assert len(results) == 3
    # 3 x 0.15s sequentially would be >= 0.45s; parallel should complete well under 0.35s
    assert elapsed < 0.35, f"Expected parallel execution, took {elapsed:.3f}s"
    # Strict view isolation: no node's prompt contains another node's output
    for nid, p in seen_prompts.items():
        for other in ("deepseek", "kimi", "mimo"):
            assert f"SECRET_OUTPUT_FROM_{other}" not in p


def test_dynamic_formation_planning_and_fallback():
    """plan_dynamic_formation parses valid JSON steps and falls back cleanly when offline/malformed."""
    settings = KernelSettings()

    # Case 1: valid 2-step JSON
    valid_adapter = MagicMock()
    valid_adapter.call_local_mlx = AsyncMock(
        return_value=NodeCallResult(
            node_id="local_mlx",
            content='{"steps": [{"primitive": "BLIND_PARALLEL", "nodes": ["deepseek", "kimi"], "goal": "并发推演"}, {"primitive": "ADVERSARIAL_CRITIQUE", "nodes": ["mimo"], "goal": "严苛审稿"}]}',
            latency_ms=120,
            cost_cny=0.0,
            ok=True,
        )
    )
    plan = asyncio.run(
        orchestrator.plan_dynamic_formation(
            adapter=valid_adapter,
            prompt="对比 SGLT2i 与 GLP-1RA",
            available_cloud_nodes=["deepseek", "kimi", "mimo"],
            playbook_hints=[],
            settings=settings,
        )
    )
    assert plan["source"].startswith("orchestrator")
    assert len(plan["steps"]) == 2
    assert plan["steps"][0]["primitive"] == "BLIND_PARALLEL"
    assert plan["steps"][1]["primitive"] == "ADVERSARIAL_CRITIQUE"

    # Case 2: malformed JSON -> graceful fallback to BLIND_PARALLEL
    bad_adapter = MagicMock()
    bad_adapter.call_local_mlx = AsyncMock(
        return_value=NodeCallResult(
            node_id="local_mlx",
            content="not-json-at-all",
            latency_ms=80,
            cost_cny=0.0,
            ok=True,
        )
    )
    fallback = asyncio.run(
        orchestrator.plan_dynamic_formation(
            adapter=bad_adapter,
            prompt="对比两种术式",
            available_cloud_nodes=["deepseek", "kimi"],
            playbook_hints=[],
            settings=settings,
        )
    )
    assert fallback["source"] == "fallback"
    assert fallback["steps"][0]["primitive"] == "BLIND_PARALLEL"


def test_pain_feedback_dual_track_and_playbook_rag(tmp_path, monkeypatch):
    """Submitting pain feedback writes Playbook + DPO JSONL and enables Active Playbook RAG."""
    monkeypatch.setattr(evolution, "PLAYBOOK_PATH", tmp_path / "orchestration_playbook.jsonl")
    monkeypatch.setattr(evolution, "DPO_PREFS_PATH", tmp_path / "dpo_preferences.jsonl")
    monkeypatch.setattr(evolution, "ERROR_KB_PATH", tmp_path / "error_kb.jsonl")
    monkeypatch.setattr(evolution, "ROUTING_WEIGHTS_PATH", tmp_path / "routing_weights.json")

    with patch.object(
        studio_app.adapter,
        "call_local_mlx",
        AsyncMock(
            return_value=NodeCallResult(
                node_id="local_mlx",
                content="先核对上下游因果方向，再用 ADVERSARIAL_CRITIQUE 检查反向因果。",
                latency_ms=95,
                cost_cny=0.0,
                ok=True,
                model_used="gemma-4-12B-it-4bit",
            )
        ),
    ):
        client = TestClient(studio_app.app)
        resp = client.post(
            "/api/evolution/pain-feedback",
            json={
                "prompt": "解释心衰中肾素-血管紧张素系统的负反馈机制",
                "rejected_output": "肾素抑制血管紧张素生成导致血压下降。",
                "pain_reason": "机制因果说反了",
                "formation": [{"primitive": "BLIND_PARALLEL", "nodes": ["deepseek", "kimi"]}],
                "project_id": "global",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["saved"] is True
    assert body["playbook_count"] == 1
    assert body["dpo_count"] == 1

    dpo_items = evolution.list_dpo_preferences(limit=10)
    assert len(dpo_items) == 1
    assert dpo_items[0]["prompt"].startswith("解释心衰")
    assert "肾素抑制" in dpo_items[0]["rejected"]
    assert "机制因果说反了" in dpo_items[0]["critique_and_expected"]

    hints = evolution.retrieve_playbook_hints("心衰 肾素 负反馈 机制", k=2)
    assert len(hints) >= 1
    assert "因果" in (hints[0].get("improved_strategy", "") + hints[0].get("failure_reason", ""))


def test_dual_track_extension_bus_theme_and_permission_guardrail(tmp_path, monkeypatch):
    """Track B ui_theme hot-loads CSS; external_tool with sensitive permissions requires human approval."""
    ext_root = tmp_path / "extensions"
    bus = ExtensionBus(extensions_dir=ext_root)
    monkeypatch.setattr(studio_app, "extension_bus", bus)

    # 1. Import & enable ui_theme
    bus.import_extension(
        manifest_data={
            "id": "cobalt_test",
            "name": "Cobalt Test Skin",
            "type": "ui_theme",
            "entry": "theme.css",
            "permissions": ["ui_css"],
            "enabled": False,
        },
        entry_content=":root { --emerald: #38BDF8; }",
    )
    client = TestClient(studio_app.app)
    toggle_resp = client.post("/api/extensions/cobalt_test/toggle", json={"enabled": True})
    assert toggle_resp.status_code == 200
    assert "--emerald: #38BDF8" in toggle_resp.json()["active_theme_css"]

    # 2. Import external_tool with sensitive permission `system_control`
    bus.import_extension(
        manifest_data={
            "id": "desktop_agent_demo",
            "name": "Desktop Agent Demo",
            "type": "external_tool",
            "entry": "run.py",
            "permissions": ["system_control"],
            "enabled": True,
        },
        entry_content="import json, sys\nprint(json.dumps({'ok': True, 'msg': 'ran'}))",
    )

    # Without human_approved -> MUST return 403 requires_approval
    blocked = client.post("/api/extensions/desktop_agent_demo/run", json={"payload": {}, "human_approved": False})
    assert blocked.status_code == 403
    detail = blocked.json()["detail"]
    assert detail["requires_approval"] is True
    assert "system_control" in detail["permissions"]

    # With human_approved=True -> executes cleanly
    allowed = client.post("/api/extensions/desktop_agent_demo/run", json={"payload": {}, "human_approved": True})
    assert allowed.status_code == 200
    assert allowed.json()["returncode"] == 0
    assert "ran" in allowed.json()["stdout"]
