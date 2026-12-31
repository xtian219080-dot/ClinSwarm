"""Automated Redline Self-Checks for Helix • Luma (ClinSwarm Studio v0.1).

Verifies:
1. BBB Isolation: `mem_private.json` secrets NEVER leak into cloud payloads.
2. Hard Budget Fuse: `BUDGET_LIMIT` immediately trips and blocks further cloud calls.
3. Evolution Sovereignty: creating proposals NEVER mutates `rules.json` until human approval;
   frozen mode blocks approval; time-machine rollback restores exact prior generation.
4. Plugin Loader & FastAPI/SSE Smoke Test.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernel.config import KernelSettings, load_settings, save_settings
from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
from kernel.evolution import (
    EvolutionFrozenError,
    approve_proposal,
    create_proposal,
    get_rules,
    harvest_teaching_case,
    list_teaching_cases,
    rollback_generation,
)
from kernel.memory import (
    BBBViolationError,
    add_memory,
    assert_cloud_payload_clean,
    build_cloud_context,
    delete_memory,
    sanitize_for_cloud,
)
from kernel.plugin_loader import PluginRegistry
from kernel.router import BudgetFuseTripped, SwarmRouter
from studio_app import app


def test_bbb_private_memory_never_leaks_to_cloud():
    secret_token = "SUPER_PRIVATE_CLINICAL_ID_998877"
    entry = add_memory("private", "patient_secret", secret_token, project_id="global")
    try:
        # 1. Cloud context must NEVER include mem_private.json
        ctx = build_cloud_context("global")
        assert secret_token not in ctx

        # 2. Outbound cloud prompt containing private content must be scrubbed
        sanitized, count = sanitize_for_cloud(f"请分析 {secret_token} 的方案")
        assert count >= 1
        assert secret_token not in sanitized
        assert "[BBB_REDACTED]" in sanitized

        # 3. Hard assertion fails closed if raw secret is passed
        with pytest.raises(BBBViolationError):
            assert_cloud_payload_clean(f"raw leak {secret_token}")
    finally:
        delete_memory("private", entry["id"])


def test_budget_hard_fuse_trips_immediately():
    adapter = DoctorsAdapter()
    registry = PluginRegistry()
    router = SwarmRouter(adapter=adapter, plugins=registry)

    # Direct hard fuse gate check
    with pytest.raises(BudgetFuseTripped):
        router.check_budget_fuse(spent_cny=0.05, limit_cny=0.05)

    # Streaming task with tight budget (¥0.001) must emit `fuse_tripped` & coral ECG alarm
    async def _run():
        events = []
        tight = KernelSettings(budget_limit_cny=0.001)

        # Monkeypatch adapter cloud call to return ¥0.002 cost
        async def fake_cloud(node_id, prompt, system_prompt, settings, timeout_sec=None):
            return NodeCallResult(
                node_id=node_id,
                content="expensive output",
                latency_ms=120,
                cost_cny=0.002,
                ok=True,
                tokens_est=800,
            )

        adapter.call_cloud_node = fake_cloud  # type: ignore[method-assign]
        async for ev in router.stream_task("测试预算熔断", mode="swarm", settings_override=tight):
            events.append(ev)
        return events

    events = asyncio.run(_run())
    ev_names = [e["event"] for e in events]
    assert "fuse_tripped" in ev_names
    alarm_ecgs = [e["data"] for e in events if e["event"] == "ecg_state" and e["data"].get("color") == "coral"]
    assert len(alarm_ecgs) >= 1


def test_evolution_sovereignty_and_rollback():
    orig_settings = load_settings()
    orig_rules = get_rules()
    orig_gen = int(orig_rules["generation"])

    try:
        # 1. Creating a proposal MUST NOT mutate rules.json
        prop = create_proposal(
            title="测试修剪 kimi",
            rationale="单元测试验证人类主权闸门",
            patch={"prune_node": "kimi"},
            source="system_diagnostic",
        )
        assert prop["status"] == "pending"
        assert "kimi" not in get_rules().get("pruned_nodes", [])
        assert int(get_rules()["generation"]) == orig_gen

        # 2. Frozen mode blocks approval
        frozen_settings = orig_settings.model_copy(update={"evolution_mode": "frozen"})
        save_settings(frozen_settings)
        with pytest.raises(EvolutionFrozenError):
            approve_proposal(prop["id"])

        # 3. Human approval mode allows explicit sign-off -> advances generation
        save_settings(orig_settings.model_copy(update={"evolution_mode": "human_approval"}))
        approved = approve_proposal(prop["id"])
        assert approved["rules"]["generation"] == orig_gen + 1
        assert "kimi" in approved["rules"]["pruned_nodes"]

        # 4. 1-click Time Machine rollback restores original generation
        restored = rollback_generation(orig_gen)
        assert int(restored["generation"]) == orig_gen
        assert "kimi" not in restored.get("pruned_nodes", [])
    finally:
        save_settings(orig_settings)


def test_plugins_and_fastapi_smoke():
    registry = PluginRegistry()
    ids = {p["id"] for p in registry.list_plugins()}
    assert "contract_coder" in ids
    assert "bbb_memory" in ids

    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Helix • Luma" in r_home.text

    r_boot = client.get("/api/bootstrap")
    assert r_boot.status_code == 200
    body = r_boot.json()
    assert body["app"] == "Helix • Luma"
    assert len(body["plugins"]) >= 2

    # Teaching casebook harvest check
    before = len(list_teaching_cases(limit=500))
    harvest_teaching_case("测试问题", "测试提纯回答", physician_note="单元测试")
    after = len(list_teaching_cases(limit=500))
    assert after == before + 1


def test_call_doctor_tuple_unpacking():
    adapter = DoctorsAdapter()

    def fake_call_doctor(model_name, prompt, system=""):
        return (
            True,
            "纯净的临床分析正文内容",
            {"prompt_tokens": 300, "completion_tokens": 200, "total_tokens": 500},
        )

    adapter._call_doctor_fn = fake_call_doctor
    adapter._doctors_loaded = True

    res = asyncio.run(
        adapter.call_cloud_node(
            node_id="deepseek",
            prompt="测试提问",
            system_prompt="系统提示",
            settings=KernelSettings(),
        )
    )
    assert res.ok is True
    assert res.content == "纯净的临床分析正文内容"
    assert "prompt_tokens" not in res.content
    assert not res.content.startswith("(")
    assert res.tokens_est == 500
    assert res.cost_cny == round((500 / 1000.0) * 0.002, 6)

    # Also verify ok=False tuple marks result failed without leaking tuple into content
    def fake_fail_doctor(model_name, prompt, system=""):
        return (False, "API quota exceeded", {"total_tokens": 10})

    adapter._call_doctor_fn = fake_fail_doctor
    fail_res = asyncio.run(
        adapter.call_cloud_node(
            node_id="kimi",
            prompt="测试失败",
            system_prompt="系统提示",
            settings=KernelSettings(),
        )
    )
    assert fail_res.ok is False
    assert fail_res.content == ""
    assert fail_res.error == "API quota exceeded"


def test_mlx_auto_model_discovery(monkeypatch):
    import httpx

    adapter = DoctorsAdapter()
    captured = {}

    async def fake_probe(base_url):
        return {"online": True, "latency_ms": 8, "models": ["mlx-community/medgemma-4b-it-4bit"], "message": "ok"}

    class FakeResp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self):
            return {
                "choices": [{"message": {"content": "【MedGemma 锁定契约】测试通过"}}],
                "usage": {"total_tokens": 88},
            }

    class FakeClient:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def post(self, url, json):
            captured["url"] = url
            captured["model"] = json["model"]
            return FakeResp()

    monkeypatch.setattr(adapter, "probe_mlx", fake_probe)
    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)

    res = asyncio.run(adapter.call_local_mlx("测试契约", "系统", KernelSettings()))
    assert res.ok is True
    assert captured["model"] == "mlx-community/medgemma-4b-it-4bit"
    assert res.content == "【MedGemma 锁定契约】测试通过"
    assert res.tokens_est == 88


def test_project_edit_and_delete():
    client = TestClient(app)
    created = client.post("/api/projects", json={"name": "临时舱", "contract": "旧契约", "plugins": ["bbb_memory"]}).json()
    pid = created["id"]

    updated = client.put(
        f"/api/projects/{pid}",
        json={"name": "升级实验舱", "contract": "新契约边界", "plugins": ["contract_coder", "bbb_memory"]},
    )
    assert updated.status_code == 200
    assert updated.json()["name"] == "升级实验舱"
    assert updated.json()["contract"] == "新契约边界"
    assert updated.json()["plugins"] == ["contract_coder", "bbb_memory"]

    # Global project cannot be deleted
    assert client.delete("/api/projects/global").status_code == 400

    # Custom project can be deleted
    assert client.delete(f"/api/projects/{pid}").status_code == 200


