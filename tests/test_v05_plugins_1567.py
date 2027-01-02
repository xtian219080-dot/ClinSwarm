"""End-to-end unit tests for Kanade v0.5 Kernel Plugins (#1, #5, #6, #7)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from kernel.plugin_loader import PluginRegistry
from plugins.budget_metronome.engine import BudgetMetronomeEngine
from plugins.mcp_bridge.engine import MCPBridgeEngine
from plugins.privacy_shield.engine import PrivacyShieldEngine
from plugins.web_pubmed_verifier.engine import WebPubMedVerifierEngine, parse_arxiv_atom


def test_plugin_registry_loads_all_four_new_plugins():
    reg = PluginRegistry()
    ids = {p["id"] for p in reg.list_plugins()}
    assert "web_pubmed_verifier" in ids
    assert "budget_metronome" in ids
    assert "privacy_shield" in ids
    assert "mcp_bridge" in ids


def test_privacy_shield_redact_and_restore_roundtrip(tmp_path: Path):
    eng = PrivacyShieldEngine(config_path=tmp_path / "ps.json")
    eng.update_config({"custom_terms": ["协和医院"]})

    sample = (
        "患者张三在协和医院住院，住院号：ZY20260901，手机号13812345678，"
        "身份证110105199001011234，邮箱doc@hospital.org，密钥 sk-abc1234567890abcdef1234。"
    )
    redacted, rev_map, counts = eng.redact_text(sample)
    assert "张三" not in redacted
    assert "协和医院" not in redacted
    assert "ZY20260901" not in redacted
    assert "13812345678" not in redacted
    assert "110105199001011234" not in redacted
    assert "doc@hospital.org" not in redacted
    assert "sk-abc1234567890abcdef1234" not in redacted
    assert "[患者A]" in redacted
    assert "[病历号1]" in redacted
    assert "[手机号1]" in redacted
    assert sum(counts.values()) >= 7

    # Simulate cloud response referencing placeholders
    cloud_reply = "针对[患者A]（[病历号1]，来自[敏感词1]）的建议：请联系[手机号1]。"
    restored, restored_count = eng.restore_text(cloud_reply, rev_map)
    assert restored_count == 4
    assert "张三" in restored
    assert "ZY20260901" in restored
    assert "协和医院" in restored
    assert "13812345678" in restored


def test_budget_metronome_ledger_and_over_budget_downgrade(tmp_path: Path):
    eng = BudgetMetronomeEngine(ledger_path=tmp_path / "bm.json")
    eng.update_config({"daily_budget_cny": 1.0, "per_turn_budget_cny": 0.5, "auto_downgrade_on_over_budget": True})

    # Under budget: no downgrade
    r1 = eng.check_and_adjust_nodes(
        candidate_nodes=["cf_opus", "deepseek"],
        available_cloud_nodes=["cf_opus", "deepseek", "mistral"],
    )
    assert r1["nodes"] == ["cf_opus", "deepseek"]
    assert r1["ecg_notes"] == []

    # Record a turn exceeding daily cap
    eng.record_turn(
        {
            "turn_id": "t-1",
            "project_id": "proj_cardio",
            "rhythm_id": "rigorous",
            "spent_cny": 1.25,
            "total_ms": 4200,
            "node_metrics": [
                {"node_id": "cf_opus", "ok": True, "latency_ms": 4200, "cost_cny": 1.25, "tokens_est": 2400},
            ],
        }
    )

    dash = eng.get_dashboard()
    assert dash["budget_state"] == "over_budget"
    assert dash["today_cny"] >= 1.25
    assert dash["by_model"][0]["node_id"] == "cf_opus"

    # Over budget: expensive flagship is downgraded to economy cloud node
    r2 = eng.check_and_adjust_nodes(
        candidate_nodes=["cf_opus"],
        available_cloud_nodes=["cf_opus", "deepseek", "mistral"],
    )
    assert r2["nodes"] == ["deepseek"]
    assert len(r2["ecg_notes"]) == 1 and "预算节拍器自动降级" in r2["ecg_notes"][0]


def test_web_pubmed_verifier_trigger_and_arxiv_parser(tmp_path: Path):
    eng = WebPubMedVerifierEngine(config_path=tmp_path / "ev.json")
    assert eng.should_trigger("高钾血症急救指南和葡萄糖酸钙剂量是什么？") is True
    assert eng.should_trigger("你好") is False

    sample_atom = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2501.00001v1</id>
        <published>2026-03-10T00:00:00Z</published>
        <title>Clinical Multi-Agent Verification Benchmarks</title>
        <summary>Evaluates hallucination reduction via PubMed grounding.</summary>
        <author><name>Jane Doe</name></author>
      </entry>
    </feed>"""
    parsed = parse_arxiv_atom(sample_atom, limit=3)
    assert len(parsed) == 1
    assert parsed[0]["source"] == "arXiv"
    assert "Clinical Multi-Agent Verification Benchmarks" in parsed[0]["title"]
    ev_block = eng.format_evidence_block("multi-agent", parsed)
    assert "[1]" in ev_block and "http://arxiv.org/abs/2501.00001v1" in ev_block


def test_mcp_bridge_server_registry_and_approval_policy(tmp_path: Path):
    eng = MCPBridgeEngine(config_path=tmp_path / "mcp.json")
    srv = eng.upsert_server(
        {
            "name": "Zotero Local",
            "transport": "http",
            "url": "http://127.0.0.1:9999/mcp",
        }
    )
    assert srv["id"] == "zotero_local"
    assert eng.get_status()["server_count"] == 1

    # Policy require_approval blocks unapproved call
    res = asyncio.run(eng.call_tool("zotero_local", "delete_item", {"id": 1}, approved=False))
    assert res["ok"] is False
    assert res.get("needs_approval") is True

    # Delete server cleanly
    assert eng.delete_server("zotero_local") is True
    assert eng.get_status()["server_count"] == 0


def test_studio_app_rest_endpoints_for_plugins_1567():
    import studio_app

    client = TestClient(studio_app.app)

    r1 = client.get("/api/plugins/web_pubmed_verifier/status")
    assert r1.status_code == 200 and "config" in r1.json()

    r5 = client.get("/api/plugins/budget_metronome/dashboard")
    assert r5.status_code == 200 and "daily_budget_cny" in r5.json()

    r6 = client.post(
        "/api/plugins/privacy_shield/preview",
        json={"text": "患者李四，手机13900139000，病历号MRN889900"},
    )
    assert r6.status_code == 200
    body6 = r6.json()
    assert "李四" not in body6["redacted"]
    assert "13900139000" not in body6["redacted"]
    assert "李四" in body6["restored"]

    r7 = client.get("/api/plugins/mcp_bridge/status")
    assert r7.status_code == 200 and "approval_policy" in r7.json()


def test_immediate_node_swap_endpoint():
    import studio_app

    client = TestClient(studio_app.app)
    resp = client.post("/api/nodes/swap", json={"from_node": "mistral", "to_node": "cf_astra"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["settings"]["node_modes"]["cf_astra"] == "active"
    assert body["settings"]["enabled_nodes"]["cf_astra"] is True
    assert body["settings"]["node_modes"]["mistral"] == "standby"
    assert body["settings"]["enabled_nodes"]["mistral"] is False
    assert body["rules"]["node_replacements"]["mistral"] == "cf_astra"

