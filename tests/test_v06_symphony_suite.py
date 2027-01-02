"""End-to-end unit tests for Kanade v0.6 Symphony Upgrade:
- Notebook full-text & page-number retrieval
- Persona Aria (project & conversation custom personas)
- Score Branch & Context Scalpel (fork/switch/merge/mute)
- Skydive & Fogg Studio (adjustable timers, Fogg items, Apple Calendar .ics, QQMusic & Notes endpoints)
- Cloud Launchpad (HTML extraction/wrapping & REST API)
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from kernel.plugin_loader import PluginRegistry
from plugins.cloud_launchpad.engine import extract_or_wrap_html
from plugins.persona_aria.engine import PersonaAriaEngine
from plugins.score_branch.engine import ScoreBranchEngine
from plugins.skydive_fogg.engine import SkydiveFoggEngine


def test_v06_plugins_registered():
    reg = PluginRegistry()
    ids = {p["id"] for p in reg.list_plugins()}
    assert "persona_aria" in ids
    assert "score_branch" in ids
    assert "skydive_fogg" in ids
    assert "cloud_launchpad" in ids


def test_persona_aria_three_tier_inheritance(tmp_path: Path):
    eng = PersonaAriaEngine(config_path=tmp_path / "pa.json")
    # Default -> kanade_classic
    assert eng.resolve_effective_persona(project_id="exam", session_id="s1")["id"] == "kanade_classic"

    # Project binding -> strict_teacher
    eng.bind_project("exam", persona_id="strict_teacher")
    eff_proj = eng.resolve_effective_persona(project_id="exam", session_id="s1")
    assert eff_proj["scope"] == "project"
    assert eff_proj["id"] == "strict_teacher"

    # Conversation custom override -> wins over project
    eng.bind_conversation("s1", custom_name="高数魔鬼教练", custom_prompt="每题必须让我自己先推一步。")
    eff_conv = eng.resolve_effective_persona(project_id="exam", session_id="s1")
    assert eff_conv["scope"] == "conversation"
    assert eff_conv["name"] == "高数魔鬼教练"
    assert "先推一步" in eff_conv["prompt"]


def test_score_branch_fork_switch_merge_and_scalpel(tmp_path: Path):
    eng = ScoreBranchEngine(store_path=tmp_path / "sb.json")
    turns = [
        {"user_message": "讲一下细胞凋亡", "assistant_answer": "细胞凋亡是程序性死亡。"},
        {"user_message": "贴了300行报错日志", "assistant_answer": "已修复。"},
    ]
    st = eng.fork_branch(session_id="s_test", fork_turn_index=1, current_turns=turns, label="分支B")
    assert len(st["branches"]) == 2
    assert len(st["active_turns"]) == 1

    # Mute turn 1 (the noisy log turn)
    eng.set_turn_scalpel(session_id="s_test", turn_index=1, state="muted")
    history = [
        {"role": "user", "content": "q0"},
        {"role": "assistant", "content": "a0"},
        {"role": "user", "content": "noisy_log"},
        {"role": "assistant", "content": "fixed"},
    ]
    filtered, muted = eng.filter_history_for_cloud(session_id="s_test", history_messages=history)
    assert muted == 1
    assert len(filtered) == 2
    assert all(m["content"] != "noisy_log" for m in filtered)


def test_skydive_fogg_timers_and_ics_export(tmp_path: Path):
    eng = SkydiveFoggEngine(store_path=tmp_path / "sf.json")
    st = eng.update_config({"warmup_min": 1.5, "focus_min": 30.0})
    assert st["warmup_min"] == 1.5
    assert st["focus_min"] == 30.0

    eng.add_item(
        {
            "title": "基础化学期末考",
            "event_time": "2027-01-06 09:30",
            "location": "二教 107 · 19座",
            "tiny_step": "翻开错题本第1页",
            "checklist": "计算器 + 2B铅笔 + 校园卡",
        }
    )
    ics = eng.export_ics()
    assert "BEGIN:VCALENDAR" in ics
    assert "基础化学期末考" in ics
    assert "二教 107" in ics
    assert "TRIGGER:-PT20M" in ics


def test_cloud_launchpad_html_extractor():
    html_code, native = extract_or_wrap_html("测试", "结果如下：\n```html\n<!DOCTYPE html><html><body>Hi</body></html>\n```")
    assert native is True
    assert "<body>Hi</body>" in html_code

    wrapped, native2 = extract_or_wrap_html("笔记", "普通 Markdown 内容")
    assert native2 is False
    assert "Published via Kanade" in wrapped


def test_v06_rest_endpoints():
    import studio_app

    client = TestClient(studio_app.app)
    assert client.get("/api/plugins/persona_aria/status").status_code == 200
    assert client.get("/api/plugins/score_branch/session/demo").status_code == 200
    assert client.get("/api/plugins/skydive_fogg/status").status_code == 200
    assert client.get("/api/plugins/skydive_fogg/calendar.ics").status_code == 200
    assert client.get("/api/plugins/skydive_fogg/qqmusic/now-playing").status_code == 200
    assert client.get("/api/plugins/cloud_launchpad/status").status_code == 200
