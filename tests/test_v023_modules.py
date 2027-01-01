"""v0.2.3 Comprehensive Verification Suite:
1. Free Hybrid 1~4 Layer DAG + First-Class `LOCAL_DISTILL` Synthesis
2. Immediate Physician Orders (`standing` vs `session`, 1-click stop, real router enforcement, brain specialization harvest)
3. Consultative Order Dialog (`医嘱共商`) + 5-Layer Cloud Consultation Security Guardrails + `local_only` hard block
4. Proposal Queue Hygiene (dedup, max 4 pending, cleared on decision, 15000ms slow-node threshold)
5. Multimodal Ingestion (PNG dimensions, DOCX xml extraction, text/markdown, video metadata, BBB sanitization on cloud)
6. Persistent Daily & Monthly Current Bills (`今日当前账单` / `本月当前账单`)
7. Frontend HTML Controls + Isolated Plugin Drop Zone Verification
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient

import studio_app
from kernel import billing, evolution, memory, multimodal, orchestrator, orders
from kernel.config import KernelSettings
from kernel.doctors_adapter import DoctorsAdapter, NodeCallResult
from kernel.plugin_loader import PluginRegistry
from kernel.router import SwarmRouter
from kernel.sessions import SessionMemoryStore


def _make_minimal_png(width: int = 32, height: int = 24) -> bytes:
    """Create a valid minimal PNG header + IHDR chunk for dimension probing tests."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    iend = struct.pack(">I", 0) + b"IEND" + b"\x00\x00\x00\x00"
    return sig + ihdr + iend


def _make_minimal_docx(paragraphs: List[str]) -> bytes:
    buf = io.BytesIO()
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))
    return buf.getvalue()


def test_hybrid_dag_with_local_distill_and_immediate_physician_orders(monkeypatch):
    """Verify:
    - Immediate standing & session physician orders work without approval queue.
    - `avoid_nodes` and `require_local_distill` actually govern SwarmRouter & planner.
    - 3-layer hybrid DAG ([local_mlx, deepseek] -> ADVERSARIAL_CRITIQUE -> LOCAL_DISTILL) executes cleanly.
    - Issued orders harvest samples into `data/brain_org_specialization.jsonl`.
    """
    orders.ensure_order_files()
    # Issue standing order requiring local distillation & avoiding kimi
    standing = orders.issue_physician_order(
        content="复杂分析把本地模型拉进并行层，避开 kimi，最后必须由本地模型做蒸馏收口",
        scope="standing",
        project_id="global",
    )
    try:
        assert standing["status"] == "active"
        assert standing["directives"]["require_local_distill"] is True
        assert standing["directives"]["include_local_in_parallel"] is True
        assert "kimi" in standing["directives"]["avoid_nodes"]
        assert orders.count_brain_specialization_samples() >= 1

        # Session-scoped order must be isolated to its own session_id
        sess_order = orders.issue_physician_order(
            content="本会话优先讨论模式",
            scope="session",
            session_id="sess-A",
        )
        active_a, dirs_a, _ = orders.merge_active_order_directives(project_id="global", session_id="sess-A")
        active_b, dirs_b, _ = orders.merge_active_order_directives(project_id="global", session_id="sess-B")
        assert any(o["id"] == sess_order["id"] for o in active_a)
        assert dirs_a["prefer_discussion"] is True
        assert all(o["id"] != sess_order["id"] for o in active_b)

        # Mock adapter for 3-layer hybrid DAG execution with LOCAL_DISTILL
        adapter = DoctorsAdapter()
        called_cloud: List[str] = []
        called_local_prompts: List[str] = []

        async def fake_local_mlx(prompt, system_prompt, settings, max_tokens=1024, node_id="local_mlx", **kwargs):
            called_local_prompts.append(system_prompt)
            if "动态编排指挥官" in system_prompt:
                plan = {
                    "rationale": "本地+云端混合盲跑 -> 对抗挑刺 -> 本地蒸馏收口",
                    "steps": [
                        {"primitive": "BLIND_PARALLEL", "parallel_mode": "isolated", "nodes": ["local_mlx", "deepseek"], "goal": "本地+云端并发"},
                        {"primitive": "ADVERSARIAL_CRITIQUE", "nodes": ["mimo"], "goal": "对抗挑刺"},
                        {"primitive": "LOCAL_DISTILL", "nodes": ["local_mlx"], "goal": "本地零成本蒸馏提纯"},
                    ],
                }
                return NodeCallResult(node_id=node_id, content=json.dumps(plan, ensure_ascii=False), latency_ms=25, cost_cny=0.0, ok=True)
            if "LOCAL_DISTILL" in system_prompt:
                return NodeCallResult(
                    node_id=node_id,
                    content="【本地蒸馏最终结论】综合本地与云端证据，建议先控制混杂因素再分层回归。",
                    latency_ms=30,
                    cost_cny=0.0,
                    ok=True,
                )
            return NodeCallResult(node_id=node_id, content="本地初步分析观点：需核查基线均衡性。", latency_ms=20, cost_cny=0.0, ok=True)

        async def fake_cloud_node(node_id, prompt, system_prompt, settings, **kwargs):
            called_cloud.append(node_id)
            return NodeCallResult(
                node_id=node_id,
                content=f"[{node_id}] 专业分析：建议采用 propensity score matching 并警惕混杂偏倚。",
                latency_ms=40,
                cost_cny=0.0012,
                ok=True,
                tokens_est=150,
            )

        monkeypatch.setattr(adapter, "call_local_mlx", fake_local_mlx)
        monkeypatch.setattr(adapter, "call_cloud_node", fake_cloud_node)

        router = SwarmRouter(adapter=adapter, plugins=PluginRegistry(), sessions=SessionMemoryStore())
        settings = KernelSettings(
            budget_limit_cny=0.05,
            enabled_nodes={"local_mlx": True, "deepseek": True, "mimo": True, "kimi": True},
        )

        async def _run():
            events = []
            async for ev in router.stream_task(
                prompt="请对比队列研究与病例对照研究中的混杂偏倚控制架构方案",
                mode="swarm",
                project_id="global",
                session_id="sess-B",
                settings_override=settings,
            ):
                events.append(ev)
            return events

        events = asyncio.run(_run())
        assert "kimi" not in called_cloud  # Standing order `avoid_nodes: ["kimi"]` enforced!
        final_ev = next(e["data"] for e in events if e["event"] == "final_artifact")
        prims = [s["primitive"] for s in final_ev["formation"]]
        assert prims == ["BLIND_PARALLEL", "ADVERSARIAL_CRITIQUE", "LOCAL_DISTILL"]
        assert "本地蒸馏最终结论" in final_ev["markdown"]
        assert final_ev["active_orders_count"] >= 1
    finally:
        orders.stop_physician_order(standing["id"])
        for o in orders.list_physician_orders(active_only=True):
            if o.get("session_id") == "sess-A":
                orders.stop_physician_order(o["id"])

    remaining = orders.list_physician_orders(active_only=True)
    assert all(o["id"] != standing["id"] for o in remaining)


def test_consultative_order_dialog_and_five_layer_cloud_security_guardrails(monkeypatch):
    """Verify:
    1. Default consultation is 100% local offline (zero cloud calls).
    2. Opt-in cloud advisor strictly scrubs private memory fingerprints, API keys, local paths,
       localhost URLs, env var names, and internal jargon, and returns `cloud_security_audit`.
    3. `local_only_locked=True` physically blocks cloud advisor even when `consult_cloud=True`.
    """
    memory.ensure_memory_files()
    secret_marker = "PATIENT_MRN_998877_PRIVATE_TOKEN"
    memory.add_memory(track="private", key="secret_patient", content=secret_marker)

    adapter = DoctorsAdapter()
    captured_cloud_prompts: List[str] = []

    async def fake_local_mlx(prompt, system_prompt, settings, **kwargs):
        reply_obj = {
            "reply": "结合当前节点表现，建议将本地 Gemma 4 加入并行盲跑层，并在末层启用 LOCAL_DISTILL。",
            "draft_order": {
                "content": "复杂医学分析把本地模型拉入并行层，末层由本地蒸馏收口",
                "recommended_scope": "standing",
            },
        }
        return NodeCallResult(node_id="local_mlx", content=json.dumps(reply_obj, ensure_ascii=False), latency_ms=22, cost_cny=0.0, ok=True)

    async def fake_cloud_node(node_id, prompt, system_prompt, settings, **kwargs):
        captured_cloud_prompts.append(prompt)
        return NodeCallResult(
            node_id=node_id,
            content="建议采用两层拓扑：先本地+云端隔离并发，再本地模型蒸馏收口。",
            latency_ms=55,
            cost_cny=0.0008,
            ok=True,
            tokens_est=120,
        )

    monkeypatch.setattr(adapter, "call_local_mlx", fake_local_mlx)
    monkeypatch.setattr(adapter, "call_cloud_node", fake_cloud_node)
    settings = KernelSettings()

    # 1) Default: 100% local offline
    res_local = asyncio.run(
        orders.consult_on_physician_order(
            message="我想让简单任务都走本地省钱，你怎么看？",
            conversation=[],
            adapter=adapter,
            settings=settings,
            consult_cloud=False,
        )
    )
    assert res_local["cloud_security_audit"]["cloud_consulted"] is False
    assert len(captured_cloud_prompts) == 0
    assert res_local["draft_order"] and res_local["draft_order"]["content"]

    # 2) Opt-in cloud advisor with sensitive data in user message -> must ALL be scrubbed!
    dirty_msg = (
        f"请帮我优化阵型，顺便别泄露 {secret_marker}，"
        "密钥 sk-abcdef1234567890abcdef1234，路径 /Users/student/clin_data/secret.csv，"
        "本地端口 http://127.0.0.1:8080/v1，变量 DEEPSEEK_API_KEY，以及 单载玻片交付 BBB 隔离。"
    )
    res_cloud = asyncio.run(
        orders.consult_on_physician_order(
            message=dirty_msg,
            conversation=[],
            adapter=adapter,
            settings=settings,
            consult_cloud=True,
            cloud_advisor_node="deepseek",
            local_only_locked=False,
        )
    )
    assert len(captured_cloud_prompts) == 1
    sent = captured_cloud_prompts[0]
    assert secret_marker not in sent
    assert "sk-abcdef1234567890" not in sent
    assert "/Users/student/clin_data" not in sent
    assert "127.0.0.1:8080" not in sent
    assert "DEEPSEEK_API_KEY" not in sent
    assert "单载玻片交付" not in sent
    audit = res_cloud["cloud_security_audit"]
    assert audit["cloud_consulted"] is True
    assert audit["read_only_advisory"] is True
    assert audit["private_memory_excluded"] is True
    assert audit["total_redactions"] >= 5

    # 3) local_only_locked=True physically blocks cloud advisor!
    res_blocked = asyncio.run(
        orders.consult_on_physician_order(
            message="请云端参谋帮我看看",
            conversation=[],
            adapter=adapter,
            settings=settings,
            consult_cloud=True,
            cloud_advisor_node="deepseek",
            local_only_locked=True,
        )
    )
    assert res_blocked["cloud_security_audit"]["blocked_by_local_only"] is True
    assert len(captured_cloud_prompts) == 1  # No new cloud call!


def test_proposal_queue_dedup_max_four_pending_and_15s_slow_threshold():
    """Verify:
    - Default slow_node_threshold_ms is 15000ms (no false-positive 4.5s spam).
    - Pending proposal queue deduplicates identical patches & caps at 4 newest pending items.
    - Approved/rejected proposals immediately vanish from pending list.
    """
    assert evolution.DEFAULT_RULES["routing"]["slow_node_threshold_ms"] == 15000
    assert evolution.MAX_PENDING_PROPOSALS == 4

    # Create 6 distinct proposals -> only newest 4 remain pending
    created = []
    for i in range(6):
        p = evolution.create_proposal(
            title=f"测试提案 {i}",
            rationale=f"理由 {i}",
            patch={"synapse_weights": {f"contract->node_{i}": 0.5 + i * 0.05}},
        )
        created.append(p)

    pending = evolution.list_proposals(status="pending")
    assert len(pending) == 4
    pending_ids = [p["id"] for p in pending]
    assert created[5]["id"] in pending_ids
    assert created[0]["id"] not in pending_ids

    # Duplicate patch refreshes in-place without inflating count
    dup = evolution.create_proposal(
        title="测试提案 5 更新版",
        rationale="更新理由",
        patch={"synapse_weights": {"contract->node_5": 0.75}},
    )
    assert dup["id"] == created[5]["id"]
    assert len(evolution.list_proposals(status="pending")) == 4

    # Rejecting a pending proposal immediately removes it from pending list
    evolution.reject_proposal(dup["id"])
    after_reject = evolution.list_proposals(status="pending")
    assert all(p["id"] != dup["id"] for p in after_reject)


def test_multimodal_attachments_extraction_and_bbb_scrubbing(monkeypatch):
    """Verify image dimension probing, DOCX XML extraction, text extraction, and BBB safety."""
    multimodal.ensure_uploads_dir()
    memory.ensure_memory_files()
    secret_str = "SECRET_DOC_TOKEN_774411"
    memory.add_memory(track="private", key="doc_secret", content=secret_str)

    # 1) PNG image ingestion
    png_bytes = _make_minimal_png(64, 48)
    img_rec = multimodal.ingest_attachment("ecg_strip.png", png_bytes, "image/png")
    assert img_rec["kind"] == "image"
    assert img_rec["meta"]["width"] == 64
    assert img_rec["meta"]["height"] == 48
    assert img_rec["preview_data_url"].startswith("data:image/png;base64,")

    # 2) DOCX document ingestion
    docx_bytes = _make_minimal_docx(["临床试验方案摘要", f"内部备注含私密指纹 {secret_str}", "主要终点：30天全因死亡率"])
    doc_rec = multimodal.ingest_attachment("protocol.docx", docx_bytes)
    assert doc_rec["kind"] == "document"
    assert "临床试验方案摘要" in doc_rec["extracted_text"]
    assert "30天全因死亡率" in doc_rec["extracted_text"]

    # 3) FastAPI /api/attachments upload + delete + /api/stream integration
    client = TestClient(studio_app.app)
    resp = client.post(
        "/api/attachments",
        json={
            "filename": "notes.md",
            "content": "# 实验记录\n样本量 N=120，p=0.013",
            "mime_type": "text/markdown",
        },
    )
    assert resp.status_code == 200
    md_rec = resp.json()
    assert md_rec["kind"] == "document"
    assert "N=120" in md_rec["extracted_text"]

    # Verify BBB scrubs private fingerprint from DOCX before reaching cloud!
    adapter = DoctorsAdapter()
    captured_cloud_prompt = []

    async def fake_local_mlx(prompt, system_prompt, settings, **kwargs):
        if "多模态视觉理解" in system_prompt:
            return NodeCallResult(node_id="local_mlx", content="图像显示窦性心律，心率约72次/分。", latency_ms=15, cost_cny=0.0, ok=True)
        return NodeCallResult(node_id="local_mlx", content="契约锁定完成", latency_ms=10, cost_cny=0.0, ok=True)

    async def fake_cloud_node(node_id, prompt, system_prompt, settings, **kwargs):
        captured_cloud_prompt.append(prompt)
        return NodeCallResult(node_id=node_id, content="已结合附件文档与心电图摘要完成分析。", latency_ms=25, cost_cny=0.001, ok=True)

    monkeypatch.setattr(adapter, "call_local_mlx", fake_local_mlx)
    monkeypatch.setattr(adapter, "call_cloud_node", fake_cloud_node)

    router = SwarmRouter(adapter=adapter, plugins=PluginRegistry(), sessions=SessionMemoryStore())
    settings = KernelSettings(enabled_nodes={"local_mlx": True, "deepseek": True})

    async def _run():
        out = []
        async for ev in router.stream_task(
            prompt="请帮我总结这两个附件的关键指标",
            mode="chat",
            attachment_ids=[img_rec["id"], doc_rec["id"]],
            settings_override=settings,
        ):
            out.append(ev)
        return out

    evs = asyncio.run(_run())
    assert len(captured_cloud_prompt) == 1
    assert "30天全因死亡率" in captured_cloud_prompt[0]
    assert "窦性心律" in captured_cloud_prompt[0]
    assert secret_str not in captured_cloud_prompt[0]  # BBB scrubbed private token inside DOCX!
    run_start = next(e["data"] for e in evs if e["event"] == "run_start")
    assert run_start["attachments_count"] == 2

    # Clean delete endpoint
    del_resp = client.delete(f"/api/attachments/{md_rec['id']}")
    assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True


def test_daily_and_monthly_billing_summary_and_api():
    """Verify persistent Daily (`今日当前账单`) and Monthly (`本月当前账单`) aggregation."""
    billing.ensure_billing_file()
    billing.BILLING_LEDGER_PATH.write_text("", encoding="utf-8")

    # Seed records across today, earlier this month, and a prior month
    rows = [
        {"ts": 1.0, "date": "2026-12-31", "month": "2026-12", "node_id": "deepseek", "cost_cny": 0.0125, "tokens_est": 500, "source": "swarm:solo", "is_local": False},
        {"ts": 2.0, "date": "2026-12-31", "month": "2026-12", "node_id": "local_mlx", "cost_cny": 0.0, "tokens_est": 300, "source": "swarm:local_distill", "is_local": True},
        {"ts": 3.0, "date": "2026-12-15", "month": "2026-12", "node_id": "mimo", "cost_cny": 0.0200, "tokens_est": 800, "source": "swarm:blind_parallel", "is_local": False},
        {"ts": 4.0, "date": "2026-11-20", "month": "2026-11", "node_id": "kimi", "cost_cny": 0.5000, "tokens_est": 4000, "source": "swarm:solo", "is_local": False},
    ]
    with billing.BILLING_LEDGER_PATH.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    summary = billing.get_billing_summary(today_str="2026-12-31", month_str="2026-12")
    assert summary["today_cny"] == 0.0125
    assert summary["today_calls"] == 2
    assert summary["today_local_calls"] == 1
    assert summary["month_cny"] == 0.0325
    assert summary["month_calls"] == 3
    assert summary["month_by_node"]["deepseek"] == 0.0125
    assert summary["month_by_node"]["mimo"] == 0.02
    assert summary["all_time_cny"] == 0.5325

    client = TestClient(studio_app.app)
    api_res = client.get("/api/billing/summary")
    assert api_res.status_code == 200
    body = api_res.json()
    assert "today_cny" in body and "month_cny" in body


def test_v023_frontend_html_controls_and_isolated_plugin_drop():
    """Verify static/index.html ships all v0.2.3 UI controls and isolates plugin drop to workshop modal."""
    html = (Path(studio_app.STATIC_DIR) / "index.html").read_text(encoding="utf-8")
    for token in (
        "ClinSwarm v0.2.3",
        "orderConsultModal",
        "openOrderConsultBtn",
        "activeOrdersList",
        "consultCloudCheckbox",
        "consultSecurityAudit",
        "LOCAL_DISTILL",
        "composerAttachmentBar",
        "attachFileBtn",
        "chatAttachmentInput",
        "handleAttachFiles",
        "isPluginWorkshopOpen",
        "settingsBillingCard",
        "billTodayVal",
        "billMonthVal",
        "今日当前账单",
        "本月当前账单",
    ):
        assert token in html, f"Missing expected v0.2.3 UI token: {token}"


def test_multipart_upload_fallback_without_python_multipart_and_cjk_pdf(monkeypatch):
    """Regression test: uploading `《军事理论》知识点汇总（2026）.pdf` via multipart/form-data
    must succeed even when `python-multipart` is absent (no 500 Internal Server Error).
    """
    assert multimodal._safe_filename("《军事理论》知识点汇总（2026）.pdf") == "军事理论_知识点汇总_2026.pdf"
    assert multimodal._safe_filename("《》.pdf") == "attachment.pdf"
    assert multimodal._safe_filename("a" * 130 + ".pdf").endswith(".pdf")

    boundary = "----WebKitFormBoundaryClinSwarmTest123"
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n(Military Theory 2026) Tj\n%%EOF"
    raw_body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="《军事理论》知识点汇总（2026）.pdf"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
    ).encode("utf-8") + pdf_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    # 1) Direct stdlib parser verification (UTF-8 filename & RFC 5987 filename*)
    files, fields = studio_app._parse_multipart_body(
        f"multipart/form-data; boundary={boundary}", raw_body
    )
    assert "file" in files
    fname, mime, payload = files["file"]
    assert fname == "《军事理论》知识点汇总（2026）.pdf"
    assert mime == "application/pdf"
    assert payload == pdf_bytes
    assert fields == {}

    # 2) Simulate Starlette missing python-multipart (`AssertionError` in request.form())
    from starlette.requests import Request

    async def _broken_form(self, *args, **kwargs):
        raise AssertionError('The `python-multipart` library must be installed to use form parsing.')

    monkeypatch.setattr(Request, "form", _broken_form)

    async def _invoke_asgi():
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            return {"type": "http.disconnect"}

        messages: List[Dict[str, Any]] = []

        async def send(msg):
            messages.append(msg)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/attachments",
            "raw_path": b"/api/attachments",
            "query_string": b"",
            "headers": [
                (b"content-type", f"multipart/form-data; boundary={boundary}".encode("latin-1")),
                (b"content-length", str(len(raw_body)).encode("latin-1")),
            ],
        }
        await studio_app.app(scope, receive, send)
        return messages

    msgs = asyncio.run(_invoke_asgi())
    start_msg = next(m for m in msgs if m["type"] == "http.response.start")
    body_bytes = b"".join(m.get("body", b"") for m in msgs if m["type"] == "http.response.body")
    assert start_msg["status"] == 200, f"Expected 200, got {start_msg['status']}: {body_bytes!r}"
    rec = json.loads(body_bytes.decode("utf-8"))
    assert rec["kind"] == "document"
    assert rec["ext"] == ".pdf"
    assert rec["filename"] == "军事理论_知识点汇总_2026.pdf"
    assert "Military Theory 2026" in rec["extracted_text"]
    assert multimodal.delete_attachment(rec["id"]) is True

