"""Helix • Luma (ClinSwarm Studio v0.2) — FastAPI + SSE Microkernel Server."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
import urllib.parse
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kernel.billing import ensure_billing_file, get_billing_summary, get_session_spent_cny
from kernel.config import BASE_DIR, DATA_DIR, KernelSettings, load_settings, save_settings
from kernel.doctors_adapter import DoctorsAdapter
from kernel.evolution import (
    EvolutionFrozenError,
    append_human_growth_log,
    approve_proposal,
    create_proposal,
    distill_error_to_skill_draft,
    ensure_evolution_files,
    get_routing_weights,
    get_rules,
    get_rules_history,
    harvest_teaching_case,
    list_dpo_preferences,
    list_error_kb,
    list_evolution_dataset,
    list_playbook,
    list_proposals,
    list_teaching_cases,
    propose_topology_evolution,
    read_human_growth_log,
    record_negative_feedback,
    record_pain_feedback,
    record_positive_feedback,
    reject_proposal,
    rollback_generation,
    trigger_mlx_lora_training,
)
from kernel.brain_topology import (
    get_node_health_snapshot,
    load_brain_topology_config,
    reset_node_health,
    save_brain_topology_config,
)
from kernel.dual_evolution import (
    ensure_dual_evolution_files,
    export_dual_track_jsonl,
    get_dual_evolution_summary,
)
from kernel.extensions import ExtensionBus, PermissionApprovalRequired
from kernel.jobs import BatchJobManager
from kernel.memory import (
    add_memory,
    append_semantic_memory_bullet,
    clear_shared_memory,
    delete_memory,
    ensure_memory_files,
    list_private_memory,
    list_shared_memory,
    read_semantic_memory_md,
    write_semantic_memory_md,
)
from kernel.multimodal import (
    delete_attachment,
    ensure_uploads_dir,
    get_attachment_record,
    ingest_attachment,
)
from kernel.notebook import (
    add_file_source_to_notebook,
    add_text_source_to_notebook,
    delete_notebook_note,
    delete_notebook_source,
    import_kanade_session_to_notebook,
    list_notebook_notes,
    list_notebook_sources,
    promote_note_to_source,
    save_notebook_note,
    update_notebook_source,
)
from kernel.orders import (
    build_local_ward_status_summary,
    consult_on_physician_order,
    count_brain_specialization_samples,
    delete_physician_order,
    ensure_order_files,
    issue_physician_order,
    list_brain_specialization_samples,
    list_physician_orders,
    stop_physician_order,
)
from kernel.pacemaker_rl import (
    PAIN_TAG_LABELS,
    apply_pacemaker_rule_update,
    ensure_pacemaker_files,
    export_pacemaker_dpo_pairs,
    list_pacemaker_dpo_pairs,
    list_pacemaker_episodes,
    preview_pacemaker_rule_update,
    update_episode_feedback,
)
from kernel.plugin_loader import PluginRegistry
from kernel.registry import (
    ComputeNodeSpec,
    delete_registry_node,
    ensure_registry_file,
    find_nodes_by_role,
    list_registry_nodes,
    upsert_registry_node,
)
from kernel.router import SwarmRouter
from kernel.sessions import SessionMemoryStore
from kernel.skill_plasmids import SkillPlasmidWorkshop
from kernel.synaptic_evolution import (
    DEFAULT_NEUROMODULATOR_POOLS,
    POOL_LABELS,
    ensure_synaptic_files,
    list_available_rhythms,
    load_synaptic_weights,
    rollback_synaptic_generation,
    run_fast_loop_tuning,
    run_slow_loop_formula_draft,
    set_synaptic_evolution_frozen,
)

# Configure transparent file logging to ~/ClinSwarm/logs/studio.log (or HELIX_LUMA_LOG_FILE)
_default_log_dir = Path(os.environ.get("HELIX_LUMA_USER_DIR", str(Path.home() / "ClinSwarm"))) / "logs"
_log_file = Path(os.environ.get("HELIX_LUMA_LOG_FILE", str(_default_log_dir / "studio.log")))
try:
    _log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.FileHandler(str(_log_file), encoding="utf-8"), logging.StreamHandler()],
    )
except Exception:
    logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kanade.studio")

PROJECTS_PATH = DATA_DIR / "projects.json"
STATIC_DIR = BASE_DIR / "static"

adapter = DoctorsAdapter()
plugins = PluginRegistry()
skills_workshop = SkillPlasmidWorkshop()
extension_bus = ExtensionBus()
session_store = SessionMemoryStore()
router_engine = SwarmRouter(
    adapter=adapter,
    plugins=plugins,
    skills=skills_workshop,
    sessions=session_store,
    extensions=extension_bus,
)
job_manager = BatchJobManager(adapter=adapter)


def _ensure_projects() -> List[Dict[str, Any]]:
    if not PROJECTS_PATH.exists():
        seed = [
            {
                "id": "proj-clinswarm-core",
                "name": "Kanade 学习与探索舱",
                "contract": "严格锚定项目资料源与核心指令，支持交互式可视化演示与高密度知识沉淀。",
                "plugins": ["contract_coder", "bbb_memory"],
                "workspace_path": "",
                "created_at": time.time(),
            },
            {
                "id": "proj-medical-lit",
                "name": "深度文献与笔记舱",
                "contract": "结构化提炼证据等级、关键概念与易错点，严禁编造来源之外的细节。",
                "plugins": ["bbb_memory"],
                "workspace_path": "",
                "created_at": time.time(),
            },
        ]
        PROJECTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        PROJECTS_PATH.write_text(json.dumps(seed, ensure_ascii=False, indent=2), encoding="utf-8")
        return seed
    try:
        return json.loads(PROJECTS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_projects(items: List[Dict[str, Any]]) -> None:
    PROJECTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROJECTS_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_memory_files()
    ensure_evolution_files()
    ensure_dual_evolution_files()
    ensure_registry_file()
    ensure_pacemaker_files()
    ensure_order_files()
    ensure_synaptic_files()
    ensure_uploads_dir()
    ensure_billing_file()
    _ensure_projects()
    # Auto-resume unfinished SQLite MinionS batch jobs after restart/sleep
    if os.environ.get("HELIX_LUMA_SKIP_AUTO_RESUME", "0") != "1":
        try:
            job_manager.resume_unfinished_jobs()
        except Exception:
            pass
    yield


app = FastAPI(title="Kanade（奏）— Cognitive Notebook & Dynamic Brain Studio v0.3.0", version="0.3.0", lifespan=lifespan)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --- Request Models ---

class PlanSteeringRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    skill_ids: List[str] = Field(default_factory=list)
    session_id: Optional[str] = None


class StreamTaskRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    session_id: Optional[str] = None
    mode: str = Field(default="auto", pattern="^(auto|chat|swarm)$")
    project_id: str = Field(default="global")
    plugin_id: Optional[str] = None
    skill_ids: List[str] = Field(default_factory=list)
    attachment_ids: List[str] = Field(default_factory=list)
    mounted_project_ids: List[str] = Field(default_factory=list)
    human_hypothesis: str = Field(default="")
    approved_contract: str = Field(default="")
    human_initial_judgment: str = Field(default="")


class MemoryCreateRequest(BaseModel):
    track: str = Field(..., pattern="^(private|shared)$")
    key: str = Field(..., min_length=1, max_length=100)
    content: str = Field(..., min_length=1, max_length=4000)
    project_id: str = Field(default="global")


class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    contract: str = Field(default="单载玻片高提纯交付。")
    plugins: List[str] = Field(default_factory=lambda: ["contract_coder"])


class ProposalCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    rationale: str = Field(default="主治医师手动进化医嘱")
    patch: Dict[str, Any] = Field(default_factory=dict)
    source: str = Field(default="human_physician")
    project_id: str = Field(default="global")


class HarvestCaseRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    final_output: str = Field(..., min_length=1)
    contract: str = Field(default="")
    physician_note: str = Field(default="")
    project_id: str = Field(default="global")


class PositiveFeedbackRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    final_output: str = Field(..., min_length=1)
    contract: str = Field(default="")
    note: str = Field(default="人类主治医师采纳")
    project_id: str = Field(default="global")
    skill_ids: List[str] = Field(default_factory=list)
    nodes_used: List[str] = Field(default_factory=list)
    edges: List[Dict[str, Any]] = Field(default_factory=list)
    episode_id: Optional[str] = None
    rhythm_id: Optional[str] = None


class NegativeFeedbackRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    bad_output: str = Field(..., min_length=1)
    root_cause: str = Field(default="")
    project_id: str = Field(default="global")
    skill_ids: List[str] = Field(default_factory=list)
    nodes_used: List[str] = Field(default_factory=list)
    edges: List[Dict[str, Any]] = Field(default_factory=list)


class SkillUpsertRequest(BaseModel):
    id: Optional[str] = None
    name: str = Field(..., min_length=1, max_length=80)
    principle: str = Field(..., min_length=1, max_length=4000)
    when_to_apply: str = Field(..., min_length=1, max_length=1000)
    tier: Literal["general", "specialist"] = "specialist"
    bbb_scope: Literal["local_only", "cloud_desensitized"] = "cloud_desensitized"
    enabled: bool = True


class BatchJobCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    instruction: str = Field(..., min_length=1, max_length=4000)
    items: List[str] = Field(..., min_length=1)
    hypothesis: str = Field(default="")
    execution_mode: Literal["local_funnel", "cloud_batch"] = "local_funnel"
    budget_limit_cny: Optional[float] = None
    auto_start: bool = True


class ExternalBatchBindRequest(BaseModel):
    external_batch_id: str = Field(..., min_length=1, max_length=128)


class GrowthLogAppendRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    human_hypothesis: str = Field(default="")
    swarm_summary: str = Field(default="")
    cognitive_delta: str = Field(..., min_length=1)


# --- Routes ---

@app.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Helix • Luma 前端尚未构建</h1>", status_code=500)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/bootstrap")
async def api_bootstrap() -> Dict[str, Any]:
    settings = load_settings()
    nodes = await adapter.get_nodes_status(settings)
    pm_preview = preview_pacemaker_rule_update()
    return {
        "app": "Helix • Luma",
        "version": "ClinSwarm Studio v0.2.3",
        "settings": settings.model_dump(),
        "nodes_status": nodes,
        "registry": [n.model_dump() for n in list_registry_nodes()],
        "plugins": plugins.list_plugins(),
        "skills": skills_workshop.list_skills(),
        "extensions": extension_bus.list_extensions(),
        "active_theme_css": extension_bus.get_active_theme_css(),
        "projects": _ensure_projects(),
        "sessions": [_enrich_session_spend(s) for s in session_store.list_sessions(limit=30)],
        "rules": get_rules(),
        "rules_history": get_rules_history(),
        "routing_weights": get_routing_weights(),
        "proposals": list_proposals(status="pending"),
        "physician_orders": list_physician_orders(active_only=True),
        "ward_status": build_local_ward_status_summary(),
        "brain_specialization_count": count_brain_specialization_samples(),
        "billing": get_billing_summary(),
        "error_kb": list_error_kb(limit=20),
        "playbook_count": len(list_playbook(limit=500)),
        "dpo_count": len(list_dpo_preferences(limit=500)),
        "pacemaker_episodes_count": pm_preview["total_episodes"],
        "pacemaker_dpo_count": pm_preview["dpo_pairs_count"],
        "pacemaker_preview": pm_preview,
        "pain_tags": PAIN_TAG_LABELS,
        "evolution_dataset_count": len(list_evolution_dataset(limit=500)),
        "teaching_cases_count": len(list_teaching_cases(limit=500)),
        "jobs": job_manager.list_jobs(limit=20),
        "memory_counts": {
            "private": len(list_private_memory()),
            "shared": len(list_shared_memory()),
        },
    }


@app.post("/api/plan")
async def api_plan_steering(req: PlanSteeringRequest) -> Dict[str, Any]:
    return await router_engine.plan_steering_contract(
        prompt=req.prompt,
        skill_ids=req.skill_ids,
        session_id=req.session_id,
    )


_ACTIVE_STREAM_TASKS: Dict[str, asyncio.Task[Any]] = {}


class CancelStreamRequest(BaseModel):
    stream_id: Optional[str] = None
    session_id: Optional[str] = None


@app.post("/api/stream/cancel")
async def api_cancel_stream(req: CancelStreamRequest) -> Dict[str, Any]:
    """Immediately cancel an in-flight stream turn and abort pending cloud node calls."""
    cancelled_ids: List[str] = []
    targets: List[str] = []
    if req.stream_id and req.stream_id in _ACTIVE_STREAM_TASKS:
        targets.append(req.stream_id)
    if req.session_id and req.session_id in _ACTIVE_STREAM_TASKS:
        targets.append(req.session_id)
    if not targets and not req.stream_id and not req.session_id:
        targets = list(_ACTIVE_STREAM_TASKS.keys())

    for key in list(dict.fromkeys(targets)):
        task = _ACTIVE_STREAM_TASKS.pop(key, None)
        if task is not None and not task.done():
            task.cancel()
            cancelled_ids.append(key)
    return {"cancelled": bool(cancelled_ids), "cancelled_ids": cancelled_ids}


@app.post("/api/stream")
async def api_stream(req: StreamTaskRequest, request: Request) -> StreamingResponse:
    stream_key = (req.session_id or "").strip() or f"stream-{uuid.uuid4().hex[:8]}"

    async def event_generator():
        queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()

        async def _producer() -> None:
            try:
                async for ev in router_engine.stream_task(
                    prompt=req.prompt,
                    mode=req.mode,
                    project_id=req.project_id,
                    plugin_id=req.plugin_id,
                    skill_ids=req.skill_ids,
                    human_hypothesis=req.human_hypothesis,
                    approved_contract=req.approved_contract,
                    human_initial_judgment=req.human_initial_judgment,
                    session_id=req.session_id,
                    attachment_ids=req.attachment_ids,
                    mounted_project_ids=getattr(req, "mounted_project_ids", None),
                ):
                    await queue.put(ev)
            except asyncio.CancelledError:
                await queue.put({"event": "cancelled", "data": {"stream_id": stream_key, "message": "乐团已应指挥要求暂停演奏"}})
                raise
            except Exception as exc:
                await queue.put({"event": "error", "data": {"message": str(exc)}})
            finally:
                await queue.put(None)

        # Cancel any stale task for the same session key
        old = _ACTIVE_STREAM_TASKS.get(stream_key)
        if old is not None and not old.done():
            old.cancel()

        task = asyncio.create_task(_producer())
        _ACTIVE_STREAM_TASKS[stream_key] = task
        try:
            yield f"event: stream_started\ndata: {json.dumps({'stream_id': stream_key}, ensure_ascii=False)}\n\n"
            while True:
                if await request.is_disconnected():
                    if not task.done():
                        task.cancel()
                    break
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    if task.done():
                        break
                    continue
                if ev is None:
                    break
                event_name = ev.get("event", "message")
                payload = json.dumps(ev.get("data", {}), ensure_ascii=False)
                yield f"event: {event_name}\ndata: {payload}\n\n"
        except asyncio.CancelledError:
            if not task.done():
                task.cancel()
        finally:
            if _ACTIVE_STREAM_TASKS.get(stream_key) is task:
                _ACTIVE_STREAM_TASKS.pop(stream_key, None)
            if not task.done():
                task.cancel()
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/settings")
async def api_get_settings() -> Dict[str, Any]:
    return load_settings().model_dump()


@app.put("/api/settings")
async def api_update_settings(new_settings: KernelSettings) -> Dict[str, Any]:
    saved = save_settings(new_settings)
    try:
        from kernel.registry import save_registry_nodes
        reg_nodes = list_registry_nodes()
        changed = False
        for n in reg_nodes:
            if n.id in saved.enabled_nodes:
                want = bool(saved.enabled_nodes[n.id])
                if n.enabled != want:
                    n.enabled = want
                    changed = True
        if changed:
            save_registry_nodes(reg_nodes)
    except Exception:
        pass
    return saved.model_dump()


@app.get("/api/nodes")
async def api_nodes() -> Dict[str, Any]:
    return await adapter.get_nodes_status(load_settings())


# --- Universal Compute Registry Endpoints ---

@app.get("/api/registry")
async def api_list_registry() -> List[Dict[str, Any]]:
    return [n.model_dump() for n in list_registry_nodes()]


@app.post("/api/registry")
async def api_upsert_registry(spec: ComputeNodeSpec) -> Dict[str, Any]:
    try:
        saved = upsert_registry_node(spec)
        # Sync enabled flag into settings.enabled_nodes as well
        st = load_settings()
        st.enabled_nodes[saved.id] = saved.enabled
        if saved.id == "local_mlx" and saved.model_id:
            st.mlx_model = saved.model_id
        save_settings(st)
        return saved.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/registry/{node_id}")
async def api_delete_registry(node_id: str) -> Dict[str, Any]:
    try:
        ok = delete_registry_node(node_id)
        if not ok:
            raise HTTPException(status_code=404, detail="未找到该算力节点")
        return {"deleted": True, "id": node_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/registry/{node_id}/test")
async def api_test_registry_node(node_id: str) -> Dict[str, Any]:
    return await adapter.test_node_connectivity(node_id, load_settings())


# --- Legacy Plugins + SkillRL Plasmid Workshop Endpoints ---

@app.get("/api/plugins")
async def api_plugins() -> List[Dict[str, Any]]:
    return plugins.list_plugins()


@app.post("/api/plugins/reload")
async def api_plugins_reload() -> List[Dict[str, Any]]:
    skills_workshop.reload()
    return plugins.reload()


@app.get("/api/skills")
async def api_list_skills() -> List[Dict[str, Any]]:
    return skills_workshop.list_skills()


@app.post("/api/skills/reload")
async def api_reload_skills() -> List[Dict[str, Any]]:
    return skills_workshop.reload()


@app.post("/api/skills")
async def api_upsert_skill(req: SkillUpsertRequest) -> Dict[str, Any]:
    return skills_workshop.upsert(req.model_dump())


@app.delete("/api/skills/{skill_id}")
async def api_delete_skill(skill_id: str) -> Dict[str, Any]:
    ok = skills_workshop.delete(skill_id)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到该 Skill 质粒")
    return {"deleted": True, "id": skill_id}


# --- Projects Endpoints ---

@app.get("/api/projects")
async def api_list_projects() -> List[Dict[str, Any]]:
    return _ensure_projects()


@app.post("/api/projects")
async def api_create_project(req: ProjectCreateRequest) -> Dict[str, Any]:
    items = _ensure_projects()
    proj = {
        "id": f"proj-{uuid.uuid4().hex[:8]}",
        "name": req.name.strip(),
        "contract": req.contract.strip(),
        "plugins": req.plugins,
        "created_at": time.time(),
    }
    items.insert(0, proj)
    _save_projects(items)
    return proj


@app.put("/api/projects/{project_id}")
async def api_update_project(project_id: str, req: ProjectCreateRequest) -> Dict[str, Any]:
    if project_id == "global":
        raise HTTPException(status_code=400, detail="全局稳态空间不可修改")
    items = _ensure_projects()
    target = next((p for p in items if p.get("id") == project_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="未找到该项目")
    target["name"] = req.name.strip()
    target["contract"] = req.contract.strip()
    target["plugins"] = req.plugins
    target["updated_at"] = time.time()
    _save_projects(items)
    return target


@app.delete("/api/projects/{project_id}")
async def api_delete_project(project_id: str) -> Dict[str, Any]:
    if project_id == "global":
        raise HTTPException(status_code=400, detail="全局稳态空间不可删除")
    items = _ensure_projects()
    filtered = [p for p in items if p.get("id") != project_id]
    if len(filtered) == len(items):
        raise HTTPException(status_code=404, detail="未找到该项目")
    _save_projects(filtered)
    return {"deleted": True, "id": project_id}


# --- BBB Memory Endpoints ---

@app.get("/api/memory")
async def api_list_memory(project_id: Optional[str] = None) -> Dict[str, Any]:
    return {
        "locked": load_settings().bbb_private_locked,
        "private": list_private_memory(),
        "shared": list_shared_memory(project_id=project_id),
    }


@app.post("/api/memory")
async def api_add_memory(req: MemoryCreateRequest) -> Dict[str, Any]:
    return add_memory(
        track=req.track,
        key=req.key,
        content=req.content,
        project_id=req.project_id,
    )


@app.delete("/api/memory/{track}/{entry_id}")
async def api_delete_memory(track: str, entry_id: str) -> Dict[str, Any]:
    if track not in ("private", "shared"):
        raise HTTPException(status_code=400, detail="track must be private or shared")
    ok = delete_memory(track=track, entry_id=entry_id)
    if not ok:
        raise HTTPException(status_code=404, detail="memory entry not found")
    return {"deleted": True, "id": entry_id}


@app.post("/api/memory/shared/clear")
async def api_clear_shared_memory() -> Dict[str, Any]:
    removed = clear_shared_memory()
    return {"cleared": removed}


# --- Evolution Sovereignty + MDTeamGPT + MetaGen Endpoints ---

@app.get("/api/evolution/state")
async def api_evolution_state() -> Dict[str, Any]:
    return {
        "evolution_mode": load_settings().evolution_mode,
        "rules": get_rules(),
        "rules_history": get_rules_history(),
        "routing_weights": get_routing_weights(),
        "proposals": list_proposals(status="pending"),
        "physician_orders": list_physician_orders(active_only=True),
        "ward_status": build_local_ward_status_summary(),
        "brain_specialization_count": count_brain_specialization_samples(),
        "error_kb": list_error_kb(limit=30),
        "evolution_dataset_count": len(list_evolution_dataset(limit=500)),
        "teaching_cases": list_teaching_cases(limit=30),
        "human_growth_log": read_human_growth_log(),
    }


@app.post("/api/evolution/proposals")
async def api_create_proposal(req: ProposalCreateRequest) -> Dict[str, Any]:
    return create_proposal(
        title=req.title,
        rationale=req.rationale,
        patch=req.patch,
        source=req.source,
        project_id=req.project_id,
    )


@app.post("/api/evolution/topology-proposal")
async def api_create_topology_proposal(project_id: str = "global") -> Dict[str, Any]:
    return propose_topology_evolution(project_id=project_id)


@app.post("/api/evolution/proposals/{proposal_id}/approve")
async def api_approve_proposal(proposal_id: str) -> Dict[str, Any]:
    try:
        return approve_proposal(proposal_id=proposal_id)
    except EvolutionFrozenError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/evolution/proposals/{proposal_id}/reject")
async def api_reject_proposal(proposal_id: str) -> Dict[str, Any]:
    try:
        return reject_proposal(proposal_id=proposal_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/evolution/rollback/{generation}")
async def api_rollback(generation: int) -> Dict[str, Any]:
    try:
        restored = rollback_generation(generation)
        return {"restored": True, "rules": restored}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/evolution/feedback/positive")
async def api_feedback_positive(req: PositiveFeedbackRequest) -> Dict[str, Any]:
    rec = record_positive_feedback(
        prompt=req.prompt,
        final_output=req.final_output,
        contract=req.contract,
        note=req.note,
        project_id=req.project_id,
        edges=req.edges,
    )
    if req.skill_ids:
        skills_workshop.record_outcome(req.skill_ids, "accepted")
    ep = update_episode_feedback(
        episode_id=req.episode_id,
        prompt=req.prompt,
        rating="positive",
        note=req.note,
        project_id=req.project_id,
    )
    topo_cfg = load_brain_topology_config()
    metabolic = str(topo_cfg.get("mode") or "emergent")
    if metabolic in ("auto", "hybrid_dual", "council"):
        metabolic = "emergent"
    used_nodes = list(
        dict.fromkeys(
            list(req.nodes_used or [])
            + [str(e.get("to") or e.get("from")) for e in (req.edges or []) if isinstance(e, dict) and (e.get("to") or e.get("from"))]
        )
    )
    pm_reward = float(ep.get("reward", 1.0)) if isinstance(ep, dict) else 1.0
    syn_tune = run_fast_loop_tuning(
        prompt=req.prompt,
        nodes_used=used_nodes,
        metabolic_mode=metabolic,
        pool_name=req.rhythm_id or None,
        explicit_rating="positive",
        pacemaker_reward=pm_reward,
        complete_delivery=True,
    )
    plugins.dispatch_after_turn_feedback(
        {
            "turn_id": req.episode_id or f"pos-{uuid.uuid4().hex[:8]}",
            "rhythm_id": syn_tune.get("active_pool", "engineering_build"),
            "project_id": req.project_id,
            "routing_confidence": 0.9,
            "pain_score": 0.0,
            "delta_beta": float(syn_tune.get("delta_beta", 0.0)),
            "delta_lambda": float(syn_tune.get("delta_lambda", 0.0)),
            "task_tags": [str(syn_tune.get("task_sig") or "general")],
        }
    )
    return {
        "saved": True,
        "record": rec,
        "episode": ep,
        "pacemaker_reward": pm_reward,
        "synaptic": syn_tune,
        "param_summary": syn_tune.get("param_summary", ""),
        "total": len(list_evolution_dataset(limit=500)),
    }


@app.post("/api/evolution/feedback/negative")
async def api_feedback_negative(req: NegativeFeedbackRequest) -> Dict[str, Any]:
    entry = record_negative_feedback(
        prompt=req.prompt,
        bad_output=req.bad_output,
        root_cause=req.root_cause,
        project_id=req.project_id,
        nodes_used=req.nodes_used,
        edges=req.edges,
    )
    if req.skill_ids:
        skills_workshop.record_outcome(req.skill_ids, "rejected")
    topo_cfg = load_brain_topology_config()
    metabolic = str(topo_cfg.get("mode") or "emergent")
    if metabolic in ("auto", "hybrid_dual", "council"):
        metabolic = "emergent"
    syn_tune = run_fast_loop_tuning(
        prompt=req.prompt,
        nodes_used=list(req.nodes_used or []),
        metabolic_mode=metabolic,
        explicit_rating="negative",
        complete_delivery=False,
    )
    plugins.dispatch_after_turn_feedback(
        {
            "turn_id": f"neg-{uuid.uuid4().hex[:8]}",
            "rhythm_id": syn_tune.get("active_pool", "engineering_build"),
            "project_id": req.project_id,
            "routing_confidence": 0.55,
            "pain_score": 0.85,
            "delta_beta": float(syn_tune.get("delta_beta", 0.0)),
            "delta_lambda": float(syn_tune.get("delta_lambda", 0.0)),
            "task_tags": [str(syn_tune.get("task_sig") or "general")],
        }
    )
    return {
        "saved": True,
        "error_entry": entry,
        "synaptic": syn_tune,
        "total_errors": len(list_error_kb(limit=500)),
    }


@app.get("/api/evolution/errors")
async def api_list_errors() -> List[Dict[str, Any]]:
    return list_error_kb(limit=50)


@app.post("/api/evolution/errors/{error_id}/distill-skill")
async def api_distill_error_skill(error_id: str) -> Dict[str, Any]:
    try:
        return distill_error_to_skill_draft(error_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/evolution/weights")
async def api_get_weights() -> Dict[str, Any]:
    return get_routing_weights()


@app.get("/api/evolution/growth-log")
async def api_get_growth_log() -> Dict[str, Any]:
    return {"markdown": read_human_growth_log()}


@app.post("/api/evolution/growth-log")
async def api_append_growth_log(req: GrowthLogAppendRequest) -> Dict[str, Any]:
    return append_human_growth_log(
        prompt=req.prompt,
        human_hypothesis=req.human_hypothesis,
        swarm_summary=req.swarm_summary,
        cognitive_delta=req.cognitive_delta,
    )


@app.post("/api/evolution/cases")
async def api_harvest_case(req: HarvestCaseRequest) -> Dict[str, Any]:
    case = harvest_teaching_case(
        prompt=req.prompt,
        final_output=req.final_output,
        contract=req.contract,
        physician_note=req.physician_note,
        project_id=req.project_id,
    )
    return {"saved": True, "case": case, "total": len(list_teaching_cases(limit=500))}


@app.post("/api/evolution/lora/train")
async def api_trigger_lora() -> Dict[str, Any]:
    return trigger_mlx_lora_training(min_samples=5)


# --- MinionS Persistent Background Batch Queue (`/api/jobs`) ---

@app.get("/api/jobs")
async def api_list_jobs() -> List[Dict[str, Any]]:
    return job_manager.list_jobs(limit=30)


@app.post("/api/jobs")
async def api_create_job(req: BatchJobCreateRequest) -> Dict[str, Any]:
    try:
        job = job_manager.create_job(
            title=req.title,
            instruction=req.instruction,
            items=req.items,
            hypothesis=req.hypothesis,
            execution_mode=req.execution_mode,
            budget_limit_cny=req.budget_limit_cny,
        )
        if req.auto_start and req.execution_mode == "local_funnel":
            job_manager.start_job_background(job["id"])
        return job
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/jobs/{job_id}")
async def api_get_job(job_id: str) -> Dict[str, Any]:
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="未找到该批量任务")
    return job


@app.post("/api/jobs/{job_id}/resume")
async def api_resume_job(job_id: str) -> Dict[str, Any]:
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="未找到该批量任务")
    job_manager.start_job_background(job_id)
    return {"resumed": True, "id": job_id}


@app.post("/api/jobs/{job_id}/external-batch")
async def api_bind_external_batch(job_id: str, req: ExternalBatchBindRequest) -> Dict[str, Any]:
    try:
        return job_manager.set_external_batch_id(job_id, req.external_batch_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/jobs/{job_id}/export/markdown", response_class=PlainTextResponse)
async def api_export_job_md(job_id: str) -> PlainTextResponse:
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="未找到该批量任务")
    return PlainTextResponse(job.get("final_markdown") or "", media_type="text/markdown; charset=utf-8")


@app.get("/api/jobs/{job_id}/export/csv", response_class=PlainTextResponse)
async def api_export_job_csv(job_id: str) -> PlainTextResponse:
    try:
        return PlainTextResponse(job_manager.export_csv(job_id), media_type="text/csv; charset=utf-8")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/jobs/{job_id}/export/jsonl", response_class=PlainTextResponse)
async def api_export_job_jsonl(job_id: str, model: str = "deepseek-chat") -> PlainTextResponse:
    try:
        return PlainTextResponse(
            job_manager.export_cloud_batch_jsonl(job_id, model=model),
            media_type="application/x-ndjson; charset=utf-8",
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# --- v0.2.1 / v0.2.2 Pain-Driven Preference Evolution & Pacemaker RL Endpoints ---

class PainFeedbackRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    rejected_output: str = Field(..., min_length=1)
    pain_reason: str = Field(..., min_length=1, max_length=1000)
    pain_tag: Optional[str] = None
    episode_id: Optional[str] = None
    expert_override_dag: Optional[List[Dict[str, Any]]] = None
    formation: List[Dict[str, Any]] = Field(default_factory=list)
    project_id: str = Field(default="global")
    skill_ids: List[str] = Field(default_factory=list)
    nodes_used: List[str] = Field(default_factory=list)
    edges: List[Dict[str, Any]] = Field(default_factory=list)
    rhythm_id: Optional[str] = None


class PacemakerOverrideRequest(BaseModel):
    episode_id: Optional[str] = None
    prompt: str = Field(..., min_length=1)
    preferred_dag: List[Dict[str, Any]] = Field(..., min_length=1)
    original_dag: List[Dict[str, Any]] = Field(default_factory=list)
    note: str = Field(default="人类专家改判最优阵型", max_length=500)
    project_id: str = Field(default="global")


class PacemakerRuleApplyRequest(BaseModel):
    human_approved: bool = False
    project_id: str = Field(default="global")


@app.post("/api/evolution/pain-feedback")
async def api_pain_feedback(req: PainFeedbackRequest) -> Dict[str, Any]:
    """10-second micro-correction card: Playbook (fast) + DPO (slow) + Pacemaker RL Reward
    + real-time Synaptic Rhythm λ/α/β & node_trust parameter adjustment."""
    settings = load_settings()
    prop_nodes = find_nodes_by_role("propagator", enabled_only=True)
    prop_id = prop_nodes[0].id if prop_nodes else "local_mlx"

    distilled_strategy = ""
    distilled_by = "deterministic_fallback"
    try:
        prop_res = await asyncio.wait_for(
            adapter.call_local_mlx(
                prompt=(
                    f"用户问题：{req.prompt[:300]}\n"
                    f"用户不满意原因：{req.pain_reason}\n"
                    "请用一句话（60字内）提炼下次同类任务的「改进策略」，防止再犯同样错误："
                ),
                system_prompt="你是偏好蒸馏传播子，输出精炼的一句话改进策略。",
                settings=settings,
                max_tokens=160,
                node_id=prop_id,
            ),
            timeout=5.0,
        )
        if prop_res.ok and prop_res.content:
            distilled_strategy = prop_res.content.strip()
            distilled_by = prop_res.model_used
    except Exception:
        distilled_strategy = ""
        distilled_by = "deterministic_fallback"

    saved = record_pain_feedback(
        prompt=req.prompt,
        rejected_output=req.rejected_output,
        pain_reason=req.pain_reason,
        formation=req.formation,
        distilled_strategy=distilled_strategy,
        project_id=req.project_id,
        edges=req.edges,
    )
    if req.skill_ids:
        skills_workshop.record_outcome(req.skill_ids, "rejected")

    # 1. Update Pacemaker RL episode & compute anti-reward-hacking conditional reward (incl. -10.0 local-SOLO veto)
    episode = update_episode_feedback(
        episode_id=req.episode_id,
        prompt=req.prompt,
        rating="negative",
        pain_tag=req.pain_tag,
        note=req.pain_reason,
        expert_override_dag=req.expert_override_dag,
        fallback_formation=req.formation,
        project_id=req.project_id,
    )
    pm_reward = float(episode.get("reward", -1.0)) if isinstance(episode, dict) else -1.0

    # 2. Collect involved nodes & identify slowest / duplicate redundant node(s)
    used_nodes: List[str] = list(req.nodes_used or [])
    node_latencies: Dict[str, int] = {}
    node_counts: Dict[str, int] = {}
    for step in (req.formation or []):
        if isinstance(step, dict):
            step_nodes_list = list(step.get("nodes") or [])
            if step.get("node_id"):
                step_nodes_list.append(step["node_id"])
            timings = step.get("node_timings") or {}
            for n in step_nodes_list:
                if not n:
                    continue
                nid = str(n)
                used_nodes.append(nid)
                node_counts[nid] = node_counts.get(nid, 0) + 1
                if isinstance(timings, dict) and nid in timings and isinstance(timings[nid], dict):
                    ms = int(timings[nid].get("latency_ms") or 0)
                    node_latencies[nid] = max(node_latencies.get(nid, 0), ms)
                elif step.get("latency_ms"):
                    node_latencies[nid] = max(node_latencies.get(nid, 0), int(step.get("latency_ms") or 0))
    for e in (req.edges or []):
        if isinstance(e, dict):
            if e.get("to"):
                used_nodes.append(str(e["to"]))
            elif e.get("from"):
                used_nodes.append(str(e["from"]))
    used_nodes = list(dict.fromkeys(used_nodes))

    redundant_nodes: List[str] = [nid for nid, cnt in node_counts.items() if cnt > 1]
    if not redundant_nodes and node_latencies:
        slowest_nid = max(node_latencies.items(), key=lambda kv: kv[1])[0]
        redundant_nodes = [slowest_nid]
    elif not redundant_nodes and len(used_nodes) > 1:
        redundant_nodes = [used_nodes[-1]]

    # 3. Apply REAL deterministic Synaptic Rhythm parameter adjustment (λ / α / β / residual_anchor & node_trust)
    topo_cfg = load_brain_topology_config()
    metabolic = str(topo_cfg.get("mode") or "emergent")
    if metabolic in ("auto", "hybrid_dual", "council"):
        metabolic = "emergent"
    implicit_sigs = ["implicit_budget_overrun"] if req.pain_tag == "overkill_cost" else []
    syn_tune = run_fast_loop_tuning(
        prompt=req.prompt,
        nodes_used=used_nodes,
        metabolic_mode=metabolic,
        pool_name=req.rhythm_id or None,
        explicit_rating="negative",
        implicit_signals=implicit_sigs,
        pain_tag=req.pain_tag,
        pacemaker_reward=pm_reward,
        redundant_nodes=redundant_nodes,
        complete_delivery=(req.pain_tag == "overkill_cost"),
    )

    # 4. Notify Rhythm Architect sentinel of pain + parameter shifts (context_drift forwarded as triage signal)
    pain_score_map = {
        "missed_hallucination": 1.0,
        "context_drift": 0.90,
        "overkill_cost": 0.75,
    }
    plugins.dispatch_after_turn_feedback(
        {
            "turn_id": req.episode_id or f"pain-{uuid.uuid4().hex[:8]}",
            "rhythm_id": syn_tune.get("active_pool", "engineering_build"),
            "project_id": req.project_id,
            "routing_confidence": 0.45 if req.pain_tag == "context_drift" else 0.65,
            "pain_score": pain_score_map.get(str(req.pain_tag or ""), 0.85),
            "delta_beta": float(syn_tune.get("delta_beta", 0.0)),
            "delta_lambda": float(syn_tune.get("delta_lambda", 0.0)),
            "triage_correction": req.pain_tag == "context_drift",
            "task_tags": [str(syn_tune.get("task_sig") or "general"), str(req.pain_tag or "pain")],
        }
    )

    return {
        "saved": True,
        "distilled_by": distilled_by,
        **saved,
        "episode": episode,
        "pacemaker_reward": pm_reward,
        "synaptic": syn_tune,
        "param_summary": syn_tune.get("param_summary", ""),
        "playbook_count": len(list_playbook(limit=500)),
        "dpo_count": len(list_dpo_preferences(limit=500)),
    }


@app.get("/api/evolution/playbook")
async def api_list_playbook() -> List[Dict[str, Any]]:
    return list_playbook(limit=50)


@app.get("/api/evolution/dpo")
async def api_list_dpo() -> List[Dict[str, Any]]:
    return list_dpo_preferences(limit=50)


@app.get("/api/pacemaker/episodes")
async def api_list_pacemaker_episodes(limit: int = 40) -> Dict[str, Any]:
    return {
        "episodes": list_pacemaker_episodes(limit=limit),
        "preview": preview_pacemaker_rule_update(),
    }


@app.post("/api/pacemaker/override")
async def api_pacemaker_override(req: PacemakerOverrideRequest) -> Dict[str, Any]:
    ep = update_episode_feedback(
        episode_id=req.episode_id,
        prompt=req.prompt,
        rating="none",
        note=req.note,
        expert_override_dag=req.preferred_dag,
        fallback_formation=req.original_dag,
        project_id=req.project_id,
    )
    return {"saved": True, "episode": ep}


@app.post("/api/pacemaker/dpo/export")
async def api_export_pacemaker_dpo() -> Dict[str, Any]:
    return export_pacemaker_dpo_pairs()


@app.get("/api/pacemaker/dpo")
async def api_list_pacemaker_dpo(limit: int = 50) -> List[Dict[str, Any]]:
    return list_pacemaker_dpo_pairs(limit=limit)


@app.get("/api/pacemaker/rules/preview")
async def api_preview_pacemaker_rules() -> Dict[str, Any]:
    return preview_pacemaker_rule_update()


@app.post("/api/pacemaker/rules/apply")
async def api_apply_pacemaker_rules(req: PacemakerRuleApplyRequest) -> Dict[str, Any]:
    try:
        return apply_pacemaker_rule_update(
            human_approved=req.human_approved,
            project_id=req.project_id,
        )
    except PermissionError as exc:
        raise HTTPException(
            status_code=403,
            detail={"requires_human_approval": True, "message": str(exc)},
        )
    except EvolutionFrozenError as exc:
        raise HTTPException(status_code=403, detail=str(exc))


# --- v0.2.1 / v0.2.2 Universal Drag-and-Drop Mod Loader & Extension Bus ---

class ExtensionImportRequest(BaseModel):
    manifest: Dict[str, Any]
    entry_content: Optional[str] = None


class ExtensionToggleRequest(BaseModel):
    enabled: bool


class ExtensionRunRequest(BaseModel):
    payload: Dict[str, Any] = Field(default_factory=dict)
    human_approved: bool = False


class PluginDropConfirmRequest(BaseModel):
    pending_token: str = Field(..., min_length=1)
    approved: bool = False


@app.get("/api/extensions")
async def api_list_extensions() -> List[Dict[str, Any]]:
    return extension_bus.list_extensions()


@app.post("/api/extensions/reload")
async def api_reload_extensions() -> List[Dict[str, Any]]:
    return extension_bus.reload()


@app.post("/api/extensions/import")
async def api_import_extension(req: ExtensionImportRequest) -> Dict[str, Any]:
    try:
        return extension_bus.import_extension(req.manifest, req.entry_content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _parse_multipart_body(
    content_type: str,
    body: bytes,
) -> Tuple[Dict[str, Tuple[str, str, bytes]], Dict[str, str]]:
    """Pure-Python stdlib multipart/form-data parser fallback.

    Works even when `python-multipart` is not installed in the user's Python venv
    (avoiding Starlette's `AssertionError` / HTTP 500 on `await request.form()`).
    Preserves UTF-8 / RFC 5987 Chinese filenames and exact binary file payloads.
    """
    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.IGNORECASE)
    if not m:
        raise HTTPException(status_code=400, detail="无效的 multipart/form-data 边界")
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delimiter = b"--" + boundary
    if delimiter not in body:
        raise HTTPException(status_code=400, detail="multipart 请求体缺少有效分隔边界")

    files: Dict[str, Tuple[str, str, bytes]] = {}
    fields: Dict[str, str] = {}

    parts = body.split(delimiter)
    for part in parts[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        elif part.startswith(b"\n"):
            part = part[1:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        elif part.endswith(b"\n"):
            part = part[:-1]

        sep_idx = part.find(b"\r\n\r\n")
        sep_len = 4
        if sep_idx == -1:
            sep_idx = part.find(b"\n\n")
            sep_len = 2
        if sep_idx == -1:
            continue

        raw_headers = part[:sep_idx]
        payload = part[sep_idx + sep_len :]

        headers: Dict[str, str] = {}
        for line in raw_headers.splitlines():
            if b":" not in line:
                continue
            hk, hv = line.split(b":", 1)
            try:
                hv_str = hv.decode("utf-8").strip()
            except UnicodeDecodeError:
                hv_str = hv.decode("latin-1").strip()
            headers[hk.decode("latin-1").strip().lower()] = hv_str

        disp = headers.get("content-disposition", "")
        name_m = re.search(r'\bname="([^"]*)"', disp) or re.search(r"\bname=([^;\s]+)", disp)
        if not name_m:
            continue
        field_name = name_m.group(1)

        filename: Optional[str] = None
        fn_star = re.search(r"\bfilename\*\s*=\s*([^'\s]*)'[^']*'([^;\s]+)", disp, re.IGNORECASE)
        if fn_star:
            enc = fn_star.group(1) or "utf-8"
            try:
                filename = urllib.parse.unquote(fn_star.group(2), encoding=enc, errors="replace")
            except LookupError:
                filename = urllib.parse.unquote(fn_star.group(2), encoding="utf-8", errors="replace")
        else:
            fn_m = re.search(r'\bfilename="((?:\\.|[^"\\])*)"', disp) or re.search(
                r"\bfilename=([^;\s]+)", disp
            )
            if fn_m:
                filename = fn_m.group(1).replace('\\"', '"').replace("\\\\", "\\")

        if filename is not None:
            part_mime = headers.get("content-type", "")
            files[field_name] = (filename, part_mime, payload)
        else:
            fields[field_name] = payload.decode("utf-8", errors="replace")

    return files, fields


async def _read_multipart_upload(
    request: Request,
    file_field: str = "file",
    default_filename: str = "attachment.bin",
    missing_detail: str = "请选择或拖入文件 (`file`)",
) -> Tuple[str, str, bytes, Dict[str, str]]:
    """Read an uploaded file from multipart/form-data, falling back to stdlib parser if needed."""
    try:
        form = await request.form()
        upload = form.get(file_field)
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail=missing_detail)
        filename = str(getattr(upload, "filename", "") or default_filename)
        mime_type = str(getattr(upload, "content_type", "") or "")
        raw_bytes = await upload.read()
        fields = {
            str(k): str(v)
            for k, v in form.multi_items()
            if k != file_field and not hasattr(v, "read")
        }
        return filename, mime_type, raw_bytes, fields
    except HTTPException:
        raise
    except (AssertionError, RuntimeError, ImportError) as exc:
        logger.info("request.form() unavailable (%s); using built-in multipart parser", exc)
        body = await request.body()
        files, fields = _parse_multipart_body(request.headers.get("content-type") or "", body)
        item = files.get(file_field)
        if item is None:
            raise HTTPException(status_code=400, detail=missing_detail)
        filename, mime_type, raw_bytes = item
        return filename or default_filename, mime_type, raw_bytes, fields


@app.post("/api/plugins/drop")
async def api_drop_plugin(request: Request) -> Dict[str, Any]:
    """Universal Drag-and-Drop Mod Loader endpoint.
    Accepts either multipart/form-data (`file`) or JSON (`{filename, content_b64 | content, confirmed}`).
    Never silently activates `tool_hook` / sensitive mods without passing the Security Gate.
    """
    ctype = (request.headers.get("content-type") or "").lower()
    filename = ""
    raw_bytes = b""
    confirmed = False

    if "multipart/form-data" in ctype:
        filename, _mime, raw_bytes, fields = await _read_multipart_upload(
            request,
            file_field="file",
            default_filename="mod.bin",
            missing_detail="请拖入或选择插件文件 (`file`)",
        )
        confirmed = str(fields.get("confirmed", "")).lower() in ("1", "true", "yes")
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"请求体解析失败: {exc}")
        filename = str(body.get("filename") or "").strip()
        if not filename:
            raise HTTPException(status_code=400, detail="缺少 filename 字段")
        if body.get("content_b64") is not None:
            try:
                raw_bytes = base64.b64decode(str(body["content_b64"]))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Base64 解码失败: {exc}")
        elif body.get("content") is not None:
            raw_bytes = str(body["content"]).encode("utf-8")
        else:
            raise HTTPException(status_code=400, detail="缺少 content_b64 或 content 内容")
        confirmed = bool(body.get("confirmed", False))

    try:
        return extension_bus.ingest_dropped_file(
            filename=filename,
            raw_bytes=raw_bytes,
            confirmed=confirmed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Plugin drop failed for %s", filename)
        raise HTTPException(status_code=500, detail=f"插件装载失败 ({type(exc).__name__}): {exc}")


@app.post("/api/plugins/drop/confirm")
async def api_confirm_drop_plugin(req: PluginDropConfirmRequest) -> Dict[str, Any]:
    try:
        return extension_bus.confirm_pending_drop(req.pending_token, approved=req.approved)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/plugins/export-playbook-mod")
async def api_export_playbook_mod() -> Response:
    fname, archive_bytes = extension_bus.export_playbook_as_mod(list_playbook(limit=200))
    return Response(
        content=archive_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/api/extensions/{ext_id}/export")
async def api_export_extension(ext_id: str) -> Response:
    try:
        fname, archive_bytes = extension_bus.export_extension_archive(ext_id)
        return Response(
            content=archive_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/extensions/{ext_id}/toggle")
async def api_toggle_extension(ext_id: str, req: ExtensionToggleRequest) -> Dict[str, Any]:
    try:
        updated = extension_bus.set_enabled(ext_id, req.enabled)
        return {"extension": updated, "active_theme_css": extension_bus.get_active_theme_css()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/extensions/{ext_id}")
async def api_delete_extension(ext_id: str) -> Dict[str, Any]:
    ok = extension_bus.delete_extension(ext_id)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到该外部插件")
    return {"deleted": True, "id": ext_id, "active_theme_css": extension_bus.get_active_theme_css()}


@app.get("/api/extensions/theme.css", response_class=PlainTextResponse)
async def api_active_theme_css() -> PlainTextResponse:
    return PlainTextResponse(extension_bus.get_active_theme_css(), media_type="text/css; charset=utf-8")


@app.post("/api/extensions/{ext_id}/run")
async def api_run_extension(ext_id: str, req: ExtensionRunRequest) -> Dict[str, Any]:
    try:
        return await extension_bus.execute_external_tool(
            ext_id=ext_id,
            payload=req.payload,
            human_approved=req.human_approved,
        )
    except PermissionApprovalRequired as exc:
        raise HTTPException(
            status_code=403,
            detail={
                "requires_approval": True,
                "ext_id": exc.ext_id,
                "permissions": exc.permissions,
                "message": str(exc),
            },
        )
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --- Multi-Turn Working Memory Sessions (`/api/sessions`) ---

class SessionCreateRequest(BaseModel):
    session_id: Optional[str] = None
    title: str = Field(default="", max_length=80)
    project_id: str = Field(default="global")


class SessionRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)


def _enrich_session_spend(sess: Dict[str, Any]) -> Dict[str, Any]:
    sid = str(sess.get("session_id") or "").strip()
    if sid:
        sess["session_spent_cny"] = round(get_session_spent_cny(sid), 4)
    return sess


@app.get("/api/sessions")
async def api_list_sessions(limit: int = 30) -> List[Dict[str, Any]]:
    return [_enrich_session_spend(s) for s in session_store.list_sessions(limit=limit)]


@app.post("/api/sessions")
async def api_create_session(req: SessionCreateRequest) -> Dict[str, Any]:
    return _enrich_session_spend(
        session_store.ensure_session(
            session_id=req.session_id,
            project_id=req.project_id,
            title=req.title,
        )
    )


@app.get("/api/sessions/{session_id}")
async def api_get_session(session_id: str) -> Dict[str, Any]:
    sess = session_store.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="未找到该会话")
    return _enrich_session_spend(sess)


@app.put("/api/sessions/{session_id}")
async def api_rename_session(session_id: str, req: SessionRenameRequest) -> Dict[str, Any]:
    ok = session_store.rename_session(session_id, req.title)
    if not ok:
        # Ensure session exists so renaming an unpersisted fresh session succeeds cleanly
        session_store.ensure_session(session_id=session_id, title=req.title)
    return session_store.get_session(session_id) or {"session_id": session_id, "title": req.title}


@app.delete("/api/sessions/{session_id}")
async def api_delete_session(session_id: str) -> Dict[str, Any]:
    deleted = session_store.delete_session(session_id)
    return {"deleted": deleted, "session_id": session_id}


# --- Physician Orders (Immediate Sovereignty) + Consultative Order Dialog (`/api/orders`) ---

class PhysicianOrderIssueRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=2000)
    scope: Literal["standing", "session"] = "standing"
    project_id: str = Field(default="global")
    session_id: Optional[str] = None
    directives_override: Optional[Dict[str, Any]] = None
    source: str = Field(default="direct_order")
    consultation_context: Optional[Dict[str, Any]] = None


class PhysicianOrderConsultRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation: List[Dict[str, str]] = Field(default_factory=list)
    project_id: str = Field(default="global")
    session_id: Optional[str] = None
    consult_cloud: bool = Field(default=False)
    cloud_advisor_node: str = Field(default="deepseek")
    skill_ids: List[str] = Field(default_factory=list)


@app.get("/api/orders")
async def api_list_orders(
    project_id: Optional[str] = None,
    session_id: Optional[str] = None,
    active_only: bool = True,
) -> Dict[str, Any]:
    return {
        "orders": list_physician_orders(
            active_only=active_only,
            project_id=project_id,
            session_id=session_id,
        ),
        "ward_status": build_local_ward_status_summary(
            project_id=project_id or "global",
            session_id=session_id,
        ),
        "brain_specialization_count": count_brain_specialization_samples(),
    }


@app.post("/api/orders")
async def api_issue_order(req: PhysicianOrderIssueRequest) -> Dict[str, Any]:
    """Issue a physician order that takes effect IMMEDIATELY (zero self-approval queue)."""
    try:
        order = issue_physician_order(
            content=req.content,
            scope=req.scope,
            project_id=req.project_id,
            session_id=req.session_id,
            directives_override=req.directives_override,
            source=req.source,
            consultation_context=req.consultation_context,
        )
        return {
            "order": order,
            "orders": list_physician_orders(active_only=True),
            "brain_specialization_count": count_brain_specialization_samples(),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/orders/{order_id}/stop")
async def api_stop_order(order_id: str) -> Dict[str, Any]:
    """1-click 停嘱: immediately deactivate a physician order."""
    try:
        stopped = stop_physician_order(order_id)
        return {
            "order": stopped,
            "orders": list_physician_orders(active_only=True),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/orders/{order_id}")
async def api_delete_order(order_id: str) -> Dict[str, Any]:
    deleted = delete_physician_order(order_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="未找到该医嘱")
    return {"deleted": True, "id": order_id, "orders": list_physician_orders(active_only=True)}


@app.post("/api/orders/consult")
async def api_consult_order(req: PhysicianOrderConsultRequest) -> Dict[str, Any]:
    """Consultative Order Dialog (`医嘱共商`) with model-agnostic local MLX brain
    + optional cloud advisor guarded by 5-layer BBB & allowlist security redlines.
    """
    settings = load_settings()
    active_skills = skills_workshop.select_for_task(
        req.message,
        explicit_ids=req.skill_ids,
        top_k_specialist=2,
    )
    local_only_locked = skills_workshop.requires_local_only(active_skills)
    return await consult_on_physician_order(
        message=req.message,
        conversation=req.conversation,
        adapter=adapter,
        settings=settings,
        project_id=req.project_id,
        session_id=req.session_id,
        consult_cloud=req.consult_cloud,
        cloud_advisor_node=req.cloud_advisor_node,
        local_only_locked=local_only_locked,
    )


@app.get("/api/brain/specialization")
async def api_brain_specialization(limit: int = 50) -> Dict[str, Any]:
    return {
        "count": count_brain_specialization_samples(),
        "samples": list_brain_specialization_samples(limit=limit),
    }


# --- Multimodal Attachments (`/api/attachments`) ---

@app.post("/api/attachments")
async def api_upload_attachment(request: Request) -> Dict[str, Any]:
    """Upload a multimodal attachment (image, document, video, or audio) for Luma chat/swarm."""
    ctype = (request.headers.get("content-type") or "").lower()
    filename = ""
    raw_bytes = b""
    mime_type = ""

    if "multipart/form-data" in ctype:
        filename, mime_type, raw_bytes, _fields = await _read_multipart_upload(
            request,
            file_field="file",
            default_filename="attachment.bin",
            missing_detail="请选择或拖入附件文件 (`file`)",
        )
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"请求体解析失败: {exc}")
        filename = str(body.get("filename") or "").strip()
        mime_type = str(body.get("mime_type") or "").strip()
        if not filename:
            raise HTTPException(status_code=400, detail="缺少 filename 字段")
        if body.get("content_b64") is not None:
            try:
                raw_bytes = base64.b64decode(str(body["content_b64"]))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Base64 解码失败: {exc}")
        elif body.get("content") is not None:
            raw_bytes = str(body["content"]).encode("utf-8")
        else:
            raise HTTPException(status_code=400, detail="缺少 content_b64 或 content")

    try:
        return ingest_attachment(filename=filename, raw_bytes=raw_bytes, mime_type=mime_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Attachment upload failed for %s", filename)
        raise HTTPException(status_code=500, detail=f"附件处理失败 ({type(exc).__name__}): {exc}")


@app.get("/api/attachments/{att_id}")
async def api_get_attachment(att_id: str) -> Dict[str, Any]:
    rec = get_attachment_record(att_id)
    if not rec:
        raise HTTPException(status_code=404, detail="未找到该附件")
    pub = dict(rec)
    pub.pop("stored_path", None)
    pub.pop("keyframe_paths", None)
    return pub


@app.delete("/api/attachments/{att_id}")
async def api_delete_attachment(att_id: str) -> Dict[str, Any]:
    ok = delete_attachment(att_id)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到该附件")
    return {"deleted": True, "id": att_id}


# --- Daily & Monthly Billing Summary (`/api/billing/summary`) ---

@app.get("/api/billing/summary")
async def api_billing_summary() -> Dict[str, Any]:
    return get_billing_summary()


# --- Kanade Notebook Workspace (`/api/notebooks/{project_id}/*`) ---

class NotebookSourcePatchRequest(BaseModel):
    enabled: Optional[bool] = None
    bbb_scope: Optional[str] = None
    title: Optional[str] = None


class NotebookImportSessionRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    bbb_scope: Literal["cloud_sanitized", "local_only"] = "cloud_sanitized"


class NotebookNoteRequest(BaseModel):
    title: str = Field(default="")
    content: str = Field(..., min_length=1)
    tags: List[str] = Field(default_factory=list)


class NotebookMemoryMdRequest(BaseModel):
    content: str = Field(default="")


class BrainTopologyUpdateRequest(BaseModel):
    mode: Optional[Literal["auto", "emergent", "reflex", "hybrid_dual", "council", "local_offline"]] = None
    conductor_node: Optional[str] = None
    thalamus_node: Optional[str] = None
    cloud_cortex_node: Optional[str] = None
    hands_node: Optional[str] = None
    slow_brain_pool: Optional[List[str]] = None
    auto_failover_on_timeout: Optional[bool] = None
    timeout_cooldown_sec: Optional[int] = None


class SynapticFreezeRequest(BaseModel):
    frozen: bool


class SynapticRollbackRequest(BaseModel):
    generation: Optional[int] = None


class SynapticSlowLoopRequest(BaseModel):
    task_sig: str = Field(default="general")
    slow_brain_node: Optional[str] = None


@app.get("/api/notebooks/{project_id}/sources")
async def api_list_notebook_sources(project_id: str) -> Dict[str, Any]:
    return {
        "project_id": project_id,
        "sources": list_notebook_sources(project_id),
        "notes": list_notebook_notes(project_id),
    }


@app.post("/api/notebooks/{project_id}/sources")
async def api_add_notebook_source(project_id: str, request: Request) -> Dict[str, Any]:
    """Upload a PDF/Doc/Image/Text or external AI conversation export into Project Sources."""
    ctype = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" in ctype:
        filename, mime_type, raw_bytes, fields = await _read_multipart_upload(
            request,
            file_field="file",
            default_filename="source.txt",
            missing_detail="请选择或拖入项目资料文件 (`file`)",
        )
        bbb_scope = fields.get("bbb_scope", "cloud_sanitized")
        as_conv = str(fields.get("as_conversation", "")).lower() in ("1", "true", "yes")
        try:
            src = add_file_source_to_notebook(
                project_id=project_id,
                filename=filename,
                raw_bytes=raw_bytes,
                mime_type=mime_type,
                bbb_scope="local_only" if bbb_scope == "local_only" else "cloud_sanitized",
                as_conversation=as_conv,
            )
            return {"source": src, "sources": list_notebook_sources(project_id)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("Notebook source upload failed for %s", filename)
            raise HTTPException(status_code=500, detail=f"资料导入失败 ({type(exc).__name__}): {exc}")

    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"请求体解析失败: {exc}")

    bbb = "local_only" if body.get("bbb_scope") == "local_only" else "cloud_sanitized"
    as_conv = bool(body.get("as_conversation", False))
    if body.get("content_b64") is not None:
        raw_bytes = base64.b64decode(str(body["content_b64"]))
        filename = str(body.get("filename") or body.get("title") or "source.bin")
        src = add_file_source_to_notebook(
            project_id=project_id,
            filename=filename,
            raw_bytes=raw_bytes,
            mime_type=str(body.get("mime_type") or ""),
            bbb_scope=bbb,
            as_conversation=as_conv,
        )
    elif as_conv and body.get("content") is not None:
        filename = str(body.get("filename") or body.get("title") or "conversation.md")
        src = add_file_source_to_notebook(
            project_id=project_id,
            filename=filename,
            raw_bytes=str(body["content"]).encode("utf-8"),
            bbb_scope=bbb,
            as_conversation=True,
        )
    else:
        src = add_text_source_to_notebook(
            project_id=project_id,
            title=str(body.get("title") or body.get("filename") or "文本资料"),
            content=str(body.get("content") or ""),
            kind=str(body.get("kind") or "note"),
            origin=str(body.get("origin") or "manual_text"),
            bbb_scope=bbb,
        )
    return {"source": src, "sources": list_notebook_sources(project_id)}


@app.post("/api/notebooks/{project_id}/sources/import-session")
async def api_import_session_to_notebook(project_id: str, req: NotebookImportSessionRequest) -> Dict[str, Any]:
    sess = session_store.get_session(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="未找到该历史会话")
    src = import_kanade_session_to_notebook(
        project_id=project_id,
        session_data=sess,
        bbb_scope=req.bbb_scope,
    )
    return {"source": src, "sources": list_notebook_sources(project_id)}


@app.patch("/api/notebooks/{project_id}/sources/{source_id}")
async def api_update_notebook_source(
    project_id: str,
    source_id: str,
    req: NotebookSourcePatchRequest,
) -> Dict[str, Any]:
    try:
        updated = update_notebook_source(
            project_id,
            source_id,
            enabled=req.enabled,
            bbb_scope=req.bbb_scope,
            title=req.title,
        )
        return {"source": updated, "sources": list_notebook_sources(project_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/notebooks/{project_id}/sources/{source_id}")
async def api_delete_notebook_source(project_id: str, source_id: str) -> Dict[str, Any]:
    ok = delete_notebook_source(project_id, source_id)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到该资料源")
    return {"deleted": True, "id": source_id, "sources": list_notebook_sources(project_id)}


@app.post("/api/notebooks/{project_id}/notes")
async def api_save_notebook_note(project_id: str, req: NotebookNoteRequest) -> Dict[str, Any]:
    try:
        note = save_notebook_note(project_id, req.title, req.content, tags=req.tags)
        return {"note": note, "notes": list_notebook_notes(project_id)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/notebooks/{project_id}/notes/{note_id}/promote")
async def api_promote_note_to_source(project_id: str, note_id: str) -> Dict[str, Any]:
    try:
        src = promote_note_to_source(project_id, note_id)
        return {
            "source": src,
            "sources": list_notebook_sources(project_id),
            "notes": list_notebook_notes(project_id),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/notebooks/{project_id}/notes/{note_id}")
async def api_delete_notebook_note(project_id: str, note_id: str) -> Dict[str, Any]:
    ok = delete_notebook_note(project_id, note_id)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到该笔记")
    return {"deleted": True, "id": note_id, "notes": list_notebook_notes(project_id)}


# --- Project Semantic MEMORY.md & Cross-Session FTS5 Episodic Recall ---

@app.get("/api/notebooks/{project_id}/memory")
async def api_get_project_memory_md(project_id: str) -> Dict[str, Any]:
    return {"project_id": project_id, "content": read_semantic_memory_md(project_id)}


@app.put("/api/notebooks/{project_id}/memory")
async def api_put_project_memory_md(project_id: str, req: NotebookMemoryMdRequest) -> Dict[str, Any]:
    saved = write_semantic_memory_md(project_id, req.content)
    return {"project_id": project_id, "content": saved}


@app.get("/api/memory/episodic/search")
async def api_search_episodic_memory(
    q: str = "",
    project_id: Optional[str] = None,
    exclude_session_id: Optional[str] = None,
    limit: int = 6,
) -> Dict[str, Any]:
    hits = session_store.search_episodic_memory(
        q,
        project_id=project_id,
        exclude_session_id=exclude_session_id,
        limit=limit,
    )
    return {"query": q, "count": len(hits), "hits": hits}


# --- Dynamic Brain Topology (`/api/brain/topology`) & Dual-Track Local Evolution (`/api/evolution/dual`) ---

@app.get("/api/brain/topology")
async def api_get_brain_topology() -> Dict[str, Any]:
    all_nodes = list_registry_nodes()
    local_nodes = [
        {"id": n.id, "display_name": n.display_name, "model_id": n.model_id, "enabled": n.enabled}
        for n in all_nodes
        if n.provider_type == "mlx_local"
    ]
    cloud_nodes = [
        {
            "id": n.id,
            "display_name": n.display_name,
            "model_id": n.model_id,
            "provider_type": n.provider_type,
            "enabled": n.enabled,
        }
        for n in all_nodes
        if n.provider_type != "mlx_local"
    ]
    return {
        "config": load_brain_topology_config(),
        "health": get_node_health_snapshot(),
        "local_nodes": local_nodes,
        "cloud_nodes": cloud_nodes,
        "synaptic": load_synaptic_weights(),
    }


@app.put("/api/brain/topology")
async def api_update_brain_topology(req: BrainTopologyUpdateRequest) -> Dict[str, Any]:
    patch = {k: v for k, v in req.model_dump().items() if v is not None}
    cfg = save_brain_topology_config(patch)
    return {"config": cfg, "health": get_node_health_snapshot()}


@app.post("/api/brain/topology/reset-health")
async def api_reset_brain_health() -> Dict[str, Any]:
    reset_node_health()
    return {"reset": True, "health": get_node_health_snapshot()}


# --- Synaptic Swarm Microkernel Plasticity & Sovereignty (`/api/synaptic/*`) ---

@app.get("/api/synaptic/state")
async def api_get_synaptic_state(project_id: Optional[str] = None) -> Dict[str, Any]:
    weights = load_synaptic_weights()
    active_orders = list_physician_orders(active_only=True, project_id=project_id)
    pitfalls = list_error_kb(limit=12)
    playbook = list_playbook(limit=12)
    rhythms = list_available_rhythms(weights)
    label_map = {r["id"]: r["label"] for r in rhythms}
    return {
        "weights": weights,
        "active_pool": weights.get("active_pool", "engineering_build"),
        "pool_labels": {**POOL_LABELS, **label_map},
        "neuromodulator_pools": weights.get("neuromodulator_pools") or DEFAULT_NEUROMODULATOR_POOLS,
        "rhythms": rhythms,
        "orders": active_orders,
        "pitfalls": pitfalls,
        "playbook": playbook,
        "dual_evolution": get_dual_evolution_summary(limit=8),
    }


@app.post("/api/synaptic/freeze")
async def api_freeze_synaptic_evolution(req: SynapticFreezeRequest) -> Dict[str, Any]:
    weights = set_synaptic_evolution_frozen(req.frozen)
    return {"frozen": bool(weights.get("frozen")), "weights": weights}


@app.post("/api/synaptic/rollback")
async def api_rollback_synaptic_generation(req: SynapticRollbackRequest) -> Dict[str, Any]:
    try:
        weights = rollback_synaptic_generation(req.generation)
        return {"rolled_back": True, "weights": weights}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/synaptic/slow-loop")
async def api_trigger_synaptic_slow_loop(req: SynapticSlowLoopRequest) -> Dict[str, Any]:
    settings = load_settings()
    topo = load_brain_topology_config()
    if topo.get("mode") == "local_offline":
        return {"promoted": False, "reason": "当前处于纯本地离线模式，禁止唤醒云端慢思考"}
    slow_pool = list(topo.get("slow_brain_pool") or ["cf_opus", "cf_astra", "deepseek"])
    chosen = req.slow_brain_node or (slow_pool[0] if slow_pool else "cf_opus")
    return await run_slow_loop_formula_draft(
        adapter=adapter,
        settings=settings,
        slow_brain_node=chosen,
        task_sig=req.task_sig,
        local_only_locked=False,
    )


# --- Pluggable Plugin REST APIs: `rhythm_architect` (节律调谐器) ---

class RhythmToggleRequest(BaseModel):
    enabled: bool


class RhythmApproveRequest(BaseModel):
    display_name: Optional[str] = Field(default=None, max_length=40)
    color_hex: Optional[str] = Field(default=None, max_length=16)
    bind_to_project_id: Optional[str] = None


class RhythmOverrideRequest(BaseModel):
    turn_id: str = Field(default="")
    project_id: str = Field(default="global")
    prompt: str = Field(default="")
    from_rhythm: str = Field(default="")
    to_rhythm: str = Field(..., min_length=1)


class RhythmProjectDefaultsRequest(BaseModel):
    project_id: Optional[str] = None
    preferred_rhythm: Optional[str] = None
    defaults: Optional[Dict[str, str]] = None


def _require_rhythm_architect_engine():
    inst = plugins.get_instance("rhythm_architect")
    eng = getattr(inst, "engine", None) if inst is not None else None
    if eng is None:
        raise HTTPException(status_code=404, detail="未装载 rhythm_architect 插件")
    return eng


@app.get("/api/plugins/rhythm_architect/status")
async def api_rhythm_architect_status() -> Dict[str, Any]:
    eng = _require_rhythm_architect_engine()
    return eng.get_status_summary()


@app.post("/api/plugins/rhythm_architect/toggle")
async def api_rhythm_architect_toggle(req: RhythmToggleRequest) -> Dict[str, Any]:
    eng = _require_rhythm_architect_engine()
    enabled = eng.set_enabled(req.enabled)
    return {"enabled": enabled, "status": eng.get_status_summary()}


@app.get("/api/plugins/rhythm_architect/proposals")
async def api_rhythm_architect_proposals(status: Optional[str] = "pending") -> Dict[str, Any]:
    eng = _require_rhythm_architect_engine()
    summary = eng.get_status_summary()
    return {
        "enabled": summary["enabled"],
        "proposals": eng.list_proposals(status=status or None),
        "capacity_notice": summary.get("capacity_notice"),
        "total_rhythms": summary["total_rhythms"],
        "max_rhythms": summary["max_rhythms"],
    }


@app.post("/api/plugins/rhythm_architect/proposals/{proposal_id}/approve")
async def api_rhythm_architect_approve(proposal_id: str, req: RhythmApproveRequest) -> Dict[str, Any]:
    eng = _require_rhythm_architect_engine()
    try:
        return eng.approve_proposal(
            proposal_id,
            display_name=req.display_name,
            color_hex=req.color_hex,
            bind_to_project_id=req.bind_to_project_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/plugins/rhythm_architect/proposals/{proposal_id}/dismiss")
async def api_rhythm_architect_dismiss(proposal_id: str) -> Dict[str, Any]:
    eng = _require_rhythm_architect_engine()
    try:
        return eng.dismiss_proposal(proposal_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/plugins/rhythm_architect/override")
async def api_rhythm_architect_override(req: RhythmOverrideRequest) -> Dict[str, Any]:
    eng = _require_rhythm_architect_engine()
    try:
        rec = eng.record_override(
            turn_id=req.turn_id,
            project_id=req.project_id,
            prompt=req.prompt,
            from_rhythm=req.from_rhythm,
            to_rhythm=req.to_rhythm,
        )
        return {"saved": True, "override": rec}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/plugins/rhythm_architect/project-defaults")
async def api_rhythm_architect_get_project_defaults() -> Dict[str, Any]:
    eng = _require_rhythm_architect_engine()
    return {
        "defaults": eng.get_project_defaults(),
        "available_rhythms": list_available_rhythms(),
    }


@app.put("/api/plugins/rhythm_architect/project-defaults")
async def api_rhythm_architect_put_project_defaults(req: RhythmProjectDefaultsRequest) -> Dict[str, Any]:
    eng = _require_rhythm_architect_engine()
    try:
        if req.defaults is not None:
            updated = eng.update_project_defaults(req.defaults)
        elif req.project_id and req.preferred_rhythm:
            updated = eng.set_project_default(req.project_id, req.preferred_rhythm)
        else:
            raise HTTPException(status_code=400, detail="请提供 project_id + preferred_rhythm 或 defaults 映射")
        return {"defaults": updated}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/evolution/dual")
async def api_get_dual_evolution(limit: int = 12) -> Dict[str, Any]:
    return get_dual_evolution_summary(limit=limit)


@app.get("/api/evolution/dual/export/{track}")
async def api_export_dual_evolution(track: Literal["conductor", "worker"]) -> Response:
    fname, body = export_dual_track_jsonl(track)
    return Response(
        content=body.encode("utf-8"),
        media_type="application/jsonl; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# ==============================================================================
# Kanade v0.4 APIs: Three-State Node Seats, Rhythm Knobs, Grand Score & Global
# Prefs, Experience Distillation Rules, Session Attachments & Symphony Control
# ==============================================================================

from kernel.dual_evolution import (
    delete_experience_rule,
    distill_experience_rule,
    list_experience_rules,
)
from kernel.memory import (
    read_global_preferences,
    read_grand_score,
    write_global_preferences,
    write_grand_score,
)
from kernel.notebook import (
    list_session_attachments,
    promote_session_attachment_to_project,
)
from kernel.symphony import (
    ACTIVE_SYMPHONIES,
    apply_squad_baton,
    approve_symphony_plan,
    execute_squad_recursive,
    plan_symphony_tree,
)
from kernel.synaptic_evolution import (
    get_standby_suggestions,
    update_rhythm_pool_params,
)


class NodeSeatUpdateRequest(BaseModel):
    node_id: str = Field(..., min_length=1, max_length=80)
    mode: Optional[Literal["active", "standby", "disabled"]] = None
    role: Optional[Literal["commander", "worker", "auto"]] = None


@app.put("/api/nodes/seat")
async def api_update_node_seat(req: NodeSeatUpdateRequest) -> Dict[str, Any]:
    s = load_settings()
    if req.mode is not None:
        s.set_node_mode(req.node_id, req.mode)
    if req.role is not None:
        s.node_roles[req.node_id] = req.role
    saved = save_settings(s)
    return {
        "node_id": req.node_id,
        "mode": saved.get_node_mode(req.node_id),
        "role": saved.get_node_role(req.node_id),
        "node_modes": saved.node_modes,
        "node_roles": saved.node_roles,
    }


@app.get("/api/nodes/standby-suggestions")
async def api_get_standby_suggestions() -> Dict[str, Any]:
    s = load_settings()
    return {"suggestions": get_standby_suggestions(s.node_modes)}


class RhythmParamsUpdateRequest(BaseModel):
    mu: Optional[float] = None
    rho: Optional[float] = None
    beta: Optional[float] = None
    alpha_same_model: Optional[float] = None
    alpha_cross_vendor: Optional[float] = None
    depth_bias: Optional[float] = None
    lead_worker_ratio: Optional[float] = None
    human_gate: Optional[Literal["auto", "plan_gate", "milestone"]] = None


@app.put("/api/rhythm/{pool_name}/params")
async def api_update_rhythm_params(pool_name: str, req: RhythmParamsUpdateRequest) -> Dict[str, Any]:
    try:
        return update_rhythm_pool_params(pool_name, req.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


class TextDocRequest(BaseModel):
    content: str = Field(default="")


@app.get("/api/memory/global-prefs")
async def api_get_global_prefs() -> Dict[str, Any]:
    return {"content": read_global_preferences()}


@app.put("/api/memory/global-prefs")
async def api_put_global_prefs(req: TextDocRequest) -> Dict[str, Any]:
    return {"content": write_global_preferences(req.content)}


@app.get("/api/memory/grand-score/{project_id}")
async def api_get_grand_score(project_id: str) -> Dict[str, Any]:
    return {"project_id": project_id, "content": read_grand_score(project_id)}


@app.put("/api/memory/grand-score/{project_id}")
async def api_put_grand_score(project_id: str, req: TextDocRequest) -> Dict[str, Any]:
    return {"project_id": project_id, "content": write_grand_score(project_id, req.content)}


class ExperienceRuleCreateRequest(BaseModel):
    rule_text: str = Field(..., min_length=2, max_length=240)
    category: Literal["blueprint", "worker_pitfall", "style_pref"] = "worker_pitfall"
    project_id: str = Field(default="global")
    source: str = Field(default="manual")
    context_tags: List[str] = Field(default_factory=list)


@app.get("/api/evolution/experience")
async def api_list_experience_rules(project_id: Optional[str] = None, include_global: bool = True) -> Dict[str, Any]:
    return {"rules": list_experience_rules(project_id=project_id, include_global=include_global)}


@app.post("/api/evolution/experience")
async def api_add_experience_rule(req: ExperienceRuleCreateRequest) -> Dict[str, Any]:
    rule = distill_experience_rule(
        rule_text=req.rule_text,
        category=req.category,
        project_id=req.project_id,
        source=req.source,
        context_tags=req.context_tags,
    )
    return {"rule": rule, "rules": list_experience_rules(project_id=req.project_id)}


@app.delete("/api/evolution/experience/{rule_id}")
async def api_delete_experience_rule(rule_id: str) -> Dict[str, Any]:
    ok = delete_experience_rule(rule_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Experience rule not found")
    return {"deleted": True, "id": rule_id}


class PromoteAttachmentRequest(BaseModel):
    target_project_id: str = Field(..., min_length=1)


@app.get("/api/sessions/{session_id}/attachments")
async def api_list_session_attachments(session_id: str) -> Dict[str, Any]:
    return {"session_id": session_id, "attachments": list_session_attachments(session_id)}


@app.post("/api/sessions/{session_id}/attachments/{source_id}/promote")
async def api_promote_session_attachment(
    session_id: str, source_id: str, req: PromoteAttachmentRequest
) -> Dict[str, Any]:
    try:
        promoted = promote_session_attachment_to_project(session_id, source_id, req.target_project_id)
        return {"promoted": promoted}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/sessions/{session_id}/move-project")
async def api_move_session_to_project(session_id: str, req: PromoteAttachmentRequest) -> Dict[str, Any]:
    """Archive/upload a Daily Chat into a target Project Notebook and migrate its session attachments."""
    target_pid = (req.target_project_id or "").strip()
    if not target_pid:
        raise HTTPException(status_code=400, detail="target_project_id is required")
    session_store.ensure_session(session_id, project_id="global")
    ok = session_store.move_session_to_project(session_id, target_pid)
    migrated_atts = 0
    for att in list_session_attachments(session_id):
        try:
            promote_session_attachment_to_project(session_id, str(att["id"]), target_pid)
            migrated_atts += 1
        except Exception:
            pass
    return {
        "moved": ok,
        "session_id": session_id,
        "project_id": target_pid,
        "migrated_attachments": migrated_atts,
    }


class SymphonyPlanRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    project_id: str = Field(default="global")
    pool_name: str = Field(default="engineering_build")
    complexity_score: float = Field(default=0.75, ge=0.0, le=1.0)
    explicit_depth: Optional[int] = Field(default=None, ge=1, le=5)
    tracks: Optional[List[Dict[str, Any]]] = None


class SymphonyApproveRequest(BaseModel):
    patches: List[Dict[str, Any]] = Field(default_factory=list)
    remove_squad_ids: List[str] = Field(default_factory=list)
    shared_contract_append: str = Field(default="")


class SymphonyBatonRequest(BaseModel):
    squad_id: str = Field(..., min_length=1)
    action: Literal["pause", "retry", "steer", "lock", "unlock"]
    directive: str = Field(default="")


@app.post("/api/symphony/plan")
async def api_symphony_plan(req: SymphonyPlanRequest) -> Dict[str, Any]:
    s = load_settings()
    active_nodes = [
        n.id for n in list_registry_nodes()
        if n.provider_type != "mlx_local" and s.get_node_mode(n.id, n.enabled) == "active"
    ]
    if not active_nodes:
        active_nodes = ["deepseek", "cf_opus"]
    sym = plan_symphony_tree(
        prompt=req.prompt,
        project_id=req.project_id,
        available_nodes=active_nodes,
        settings=s,
        pool_name=req.pool_name,
        tracks=req.tracks,
        complexity_score=req.complexity_score,
        explicit_depth=req.explicit_depth,
    )
    return sym.to_dict()


@app.post("/api/symphony/{symphony_id}/approve")
async def api_symphony_approve(symphony_id: str, req: SymphonyApproveRequest) -> Dict[str, Any]:
    try:
        sym = approve_symphony_plan(
            symphony_id,
            patches=req.patches,
            remove_squad_ids=req.remove_squad_ids,
            shared_contract_append=req.shared_contract_append,
        )
        return sym.to_dict()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/symphony/{symphony_id}/baton")
async def api_symphony_baton(symphony_id: str, req: SymphonyBatonRequest) -> Dict[str, Any]:
    try:
        return apply_squad_baton(symphony_id, req.squad_id, req.action, directive=req.directive)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/symphony/{symphony_id}/execute")
async def api_symphony_execute(symphony_id: str) -> Dict[str, Any]:
    sym = ACTIVE_SYMPHONIES.get(symphony_id)
    if sym is None:
        raise HTTPException(status_code=404, detail="Symphony session not found")
    s = load_settings()

    async def _call(node_id: str, prompt_text: str) -> str:
        res = await router_engine.adapter.call_cloud_node(
            node_id=node_id,
            prompt=prompt_text,
            system_prompt="你是 Kanade 交响工程乐团成员，请严格遵守共享契约，直接输出干净、可交付的专业成果。",
            settings=s,
            max_tokens=8192,
        )
        return res.content if res.ok else f"[{node_id} 暂未响应: {res.error}]"

    final_output = await execute_squad_recursive(sym.root, symphony=sym, call_node_fn=_call)
    return {"symphony": sym.to_dict(), "final_output": final_output}


# ==============================================================================
# Kanade v0.5 Kernel Plugins REST APIs:
# #1 web_pubmed_verifier · #5 budget_metronome · #6 privacy_shield · #7 mcp_bridge
# ==============================================================================

def _require_plugin_engine(plugin_id: str):
    inst = plugins.get_instance(plugin_id)
    if inst is None or not hasattr(inst, "engine"):
        raise HTTPException(status_code=404, detail=f"未装载插件: {plugin_id}")
    return inst.engine


class EvidenceSearchRequest(BaseModel):
    query: str
    sources: Optional[List[str]] = None
    limit: Optional[int] = None


class BudgetResetRequest(BaseModel):
    today_only: bool = True


class PrivacyPreviewRequest(BaseModel):
    text: str


class MCPToggleRequest(BaseModel):
    enabled: bool


class MCPToolCallRequest(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    approved: bool = False


# --- #1 Web & PubMed/arXiv Evidence Verifier ---

@app.get("/api/plugins/web_pubmed_verifier/status")
async def api_evidence_verifier_status() -> Dict[str, Any]:
    return _require_plugin_engine("web_pubmed_verifier").get_status()


@app.put("/api/plugins/web_pubmed_verifier/config")
async def api_evidence_verifier_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("web_pubmed_verifier")
    return {"config": eng.update_config(payload), "status": eng.get_status()}


@app.post("/api/plugins/web_pubmed_verifier/search")
async def api_evidence_verifier_search(req: EvidenceSearchRequest) -> Dict[str, Any]:
    eng = _require_plugin_engine("web_pubmed_verifier")
    return await eng.verify_and_retrieve(req.query, sources=req.sources, limit_per_source=req.limit)


# --- #5 Budget Metronome ---

@app.get("/api/plugins/budget_metronome/dashboard")
async def api_budget_metronome_dashboard() -> Dict[str, Any]:
    return _require_plugin_engine("budget_metronome").get_dashboard()


@app.put("/api/plugins/budget_metronome/config")
async def api_budget_metronome_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("budget_metronome")
    eng.update_config(payload)
    return eng.get_dashboard()


@app.post("/api/plugins/budget_metronome/reset")
async def api_budget_metronome_reset(req: BudgetResetRequest) -> Dict[str, Any]:
    eng = _require_plugin_engine("budget_metronome")
    eng.clear_ledger(today_only=req.today_only)
    return eng.get_dashboard()


# --- #6 Privacy Shield ---

@app.get("/api/plugins/privacy_shield/status")
async def api_privacy_shield_status() -> Dict[str, Any]:
    return _require_plugin_engine("privacy_shield").get_status()


@app.put("/api/plugins/privacy_shield/config")
async def api_privacy_shield_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _require_plugin_engine("privacy_shield").update_config(payload)


@app.post("/api/plugins/privacy_shield/preview")
async def api_privacy_shield_preview(req: PrivacyPreviewRequest) -> Dict[str, Any]:
    return _require_plugin_engine("privacy_shield").preview(req.text)


# --- #7 MCP Bridge ---

@app.get("/api/plugins/mcp_bridge/status")
async def api_mcp_bridge_status() -> Dict[str, Any]:
    return _require_plugin_engine("mcp_bridge").get_status()


@app.put("/api/plugins/mcp_bridge/config")
async def api_mcp_bridge_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _require_plugin_engine("mcp_bridge").update_config(payload)


@app.post("/api/plugins/mcp_bridge/servers")
async def api_mcp_bridge_upsert_server(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("mcp_bridge")
    try:
        srv = eng.upsert_server(payload)
        return {"server": srv, "status": eng.get_status()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/plugins/mcp_bridge/servers/{server_id}")
async def api_mcp_bridge_delete_server(server_id: str) -> Dict[str, Any]:
    eng = _require_plugin_engine("mcp_bridge")
    deleted = eng.delete_server(server_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"未找到 MCP 服务: {server_id}")
    return {"deleted": True, "status": eng.get_status()}


@app.post("/api/plugins/mcp_bridge/servers/{server_id}/toggle")
async def api_mcp_bridge_toggle_server(server_id: str, req: MCPToggleRequest) -> Dict[str, Any]:
    eng = _require_plugin_engine("mcp_bridge")
    try:
        srv = eng.toggle_server(server_id, req.enabled)
        return {"server": srv, "status": eng.get_status()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/plugins/mcp_bridge/servers/{server_id}/discover")
async def api_mcp_bridge_discover(server_id: str) -> Dict[str, Any]:
    eng = _require_plugin_engine("mcp_bridge")
    try:
        return await eng.discover_tools(server_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/plugins/mcp_bridge/servers/{server_id}/call")
async def api_mcp_bridge_call(server_id: str, req: MCPToolCallRequest) -> Dict[str, Any]:
    eng = _require_plugin_engine("mcp_bridge")
    try:
        return await eng.call_tool(
            server_id,
            req.tool_name,
            req.arguments,
            approved=req.approved,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


class NodeSwapRequest(BaseModel):
    from_node: str
    to_node: str


@app.post("/api/nodes/swap")
async def api_swap_node_immediate(req: NodeSwapRequest) -> Dict[str, Any]:
    """Immediately swap `from_node` -> `to_node` in settings seats AND routing rules (takes effect on next turn)."""
    from_n = str(req.from_node or "").strip()
    to_n = str(req.to_node or "").strip()
    if not from_n or not to_n or from_n == to_n:
        raise HTTPException(status_code=400, detail="请提供不同的源节点与目标节点 ID")

    # 1. Update seat modes in settings.json: promote to_n to active, move from_n to standby
    s = load_settings()
    s.node_modes = dict(s.node_modes or {})
    s.enabled_nodes = dict(s.enabled_nodes or {})
    s.node_modes[to_n] = "active"
    s.enabled_nodes[to_n] = True
    if from_n != "local_mlx":
        s.node_modes[from_n] = "standby"
        s.enabled_nodes[from_n] = False
    save_settings(s)

    # 2. Update live routing rules & persistent node_replacements map
    from kernel.evolution import RULES_PATH, get_rules
    rules = get_rules()
    routing = rules.setdefault("routing", {})
    default_nodes = list(routing.get("default_swarm_nodes") or [])
    new_default = [to_n if n == from_n else n for n in default_nodes]
    if to_n not in new_default:
        new_default.insert(0, to_n)
    routing["default_swarm_nodes"] = list(dict.fromkeys(new_default))
    replacements = dict(rules.get("node_replacements") or {})
    # Avoid cycles: if to_n previously mapped elsewhere, clear it
    replacements.pop(to_n, None)
    replacements[from_n] = to_n
    rules["node_replacements"] = replacements
    rules["pruned_nodes"] = [n for n in (rules.get("pruned_nodes") or []) if n != to_n]
    rules.setdefault("synapse_weights", {})[f"contract->{to_n}"] = 0.90
    RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
    RULES_PATH.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "from_node": from_n,
        "to_node": to_n,
        "settings": s.model_dump(),
        "rules": rules,
    }


# ==============================================================================
# Kanade v0.6 Plugins REST APIs:
# persona_aria · score_branch · skydive_fogg (QQMusic/Notes/ICS) · cloud_launchpad
# ==============================================================================

# --- Persona Aria (声部人格) ---

@app.get("/api/plugins/persona_aria/status")
async def api_persona_aria_status(project_id: str = "", session_id: str = "") -> Dict[str, Any]:
    return _require_plugin_engine("persona_aria").get_status(project_id=project_id, session_id=session_id)


@app.post("/api/plugins/persona_aria/personas")
async def api_persona_aria_upsert(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("persona_aria")
    try:
        p = eng.upsert_persona(payload)
        return {"persona": p, "status": eng.get_status()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/plugins/persona_aria/personas/{persona_id}")
async def api_persona_aria_delete(persona_id: str) -> Dict[str, Any]:
    eng = _require_plugin_engine("persona_aria")
    if not eng.delete_persona(persona_id):
        raise HTTPException(status_code=404, detail="未找到可删除的自定义人格")
    return {"deleted": True, "status": eng.get_status()}


@app.post("/api/plugins/persona_aria/bind-project")
async def api_persona_aria_bind_project(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("persona_aria")
    try:
        pid = str(payload.get("project_id") or "")
        b = eng.bind_project(
            pid,
            persona_id=str(payload.get("persona_id") or ""),
            custom_name=str(payload.get("custom_name") or ""),
            custom_prompt=str(payload.get("custom_prompt") or ""),
        )
        return {"binding": b, "status": eng.get_status(project_id=pid)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/plugins/persona_aria/bind-conversation")
async def api_persona_aria_bind_conversation(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("persona_aria")
    try:
        sid = str(payload.get("session_id") or "")
        pid = str(payload.get("project_id") or "")
        b = eng.bind_conversation(
            sid,
            persona_id=str(payload.get("persona_id") or ""),
            custom_name=str(payload.get("custom_name") or ""),
            custom_prompt=str(payload.get("custom_prompt") or ""),
        )
        return {"binding": b, "status": eng.get_status(project_id=pid, session_id=sid)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --- Score Branch & Scalpel (平行乐章) ---

@app.get("/api/plugins/score_branch/session/{session_id}")
async def api_score_branch_state(session_id: str) -> Dict[str, Any]:
    return _require_plugin_engine("score_branch").get_session_state(session_id)


@app.post("/api/plugins/score_branch/fork")
async def api_score_branch_fork(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("score_branch")
    return eng.fork_branch(
        session_id=str(payload.get("session_id") or "default"),
        fork_turn_index=int(payload.get("fork_turn_index") or 0),
        current_turns=list(payload.get("current_turns") or []),
        label=str(payload.get("label") or ""),
    )


@app.post("/api/plugins/score_branch/switch")
async def api_score_branch_switch(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("score_branch")
    try:
        return eng.switch_branch(
            session_id=str(payload.get("session_id") or "default"),
            branch_id=str(payload.get("branch_id") or "main"),
            current_turns=payload.get("current_turns"),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/plugins/score_branch/merge")
async def api_score_branch_merge(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("score_branch")
    try:
        return eng.merge_branch(
            session_id=str(payload.get("session_id") or "default"),
            source_branch_id=str(payload.get("source_branch_id") or ""),
            target_branch_id=str(payload.get("target_branch_id") or "main"),
            summary_note=str(payload.get("summary_note") or ""),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/plugins/score_branch/scalpel")
async def api_score_branch_scalpel(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("score_branch")
    try:
        return eng.set_turn_scalpel(
            session_id=str(payload.get("session_id") or "default"),
            turn_index=int(payload.get("turn_index") or 0),
            state=str(payload.get("state") or "normal"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --- Skydive & Fogg Studio (深潜奏鸣) ---

@app.get("/api/plugins/skydive_fogg/status")
async def api_skydive_fogg_status() -> Dict[str, Any]:
    return _require_plugin_engine("skydive_fogg").get_status()


@app.put("/api/plugins/skydive_fogg/config")
async def api_skydive_fogg_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _require_plugin_engine("skydive_fogg").update_config(payload)


@app.post("/api/plugins/skydive_fogg/complete")
async def api_skydive_fogg_complete(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _require_plugin_engine("skydive_fogg").record_session_complete(float(payload.get("minutes") or 25.0))


@app.post("/api/plugins/skydive_fogg/items")
async def api_skydive_fogg_add_item(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("skydive_fogg")
    try:
        item = eng.add_item(payload)
        return {"item": item, "status": eng.get_status()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/plugins/skydive_fogg/items/{item_id}/toggle")
async def api_skydive_fogg_toggle_item(item_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("skydive_fogg")
    try:
        item = eng.toggle_item(item_id, bool(payload.get("done", True)))
        return {"item": item, "status": eng.get_status()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/plugins/skydive_fogg/items/{item_id}")
async def api_skydive_fogg_delete_item(item_id: str) -> Dict[str, Any]:
    eng = _require_plugin_engine("skydive_fogg")
    if not eng.delete_item(item_id):
        raise HTTPException(status_code=404, detail="未找到日程项")
    return {"deleted": True, "status": eng.get_status()}


@app.get("/api/plugins/skydive_fogg/calendar.ics")
async def api_skydive_fogg_ics() -> Response:
    ics = _require_plugin_engine("skydive_fogg").export_ics()
    return Response(
        content=ics.encode("utf-8"),
        media_type="text/calendar; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="kanade-fogg-schedule.ics"'},
    )


@app.get("/api/plugins/skydive_fogg/qqmusic/now-playing")
async def api_skydive_qqmusic_now() -> Dict[str, Any]:
    return _require_plugin_engine("skydive_fogg").qqmusic_now_playing()


@app.post("/api/plugins/skydive_fogg/qqmusic/control")
async def api_skydive_qqmusic_control(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("skydive_fogg")
    try:
        return eng.qqmusic_control(str(payload.get("action") or "play_pause"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/plugins/skydive_fogg/open-notes")
async def api_skydive_open_notes() -> Dict[str, Any]:
    return _require_plugin_engine("skydive_fogg").open_mac_notes()


# --- Cloud Launchpad (星云发射台) ---

@app.get("/api/plugins/cloud_launchpad/status")
async def api_cloud_launchpad_status() -> Dict[str, Any]:
    return _require_plugin_engine("cloud_launchpad").get_status()


@app.put("/api/plugins/cloud_launchpad/config")
async def api_cloud_launchpad_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _require_plugin_engine("cloud_launchpad").update_config(payload)


@app.post("/api/plugins/cloud_launchpad/launch")
async def api_cloud_launchpad_launch(payload: Dict[str, Any]) -> Dict[str, Any]:
    eng = _require_plugin_engine("cloud_launchpad")
    try:
        return eng.launch(
            target=str(payload.get("target") or "github_portfolio"),
            title=str(payload.get("title") or "Kanade 作品"),
            content=str(payload.get("content") or ""),
            repo_name=str(payload.get("repo_name") or ""),
            slug=str(payload.get("slug") or ""),
            drive_folder_id=str(payload.get("drive_folder_id") or ""),
            file_format=str(payload.get("file_format") or "html"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


