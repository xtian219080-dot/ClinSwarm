"""Helix • Luma (ClinSwarm Studio v0.2) — FastAPI + SSE Microkernel Server."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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
from kernel.extensions import ExtensionBus, PermissionApprovalRequired
from kernel.jobs import BatchJobManager
from kernel.memory import (
    add_memory,
    clear_shared_memory,
    delete_memory,
    ensure_memory_files,
    list_private_memory,
    list_shared_memory,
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
from kernel.skill_plasmids import SkillPlasmidWorkshop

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

PROJECTS_PATH = DATA_DIR / "projects.json"
STATIC_DIR = BASE_DIR / "static"

adapter = DoctorsAdapter()
plugins = PluginRegistry()
skills_workshop = SkillPlasmidWorkshop()
extension_bus = ExtensionBus()
router_engine = SwarmRouter(adapter=adapter, plugins=plugins, skills=skills_workshop)
job_manager = BatchJobManager(adapter=adapter)


def _ensure_projects() -> List[Dict[str, Any]]:
    if not PROJECTS_PATH.exists():
        seed = [
            {
                "id": "proj-clinswarm-core",
                "name": "微内核契约实验舱",
                "contract": "单载玻片高提纯交付，严格遵守 BBB 隔离与 ¥0.05 ATP 红线。",
                "plugins": ["contract_coder", "bbb_memory"],
                "created_at": time.time(),
            },
            {
                "id": "proj-medical-lit",
                "name": "临床文献精炼舱",
                "contract": "结构化提炼临床证据等级、样本量与局限性，杜绝幻觉引用。",
                "plugins": ["bbb_memory"],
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
    ensure_registry_file()
    _ensure_projects()
    # Auto-resume unfinished SQLite MinionS batch jobs after restart/sleep
    if os.environ.get("HELIX_LUMA_SKIP_AUTO_RESUME", "0") != "1":
        try:
            job_manager.resume_unfinished_jobs()
        except Exception:
            pass
    yield


app = FastAPI(title="Helix • Luma (ClinSwarm Studio v0.2)", version="0.2.0", lifespan=lifespan)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --- Request Models ---

class PlanSteeringRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    skill_ids: List[str] = Field(default_factory=list)


class StreamTaskRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    mode: str = Field(default="auto", pattern="^(auto|chat|swarm)$")
    project_id: str = Field(default="global")
    plugin_id: Optional[str] = None
    skill_ids: List[str] = Field(default_factory=list)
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
    edges: List[Dict[str, Any]] = Field(default_factory=list)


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
    return {
        "app": "Helix • Luma",
        "version": "ClinSwarm Studio v0.2.1",
        "settings": settings.model_dump(),
        "nodes_status": nodes,
        "registry": [n.model_dump() for n in list_registry_nodes()],
        "plugins": plugins.list_plugins(),
        "skills": skills_workshop.list_skills(),
        "extensions": extension_bus.list_extensions(),
        "active_theme_css": extension_bus.get_active_theme_css(),
        "projects": _ensure_projects(),
        "rules": get_rules(),
        "rules_history": get_rules_history(),
        "routing_weights": get_routing_weights(),
        "proposals": list_proposals(),
        "error_kb": list_error_kb(limit=20),
        "playbook_count": len(list_playbook(limit=500)),
        "dpo_count": len(list_dpo_preferences(limit=500)),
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
    )


@app.post("/api/stream")
async def api_stream(req: StreamTaskRequest) -> StreamingResponse:
    async def event_generator():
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
            ):
                event_name = ev.get("event", "message")
                payload = json.dumps(ev.get("data", {}), ensure_ascii=False)
                yield f"event: {event_name}\ndata: {payload}\n\n"
        except Exception as exc:
            err = json.dumps({"message": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {err}\n\n"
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
        "proposals": list_proposals(),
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
    return {"saved": True, "record": rec, "total": len(list_evolution_dataset(limit=500))}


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
    return {"saved": True, "error_entry": entry, "total_errors": len(list_error_kb(limit=500))}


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


# --- v0.2.1 Pain-Driven Preference Evolution Endpoints ---

class PainFeedbackRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    rejected_output: str = Field(..., min_length=1)
    pain_reason: str = Field(..., min_length=1, max_length=1000)
    formation: List[Dict[str, Any]] = Field(default_factory=list)
    project_id: str = Field(default="global")
    skill_ids: List[str] = Field(default_factory=list)
    edges: List[Dict[str, Any]] = Field(default_factory=list)


@app.post("/api/evolution/pain-feedback")
async def api_pain_feedback(req: PainFeedbackRequest) -> Dict[str, Any]:
    """10-second micro-correction card: propagator distills -> Playbook (fast) + DPO (slow)."""
    settings = load_settings()
    prop_nodes = find_nodes_by_role("propagator", enabled_only=True)
    prop_id = prop_nodes[0].id if prop_nodes else "local_mlx"

    distilled_strategy = ""
    prop_res = await adapter.call_local_mlx(
        prompt=(
            f"用户问题：{req.prompt[:300]}\n"
            f"用户不满意原因：{req.pain_reason}\n"
            "请用一句话（60字内）提炼下次同类任务的「改进策略」，防止再犯同样错误："
        ),
        system_prompt="你是偏好蒸馏传播子，输出精炼的一句话改进策略。",
        settings=settings,
        max_tokens=160,
        node_id=prop_id,
    )
    if prop_res.ok and prop_res.content:
        distilled_strategy = prop_res.content.strip()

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
    return {
        "saved": True,
        "distilled_by": prop_res.model_used if prop_res.ok else "deterministic_fallback",
        **saved,
        "playbook_count": len(list_playbook(limit=500)),
        "dpo_count": len(list_dpo_preferences(limit=500)),
    }


@app.get("/api/evolution/playbook")
async def api_list_playbook() -> List[Dict[str, Any]]:
    return list_playbook(limit=50)


@app.get("/api/evolution/dpo")
async def api_list_dpo() -> List[Dict[str, Any]]:
    return list_dpo_preferences(limit=50)


# --- v0.2.1 Dual-Track Extension Bus (Track B: ui_theme & external_tool) ---

class ExtensionImportRequest(BaseModel):
    manifest: Dict[str, Any]
    entry_content: Optional[str] = None


class ExtensionToggleRequest(BaseModel):
    enabled: bool


class ExtensionRunRequest(BaseModel):
    payload: Dict[str, Any] = Field(default_factory=dict)
    human_approved: bool = False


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

