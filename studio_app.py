"""Helix • Luma (ClinSwarm Studio v0.1) — FastAPI + SSE Microkernel Server."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kernel.config import BASE_DIR, DATA_DIR, KernelSettings, load_settings, save_settings
from kernel.doctors_adapter import DoctorsAdapter
from kernel.evolution import (
    EvolutionFrozenError,
    approve_proposal,
    create_proposal,
    ensure_evolution_files,
    get_rules,
    get_rules_history,
    harvest_teaching_case,
    list_proposals,
    list_teaching_cases,
    reject_proposal,
    rollback_generation,
    trigger_mlx_lora_training,
)
from kernel.memory import (
    add_memory,
    clear_shared_memory,
    delete_memory,
    ensure_memory_files,
    list_private_memory,
    list_shared_memory,
)
from kernel.plugin_loader import PluginRegistry
from kernel.router import SwarmRouter

PROJECTS_PATH = DATA_DIR / "projects.json"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Helix • Luma (ClinSwarm Studio v0.1)", version="0.1.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

adapter = DoctorsAdapter()
plugins = PluginRegistry()
router_engine = SwarmRouter(adapter=adapter, plugins=plugins)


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


@app.on_event("startup")
def _on_startup() -> None:
    ensure_memory_files()
    ensure_evolution_files()
    _ensure_projects()


# --- Request Models ---

class StreamTaskRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    mode: str = Field(default="auto", pattern="^(auto|chat|swarm)$")
    project_id: str = Field(default="global")
    plugin_id: Optional[str] = None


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
        "version": "ClinSwarm Studio v0.1",
        "settings": settings.model_dump(),
        "nodes_status": nodes,
        "plugins": plugins.list_plugins(),
        "projects": _ensure_projects(),
        "rules": get_rules(),
        "rules_history": get_rules_history(),
        "proposals": list_proposals(),
        "teaching_cases_count": len(list_teaching_cases(limit=500)),
        "memory_counts": {
            "private": len(list_private_memory()),
            "shared": len(list_shared_memory()),
        },
    }


@app.post("/api/stream")
async def api_stream(req: StreamTaskRequest) -> StreamingResponse:
    async def event_generator():
        try:
            async for ev in router_engine.stream_task(
                prompt=req.prompt,
                mode=req.mode,
                project_id=req.project_id,
                plugin_id=req.plugin_id,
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


@app.get("/api/plugins")
async def api_plugins() -> List[Dict[str, Any]]:
    return plugins.list_plugins()


@app.post("/api/plugins/reload")
async def api_plugins_reload() -> List[Dict[str, Any]]:
    return plugins.reload()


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


# --- Evolution Sovereignty Endpoints ---

@app.get("/api/evolution/state")
async def api_evolution_state() -> Dict[str, Any]:
    return {
        "evolution_mode": load_settings().evolution_mode,
        "rules": get_rules(),
        "rules_history": get_rules_history(),
        "proposals": list_proposals(),
        "teaching_cases": list_teaching_cases(limit=30),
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
