"""Owner-scoped memory management; SQL remains usable when inference is offline."""
from typing import Literal

from fastapi import APIRouter, Query, Request

from api_contracts import (
    ERROR_RESPONSES,
    MemoryAuditPage,
    MemoryCorrectionBody,
    MemoryEpisodePage,
    MemoryEpisodeResponse,
    MemoryFactPage,
    MemoryFactResponse,
    MemoryForgetResponse,
    MemoryRetractBody,
)
from memory_repository import MemoryRepository
from memory_types import MemoryScope

router = APIRouter(prefix="/v1/memory", tags=["memory"], responses=ERROR_RESPONSES)


def authority(request):
    services = request.app.state.services
    return services, request.state.user_context, MemoryRepository(services.repository.engine)


def selected_scope(kind, identifier):
    if kind is None:
        if identifier is not None:
            raise ValueError("Specify scope_kind together with scope_id")
        return None
    return MemoryScope(kind=kind, id=identifier or "")


@router.get("/facts", response_model=MemoryFactPage)
async def facts(request: Request, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100),
                status: Literal["active", "retracted", "superseded", "expired", "all"] = "active",
                memory_id: str | None = None,
                scope_kind: Literal["task", "project", "user"] | None = None, scope_id: str | None = None):
    _, owner, repository = authority(request)
    rows = await repository.list_facts(owner, memory_id=memory_id,
        scope=selected_scope(scope_kind, scope_id), status=None if status == "all" else status,
        offset=offset, limit=limit + 1)
    return {"items": rows[:limit], "next_offset": offset + limit if len(rows) > limit else None}


@router.get("/episodes", response_model=MemoryEpisodePage)
async def episodes(request: Request, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100),
                   scope_kind: Literal["task", "project", "user"] | None = None, scope_id: str | None = None,
                   include_forgotten: bool = False):
    services, owner, repository = authority(request)
    rows = await repository.list_episodes(owner, scope=selected_scope(scope_kind, scope_id),
        offset=offset, limit=limit + 1, include_forgotten=include_forgotten)
    items = []
    for episode in rows[:limit]:
        receipt = await services.memory.write_receipt(owner, episode) if services.memory and services.memory.retrieval_available else None
        items.append({**episode.model_dump(mode="json"), "index": receipt})
    return {"items": items, "next_offset": offset + limit if len(rows) > limit else None}


@router.post("/facts/{fact_id}/retract", response_model=MemoryFactResponse)
async def retract(fact_id: str, body: MemoryRetractBody, request: Request):
    _, owner, repository = authority(request)
    return await repository.retract_fact(owner, fact_id, expected_revision=body.expected_revision, reason=body.reason)


@router.post("/facts/{fact_id}/correct", response_model=MemoryFactResponse)
async def correct(fact_id: str, body: MemoryCorrectionBody, request: Request):
    _, owner, repository = authority(request)
    return await repository.correct_fact(owner, fact_id, expected_revision=body.expected_revision, value=body.value, reason=body.reason)


@router.get("/facts/{fact_id}/audit", response_model=MemoryAuditPage)
async def audit(fact_id: str, request: Request, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100)):
    _, owner, repository = authority(request)
    rows = await repository.fact_audit(owner, fact_id, offset=offset, limit=limit + 1)
    return {"items": rows[:limit], "next_offset": offset + limit if len(rows) > limit else None}


@router.post("/episodes/{episode_id}/retry-index", response_model=MemoryEpisodeResponse, status_code=202)
async def retry_index(episode_id: str, request: Request):
    from agent_types import AgentNotConfigured
    services, owner, repository = authority(request)
    episode = await repository.index_episode(owner, episode_id)
    memory = services.memory
    if memory is None or not memory.retrieval_available:
        raise AgentNotConfigured("检索服务尚未就绪；SQL 记忆与生命周期状态已保留")
    await repository.queue_profile(memory.profile, context=owner, memory_id=episode.id)
    await repository.retry_index(owner, episode.id, memory.profile)
    services.memory_wakeup.set()
    return {**episode.model_dump(mode="json"), "index": await memory.write_receipt(owner, episode)}


@router.delete("/episodes/{episode_id}", response_model=MemoryForgetResponse)
async def forget(episode_id: str, request: Request):
    services, owner, repository = authority(request)
    await repository.forget_episode(owner, episode_id)
    services.memory_wakeup.set()
    return {"episode_id": episode_id, "status": "forgotten", "recall_disabled": True,
            "index_cleanup": "pending" if services.memory and services.memory.retrieval_available else "unavailable"}
