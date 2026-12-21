"""HTTP resource adapters. Request bodies never name server-side import/file paths."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query, Request
from pydantic import Field

from mcp_adapter import validate_http_service
from external_authorization import ExternalGrantView, list_grants, revoke_grant
from resources import (
    DataRegistration,
    MCPServiceDefinition,
    ResourceDefinition,
    ResourceKind,
    ResourceNotFound,
    ResourcePatch,
    SelectionPolicy,
    SoftwareDefinition,
    StrictModel,
)
from tool_adapter import PythonToolRegistration

router = APIRouter(prefix="/v1", tags=["resources"])


def current(request):
    services = request.app.state.services
    context = request.state.user_context
    return services, context, services.for_user(context)


def require_system(context, system):
    if system and not context.is_system_admin:
        raise PermissionError("Only a platform administrator may create system resources")


class SourceTool(ResourceDefinition):
    entrypoint: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    source_code: str = Field(min_length=1)
    input_schema: dict
    output_schema: dict | None = None


class TextData(ResourceDefinition):
    filename: str = Field(min_length=1, max_length=256)
    content: str
    format: str = "txt"
    purpose: Literal["analysis"] = "analysis"
    encoding: Literal["utf-8"] = "utf-8"


class PrepareTask(StrictModel):
    policy: SelectionPolicy = Field(default_factory=SelectionPolicy)
    expected_binding_revision: int | None = Field(default=None, ge=0)


def validate_mcp(services, definition):
    validate_http_service(definition, services.settings.allowed_mcp_hosts)


@router.get('/external-grants', response_model=list[ExternalGrantView])
async def external_grants(request: Request):
    services = request.app.state.services
    return await list_grants(services.store, request.state.user_context.user_id)


@router.delete('/external-grants/{grant_id}', status_code=204)
async def delete_external_grant(grant_id: str, request: Request):
    services = request.app.state.services
    await revoke_grant(services.store, request.state.user_context.user_id, grant_id)


@router.get("/resources")
async def resources(request: Request, kind: ResourceKind | None = None, enabled: bool = True,
                    offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500)):
    _, _, user = current(request)
    return await user.agent.manage_resource("list", kind=kind, enabled=enabled, offset=offset, limit=limit)


@router.get("/resources/{resource_id}")
async def get_resource(resource_id: str, request: Request, revision: int | None = Query(None, ge=1)):
    _, _, user = current(request)
    return await user.agent.manage_resource("get", resource_id=resource_id, revision=revision)


@router.patch("/resources/{resource_id}")
async def update_resource(resource_id: str, patch: ResourcePatch, request: Request,
                          expected_revision: int = Query(..., ge=1)):
    services, _, user = current(request)
    if isinstance(patch.definition, MCPServiceDefinition):
        validate_mcp(services, patch.definition)
    return await user.agent.manage_resource("update", resource_id=resource_id, patch=patch,
                                           expected_revision=expected_revision)


@router.delete("/resources/{resource_id}")
async def remove_resource(resource_id: str, request: Request, expected_revision: int = Query(..., ge=1)):
    _, _, user = current(request)
    return await user.agent.manage_resource("remove", resource_id=resource_id, expected_revision=expected_revision)


@router.post("/tools", status_code=201)
async def add_tool(body: SourceTool, request: Request, system: bool = False):
    _, context, user = current(request)
    require_system(context, system)
    return await user.agent.add_tool(PythonToolRegistration(**body.model_dump()), system=system)


@router.put("/tools/{resource_id}/source")
async def replace_tool(resource_id: str, body: SourceTool, request: Request,
                       expected_revision: int = Query(..., ge=1)):
    _, _, user = current(request)
    return await user.agent.update_custom_tool(resource_id, PythonToolRegistration(**body.model_dump()),
                                               expected_revision=expected_revision)


@router.post("/mcp-services", status_code=201)
async def add_mcp(body: MCPServiceDefinition, request: Request, system: bool = False):
    services, context, user = current(request)
    require_system(context, system)
    validate_mcp(services, body)
    return await user.agent.add_mcp(body, system=system)


@router.post("/data", status_code=201)
async def add_data(body: TextData, request: Request, system: bool = False):
    _, context, user = current(request)
    require_system(context, system)
    return await user.agent.add_data(DataRegistration(**body.model_dump()), system=system)


@router.put("/data/{resource_id}/content")
async def replace_data(resource_id: str, body: TextData, request: Request,
                       expected_revision: int = Query(..., ge=1)):
    _, _, user = current(request)
    return await user.agent.update_custom_data(resource_id, DataRegistration(**body.model_dump()),
                                               expected_revision=expected_revision)


@router.post("/data/upload", status_code=201)
async def upload_data(request: Request, name: str = Query(..., min_length=1, max_length=128),
                      description: str = Query(..., min_length=1, max_length=20000),
                      filename: str = Query(..., min_length=1, max_length=256),
                      purpose: Literal["analysis"] = "analysis",
                      format: str | None = None, system: bool = False):
    _, context, user = current(request)
    require_system(context, system)
    return await user.agent.add_data(DataRegistration(name=name, description=description,
        filename=filename, content=await request.body(), purpose=purpose, format=format), system=system)


@router.post("/software", status_code=201)
async def add_software(body: SoftwareDefinition, request: Request, system: bool = False):
    _, context, user = current(request)
    require_system(context, system)
    return await user.agent.add_software(body, system=system)


@router.post("/skills", status_code=201)
async def add_skill(request: Request, system: bool = False):
    """Raw ZIP body. Parse with the existing Skill parser, store via existing facade."""
    _, context, user = current(request)
    require_system(context, system)
    from skills import SkillService

    return await SkillService(user.agent).import_bytes(await request.body(), system=system)


@router.get("/resources/{resource_id}/content")
async def resource_content(resource_id: str, request: Request, revision: int | None = Query(None, ge=1),
                           preview: bool = False):
    from api_downloads import download

    _, _, user = current(request)
    current_record = await user.agent.manage_resource("get", resource_id=resource_id)
    if not current_record.enabled:
        raise ResourceNotFound("Resource is disabled")
    record = await user.agent.manage_resource("get", resource_id=resource_id, revision=revision)
    if not record.enabled:
        raise ResourceNotFound("Resource revision is disabled")
    if record.kind == ResourceKind.DATA and preview:
        return await user.agent.get_data_content(resource_id, revision=revision, preview=True)
    definition = record.definition
    artifact = getattr(definition, "artifact", None) or getattr(getattr(definition, "binding", None), "artifact", None)
    if artifact is None:
        raise ResourceNotFound("Resource has no downloadable content")
    path = await user.agent.storage.verify(artifact, owner_id=record.owner_id)
    return download(request, path, filename=artifact.filename, media_type="application/octet-stream")


@router.post("/tasks/{task_id}/prepare")
async def prepare_task(task_id: str, body: PrepareTask, request: Request):
    services, context, user = current(request)
    async with services.lock(context, task_id):
        await services.jobs.assert_task_idle(context, task_id)
        return await user.agent.prepare_task(task_id, body.policy, expected_binding_revision=body.expected_binding_revision)


@router.get("/tasks/{task_id}/resources")
async def task_resources(task_id: str, request: Request):
    _, _, user = current(request)
    return {"binding_revision": await user.agent.task_binding_revision(task_id),
            "resources": await user.agent.task_resources(task_id)}
