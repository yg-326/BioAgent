"""Private streaming imports; install only through the EnvironmentManager."""
import asyncio
from contextlib import nullcontext
import json
import re
import tarfile
import time
import zipfile
from uuid import uuid4

from fastapi import APIRouter, Query, Request

from api_contracts import ERROR_RESPONSES
from capability_types import DependencyPreparationBlocked, PackageRequirement
from dependency_import_contracts import DependencyImportConfirm, DependencyImportRequest, DependencyImportView
from package_materials import material_lease, save_json
from resources import ConcurrentUpdate, InvalidResource, ResourceNotFound
from runtime_store import LeaseRow, scope_key
from tool_adapter import PythonToolRegistration

router = APIRouter(prefix="/v1/software/imports", tags=["dependency imports"], responses=ERROR_RESPONSES)


def current_imports(request):
    from api_resources import current
    services, context, user = current(request)
    if services.dependencies is None or services.executor is None:
        raise InvalidResource("Managed package preparation is not configured")
    try:
        backend, materials = services.dependencies.material_context(services.executor, context.user_id)
    except DependencyPreparationBlocked as error:
        raise InvalidResource(str(error)) from error
    if getattr(backend,'can_prepare',False):
        materials.max_cache_bytes=backend.build.max_material_bytes
        materials.capacity_root=materials.root.parent
    return services, user, materials


def session_path(materials, identifier):
    if not re.fullmatch(r"[0-9a-f]{32}", identifier):
        raise ResourceNotFound("Upload not found")
    path = materials.root / "uploads" / identifier
    if not (path / "session.json").is_file():
        raise ResourceNotFound("Upload not found")
    return path


def require_package_import_support(services, ecosystem):
    executor = services.executor
    if ecosystem != 'tool' and not getattr(executor, 'supports_package_installation',
                                          getattr(executor, 'supports_managed_packages', False)):
        raise InvalidResource('This execution backend can only verify preinstalled packages')


def read_session(path):
    return json.loads((path / "session.json").read_text(encoding="utf-8"))


def view(path):
    saved = read_session(path)
    fields = {key: saved[key] for key in DependencyImportView.model_fields if key in saved}
    fields["received_bytes"] = (path / "payload.part").stat().st_size if (path / "payload.part").exists() else 0
    return DependencyImportView(**fields)


@router.post("", status_code=201, response_model=DependencyImportView)
async def create_import(body: DependencyImportRequest, request: Request):
    services, _, materials = current_imports(request)
    require_package_import_support(services, body.ecosystem)
    ceiling=getattr(materials,'max_cache_bytes',None)
    if ceiling is not None:
        used=await asyncio.to_thread(lambda:sum(p.stat().st_size for p in getattr(materials,'capacity_root',materials.root).rglob('*') if p.is_file()))
        if used+body.total_bytes>ceiling:
            raise InvalidResource(f'Linux package material budget exceeded: upload={body.total_bytes}, available={max(0,ceiling-used)}')
    if body.filename in {".", ".."} or re.search(r'[\\/:\x00-\x1f]', body.filename) or body.filename.endswith((".", " ")):
        raise InvalidResource("Supply a filename without directories")
    if body.ecosystem == "tool" and (not body.entrypoint or body.input_schema is None):
        raise InvalidResource("Tool imports require an entrypoint and input_schema")
    identifier = uuid4().hex
    path = materials.root / "uploads" / identifier
    path.mkdir(parents=True)
    await asyncio.to_thread(save_json, path / "session.json",
        {**body.model_dump(), "id": identifier, "status": "uploading", "packages": [], "error": None})
    return view(path)


@router.get("/{identifier}", response_model=DependencyImportView)
async def import_status(identifier: str, request: Request):
    services, _, materials = current_imports(request)
    path = session_path(materials, identifier)
    saved = read_session(path)
    if (saved["status"] == "preparing" and identifier not in services.package_import_tasks
            and time.time() - saved.get("preparation_started_at", 0) > 30):
        # Use the same shared lease as the worker; another API worker's live
        # installation must not be mistaken for a dead local asyncio task.
        key = scope_key("@package-material", str(materials.root) + ":manual-prepare")
        async with materials.store.sessions() as session:
            lease = await session.get(LeaseRow, key)
            active = lease is not None and lease.expires > time.time()
        if not active:
            saved.update(status="blocked", error="上次安装进程已停止；上传包保留，可再次确认安装")
            await asyncio.to_thread(save_json, path / "session.json", saved)
    return view(path)


@router.put("/{identifier}/content", response_model=DependencyImportView)
async def append_import(identifier: str, request: Request, offset: int = Query(..., ge=0)):
    services, _, materials = current_imports(request)
    path = session_path(materials, identifier)
    ceiling=getattr(materials,'max_cache_bytes',None)
    gate=material_lease(materials.store,str(getattr(materials,'capacity_root',materials.root))+':capacity') if ceiling is not None else nullcontext()
    async with gate,material_lease(materials.store, str(path)):
        saved = read_session(path)
        require_package_import_support(services, saved['ecosystem'])
        if saved["status"] != "uploading":
            raise ConcurrentUpdate("Upload is already finalized")
        payload = path / "payload.part"
        received = payload.stat().st_size if payload.exists() else 0
        if offset != received:
            raise ConcurrentUpdate("Upload offset changed; query status and continue from received_bytes")
        with payload.open("ab") as stream:
            async for chunk in request.stream():
                if received + len(chunk) > saved["total_bytes"]:
                    raise InvalidResource("Upload exceeds its declared file length")
                if ceiling is not None:
                    used=await asyncio.to_thread(lambda:sum(p.stat().st_size for p in getattr(materials,'capacity_root',materials.root).rglob('*') if p.is_file()))
                    if used+len(chunk)>ceiling:
                        raise InvalidResource('Linux package material cache capacity exhausted')
                await asyncio.to_thread(stream.write, chunk)
                received += len(chunk)
        return view(path)


@router.post("/{identifier}/complete", response_model=DependencyImportView)
async def complete_import(identifier: str, request: Request):
    services, _, materials = current_imports(request)
    path = session_path(materials, identifier)
    async with material_lease(materials.store, str(path)):
        saved = read_session(path)
        if saved["status"] != "uploading":
            return view(path)
        require_package_import_support(services, saved['ecosystem'])
        payload = path / "payload.part"
        if not payload.exists() or payload.stat().st_size != saved["total_bytes"]:
            raise InvalidResource("File is incomplete; continue uploading before finalizing")
        try:
            from api_resources import current
            _, context, _ = current(request)
            backend, _ = services.dependencies.material_context(services.executor, context.user_id)
            validate = getattr(backend, 'validate_material', None)
            if callable(validate):
                await validate(payload, saved["filename"], saved["ecosystem"])
            info = await materials.register(payload, saved["filename"], saved["ecosystem"])
        except (DependencyPreparationBlocked, ValueError, OSError, KeyError, SyntaxError, tarfile.TarError, zipfile.BadZipFile) as error:
            raise InvalidResource("Package metadata validation failed: " + str(error)) from error
        saved.update(status="uploaded", packages=[info])
        await asyncio.to_thread(save_json, path / "session.json", saved)
    return view(path)


@router.post("/{identifier}/prepare", status_code=202, response_model=DependencyImportView)
async def prepare_import(identifier: str, body: DependencyImportConfirm, request: Request):
    services, user, materials = current_imports(request)
    path = session_path(materials, identifier)
    paths = [session_path(materials, value) for value in dict.fromkeys((identifier, *body.import_ids))]
    states = [read_session(value) for value in paths]
    for state in states:
        require_package_import_support(services, state['ecosystem'])
    if len({value["ecosystem"] for value in states}) != 1 or (states[0]["ecosystem"] == "tool" and len(states) != 1):
        raise InvalidResource("Prepare one ecosystem at a time; Tool sources are confirmed individually")
    if any(value["status"] == "uploading" for value in states):
        raise InvalidResource("Complete all selected uploads before installation")
    packages = [package for value in states for package in value["packages"]]
    versions = {}
    for package in packages:
        key = package["ecosystem"] + ":" + package["name"]
        if key in versions and versions[key] != package["version"]:
            raise InvalidResource("Selected imports request conflicting versions of " + package["name"])
        versions[key] = package["version"]
    async with material_lease(materials.store, str(path)):
        saved = read_session(path)
        if all(value["status"] == "ready" for value in states) or identifier in getattr(services, "package_import_tasks", {}):
            return view(path)
        if saved["status"] == "uploading":
            raise InvalidResource("Complete the upload before confirming installation")
        saved.update(status="preparing", error=None, preparation_started_at=time.time())
        await asyncio.to_thread(save_json, path / "session.json", saved)
        for other in paths[1:]:
            state = read_session(other)
            state.update(status="preparing", error=None, preparation_started_at=time.time())
            await asyncio.to_thread(save_json, other / "session.json", state)

    async def run():
        async with material_lease(materials.store, str(materials.root) + ":manual-prepare"):
            state = read_session(path)
            if all(read_session(value)["status"] == "ready" for value in paths):
                return

            async def progress(packet):
                state["progress"] = packet
                await asyncio.to_thread(save_json, path / "session.json", state)
                for other in paths[1:]:
                    secondary = read_session(other)
                    secondary["progress"] = packet
                    await asyncio.to_thread(save_json, other / "session.json", secondary)

            try:
                if state["ecosystem"] == "tool":
                    package = state["packages"][0]
                    source = await materials.imported(package["filename"], package["sha256"])
                    record = await user.agent.add_tool(PythonToolRegistration(name=package["name"],
                        description="User-confirmed local Tool source", source="manual-import", version=package["version"],
                        source_path=source, entrypoint=state["entrypoint"], input_schema=state["input_schema"]))
                    resources = [{"id": record.id, "revision": record.revision}]
                else:
                    requirements = list({(p["ecosystem"], p["name"]): PackageRequirement(ecosystem=p["ecosystem"], name=p["name"], version=p["version"])
                                         for p in packages}.values())
                    receipt = await services.dependencies.prepare_import(user.agent, services.executor, requirements,
                                                                        progress=progress)
                    resources = receipt["resources"]
                state.update(status="ready", resources=resources, error=None)
            except asyncio.CancelledError:
                state.update(status="blocked", error="准备已停止；已上传的安装包保留，可再次确认安装")
                raise
            except Exception as error:
                from execution_evidence import exception_facts, exception_text, record_cleanup_failure
                record_cleanup_failure(None, error, source='package import preparation')
                state.update(status="blocked", error=exception_text(error), diagnostics=exception_facts(error))
            finally:
                await asyncio.to_thread(save_json, path / "session.json", state)
                for other in paths[1:]:
                    secondary = read_session(other)
                    secondary.update({key: state[key] for key in ("status", "error", "resources", "progress", "diagnostics") if key in state})
                    await asyncio.to_thread(save_json, other / "session.json", secondary)

    if not hasattr(services, "package_import_tasks"):
        services.package_import_tasks = {}
    task = asyncio.create_task(run(), name="dependency-import-" + identifier)
    services.package_import_tasks[identifier] = task
    task.add_done_callback(lambda done: services.package_import_tasks.pop(identifier, None)
                           if services.package_import_tasks.get(identifier) is done else None)
    return view(path)
