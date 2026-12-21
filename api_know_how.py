"""Know-how catalog, full-file reads and explicit MCP-backed incremental refresh."""

from fastapi import APIRouter, Query, Request
from pydantic import Field

from api_resources import current, require_system
from know_how import KnowHowService
from know_how_types import KnowHowSchema, KnowHowSource
from model_control import model_call_gate
from resources import DataDefinition, InvalidResource, ResourcePatch, StrictModel

router = APIRouter(prefix="/v1/know-how", tags=["know-how"])


class KnowHowWrite(StrictModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1, max_length=20000)
    content: str = Field(min_length=1)
    schemas: tuple[KnowHowSchema, ...] | None = Field(default=None, min_length=1, max_length=100)
    source: KnowHowSource | None = None
    metadata: dict[str, str] | None = None
    annotations: str | None = Field(default=None, max_length=12000)


class Refresh(StrictModel):
    expected_revision: int = Field(ge=1)
    replace_local_changes: bool = False


class MCPImport(StrictModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1, max_length=20000)
    source: KnowHowSource


def service(request):
    shared, _, user = current(request)
    extractor = None
    if shared.models is not None:
        from rag_llm import LangChainKnowHowExtractor

        extractor = LangChainKnowHowExtractor(shared.models.roles["rag_category"], user.rag.config.taxonomy)
    return shared, KnowHowService(user.agent, index=user.rag.index, extractor=extractor)


@router.get("")
async def catalog(request: Request):
    _, library = service(request)
    result = []
    for record in await library.records():
        manifest = await library.manifest(record)
        result.append({"id": record.id, "revision": record.revision, "owner_id": record.owner_id,
                       "name": record.definition.name, "description": record.definition.description,
                       "schemas": manifest.schemas, "schema_mode": manifest.schema_mode,
                       "source_uri": manifest.source.uri, "locally_modified": manifest.locally_modified})
    return result


@router.post("", status_code=201)
async def create(body: KnowHowWrite, request: Request, system: bool = False):
    require_system(request.state.user_context, system)
    shared, library = service(request)
    with model_call_gate(shared.model_gate):
        return await library.write(**body.model_dump(exclude={"schemas", "source"}), schemas=body.schemas,
                                   source=body.source, system=system)


@router.post("/upload", status_code=201)
async def upload(request: Request, name: str = Query(..., min_length=1, max_length=128),
                 filename: str = Query(..., min_length=1, max_length=256),
                 description: str = Query(..., min_length=1, max_length=20000)):
    import asyncio
    from pathlib import Path

    from know_how import read_utf8

    shared, library = service(request)
    owner = library.agent.context.user_id
    storage = library.agent.storage
    artifact = await storage.save_bytes(owner, filename, await request.body())
    try:
        format_ = Path(filename).suffix.lower().lstrip(".")
        if format_ in {"md", "txt"}:
            path = await storage.verify(artifact, owner_id=owner)
            try:
                text = await asyncio.to_thread(read_utf8, path)
            except UnicodeError as error:
                raise InvalidResource("Know-how text must be encoded as UTF-8") from error
        else:
            definition = DataDefinition(name=name, description=description, artifact=artifact,
                                        purpose="knowledge", format=format_)
            documents = await storage.load_documents(definition, owner_id=owner)
            text = "\n\n".join(document.page_content for document in documents)
        with model_call_gate(shared.model_gate):
            return await library.write(name=name, description=description, content=text)
    finally:
        await storage.discard_unregistered(artifact, owner_id=owner)


@router.post("/reload-directory")
async def reload_directory(request: Request):
    require_system(request.state.user_context, True)
    from api_services import _bootstrap_know_how

    shared, _, _ = current(request)
    async with shared.know_how_reload_lock:
        return await _bootstrap_know_how(shared, shared.settings.root.resolve())


@router.get("/{document_id}")
async def get(document_id: str, request: Request, revision: int | None = Query(None, ge=1)):
    _, library = service(request)
    record, manifest, _ = await library.get(document_id, revision=revision)
    return {"resource": record, "manifest": manifest}


@router.post("/import-mcp", status_code=201)
async def import_mcp(body: MCPImport, request: Request, system: bool = False):
    require_system(request.state.user_context, system)
    shared, library = service(request)
    with model_call_gate(shared.model_gate):
        return await library.import_source(name=body.name, description=body.description, source=body.source, system=system)


@router.get("/{document_id}/content")
async def content(document_id: str, request: Request, revision: int | None = Query(None, ge=1)):
    from api_downloads import download

    _, library = service(request)
    record, _, _ = await library.get(document_id, revision=revision)
    path = await library.agent.storage.verify(record.definition.artifact, owner_id=record.owner_id)
    return download(request, path, filename=record.definition.artifact.filename, media_type="text/markdown")


@router.put("/{document_id}")
async def replace(document_id: str, body: KnowHowWrite, request: Request, expected_revision: int = Query(..., ge=1)):
    shared, library = service(request)
    with model_call_gate(shared.model_gate):
        return await library.write(**body.model_dump(exclude={"schemas", "source"}), schemas=body.schemas,
            source=body.source, resource_id=document_id, expected_revision=expected_revision)


@router.post("/{document_id}/refresh")
async def refresh(document_id: str, body: Refresh, request: Request):
    shared, library = service(request)
    with model_call_gate(shared.model_gate):
        return await library.refresh(document_id, **body.model_dump())


@router.delete("/{document_id}")
async def disable(document_id: str, request: Request, expected_revision: int = Query(..., ge=1)):
    _, library = service(request)
    await library.get(document_id)
    return await library.agent.manage_resource("update", resource_id=document_id, expected_revision=expected_revision,
                                               patch=ResourcePatch(enabled=False))
