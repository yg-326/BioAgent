"""FastAPI entry point. Shared services are created/closed only in lifespan."""

from __future__ import annotations

import asyncio
import hmac
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPBearer
from sqlalchemy import text
from starlette.middleware.trustedhost import TrustedHostMiddleware

from admission import AdmissionUnavailable
from agent_types import AgentNotConfigured, RunRequest, RunResult, UserDecision
from api_config import APISettings
from api_contracts import CapabilitiesResponse, ERROR_RESPONSES, ReadinessResponse, RunView
from api_contracts import ArtifactContentResponse, HTTPRunEvent, BudgetExtensionBody, BudgetExtensionView
from api_errors import error_response, install_error_handlers
from api_downloads import download
from api_jobs import QueueFull
from api_resources import current
from api_services import open_services
from model_control import ModelQueueFull, model_call_gate
from rag_types import RAGBudgetExceeded, RAGError, RAGReviewRequired
from resources import ConcurrentUpdate, InvalidResource, ResourceError, ResourceNotFound, StrictModel
from runtime_store import scope_key


class HTTPBoundary:
    """Authenticate before reading uploads and bound chunked as well as sized bodies."""

    def __init__(self, app, host_app, website_identity=None):
        self.app, self.host_app, self.website_identity = app, host_app, website_identity

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope["path"] in {"/health/live", "/docs", "/docs/oauth2-redirect", "/openapi.json", "/redoc"}:
            return await self.app(scope, receive, send)
        services = getattr(self.host_app.state, "services", None)
        if services is None:
            return await error_response("service_not_started", status=503)(scope, receive, send)
        headers = dict(scope["headers"])
        authorization = headers.get(b"authorization", b"").decode("latin-1")
        scheme, _, token = authorization.partition(" ")
        context = await self.website_identity(scope) if self.website_identity is not None else None
        if self.website_identity is None and scheme.lower() == "bearer":
            for expected, candidate in services.settings.api_keys.items():
                if hmac.compare_digest(token.encode(), expected.encode()):
                    context = candidate
        if context is None:
            return await error_response("invalid_credentials", status=401,
                headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
        scope.setdefault("state", {})["user_context"] = context
        if services.account_models is not None:
            await services.account_models.refresh(context.user_id)
        if self.website_identity is not None:
            async def identity_is_current():
                identity = await self.website_identity(scope)
                return identity is not None and identity.user_id == context.user_id
            scope["state"]["identity_is_current"] = identity_is_current
        maximum = services.settings.max_body_bytes
        if scope["method"] in {"POST", "PUT", "PATCH", "DELETE"}:
            try:
                length = int(headers.get(b"content-length", b"0"))
            except ValueError:
                return await error_response("invalid_content_length", status=400)(scope, receive, send)
            if (services.settings.local_limits_enabled and length > maximum) or length < 0:
                return await error_response("body_too_large", status=413)(scope, receive, send)
            if not services.settings.local_limits_enabled:
                # Import handlers stream to disk; unlimited uploads must not be buffered in RAM.
                with model_call_gate(services.model_gate):
                    return await self.app(scope, receive, send)
            chunks, size = [], 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                size += len(message.get("body", b""))
                if services.settings.local_limits_enabled and size > maximum:
                    return await error_response("body_too_large", status=413)(scope, receive, send)
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    break
            content, consumed = b"".join(chunks), False

            async def bounded_receive():
                nonlocal consumed
                if not consumed:
                    consumed = True
                    return {"type": "http.request", "body": content, "more_body": False}
                return await receive()

            with model_call_gate(services.model_gate):
                return await self.app(scope, bounded_receive, send)
        with model_call_gate(services.model_gate):
            return await self.app(scope, receive, send)


class ResumeBody(StrictModel):
    decision: UserDecision | None = None
    recover_execution: bool = False


def create_app(settings: APISettings | None = None, *, services_factory=open_services, website_identity=None, account_models=None):
    selected = settings or APISettings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        async with services_factory(selected) as services:
            services.account_models = account_models
            app.state.services = services
            try:
                yield
            finally:
                # Jobs settle before executors, HTTP clients, Qdrant and SQL close.
                await services.jobs.close()
                del app.state.services

    app = FastAPI(title="BioAgent1 HTTP API", version="0.2.0", lifespan=lifespan,
                  docs_url="/docs" if selected.docs_enabled else None, redoc_url=None,
                  openapi_url="/openapi.json" if selected.docs_enabled else None,
                  dependencies=[Depends(HTTPBearer(auto_error=False))])
    app.add_middleware(HTTPBoundary, host_app=app, website_identity=website_identity)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=selected.allowed_hosts)
    install_error_handlers(app)

    async def expected_error(request, error):
        from execution_evidence import diagnostic_value, exception_text
        from environment_contracts import EnvironmentError, FailureKind
        from api_contracts import ErrorDetail
        logging.getLogger(__name__).warning('HTTP operation rejected:\n%s', exception_text(error))
        issues = getattr(error, 'issues', ())
        conflicts = getattr(error, 'conflicts', ())
        details = [ErrorDetail(loc=list(issue.get('field_path', ())),
            type=issue.get('code', 'invalid_input'), msg=diagnostic_value(issue.get('reason') or issue.get('message') or str(error)))
            for issue in issues if isinstance(issue, dict)]
        code = (404 if isinstance(error, ResourceNotFound) else 403 if isinstance(error, PermissionError)
                else 409 if isinstance(error, (ConcurrentUpdate, RAGReviewRequired))
                else 429 if isinstance(error, (QueueFull, ModelQueueFull))
                else 503 if isinstance(error, (AgentNotConfigured, AdmissionUnavailable)) else 422)
        if isinstance(error, EnvironmentError):
            code = (403 if error.failure.kind == FailureKind.POLICY else 409 if error.failure.kind == FailureKind.BINDING
                    else 503 if error.failure.kind in {FailureKind.SOURCE,FailureKind.CAPACITY,FailureKind.BUILD} else 422)
            return error_response(error.public_code, status=code, message=diagnostic_value(str(error)), details=details,
                legacy_detail={'issues':diagnostic_value(issues),'failure':diagnostic_value(error.failure)})
        return error_response(type(error).__name__, status=code, message=diagnostic_value(str(error)), details=details,
                              legacy_detail=({'issues': diagnostic_value(issues), 'conflicts': diagnostic_value(conflicts)}
                                  if issues or conflicts else diagnostic_value(str(error))),
                              headers={"Retry-After": "2"} if code == 429 else {})

    from environment_contracts import EnvironmentError
    for kind in (ResourceNotFound, PermissionError, ConcurrentUpdate, InvalidResource, AgentNotConfigured, EnvironmentError,
                 QueueFull, ModelQueueFull, AdmissionUnavailable, RAGReviewRequired, RAGBudgetExceeded, RAGError, ResourceError, ValueError):
        app.add_exception_handler(kind, expected_error)

    @app.exception_handler(Exception)
    async def unexpected_error(request, error):
        from execution_evidence import exception_text
        logging.getLogger(__name__).error("HTTP operation failed:\n%s", exception_text(error))
        return error_response("internal_error", status=500)

    @app.get("/health/live", tags=["service"])
    async def live():
        return {"alive": True}

    @app.get("/health/ready", tags=["service"], response_model=ReadinessResponse,
             responses={503: {"model": ReadinessResponse}})
    async def ready(request: Request):
        services = request.app.state.services
        capabilities = services.capabilities(request.state.user_context)
        database = True
        try:
            async with asyncio.timeout(3), services.repository.engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
        except Exception:
            database = False
        admission = True
        if services.settings.quota_mode == "redis":
            try:
                async with asyncio.timeout(3):
                    admission = bool(await services.quota.client.ping()) if services.quota else False
            except Exception:
                admission = False
        available = database and admission and capabilities["chat"]["available"]
        return JSONResponse({"ready": available, "resources_available": database, "profile": capabilities["profile"]},
                            status_code=200 if available else 503)

    @app.get("/v1/capabilities", tags=["service"], response_model=CapabilitiesResponse)
    async def capabilities(request: Request):
        return request.app.state.services.capabilities(request.state.user_context)

    @app.post("/v1/tasks/{task_id}/runs/{run_id}/memory/retry", status_code=202,
              tags=["runs"], response_model=RunView, responses=ERROR_RESPONSES)
    async def retry_memory(task_id: str, run_id: str, request: Request):
        services, context, _ = current(request)
        return await services.jobs.retry_memory(context, task_id, run_id)

    @app.post("/v1/runs", status_code=202, tags=["runs"], response_model=RunView,
              responses=ERROR_RESPONSES)
    async def submit(body: RunRequest, request: Request, wait: bool = False):
        services, context, _ = current(request)
        async with services.lock(context, body.task_id):
            result = await services.jobs.submit(context, body)
        if wait:
            result = await services.jobs.wait(context, body.task_id, body.run_id)
        return result

    @app.get("/v1/tasks/{task_id}/runs/{run_id}", tags=["runs"], response_model=RunView,
             responses=ERROR_RESPONSES)
    async def status(task_id: str, run_id: str, request: Request):
        services, context, _ = current(request)
        return await services.jobs.view(context, task_id, run_id)

    @app.post("/v1/tasks/{task_id}/runs/{run_id}/resume", status_code=202, tags=["runs"],
              response_model=RunView, responses=ERROR_RESPONSES)
    @app.post("/v1/tasks/{task_id}/runs/{run_id}/decisions", status_code=202, tags=["runs"],
              response_model=RunView, responses=ERROR_RESPONSES)
    async def resume(task_id: str, run_id: str, body: ResumeBody, request: Request, wait: bool = False):
        services, context, _ = current(request)
        async with services.lock(context, task_id):
            result = await services.jobs.resume(context, task_id, run_id, decision=body.decision,
                recover_execution=body.recover_execution)
        return await services.jobs.wait(context, task_id, run_id) if wait else result

    @app.post("/v1/tasks/{task_id}/runs/{run_id}/budget-extensions", tags=["runs"],
              response_model=BudgetExtensionView, responses=ERROR_RESPONSES,
              description="Approve finite cumulative ceilings for an operator-enabled exhausted Run. Preserves original input, usage, execution receipts and all approval gates. Does not resume automatically.")
    async def extend_budget(task_id: str, run_id: str, body: BudgetExtensionBody, request: Request):
        services, context, _ = current(request)
        from budget_extensions import approve_extension
        async with services.lock(context, task_id):
            return await approve_extension(services, context, task_id, run_id, body)

    @app.post("/v1/tasks/{task_id}/runs/{run_id}/pause", status_code=202, tags=["runs"],
              response_model=RunView, responses=ERROR_RESPONSES)
    async def pause(task_id: str, run_id: str, request: Request):
        services, context, _ = current(request)
        async with services.lock(context, task_id):
            return await services.jobs.pause(context, task_id, run_id)

    @app.post("/v1/tasks/{task_id}/runs/{run_id}/cancel", tags=["runs"], response_model=RunView,
              responses={**ERROR_RESPONSES, 202: {"model": RunView}})
    async def cancel(task_id: str, run_id: str, request: Request):
        services, context, _ = current(request)
        async with services.lock(context, task_id):
            result = await services.jobs.cancel(context, task_id, run_id)
            # Preserve cancellation settlement/cleanup semantics; only normalize
            # the HTTP envelope, never rewrite the internal terminal result.
            pending = isinstance(result, dict) or result.status == "blocked"
            view = RunView.model_validate(await services.jobs.view(context, task_id, run_id))
        return JSONResponse(view.model_dump(mode="json"), status_code=202 if pending else 200)

    @app.get("/v1/tasks/{task_id}/runs/{run_id}/events", tags=["runs"])
    async def events(task_id: str, run_id: str, request: Request,
                     after: int = Query(0, ge=0), last_event_id: str | None = Header(None)):
        services, context, _ = current(request)
        await services.owned_state(context, task_id, run_id)
        key = scope_key(context.user_id, task_id, run_id)
        if last_event_id:
            after = await services.http_store.cursor(key, last_event_id)

        async def feed():
            cursor, heartbeat = after, time.monotonic()

            def frame(event):
                # Compatibility for old stored events: missing timestamps stay unknown.
                public = HTTPRunEvent.model_validate({"task_id": task_id, "run_id": run_id,
                    "runtime_sequence": None, "created_at": None, "node": "", "summary": "", "data": {}, **event})
                return f"id: {public.id}\nevent: {public.type}\ndata: {public.model_dump_json()}\n\n"

            while True:
                if await request.is_disconnected():
                    return
                validate_identity = getattr(request.state, "identity_is_current", None)
                if validate_identity is not None and not await validate_identity():
                    return  # Revocation/expiry closes the stream, not the background job.
                batch = await services.http_store.events(key, after=cursor)
                for event in batch:
                    cursor = event["sequence"]
                    yield frame(event)
                if len(batch) == 100:
                    continue
                if not await services.jobs.inflight(key):
                    # A final event may have committed between the first read and
                    # release of the remote dispatch lease. Drain that tail too.
                    tail = await services.http_store.events(key, after=cursor)
                    for event in tail:
                        cursor = event["sequence"]
                        yield frame(event)
                    if len(tail) == 100:
                        continue
                    return  # Terminal, paused, or lease lost; explicit resume is available.
                if time.monotonic() - heartbeat >= services.settings.sse_heartbeat_seconds:
                    yield ": keep-alive\n\n"
                    heartbeat = time.monotonic()
                await asyncio.sleep(0.2)

        return StreamingResponse(feed(), media_type="text/event-stream", headers={
            "Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/v1/tasks/{task_id}/runs/{run_id}/report", tags=["files"])
    async def report(task_id: str, run_id: str, request: Request,
                     format: Literal["markdown", "html", "json"] = "markdown", include_execution: bool = False):
        from media import ArtifactManager
        from reporting import ReportExporter

        services, context, _ = current(request)
        # A concurrent deletion cannot be followed by a late cache-file write.
        async with services.lock(context, task_id):
            view = await services.jobs.view(context, task_id, run_id)
            if not view["result"]:
                raise ConcurrentUpdate("This run has no report yet")
            result = RunResult.model_validate(view["result"])
            artifact = await ReportExporter(ArtifactManager(services.storage), owner_id=context.user_id).export(
                result, format=format, include_execution=include_execution)
            path = await services.storage.verify(artifact.original, owner_id=context.user_id)
            return download(request, path, media_type=artifact.media_type, filename=artifact.original.filename)

    @app.get("/v1/tasks/{task_id}/runs/{run_id}/artifacts/{artifact_id}/content", tags=["files"],
             response_model=ArtifactContentResponse, responses=ERROR_RESPONSES)
    async def artifact_content(task_id: str, run_id: str, artifact_id: str, request: Request,
                               offset: int = Query(default=0, ge=0, le=100000),
                               limit: int = Query(default=50, ge=1, le=100)):
        from agent_types import RunArtifact
        from artifact_preview import read_artifact_content
        from media import ArtifactManager

        services, context, _ = current(request)
        state = await services.owned_state(context, task_id, run_id)
        item = next((item for item in state.get("artifacts", []) if item["id"] == artifact_id), None)
        if item is None:
            raise ResourceNotFound("Artifact not found")
        record = RunArtifact.model_validate(item)
        await ArtifactManager(services.storage).verify(record, owner_id=context.user_id, task_id=task_id, run_id=run_id)
        path = services.storage.path(record.original, owner_id=context.user_id)
        content = await asyncio.to_thread(read_artifact_content, path, filename=record.original.filename,
            media_type=record.media_type, artifact_id=record.id, offset=offset, limit=limit)
        return JSONResponse(ArtifactContentResponse.model_validate(content).model_dump(mode="json"),
                            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @app.get("/v1/tasks/{task_id}/runs/{run_id}/artifacts/{artifact_id}", tags=["files"])
    async def artifact(task_id: str, run_id: str, artifact_id: str, request: Request, preview: bool = False):
        from agent_types import RunArtifact
        from media import ArtifactManager

        services, context, _ = current(request)
        state = await services.owned_state(context, task_id, run_id)
        item = next((item for item in state.get("artifacts", []) if item["id"] == artifact_id), None)
        if item is None:
            raise ResourceNotFound("Artifact not found")
        record = RunArtifact.model_validate(item)
        await ArtifactManager(services.storage).verify(record, owner_id=context.user_id, task_id=task_id, run_id=run_id)
        ref = record.preview if preview else record.original
        if ref is None:
            raise ResourceNotFound("Preview not available")
        path = await services.storage.verify(ref, owner_id=context.user_id)
        return download(request, path, filename=ref.filename,
                        media_type=record.preview_media_type if preview else record.media_type)

    from api_demo import router as demo_router
    from api_know_how import router as know_how_router
    from api_memory import router as memory_router
    from api_resources import router as resources_router

    app.include_router(resources_router)
    from dependency_imports import router as dependency_import_router
    app.include_router(dependency_import_router)
    app.include_router(demo_router)
    app.include_router(know_how_router)
    app.include_router(memory_router)
    from api_schema import public_openapi

    app.openapi = lambda: public_openapi(app)
    return app
