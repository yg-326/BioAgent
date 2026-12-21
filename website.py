"""Loopback website gateway: real accounts, Cookie sessions and owner-scoped API."""
from __future__ import annotations

import re
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from http.cookies import SimpleCookie

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, field_validator, model_validator
from sqlalchemy import delete, func, select, update
from starlette.middleware.trustedhost import TrustedHostMiddleware

from api import create_app
from api_contracts import TaskPage
from api_jobs import project_run_status
from api_errors import error_response, install_error_handlers, validation_details
from run_control import RunControlRow, control_snapshot
from conversation_deletion import delete_conversation
from resources import ConcurrentUpdate, ResourceNotFound
from resources import StrictModel, UserContext
from runtime_store import RunRow, scope_key
from website_config import WebsiteSettings, website_origin
from website_store import AccountRow, ChallengeRow, SessionRow, TaskTitleRow, WebsiteError, WebsiteStore, digest

COOKIE = "bioagent_local_session"


class EmailBody(StrictModel):
    email: str = Field(min_length=3, max_length=254)

    @field_validator("email")
    @classmethod
    def email_address(cls, value):
        value = value.strip().casefold()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            raise ValueError("Invalid email")
        return value


class LoginBody(EmailBody):
    password: str = Field(min_length=1, max_length=1024, repr=False)


class CodeBody(EmailBody):
    purpose: str


class RegisterBody(LoginBody):
    nickname: str = Field(min_length=1, max_length=40)
    code: str = Field(default="", max_length=12, repr=False)
    terms_version: str = ""
    privacy_version: str = ""


class ResetBody(StrictModel):
    token: str = Field(min_length=1, max_length=128, repr=False)
    password: str = Field(min_length=1, max_length=1024, repr=False)


class ProfileBody(StrictModel):
    nickname: str = Field(min_length=1, max_length=40)
    research_direction: str = Field(max_length=160)
    expected_revision: int = Field(ge=1)


class PasswordBody(StrictModel):
    current_password: str = Field(min_length=1, max_length=1024, repr=False)
    new_password: str = Field(min_length=1, max_length=1024, repr=False)


class TaskTitleBody(StrictModel):
    title: str = Field(min_length=1, max_length=80)


class DeleteConversationBody(StrictModel):
    expected_run_ids: list[str] = Field(min_length=1, max_length=10000)
    delete_files: bool
    preserve_resource_ids: list[str] = Field(default_factory=list, max_length=5000)


class ModelRevisionBody(StrictModel):
    expected_revision: int = Field(ge=0)


class ModelKeyBody(ModelRevisionBody):
    api_key: str = Field(min_length=1, max_length=4096, repr=False)
    base_url: str | None = Field(default=None, max_length=2048)
    model: str | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def endpoint_configuration(self):
        if self.base_url is not None or self.model is not None:
            from model_endpoint import validate_endpoint
            self.base_url, self.model = validate_endpoint(self.base_url, self.model)
        return self

    @field_validator("api_key")
    @classmethod
    def api_key_value(cls, value):
        value = value.strip()
        if not value or any(ord(char) < 33 or ord(char) > 126 for char in value):
            raise ValueError("Invalid API credential")
        return value


def token_from_scope(scope):
    try:
        cookie = SimpleCookie()
        cookie.load(dict(scope.get("headers", [])).get(b"cookie", b"").decode("latin-1"))
        return cookie[COOKIE].value if COOKIE in cookie else ""
    except Exception:
        return ""


def profile_view(user):
    return {name: getattr(user, name) for name in (
        "id", "nickname", "email", "email_verified", "research_direction", "revision")}


def create_website(api_settings, website_settings: WebsiteSettings, *, origin="http://127.0.0.1:5180", services_factory=None,
                   account_models=True, model_factory=None):
    origin = website_origin(origin, website_settings)
    api_settings = api_settings.model_copy(update={"account_model_credentials": account_models,
        "default_run_input_chars": website_settings.run_input_chars})
    if website_settings.upload_file_bytes is not None:
        # One website setting drives storage, request limits and the UI capability.
        api_settings = api_settings.model_copy(update={
            "max_file_bytes": website_settings.upload_file_bytes,
            "max_body_bytes": max(api_settings.max_body_bytes, website_settings.upload_file_bytes + 1024 * 1024),
        })
    store = WebsiteStore(api_settings.root, website_settings)
    from website_models import AccountModelError, AccountModels
    models = AccountModels(store, factory=model_factory) if account_models else None

    def request_source(scope):
        headers = dict(scope.get("headers", []))
        supplied = headers.get(b"origin", b"").decode("latin-1")
        return (headers.get(b"x-bioagent-client") == b"frontend-v1"
            and (not supplied or supplied == origin)
            and headers.get(b"sec-fetch-site") != b"cross-site")

    async def core_identity(scope):
        if not request_source(scope):
            return None
        identity = await store.identity(token_from_scope(scope))
        return UserContext(user_id=identity[0].id, is_system_admin=False) if identity else None

    kwargs = {"services_factory": services_factory} if services_factory else {}
    core = create_app(api_settings, website_identity=core_identity, account_models=models, **kwargs)

    @asynccontextmanager
    async def lifespan(app):
        try:
            await store.initialize()
            async with core.router.lifespan_context(core):
                yield
        finally:
            if models:
                await models.aclose()
            await store.close()

    app = FastAPI(title="BioAgent local website accounts", docs_url=None, redoc_url=None,
        openapi_url=None, lifespan=lifespan)
    app.state.website_store, app.state.science_api = store, core
    app.state.account_models = models
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(website_settings.trusted_hosts) if website_settings.product_mode else ["127.0.0.1", "localhost", "[::1]", "testserver"])
    install_error_handlers(app)

    @app.middleware("http")
    async def website_boundary(request, call_next):
        if request.url.path.startswith("/api/") and not request_source(request.scope):
            return error_response("invalid_request_source", status=403, headers={"Cache-Control": "no-store"})
        # Website JSON has a protocol safety bound independent of file-upload policy.
        if request.method in {"POST", "PATCH", "PUT"} and not request.url.path.startswith("/api/v1/"):
            try:
                if int(request.headers.get("content-length", "0")) > 65536:
                    return error_response("request_too_large", status=413)
            except ValueError:
                return error_response("invalid_request", status=400)
            size = 0
            chunks = []
            async for chunk in request.stream():
                size += len(chunk)
                if size > 65536:
                    return error_response("request_too_large", status=413)
                chunks.append(chunk)
            request._body = b"".join(chunks)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.exception_handler(WebsiteError)
    async def website_error(request, error):
        return error_response(error.code, status=error.status,
            headers={"Retry-After": str(error.retry_after)} if error.retry_after else {})

    @app.exception_handler(AccountModelError)
    async def model_error(request, error):
        return error_response(error.code, status=503)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request, error):
        # Pydantic's input/error payload can contain passwords and reset tokens.
        return error_response("invalid_input", status=422, details=validation_details(error, private=True))

    @app.exception_handler(Exception)
    async def internal_error(request, error):
        return error_response("website_service_error", status=500)

    async def current(request):
        identity = await store.identity(token_from_scope(request.scope))
        if not identity:
            raise WebsiteError(401, "session_expired")
        return identity

    async def limited(request, operation, email=""):
        address = request.client.host if request.client else "local"
        await store.rate(operation + ":address", address)
        if email:
            await store.rate(operation + ":email", email)

    def require_feature(name):
        if not website_settings.capabilities()["features"][name]:
            raise WebsiteError(503, "account_configuration_pending")

    def public_session(identity):
        return {"authenticated": True, "localTesting": website_settings.local_testing, "history": "server",
            "scope": digest(str(api_settings.root.resolve()) + "\0" + identity[0].id)[:24],
            "user": {"id": identity[0].id, "isAdmin": False}}

    async def cookie_response(token, *, registration=False):
        identity = await store.identity(token)
        body = public_session(identity)
        response = JSONResponse({"created": True, "session": body} if registration else body)
        # HTTP is allowed only because both server and origin are loopback-only.
        response.set_cookie(COOKIE, token, max_age=7 * 86400, httponly=True,
            secure=origin.startswith("https://"), samesite="strict", path="/api")
        return response

    @app.get("/health/live")
    async def live():
        return {"alive": True, "localTesting": website_settings.local_testing}

    @app.get("/api/auth/capabilities")
    async def capabilities():
        capabilities = website_settings.capabilities()
        capabilities["features"]["model_api"] = models is not None
        if website_settings.product_mode:
            capabilities["features"]["registration"] = await store.first_account_available()
        return capabilities

    @app.get("/api/account/model-api")
    async def model_api(request: Request):
        user, _ = await current(request)
        if models is None:
            raise WebsiteError(503, "model_configuration_unavailable")
        return await models.refresh(user.id)

    @app.put("/api/account/model-api")
    async def save_model_api(body: ModelKeyBody, request: Request):
        user, _ = await current(request)
        if models is None:
            raise WebsiteError(503, "model_configuration_unavailable")
        await limited(request, "model-api-save", user.email)
        result = await store.save_model_key(user.id, body.api_key, body.expected_revision,
            base_url=body.base_url, model=body.model)
        await models.invalidate(user.id)
        return result

    @app.delete("/api/account/model-api")
    async def remove_model_api(body: ModelRevisionBody, request: Request):
        user, _ = await current(request)
        if models is None:
            raise WebsiteError(503, "model_configuration_unavailable")
        await limited(request, "model-api-delete", user.email)
        result = await store.delete_model_key(user.id, body.expected_revision)
        await models.invalidate(user.id)
        return result

    @app.post("/api/account/model-api/check")
    async def check_model_api(body: ModelRevisionBody, request: Request):
        user, _ = await current(request)
        if models is None:
            raise WebsiteError(503, "model_configuration_unavailable")
        await limited(request, "model-api-check", user.email)
        return await models.check(user.id, body.expected_revision)

    @app.get("/api/session")
    async def session(request: Request):
        identity = await store.identity(token_from_scope(request.scope))
        return public_session(identity) if identity else {"authenticated": False, "localTesting": website_settings.local_testing}

    @app.post("/api/auth/email-code")
    async def email_code(body: CodeBody, request: Request):
        require_feature("registration")
        if website_settings.product_mode or body.purpose != "registration":
            raise WebsiteError(422, "invalid_input")
        await limited(request, "email-code", body.email)
        return await store.send_code(body.email)

    @app.post("/api/auth/register")
    async def register(body: RegisterBody, request: Request):
        require_feature("registration")
        await limited(request, "register", body.email)
        if not website_settings.product_mode and (body.terms_version != "local-test-v1" or body.privacy_version != "local-test-v1"):
            raise WebsiteError(409, "legal_changed")
        if not body.nickname.strip():
            raise WebsiteError(422, "invalid_input")
        if website_settings.product_mode:
            token = await store.create_first_account(body.email, body.nickname.strip(), body.password)
        else:
            token = await store.register(body.email, body.nickname.strip(), body.code, body.password)
        return await cookie_response(token, registration=True)

    @app.post("/api/auth/login")
    async def login(body: LoginBody, request: Request):
        require_feature("login")
        await limited(request, "login", body.email)
        return await cookie_response(await store.login(body.email, body.password))

    @app.post("/api/auth/logout")
    async def logout(request: Request):
        identity = await current(request)
        async with store.transaction() as session:
            await session.execute(update(SessionRow).where(SessionRow.digest == identity[1].digest).values(revoked=True))
        response = JSONResponse({"authenticated": False})
        response.delete_cookie(COOKIE, path="/api", httponly=True, samesite="strict")
        return response

    @app.post("/api/auth/password/forgot")
    async def forgot(body: EmailBody, request: Request):
        require_feature("password_reset")
        await limited(request, "forgot", body.email)
        return await store.forgot(body.email, origin)

    @app.post("/api/auth/password/reset")
    async def reset(body: ResetBody, request: Request):
        require_feature("password_reset")
        await limited(request, "reset")
        previous = await store.identity(token_from_scope(request.scope))
        result = await store.reset(body.token, body.password)
        revoked = bool(previous and not await store.identity(token_from_scope(request.scope)))
        response = JSONResponse(dict(result, session_revoked=revoked,
            cleared_scope=public_session(previous)["scope"] if revoked else None))
        if revoked:
            response.delete_cookie(COOKIE, path="/api", httponly=True, samesite="strict")
        return response

    @app.get("/api/auth/policies/{kind}")
    async def policy(kind: str):
        if kind not in {"terms", "privacy"}:
            raise WebsiteError(404, "not_found")
        return {"published": website_settings.local_test_policies is True,
            "version": "local-test-v1" if website_settings.local_test_policies else None,
            "title": "本地测试文本", "updated_at": None,
            "markdown": "# 本地测试占位文本\n\n仅用于本机账号流程测试，不是正式用户协议或隐私政策。没有真实邮件发送或云端服务承诺。" if website_settings.local_test_policies else ""}

    @app.get("/api/account/profile")
    async def profile(request: Request):
        user, _ = await current(request)
        return profile_view(user)

    @app.patch("/api/account/profile")
    async def save_profile(body: ProfileBody, request: Request):
        user, _ = await current(request)
        if not body.nickname.strip():
            raise WebsiteError(422, "invalid_input")
        async with store.transaction() as session:
            row = await session.get(AccountRow, user.id)
            if row.revision != body.expected_revision:
                raise WebsiteError(409, "revision_conflict")
            row.nickname, row.research_direction = body.nickname.strip(), body.research_direction.strip()
            row.revision += 1
            result = profile_view(row)
        return result

    @app.get("/api/account/sessions")
    async def sessions(request: Request):
        user, active = await current(request)
        async with store.sessions() as session:
            rows = (await session.execute(select(SessionRow).where(SessionRow.user_id == user.id,
                SessionRow.revoked.is_(False), SessionRow.expires > time.time()).order_by(SessionRow.created.desc()))).scalars().all()
        return {"sessions": [{"id": row.id, "current": row.id == active.id, "device": None,
            "created_at": datetime.fromtimestamp(row.created, UTC).isoformat(), "last_seen_at": None} for row in rows]}

    @app.post("/api/account/sessions/revoke-others")
    async def revoke(request: Request):
        user, active = await current(request)
        async with store.transaction() as session:
            await session.execute(update(SessionRow).where(SessionRow.user_id == user.id, SessionRow.id != active.id).values(revoked=True))
        return {"revoked": True}

    @app.post("/api/account/password")
    async def change_password(body: PasswordBody, request: Request):
        require_feature("password_change")
        user, active = await current(request)
        await limited(request, "change-password", user.email)
        store.check_password(body.new_password)
        if not await store.verify_password(body.current_password, user.password_hash):
            raise WebsiteError(422, "current_password_invalid")
        encoded = await store.hash_password(body.new_password)
        async with store.transaction() as session:
            row = await session.get(AccountRow, user.id)
            live = await session.get(SessionRow, active.digest)
            if not live or live.revoked or live.expires <= time.time():
                raise WebsiteError(401, "session_expired")
            if not row or not row.active or row.password_hash != user.password_hash:
                raise WebsiteError(409, "revision_conflict")
            row.password_hash = encoded
            await session.execute(update(SessionRow).where(SessionRow.user_id == user.id).values(revoked=True))
            await session.execute(update(ChallengeRow).where(ChallengeRow.email == user.email,
                ChallengeRow.purpose == "reset").values(consumed=True))
        response = JSONResponse({"changed": True, "reauthenticate": True, "all_sessions_revoked": True})
        response.delete_cookie(COOKIE, path="/api", httponly=True, samesite="strict")
        return response

    @app.get("/api/tasks", response_model=TaskPage)
    async def tasks(request: Request, limit: int = Query(ge=1, le=500), offset: int = Query(default=0, ge=0)):
        user, _ = await current(request)
        async with core.state.services.store.sessions() as session:
            # Read only public index fields, never checkpoint/code/evidence blobs.
            req = RunRow.config["request"]
            task_column = req["task_id"].as_string()
            created_column = RunRow.state["started_at"].as_string()
            owner_filter = RunRow.state["owner_id"].as_string() == user.id
            selected = (await session.execute(select(task_column, func.min(created_column)).where(owner_filter)
                .group_by(task_column).order_by(func.min(created_column).desc(), task_column.desc())
                .offset(offset).limit(limit + 1))).all()
            ids = [row[0] for row in selected[:limit] if row[0]]
            rows = (await session.execute(select(req["task_id"].as_string(), req["run_id"].as_string(),
                req["query"].as_string(), req["mode"].as_string(), RunRow.state["status"].as_string(),
                RunRow.state["started_at"].as_string(), RunRow.state["terminal"].as_boolean(), RunControlRow)
                .outerjoin(RunControlRow, RunControlRow.key == RunRow.key).where(
                    owner_filter, task_column.in_(ids)).order_by(
                        RunRow.state["started_at"].as_string(), RunRow.key))).all()
        async with store.sessions() as session:
            titles = {row.task_id: row.title for row in (await session.execute(select(TaskTitleRow).where(
                TaskTitleRow.owner_id == user.id, TaskTitleRow.task_id.in_(ids)))).scalars()}
        result = {}
        observed_at = time.time()
        for task_id, run_id, query, mode, status, created, terminal, control in rows:
            if not task_id or not run_id:
                continue
            task = result.setdefault(task_id, {"id": task_id, "title": titles.get(task_id) or (query or task_id).split("\n")[0][:26],
                "createdAt": created or "", "runs": []})
            public_status = project_run_status({"terminal": terminal, "status": status},
                                               control_snapshot(control, now=observed_at))
            task["runs"].append({"id": run_id, "query": query or "", "mode": mode or "answer",
                "status": public_status, "terminal": bool(terminal), "createdAt": created or ""})
        return {"tasks": [result[key] for key in ids if key in result],
            "next_offset": offset + limit if len(selected) > limit else None}

    @app.patch("/api/tasks/{task_id}")
    async def rename_task(task_id: str, body: TaskTitleBody, request: Request):
        user, _ = await current(request)
        if not body.title.strip():
            raise WebsiteError(422, "invalid_input")
        async with core.state.services.store.sessions() as session:
            owned = (await session.execute(select(RunRow.key).where(
                RunRow.state["owner_id"].as_string() == user.id,
                RunRow.config["request"]["task_id"].as_string() == task_id).limit(1))).first()
        if not owned:
            raise WebsiteError(404, "not_found")
        key = scope_key(user.id, task_id)
        async with store.transaction() as session:
            row = await session.get(TaskTitleRow, key)
            if row:
                row.title = body.title.strip()
            else:
                session.add(TaskTitleRow(key=key, owner_id=user.id, task_id=task_id, title=body.title.strip()))
        return {"id": task_id, "title": body.title.strip()}

    @app.delete("/api/tasks/{task_id}")
    async def remove_conversation(task_id: str, body: DeleteConversationBody, request: Request):
        user, _ = await current(request)
        try:
            result = await delete_conversation(core.state.services, user.id, task_id,
                expected_run_ids=body.expected_run_ids, delete_files=body.delete_files,
                preserve_resource_ids=body.preserve_resource_ids)
        except ResourceNotFound as error:
            return error_response("not_found", status=404, message=str(error), legacy_detail=str(error))
        except ConcurrentUpdate as error:
            return error_response("revision_conflict", status=409, message=str(error), legacy_detail=str(error))
        async with store.transaction() as sql:
            await sql.execute(delete(TaskTitleRow).where(TaskTitleRow.owner_id == user.id, TaskTitleRow.task_id == task_id))
        return result

    # Scientific routes retain their existing implementation and lifecycle.
    app.mount("/api", core)
    from api_schema import public_openapi

    app.openapi = lambda: public_openapi(app, core)
    return app
