"""Account-owned chat clients. Secrets stay out of prompts, snapshots and errors."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass

from langchain_core.messages import HumanMessage
from langchain_core.runnables import Runnable

from agent_types import AgentNotConfigured
from model_defaults import DefaultModels, build_default_models, default_model_snapshot
from website_store import WebsiteError


def failure_code(error):
    from run_budget import _provider_facts
    facts = _provider_facts(error)
    error, status = facts['error'], facts['status']
    if facts['code'] and facts['code'] != 'model_provider_error':
        return facts['code']
    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, dict) else {}
    details = details if isinstance(details, dict) else {}
    context_codes = {"context_length_exceeded", "context_window_exceeded", "input_too_long"}
    message = str(details.get("message", getattr(error, "message", ""))).casefold()
    if (details.get("code") in context_codes or getattr(error, "code", None) in context_codes
            or (status == 400 and any(part in message for part in (
                "maximum context length", "context length exceeded", "context window exceeded", "input is too long")))):
        return "model_context_exceeded"
    if status == 401:
        return "api_key_rejected"
    if status == 402:
        return "model_balance_required"
    if status == 403:
        return "model_access_denied"
    if status == 404:
        return "model_unavailable"
    if status == 429:
        return "model_rate_limited"
    if facts['blocked']:
        return 'model_provider_error'
    import httpx

    from run_budget import _provider_error_types
    connections, timeouts = _provider_error_types()
    if isinstance(error, (TimeoutError, httpx.TimeoutException, *timeouts)):
        return "model_timeout"
    if isinstance(error, (OSError, httpx.NetworkError, httpx.RemoteProtocolError, *connections)):
        return "model_connection_failed"
    return "model_provider_error"


class AccountModelError(AgentNotConfigured):
    def __init__(self, code, *, status_code=None, retry_headers=None):
        self.code = code
        self.public_code = code
        self.status_code = status_code
        self.retry_headers = retry_headers or {}
        super().__init__(f"Model API request failed ({code}); check your account model settings")


class AccountRole(Runnable):
    def __init__(self, manager, user_id, role, operations=(), *, unlimited_timeout=False):
        self.manager, self.user_id, self.role, self.operations = manager, user_id, role, operations
        self.unlimited_timeout = unlimited_timeout

    def with_unlimited_timeout(self):
        return AccountRole(self.manager, self.user_id, self.role, self.operations, unlimited_timeout=True)

    def invoke(self, input, config=None, **kwargs):
        raise NotImplementedError("Account models use async invocation")

    def with_structured_output(self, schema, **kwargs):
        return AccountRole(self.manager, self.user_id, self.role,
            self.operations + (("with_structured_output", (schema,), kwargs),), unlimited_timeout=self.unlimited_timeout)

    async def ainvoke(self, input, config=None, **kwargs):
        try:
            async with self.manager.borrow(self.user_id) as models:
                from run_budget import configure_model, structured_model, unlimited_model
                model = configure_model(models.roles[self.role], self.role, models.snapshot.model_dump(mode="json"))
                if self.unlimited_timeout:
                    model = unlimited_model(model)
                for method, args, options in self.operations:
                    model = structured_model(model, *args, **options) if method == "with_structured_output" else getattr(model, method)(*args, **options)
                return await model.ainvoke(input, config=config, **kwargs)
        except (AccountModelError, asyncio.CancelledError):
            raise
        except WebsiteError as error:
            raise AccountModelError(error.code) from error
        except Exception as error:
            # Provider exceptions may echo credentials or request fields.
            code = failure_code(error)
            from execution_evidence import exception_chain
            from run_budget import _provider_facts
            facts = _provider_facts(error)
            status = facts['status']
            status = status if type(status) is int else None
            headers = facts['headers']
            retry_headers = {name: headers[name] for name in ("retry-after", "retry-after-ms", "x-should-retry") if name in headers}
            causes = [(type(cause).__name__,getattr(cause,'errno',None),getattr(cause,'winerror',None))
                for cause in exception_chain(error, include_hidden=True)]
            logging.getLogger(__name__).warning("Account model request failed: code=%s status=%s causes=%s", code, status, causes)
            raise AccountModelError(code, status_code=status, retry_headers=retry_headers) from error


@dataclass
class ClientEntry:
    revision: int
    models: DefaultModels
    readers: int = 0
    retired: bool = False


class AccountModels:
    def __init__(self, store, *, factory=None):
        self.store, self.factory = store, factory or build_default_models
        self.clients, self.routes, self.status = {}, {}, {}
        self.lock = asyncio.Lock()
        self.retired = []

    def user_models(self, user_id):
        status = self.status.get(user_id, {})
        selected = status.get("models", {}).get("main") if status.get("configured") else None
        snapshot = default_model_snapshot(model=selected)
        if user_id not in self.routes or self.routes[user_id].snapshot != snapshot:
            self.routes[user_id] = DefaultModels({role: AccountRole(self, user_id, role) for role in snapshot.roles}, snapshot)
        return self.routes[user_id]

    async def refresh(self, user_id):
        status = await self.store.model_configuration(user_id)
        self.status[user_id] = status
        return status

    def configured(self, user_id):
        return bool(self.status.get(user_id, {}).get("configured"))

    async def invalidate(self, user_id):
        async with self.lock:
            entry = self.clients.pop(user_id, None)
            if entry:
                entry.retired = True
                self.retired.append(entry)
        await self.reap()
        await self.refresh(user_id)

    async def reap(self):
        async with self.lock:
            ready = [entry for entry in self.retired if entry.readers == 0]
            self.retired = [entry for entry in self.retired if entry.readers != 0]
        pending = list(ready)
        try:
            for entry in ready:
                try:
                    await entry.models.aclose()
                except Exception as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(None, error, source='retired account model close')
                else:
                    pending.remove(entry)
        finally:
            # Selected entries stay owned by this invocation until closed/requeued.
            async with self.lock:
                self.retired.extend(entry for entry in pending
                    if not any(entry is prior for prior in self.retired))

    @asynccontextmanager
    async def borrow(self, user_id, expected_revision=None):
        if hasattr(self.store, "read_model_configuration"):
            revision, key, configuration = await self.store.read_model_configuration(user_id)
        else:
            revision, key = await self.store.read_model_key(user_id)
            configuration = {}
        if expected_revision is not None and revision != expected_revision:
            raise WebsiteError(409, "model_configuration_changed")
        async with self.lock:
            entry = self.clients.get(user_id)
            if entry is None or entry.revision != revision:
                try:
                    models = self.factory(api_key=key, **configuration)
                except Exception as error:
                    raise AccountModelError("model_client_unavailable") from error
                if entry:
                    entry.retired = True
                    self.retired.append(entry)
                entry = ClientEntry(revision, models)
                self.clients[user_id] = entry
            entry.readers += 1
        key = None
        try:
            yield entry.models
        finally:
            primary = sys.exception()
            async def release():
                async with self.lock:
                    entry.readers -= 1
                await self.reap()
            cleanup = asyncio.create_task(release())
            interrupted = None
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError as error:
                    interrupted = error
                except Exception:
                    break
            try:
                cleanup.result()
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary or interrupted, error, source='account model release')
            if interrupted is not None:
                raise interrupted

    async def check(self, user_id, expected_revision):
        checks, checked_models = {}, {}
        async with self.borrow(user_id, expected_revision) as models:
            for label, role in (("main", "main"), ("auxiliary", "answer")):
                settings = models.snapshot.roles[role]
                identity = (settings.model, json.dumps(settings.parameters, sort_keys=True))
                if identity in checked_models:
                    checks[label] = dict(checked_models[identity])
                    continue
                try:
                    async with asyncio.timeout(15):
                        await models.roles[role].ainvoke([HumanMessage(content="Reply only with OK.")], max_tokens=16)
                    checks[label] = {"ok": True, "code": "connected"}
                except Exception as error:
                    checks[label] = {"ok": False, "code": failure_code(error)}
                checked_models[identity] = checks[label]
        return await self.store.record_model_check(user_id, expected_revision, checks)

    async def aclose(self):
        for entry in [*self.clients.values(), *self.retired]:
            await entry.models.aclose()
        self.clients.clear()
        self.retired.clear()
        self.routes.clear()
        self.status.clear()
