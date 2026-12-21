"""Tenant-scoped MCP discovery/calls using FastMCP's async, reentrant client."""

from __future__ import annotations

import asyncio
import hashlib
import keyword
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx2 as httpx
from fastmcp import Client
from fastmcp.client.transports import StdioTransport, StreamableHttpTransport
from pydantic import Field

from resources import (
    ArtifactReference,
    HTTPConnection,
    InvalidResource,
    MCPBinding,
    MCPServiceDefinition,
    ResourceNotFound,
    ResourceRecord,
    StrictModel,
    ToolDefinition,
    UserContext,
)
from storage import LocalStorage
from tool_adapter import check_schema, schema_validator

# The provider must look up (owner, reference), not arbitrary environment-variable names.
CredentialProvider = Callable[[str, str], Awaitable[dict[str, str]]]
ClientFactory = Callable[[MCPServiceDefinition, dict[str, str]], Client]


def validate_http_service(definition, allowed_hosts):
    if not isinstance(definition.connection, HTTPConnection):
        raise InvalidResource("HTTP registration supports Streamable HTTP; operator stdio services are configured separately")
    if definition.connection.url.host.lower() not in allowed_hosts:
        raise InvalidResource("MCP host is not on the operator's allowlist")
    if definition.connection.timeout_seconds > 60 or definition.connection.max_concurrency > 8:
        raise InvalidResource("HTTP MCP limits are timeout<=60s and concurrency<=8")


def validate_dynamic_service(definition, use):
    from external_discovery import public_destination

    connection = definition.connection
    if (use.candidate.kind != 'mcp' or not isinstance(connection, HTTPConnection)
            or connection.credential_ref is not None
            or public_destination(str(connection.url)) != use.candidate.url):
        raise InvalidResource('MCP connection differs from its user-approved public endpoint')
    validate_http_service(definition, {connection.url.host})


async def restricted_mcp_manager(storage, *, allowed_mcp_hosts, allowed_mcp_networks, mcp_credentials_file):
    from mcp_network import MCPNetworkPolicy

    provider = None
    if mcp_credentials_file is not None:
        from mcp_credentials import FileCredentialProvider

        provider = await asyncio.to_thread(FileCredentialProvider.from_file, mcp_credentials_file)
    return MCPManager(storage, max_sessions=4, idle_seconds=30, credential_provider=provider,
        network_policy=MCPNetworkPolicy(allowed_mcp_hosts, allowed_mcp_networks),
        http_service_policy=lambda definition: validate_http_service(definition, allowed_mcp_hosts))


class MCPResult(StrictModel):
    content: list[dict[str, Any]] = Field(default_factory=list)
    structured_content: dict[str, Any] | None = None
    is_error: bool = False
    meta: dict[str, Any] | None = None
    artifact: ArtifactReference | None = None
    preview: str = ""


def response_error_message(result):
    """Remote error text is evidence, never a fabricated Python traceback."""
    from dependency_diagnostics import redact
    from execution_evidence import excerpt

    text = '\n'.join(str(block.get('text', '')) for block in result.content)
    if result.structured_content:
        import json

        text += '\n' + json.dumps(result.structured_content, ensure_ascii=False)
    return 'MCP returned an error: ' + excerpt(redact(text or result.preview or 'No error text supplied'), 12000)


class MCPToolError(InvalidResource):
    """Catchable, known tool failure; does not authorize replay of remote effects."""
    def __init__(self, result):
        self.result = result
        self.call_context = {}
        super().__init__(response_error_message(result))


class MCPResponseError(InvalidResource):
    """A response was received, but its local persistence/delivery failed."""
    def __init__(self, result):
        self.result = result
        super().__init__(response_error_message(result) if result.is_error else
                         'MCP response received; local response evidence is incomplete')


def response_outcome(result, output_schema):
    """One response interpretation; execution, journaling and retries stay at callers."""
    from parameter_contracts import ContractViolation, validate_output

    if result.is_error:
        return 'returned_error', (), response_error_message(result)
    if output_schema is not None:
        try:
            validate_output(result.structured_content, output_schema,
                            schema_validator(output_schema, require_object=False))
        except ContractViolation as error:
            return 'returned_invalid', error.issues, str(error)
    return 'returned_valid', (), None


class MCPRegistration(StrictModel):
    service: ResourceRecord
    tools: list[ResourceRecord]


@dataclass(eq=False, slots=True)
class _Session:
    key: tuple
    client: Client
    semaphore: asyncio.Semaphore
    users: int = 0
    last_use: float = field(default_factory=time.monotonic)
    invalid: bool = False
    close_task: asyncio.Task | None = None
    tool_schemas: dict = field(default_factory=dict)


def local_tool_name(remote_name: str):
    name = re.sub(r"[^A-Za-z0-9_]", "_", remote_name)
    if not name or name[0].isdigit() or keyword.iskeyword(name):
        name = "mcp_" + name
    if len(name) > 128:
        name = name[:110] + "_" + hashlib.sha256(remote_name.encode()).hexdigest()[:12]
    return name


class MCPManager:
    def __init__(
        self,
        storage: LocalStorage,
        *,
        credential_provider: CredentialProvider | None = None,
        client_factory: ClientFactory | None = None,
        http_service_policy: Callable[[MCPServiceDefinition], None] | None = None,
        network_policy=None,
        max_sessions: int = 128,
        max_inline_bytes: int = 65536,
        idle_seconds: float = 300,
    ):
        if max_sessions < 1 or max_inline_bytes < 1 or idle_seconds < 0:
            raise ValueError("MCP capacity and inline result size must be positive")
        self.storage = storage
        self.credential_provider = credential_provider
        self.client_factory = client_factory or self._make_client
        self.http_service_policy = http_service_policy
        self.network_policy = network_policy
        self.max_sessions, self.max_inline_bytes = max_sessions, max_inline_bytes
        self.idle_seconds = idle_seconds
        # This lock guards bookkeeping only; network I/O never runs while it is held.
        self._lock = asyncio.Lock()
        self._entries: dict[tuple, _Session] = {}
        self._connecting: dict[tuple, asyncio.Task] = {}
        self._retired: set[_Session] = set()
        self._operations: set[asyncio.Task] = set()
        self._background: set[asyncio.Task] = set()
        self._cleanup_errors: list[Exception] = []
        self._closed = False
        self._session_count = 0
        self._shutdown_task: asyncio.Task | None = None

    @property
    def _sessions(self):
        """A diagnostic snapshot of reusable connections, without exposing mutable pool state."""
        return {key: (entry.client, entry.semaphore) for key, entry in self._entries.items()}

    @staticmethod
    def _track(task: asyncio.Task, collection: set[asyncio.Task]):
        collection.add(task)

        def finished(completed):
            collection.discard(completed)
            # A cancelled caller may no longer be waiting for a shared startup/cleanup.
            if not completed.cancelled():
                completed.exception()

        task.add_done_callback(finished)
        return task

    async def _operation(self, action, *args):
        if self._closed:
            raise RuntimeError("MCP manager is closed")
        # Track an internal operation, never the entire FastAPI/request caller task.
        task = self._track(asyncio.create_task(action(*args)), self._operations)
        return await task

    @staticmethod
    async def _while_authorized(awaitable, authority):
        if authority is None:
            return await awaitable
        operation = asyncio.ensure_future(awaitable)
        try:
            while True:
                done, _ = await asyncio.wait({operation}, timeout=0.5)
                await authority()
                if done:
                    return operation.result()
        finally:
            if not operation.done():
                operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)

    def _make_client(self, service: MCPServiceDefinition, credentials: dict[str, str], *, dynamic=False):
        connection = service.connection
        if isinstance(connection, HTTPConnection):
            from mcp_network import MCPNetworkPolicy, client_factory

            policy = (MCPNetworkPolicy({connection.url.host}, public_only=True) if dynamic else
                      self.network_policy or MCPNetworkPolicy({connection.url.host}))
            transport = StreamableHttpTransport(str(connection.url), headers=credentials,
                httpx_client_factory=client_factory(policy, str(connection.url)))
        else:
            transport = StdioTransport(
                command=connection.command, args=connection.args, cwd=connection.cwd, env=credentials or None
            )
        # Legacy mode preserves tools/list pagination/session behavior for existing BIOMNI-era servers.
        return Client(
            transport,
            timeout=connection.timeout_seconds,
            init_timeout=connection.timeout_seconds,
            mode="legacy",
        )

    async def _credentials(self, owner_id: str, service: MCPServiceDefinition):
        reference = service.connection.credential_ref
        if reference is None:
            return {}
        if self.credential_provider is None:
            raise InvalidResource("An owner-aware credential provider is required for this MCP service")
        return await self.credential_provider(owner_id, reference)

    def _check_http_service(self, service: MCPServiceDefinition):
        if self.http_service_policy is not None and isinstance(service.connection, HTTPConnection):
            self.http_service_policy(service)

    async def discover(self, owner_id: str, service: MCPServiceDefinition):
        return await self._operation(self._discover, owner_id, service)

    async def discover_authorized(self, store, owner_id, task_id, ref, service):
        from external_authorization import ExternalAuthorizationRejected, mcp_connection_failure, verify_grant

        async def authority():
            use = await verify_grant(store, owner_id, task_id, ref)
            validate_dynamic_service(service, use)
            if 'discover' not in use.operations:
                raise InvalidResource('MCP discovery is not authorized')
            return use

        try:
            return await self._operation(self._discover, owner_id, service, authority)
        except ExternalAuthorizationRejected:
            raise
        except (OSError, httpx.HTTPError, RuntimeError, InvalidResource, ExceptionGroup) as error:
            raise mcp_connection_failure(error,'Unable to connect to the approved MCP endpoint or read its tool catalog') from error

    async def _reserve(self):
        await self.close_idle()
        async with self._lock:
            if self._closed:
                raise RuntimeError("MCP manager is closed")
            if self._session_count >= self.max_sessions:
                raise InvalidResource("MCP connection capacity reached")
            self._session_count += 1

    async def _dispose_client(self, client: Client | None, entry: _Session | None = None,
                              *, operation_error: Exception | None = None):
        try:
            if client is not None:
                # __aexit__ alone retains a keep-alive stdio subprocess.
                try:
                    await client.close()
                except Exception as session_error:
                    # A failed session teardown must still attempt the transport cleanup.
                    try:
                        await client.transport.close()
                    except Exception as transport_error:
                        raise ExceptionGroup(
                            "Failed to close MCP session and transport", [session_error, transport_error]
                        ) from session_error
                    # FastMCP close can re-raise the original failed session task.
                    if operation_error is not session_error and getattr(operation_error, '__cause__', None) is not session_error:
                        raise
        except Exception as error:
            self._cleanup_errors.append(error)
            raise
        finally:
            async with self._lock:
                self._session_count -= 1
                if entry is not None:
                    self._retired.discard(entry)

    def _dispose_later(self, client: Client | None, entry: _Session | None = None,
                       *, operation_error: Exception | None = None):
        task = self._track(asyncio.create_task(self._dispose_client(client, entry, operation_error=operation_error)), self._background)
        if entry is not None:
            entry.close_task = task
        return task

    def _retire_locked(self, entry: _Session):
        entry.invalid = True
        if self._entries.get(entry.key) is entry:
            del self._entries[entry.key]
        self._retired.add(entry)
        if entry.users == 0 and entry.close_task is None:
            return self._dispose_later(entry.client, entry)
        return entry.close_task

    async def _discover(self, owner_id: str, service: MCPServiceDefinition, authority=None):
        use = None
        if authority is None:
            self._check_http_service(service)
        else:
            use = await authority()
        await self._reserve()
        client = None
        operation_error = None
        try:
            async with asyncio.timeout(service.connection.timeout_seconds):
                credentials = await self._credentials(owner_id, service)
                client = (self._make_client(service, credentials, dynamic=True) if authority else
                          self.client_factory(service, credentials))
                await client.__aenter__()
                tools = await self._while_authorized(client.list_tools(), authority)
            selected = [tool for tool in tools if 'tool:' + tool.name in use.operations] if use else tools
            await asyncio.to_thread(self._validate_tools, selected)
            return tools
        except Exception as error:
            operation_error = error
            raise
        finally:
            await asyncio.shield(self._dispose_later(client, operation_error=operation_error))

    @staticmethod
    def _validate_tools(tools):
        names = set()
        for tool in tools:
            if tool.name in names:
                raise InvalidResource("MCP server advertised duplicate tool names")
            names.add(tool.name)
            check_schema(tool.input_schema)
            if tool.output_schema is not None:
                check_schema(tool.output_schema, require_object=False)

    @staticmethod
    def definitions(service_id: str, service: MCPServiceDefinition, tools, aliases: dict[str, str] | None):
        aliases = aliases or {}
        if aliases.keys() - {tool.name for tool in tools}:
            raise InvalidResource("An alias refers to a tool not advertised by the MCP server")
        names, definitions = set(), []
        for tool in tools:
            name = aliases.get(tool.name, local_tool_name(tool.name))
            if name in names:
                if tool.name in aliases:
                    raise InvalidResource("MCP aliases must be unique within the service")
                name = name[:110] + "_" + hashlib.sha256(tool.name.encode()).hexdigest()[:12]
            if name in names:
                raise InvalidResource("MCP tool names could not be mapped uniquely")
            names.add(name)
            definitions.append(
                ToolDefinition(
                    name=name,
                    description=tool.description or f"MCP tool {tool.name} from {service.name}",
                    version=service.version,
                    source=f"mcp:{service.name}",
                    binding=MCPBinding(service_id=service_id, remote_name=tool.name),
                    input_schema=tool.input_schema,
                    output_schema=tool.output_schema,
                )
            )
        return definitions

    async def _connect(self, key: tuple, service: ResourceRecord, authority=None):
        client = None
        reserved = False
        transferred = False
        operation_error = None
        use = None
        try:
            if authority is None:
                self._check_http_service(service.definition)
            else:
                use = await authority()
            # Reserve inside the task: cancellation before its first step owns no slot.
            await self._reserve()
            reserved = True
            definition = service.definition
            async with asyncio.timeout(definition.connection.timeout_seconds):
                credentials = await self._credentials(service.owner_id, definition)
                client = (self._make_client(definition, credentials, dynamic=True) if authority else
                          self.client_factory(definition, credentials))
                await client.__aenter__()
                # Prime every page on this live session. The underlying SDK's
                # implicit tools/list on call_tool fetches only the first page,
                # leaving later tools without their structured-result Schema.
                tools = await self._while_authorized(client.list_tools(), authority)
            entry = _Session(key, client, asyncio.Semaphore(definition.connection.max_concurrency))
            if use:
                selected = [tool for tool in tools if 'tool:' + tool.name in use.operations]
                self._validate_tools(selected)
                entry.tool_schemas = {tool.name: (tool.input_schema, tool.output_schema) for tool in selected}
            async with self._lock:
                if self._closed:
                    self._retire_locked(entry)
                else:
                    self._entries[key] = entry
                transferred = True
            return entry
        except Exception as error:
            operation_error = error
            raise
        finally:
            try:
                if reserved and not transferred:
                    await asyncio.shield(self._dispose_later(client, operation_error=operation_error))
            finally:
                async with self._lock:
                    if self._connecting.get(key) is asyncio.current_task():
                        del self._connecting[key]

    async def _session(self, context: UserContext, service: ResourceRecord, *, authority=None, grant_id=None):
        key = (context.user_id, service.owner_id, service.id, service.revision)
        if grant_id is not None:
            key += (grant_id,)
        while True:
            cleanup = None
            async with self._lock:
                if self._closed:
                    raise RuntimeError("MCP manager is closed")
                entry = self._entries.get(key)
                if entry is not None:
                    if not entry.invalid and entry.client.is_connected():
                        entry.users += 1
                        return entry
                    cleanup = self._retire_locked(entry)
                connecting = self._connecting.get(key)
            if cleanup is not None:
                await asyncio.shield(cleanup)
            if connecting is None:
                await self.close_idle()
                async with self._lock:
                    if self._closed:
                        raise RuntimeError("MCP manager is closed")
                    if key in self._entries:
                        continue
                    connecting = self._connecting.get(key)
                    if connecting is None:
                        connecting = self._track(
                            asyncio.create_task(self._connect(key, service, authority) if authority else
                                                self._connect(key, service)), self._background
                        )
                        self._connecting[key] = connecting
            # Cancelling one waiter must not cancel a connection shared by other callers.
            await asyncio.shield(connecting)

    async def _invalidate(self, entry: _Session):
        async with self._lock:
            self._retire_locked(entry)

    async def _release(self, entry: _Session):
        async with self._lock:
            entry.users -= 1
            entry.last_use = time.monotonic()
            if entry.invalid and entry.users == 0 and entry.close_task is None:
                self._dispose_later(entry.client, entry)

    async def close_idle(self):
        """Lazy pool eviction; active and semaphore-waiting calls retain their connection."""
        async with self._lock:
            now = time.monotonic()
            tasks = [
                self._retire_locked(entry)
                for entry in list(self._entries.values())
                if entry.users == 0 and now - entry.last_use >= self.idle_seconds
            ]
        if tasks:
            await asyncio.shield(asyncio.gather(*tasks))

    async def call(
        self,
        repository,
        context: UserContext,
        resource_id: str,
        arguments: dict[str, Any],
        *,
        revision: int | None = None,
        external=None,
    ) -> MCPResult:
        return await self._operation(self._call, repository, context, resource_id, arguments, revision, external)

    @staticmethod
    async def _available(repository, context: UserContext, record: ResourceRecord):
        current = await repository.get(context, record.id)
        if not current.enabled or not record.enabled:
            raise ResourceNotFound("MCP tool has been disabled")
        service = await repository.get(context, record.definition.binding.service_id)
        if not service.enabled or service.owner_id != record.owner_id:
            raise ResourceNotFound("MCP service is unavailable")

    @staticmethod
    def _normalize_result(result):
        normalized = MCPResult(
            content=[block.model_dump(mode="json") for block in result.content],
            structured_content=result.structured_content,
            is_error=result.is_error,
            meta=result.meta,
        )
        raw = normalized.model_dump_json().encode("utf-8")
        preview = "\n".join(block.get("text", "")[:2000] for block in normalized.content)[:2000]
        if normalized.is_error:
            from execution_evidence import excerpt

            preview = excerpt(response_error_message(normalized).removeprefix('MCP returned an error: '), 2000)
            normalized = normalized.model_copy(update={'preview': preview})
        return normalized, raw, preview

    async def _call(self, repository, context, resource_id, arguments, revision, external=None):
        entry = None
        try:
            current = await repository.get(context, resource_id)
            if not current.enabled:
                raise ResourceNotFound("MCP tool has been disabled")
            record = (
                current if revision is None else await repository.get(context, resource_id, revision=revision)
            )
            if not record.enabled:
                raise ResourceNotFound("This MCP tool revision was disabled")
            definition = record.definition
            if not isinstance(definition, ToolDefinition) or definition.binding.backend != "mcp":
                raise InvalidResource("This resource is not an MCP tool")
            binding = definition.binding
            await self._available(repository, context, record)
            service = await repository.get(context, binding.service_id, revision=binding.service_revision)
            authority = None
            grant_id = None
            if external is None:
                if service.definition.source.startswith('dynamic-mcp:'):
                    raise InvalidResource('This MCP service requires current task authorization')
                self._check_http_service(service.definition)
            else:
                from external_authorization import ExternalAuthorizationRejected, ExternalMCPSchemaChanged, ExternalMCPUnavailable, mcp_connection_failure, verify_grant
                store, task_id, ref = external
                grant_id = ref.id

                async def authority():
                    from public_fetch import digest

                    use = await verify_grant(store, context.user_id, task_id, ref)
                    validate_dynamic_service(service.definition, use)
                    if 'tool:' + binding.remote_name not in use.operations or not set(arguments) <= set(use.transmitted_fields):
                        raise ExternalAuthorizationRejected('MCP tool or transmitted fields exceed the user authorization')
                    if use.schema_digest and use.schema_digest != digest([definition.input_schema, definition.output_schema]):
                        raise ExternalAuthorizationRejected('The registered schema is outside the confirmed MCP scope')
                    return use

                await authority()
            from tool_adapter import validate_argument_schema
            await asyncio.to_thread(validate_argument_schema, arguments, definition.input_schema)
            if authority:
                try:
                    entry = await self._session(context, service, authority=authority, grant_id=grant_id)
                except ExternalAuthorizationRejected:
                    raise
                except (OSError, httpx.HTTPError, RuntimeError, InvalidResource, ExceptionGroup) as error:
                    raise mcp_connection_failure(error,'Unable to open the approved MCP session before calling its tool') from error
            else:
                entry = await self._session(context, service)
            async with entry.semaphore:
                # Revocation may have occurred while this call waited for a slot.
                await self._available(repository, context, record)
                if authority:
                    await authority()
                    if entry.tool_schemas.get(binding.remote_name) != (definition.input_schema, definition.output_schema):
                        await self._invalidate(entry)
                        raise ExternalMCPSchemaChanged('The remote MCP tool changed its registered schema; review the updated capability')
                else:
                    self._check_http_service(service.definition)
                if entry.invalid or not entry.client.is_connected():
                    await self._invalidate(entry)
                    if authority:
                        raise ExternalMCPUnavailable('The approved MCP session disconnected before tool invocation')
                    raise InvalidResource("MCP connection is unavailable; submit a new call when ready")
                try:
                    # The pool holds the client context for the entire lease lifetime.
                    result = await self._while_authorized(entry.client.call_tool(
                        binding.remote_name,
                        arguments,
                        timeout=service.definition.connection.timeout_seconds,
                        raise_on_error=False,
                    ), authority)
                except Exception as error:
                    # Retire uncertain protocol/transport sessions, but never replay a tool call.
                    # Other active leases keep the old connection until they finish.
                    await self._invalidate(entry)
                    if authority and isinstance(error, ExternalAuthorizationRejected):
                        raise InvalidResource('MCP authorization ended after tool dispatch began; reconcile the original call') from error
                    raise
                except asyncio.CancelledError:
                    if not entry.client.is_connected():
                        await self._invalidate(entry)
                    raise
            normalized, raw, preview = await asyncio.to_thread(self._normalize_result, result)
            if len(raw) > self.max_inline_bytes:
                try:
                    artifact = await self.storage.save_bytes(context.user_id, "mcp_result.json", raw)
                except Exception as error:
                    raise MCPResponseError(normalized) from error
                return MCPResult(is_error=normalized.is_error, artifact=artifact, preview=preview)
            return normalized
        finally:
            if entry is not None:
                # Repeated cancellation must not strand a lease and keep a subprocess alive.
                import sys
                from execution_evidence import record_cleanup_failure

                primary = sys.exception()
                release = self._track(asyncio.create_task(self._release(entry)), self._background)
                try:
                    await asyncio.shield(release)
                except Exception as error:
                    if primary is None:
                        raise
                    record_cleanup_failure(primary, error, source='mcp_session_release')

    @staticmethod
    def _read_result(path: Path):
        return MCPResult.model_validate_json(path.read_text(encoding="utf-8"))

    async def read_result(self, context: UserContext, result: MCPResult, *, keep_reference=False):
        if result.artifact is None:
            return result
        try:
            path = await self.storage.verify(result.artifact, owner_id=context.user_id)
            full = await asyncio.to_thread(self._read_result, path)
        except Exception as error:
            raise MCPResponseError(result) from error
        if keep_reference:
            return full.model_copy(update={'artifact': result.artifact, 'preview': result.preview})
        return full

    async def close(self):
        if self._shutdown_task is None:
            self._closed = True
            self._shutdown_task = asyncio.create_task(self._shutdown())
        # A cancelled shutdown caller must not strand stdio transports or connection slots.
        await asyncio.shield(self._shutdown_task)

    async def _shutdown(self):
        tasks = set(self._operations) | set(self._connecting.values())
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=30)
            for task in pending:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        async with self._lock:
            for entry in list(self._entries.values()):
                self._retire_locked(entry)
            for entry in list(self._retired):
                if entry.users == 0 and entry.close_task is None:
                    self._dispose_later(entry.client, entry)
        # Operation/startup finalizers may have queued additional transport cleanup.
        while self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)
        if self._cleanup_errors:
            raise ExceptionGroup("Failed to close MCP connections", self._cleanup_errors)
