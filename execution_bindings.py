"""Loaded ONLY inside an isolated Kernel; reuse PythonToolRuntime and MCPManager.

The manifest contains task-pinned, authorized definitions. No DB passwords or
process-wide builtins registration. The parent runtime rechecks live resources
before every execution; credential lookup is a platform-injected image module.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import threading
from pathlib import Path

from mcp_adapter import MCPManager, MCPResponseError, MCPToolError, response_outcome
from parameter_contracts import (
    CALL_JOURNAL,
    OUTPUT_CONTRACT_PROTOCOL,
    ContractViolation,
    ToolCallJournal,
    check_tool_continuation,
    digest,
)
from resources import (
    InvalidResource,
    ResourceKind,
    ResourceNotFound,
    ResourceRecord,
    ToolDefinition,
    UserContext,
)
from storage import LocalStorage
from tool_adapter import PythonToolRuntime


class ManifestRepository:
    def __init__(self, records, context):
        self.records = {item.id: item for item in records}
        self.context = context

    async def get(self, context, resource_id, *, revision=None):
        record = self.records.get(resource_id)
        if (context != self.context or record is None or not record.enabled
                or record.owner_id not in {context.user_id, "@system"}
                or (revision is not None and revision != record.revision)):
            raise ResourceNotFound("Execution resource is not in this pinned manifest")
        return record


class MountedStorage(LocalStorage):
    def __init__(self, root, mounts):
        super().__init__(root)
        self.mounts = mounts

    def path(self, artifact, *, owner_id):
        key = owner_id + ":" + artifact.key
        if key in self.mounts:
            return Path(self.mounts[key])
        return super().path(artifact, owner_id=owner_id)

    async def verify(self, artifact, *, owner_id):
        key = owner_id + ":" + artifact.key
        if key not in self.mounts:
            return await super().verify(artifact, owner_id=owner_id)
        path = self.path(artifact, owner_id=owner_id)
        data = await asyncio.to_thread(path.read_bytes)
        if len(data) != artifact.size_bytes or hashlib.sha256(data).hexdigest() != artifact.sha256:
            raise InvalidResource("Mounted tool/data no longer matches its pinned hash")
        return path


class CodeToolBindings:
    output_contract_protocol = OUTPUT_CONTRACT_PROTOCOL
    def __init__(self, manifest, *, result_root="/workspace/mcp-results"):
        self.context = UserContext(user_id=manifest["owner_id"])
        self.records = [ResourceRecord.model_validate(item) for item in manifest["resources"]]
        self.repository = ManifestRepository(self.records, self.context)
        self.storage = MountedStorage(result_root, manifest["mounts"])
        self.python = PythonToolRuntime(self.repository, self.storage, self.context)
        self.isolated_tool_call = manifest.get('isolated_tool_call', False)
        self.tool_reexecution_policies = manifest.get('tool_reexecution_policies', ())
        credential_provider = None
        module = manifest.get("credential_provider_module")
        if module:
            credential_provider = importlib.import_module(module).credential_provider
        self.mcp = MCPManager(self.storage, credential_provider=credential_provider)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        if self.isolated_tool_call:
            # Establish the trusted runtime's worker before the host records its baseline.
            asyncio.run_coroutine_threadsafe(asyncio.to_thread(lambda: None), self.loop).result(timeout=10)
        self.allowed_resource_ids = set()
        self.result_root = Path(result_root)
        self.journal = None
        self.step_execution_id = None
        self.step_request_digest = None
        self.step_parameters_digest = None
        self._contract_lock = asyncio.Lock()

    def set_step(self, request):
        request_digest = digest(request)
        if self.step_execution_id == request['execution_id']:
            if self.step_request_digest != request_digest:
                raise InvalidResource('The current Tool execution request changed')
            return
        self.allowed_resource_ids = set(request["allowed_resource_ids"])
        if self.isolated_tool_call or any(isinstance(item.definition, ToolDefinition)
               and item.id in self.allowed_resource_ids and (item.definition.binding.backend == 'mcp'
               or item.definition.output_schema is not None) for item in self.records):
            self.journal = ToolCallJournal(self.result_root / "contracts", request)
        else:
            self.journal = None
        self.step_execution_id = request['execution_id']
        self.step_request_digest = request_digest
        self.step_parameters_digest = digest(request['parameters'])

    async def _call(self, record, arguments, positional=()):
        # Queue concurrent requests inside this approved execution. Never start
        # another Tool while an earlier contract-bearing call is unresolved.
        # A failed first call makes queued calls fail closed, without invoking.
        if self.journal is not None:
            async with self._contract_lock:
                return await self._invoke(record, arguments, positional)
        return await self._invoke(record, arguments, positional)

    async def _invoke(self, record, arguments, positional=()):
        if record.id not in self.allowed_resource_ids:
            raise InvalidResource("Tool is outside this approved step's capability scope")
        if self.isolated_tool_call and (self.journal.calls or positional
                or digest(arguments) != self.step_parameters_digest):
            raise InvalidResource('Isolated source Tool permits one call with exact approved arguments')
        if self.journal is not None:
            check_tool_continuation(self.journal.calls, record, self.records, self.tool_reexecution_policies)
        if positional:
            if record.definition.binding.backend == "python":
                tool = await self.python.load(record.id, revision=record.revision)
                function = getattr(tool, "func", None) or getattr(tool, "coroutine", None)
                if function is None:
                    raise InvalidResource("This tool supports keyword arguments only")
                arguments = dict(inspect.signature(function).bind(*positional, **arguments).arguments)
            else:
                names = list(record.definition.input_schema.get("properties", {}))
                if len(positional) > len(names) or any(name in arguments for name in names[:len(positional)]):
                    raise TypeError("MCP positional arguments conflict with its declared Schema")
                arguments = {**dict(zip(names, positional, strict=False)), **arguments}
        if record.definition.binding.backend == "python":
            if self.isolated_tool_call:
                call_id = self.journal.start(record, arguments)
                token = CALL_JOURNAL.set(None)
                try:
                    value = await self.python.ainvoke(record.id, arguments, revision=record.revision)
                except ContractViolation as error:
                    self.journal.finish(call_id, 'returned_invalid', value=error.raw_value, issues=error.issues)
                    raise
                else:
                    self.journal.finish(call_id, 'returned_valid', value=value)
                    return value
                finally:
                    CALL_JOURNAL.reset(token)
            token = CALL_JOURNAL.set(self.journal)
            try:
                return await self.python.ainvoke(record.id, arguments, revision=record.revision)
            finally:
                CALL_JOURNAL.reset(token)
        from tool_adapter import validate_argument_schema
        validate_argument_schema(arguments, record.definition.input_schema)
        call_id = self.journal.start(record, arguments)
        evidence_error = None
        try:
            result = await self.mcp.call(self.repository, self.context, record.id, arguments, revision=record.revision)
            if result.artifact is not None:
                result = await self.mcp.read_result(self.context, result, keep_reference=True)
        except MCPResponseError as error:
            if not error.result.is_error and error.result.artifact is not None:
                raise
            result, evidence_error = error.result, error
        state, issues, _ = response_outcome(result, record.definition.output_schema)
        primary = MCPToolError(result) if result.is_error else None
        from execution_evidence import record_cleanup_failure

        if evidence_error is not None:
            record_cleanup_failure(primary, evidence_error, source='mcp_response_evidence')
        try:
            self.journal.finish(call_id, state, value=result.model_dump(mode='json'), issues=issues)
        except Exception as error:
            if primary is None:
                raise
            record_cleanup_failure(primary, error, source='mcp_journal_persistence')
            raise primary from error
        if primary is not None:
            primary.call_context = {'call_id': call_id, 'tool_id': record.id}
            raise primary
        if issues:
            raise ContractViolation(issues, raw_value=result.model_dump(mode='json'))
        return result.model_dump(mode='json')

    def namespace(self):
        result = {'MCPToolError': MCPToolError}
        for record in self.records:
            if record.kind != ResourceKind.TOOL:
                continue

            def bind(item):
                def invoke(*positional, **arguments):
                    return asyncio.run_coroutine_threadsafe(self._call(item, arguments, positional), self.loop).result()

                async def ainvoke(*positional, **arguments):
                    future = asyncio.run_coroutine_threadsafe(self._call(item, arguments, positional), self.loop)
                    return await asyncio.wrap_future(future)

                invoke.__name__, invoke.__doc__ = item.definition.name, item.definition.description
                invoke.ainvoke = ainvoke
                return invoke

            result[record.definition.name] = bind(record)
        return result
