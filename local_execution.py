"""Low-load local smoke execution. Only operator-registered exact Python scripts.

This runs as the current desktop user and is NOT a security sandbox. Never register
unreviewed model output, downloaded Skill scripts or user-supplied code here. Cloud
execution must keep using the isolated execution backend. No model/driver download.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from agent_types import AgentNotConfigured, CodeDecision, ExecutionResult
from execution import execution_outcome, rejected_execution
from resources import InvalidResource, ToolDefinition
from runtime_store import RuntimeStore, scope_key

MAX_LINE = 262144


class LocalProcessExecutor:
    def __init__(self, *, store: RuntimeStore, root: Path, allowed_code: tuple[str, ...],
                 tool_callback=None, max_sessions: int = 1):
        if type(max_sessions) is not int or not 1 <= max_sessions <= 4:
            raise ValueError("Local smoke execution permits 1..4 sessions; default is 1")
        if not allowed_code or any(not isinstance(code, str) or not code.strip()
                                   or len(code.encode()) > MAX_LINE // 2 for code in allowed_code):
            raise ValueError("Register bounded, nonempty operator-authored smoke scripts")
        self.store, self.root = store, Path(root).resolve()
        self.allowed = frozenset(hashlib.sha256(code.encode()).hexdigest() for code in allowed_code)
        self.tool_callback, self.max_sessions = tool_callback, max_sessions
        self._sessions, self._locks = {}, {}
        self._spawn_lock = asyncio.Lock()

    def _validate(self, code, language="python"):
        if language != "python" or hashlib.sha256(code.encode()).hexdigest() not in self.allowed:
            raise InvalidResource("Local executor only permits pre-registered exact Python smoke scripts")

    async def prepare_run(self, *, owner_id, task_id, run_id, binding_revision, resources, skills,
                          required_environment_ids=None):
        if set(required_environment_ids or ()) - {"local-python"}:
            raise AgentNotConfigured("Local smoke executor only supports the local-python environment")
        resources = tuple(resources)
        tools = {item.definition.name: item.id for item in resources if isinstance(item.definition, ToolDefinition)}
        if any(not name.isidentifier() or name.startswith("_") for name in tools):
            raise InvalidResource("Local smoke tool names must be public Python identifiers")
        config = {"backend": "operator-local-smoke-v1", "binding_revision": binding_revision,
                  "resources": sorted((item.id, item.revision) for item in resources), "allowed": sorted(self.allowed)}
        signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        key = scope_key(owner_id, task_id, run_id)
        await self.store.environment(key, config_hash=signature, metadata={
            **config, "config_hash": signature, "tools": tools, "status": "prepared", "had_execution": False})

    async def describe(self, *, owner_id, task_id, run_id, binding_revision):
        metadata = await self.store.environment(scope_key(owner_id, task_id, run_id))
        if metadata is None or metadata["binding_revision"] != binding_revision:
            raise AgentNotConfigured("Prepare the pinned local smoke environment first")
        return json.dumps({"environment": "local-python", "tools": list(metadata["tools"]),
            "protocol": "Python only; registered smoke scripts; persistent variables within this live run",
            "limitations": "Current desktop user, no security sandbox; no arbitrary generated code",
            "parameters": "_bioagent_parameters"})

    async def assess(self, decision, plan, *, owner_id, task_id, run_id):
        decision = CodeDecision.model_validate(decision)
        self._validate(decision.text, decision.language)
        return ()

    async def _session(self, key, metadata):
        async with self._spawn_lock:
            if key in self._sessions:
                process = self._sessions[key]
                if process.returncode is not None:
                    raise AgentNotConfigured("Local namespace was lost; start a new run instead of replaying code")
                return process
            if metadata["had_execution"] or metadata["status"] != "prepared":
                raise AgentNotConfigured("Local namespace cannot be reconstructed automatically; start a new run")
            if len(self._sessions) >= self.max_sessions:
                raise AgentNotConfigured("Local smoke session limit reached; close the other run first")
            directory = (self.root / key).resolve()
            if not directory.is_relative_to(self.root) or directory == self.root:
                raise InvalidResource("Local workspace escaped its root")
            await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
            options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
            process = await asyncio.create_subprocess_exec(sys.executable, "-I", "-u",
                str(Path(__file__).with_name("local_code_worker.py")), cwd=directory,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                limit=MAX_LINE + 1, **options)
            self._sessions[key] = process
            return process

    async def _send(self, process, message, *, facts=None):
        data = json.dumps(message, ensure_ascii=False, allow_nan=False).encode() + b"\n"
        if len(data) > MAX_LINE:
            raise InvalidResource("Local smoke protocol message exceeds 256 KiB")
        if facts is not None:
            facts['submission'] = 'unknown'  # Write/drain is not a worker acknowledgement.
        process.stdin.write(data)
        await process.stdin.drain()

    async def _exchange(self, process, request, tools, facts):
        allowed = {name: resource for name, resource in tools.items() if resource in request.allowed_resource_ids}
        await self._send(process, {"execution_id": request.execution_id, "code": request.code,
                                  "parameters": request.parameters, "tools": list(allowed)}, facts=facts)
        while True:
            line = await process.stdout.readline()
            if not line or len(line) > MAX_LINE:
                raise InvalidResource("Local smoke worker closed or exceeded protocol limits")
            message = json.loads(line)
            if message.get("type") == "started" and message.get("execution_id") == request.execution_id:
                facts['submission'] = 'submitted'
                continue
            if message.get("type") == "result" and message.get("execution_id") == request.execution_id:
                facts['submission'] = 'submitted'
                result = ExecutionResult.model_validate({key: value for key, value in message.items() if key != "type"})
                return execution_outcome(request, status=result.status, phase='completed', submission='submitted',
                    code='execution_failed', stdout=result.stdout, stderr=result.stderr, summary=result.summary)
            if message.get("type") != "tool_call":
                raise InvalidResource("Unexpected local smoke worker message")
            facts['submission'] = 'submitted'
            response = {"type": "tool_result", "id": message["id"]}
            try:
                if message["name"] not in allowed or self.tool_callback is None or not isinstance(message["arguments"], dict):
                    raise InvalidResource("Tool is not authorized/configured for this execution step")
                response["result"] = await self.tool_callback(message["name"], message["arguments"], request)
                json.dumps(response, allow_nan=False)
            except Exception as error:
                from execution_evidence import exception_text, excerpt
                response["error"] = excerpt(exception_text(error))
                response.pop("result", None)
            await self._send(process, response)

    async def execute(self, request):
        key = scope_key(request.owner_id, request.task_id, request.run_id)
        async with self._locks.setdefault(key, asyncio.Lock()), self.store.lease(scope_key("local-executor", key, "process-lease")):
            metadata = await self.store.environment(key)
            if metadata is None or metadata["binding_revision"] != request.binding_revision:
                return rejected_execution(request, 'Local smoke binding is not prepared/current', code='binding_invalid')
            prior = await self.store.claim_execution(request, {"run_key": key, "config_hash": metadata["config_hash"]})
            if prior and prior["result"] is not None:
                return ExecutionResult.model_validate(prior["result"])
            if prior and prior["status"] != "reserved":
                return execution_outcome(request, status='unknown', phase='submission', submission='unknown', code='receipt_unavailable',
                    summary="Existing execution has no terminal receipt; replay stopped")
            try:
                self._validate(request.code, request.language)
                # Serialize exactly the request sent below, before worker creation.
                allowed = [name for name, identifier in metadata['tools'].items() if identifier in request.allowed_resource_ids]
                encoded = json.dumps({'execution_id':request.execution_id, 'code':request.code,
                    'parameters':request.parameters, 'tools':allowed}, ensure_ascii=False, allow_nan=False).encode()+b'\n'
                if len(encoded) > MAX_LINE:
                    raise InvalidResource('Local smoke protocol message exceeds 256 KiB')
            except (ValueError, TypeError, InvalidResource) as error:
                result = rejected_execution(request, error)
                await self.store.mark_execution(request, result.status, result)
                return result
            try:
                process = await self._session(key, metadata)
            except Exception as error:
                result = rejected_execution(request, error, phase='staging', code='staging_failed')
                await self.store.mark_execution(request, result.status, result)
                return result
            metadata.update(had_execution=True, status="running")
            await self.store.update_environment(key, metadata)
            await self.store.mark_execution(request, "running")  # Durable intent precedes code submission.
            started = time.monotonic()
            facts = {'submission':'not_submitted'}
            try:
                result = await asyncio.wait_for(self._exchange(process, request, metadata["tools"], facts), request.timeout_seconds)
            except BaseException as error:
                from execution import ExecutionStopResult
                try:
                    stopped = await asyncio.shield(self.cancel(owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id))
                except Exception as cleanup_error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(error, cleanup_error, source='local smoke process cancellation')
                    stopped = ExecutionStopResult(status='unknown')
                if not isinstance(error, (Exception, asyncio.CancelledError)):
                    raise
                if facts['submission'] == 'not_submitted':
                    result = rejected_execution(request, error)
                    try:
                        await self.store.mark_execution(request, result.status, result)
                    except Exception as receipt_error:
                        if not isinstance(error, asyncio.CancelledError):
                            raise
                        from execution_evidence import record_cleanup_failure
                        record_cleanup_failure(error, receipt_error, source='local smoke cancellation receipt')
                    if isinstance(error, asyncio.CancelledError):
                        raise
                    return result
                status = ('timeout' if isinstance(error, TimeoutError) else 'cancelled') if (
                    facts['submission'] == 'submitted' and stopped.status == 'stopped'
                    and isinstance(error, (TimeoutError, asyncio.CancelledError))) else 'unknown'
                result = execution_outcome(request, status=status, phase='running' if facts['submission']=='submitted' else 'submission',
                    submission=facts['submission'], code='execution_'+status,
                    summary=f'Local worker outcome: {type(error).__name__}: {str(error)[:1000]}; prior effects may exist')
                if isinstance(error, asyncio.CancelledError):
                    result = result.model_copy(update={"duration_seconds": time.monotonic() - started})
                    try:
                        await self.store.mark_execution(request, result.status, result)
                    except Exception as receipt_error:
                        from execution_evidence import record_cleanup_failure
                        record_cleanup_failure(error, receipt_error, source='local smoke cancellation receipt')
                    raise
            result = result.model_copy(update={"duration_seconds": time.monotonic() - started})
            await self.store.mark_execution(request, result.status, result)
            return result

    async def cancel(self, *, owner_id, task_id, run_id):
        from execution import ExecutionStopResult

        key = scope_key(owner_id, task_id, run_id)
        process = self._sessions.get(key)
        metadata = await self.store.environment(key)
        if process is None and metadata is not None and metadata.get("status") == "running":
            # A different process may own this local child. It must acknowledge
            # termination; the absence of a local handle is not proof of exit.
            return ExecutionStopResult(status="unknown")
        await self._terminate(process)
        self._sessions.pop(key, None)
        if metadata is not None:
            metadata["status"] = "stopped"
            await self.store.update_environment(key, metadata)
        return ExecutionStopResult(status="stopped")

    async def query(self, request):
        saved = await self.store.get_execution(request)
        return ExecutionResult.model_validate(saved["result"]) if saved and saved["result"] else None

    async def _terminate(self, process):
        if process is not None and process.returncode is None:
            if os.name == "nt":
                killer = await asyncio.create_subprocess_exec("taskkill", "/PID", str(process.pid), "/T", "/F",
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                await killer.wait()
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if process.returncode is None:
                # The process may have exited between returncode inspection and kill.
                with suppress(ProcessLookupError):
                    process.kill()
            await process.wait()

    async def close(self):
        for key, process in tuple(self._sessions.items()):
            # Scope identities are intentionally not reconstructed from a hash.
            # Killing owned children is sufficient; persisted had_execution blocks replay.
            await self._terminate(process)
            self._sessions.pop(key, None)
