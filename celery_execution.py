"""Queue adapter and consumer around the existing CodeExecutor contract.

No Celery, Docker, model or network service is started on import. The consumer
receives only a SQL key, independently verifies authorization and records actual
results in RuntimeStore. Cancellation is polled by the active consumer, outside
the busy compute queue. API shutdown detaches a waiter without cancelling work.
"""

from __future__ import annotations

import asyncio
import time

from agent_types import ExecutionRequest, ExecutionResult
from background_store import BackgroundStore
from execution import ExecutionRetryAssessment, ExecutionStopResult, execution_outcome, rejected_execution
from planning import fingerprint
from resources import ConcurrentUpdate, InvalidResource, ResourceNotFound, UserContext
from run_control import RunControl
from runtime_store import scope_key


class ExecutionAuthorization:
    """Recheck the saved code approval and live pinned resources after queueing."""

    input_policy_versions = ('input-policy/v1',)

    def __init__(self, runtime, repository, *, admission_executor=None):
        self.runtime, self.repository = runtime, repository
        self.admission_executor = admission_executor

    async def __call__(self, request):
        key = scope_key(request.owner_id, request.task_id, request.run_id)
        state = await self.runtime.load(key)
        saved = state.get("request", {})
        if (state.get("owner_id"), saved.get("task_id"), saved.get("run_id")) != (
                request.owner_id, request.task_id, request.run_id) or state.get("terminal"):
            raise InvalidResource("Execution run identity is invalid or finished")
        plan = state.get("plan") or {}
        step = next((s for s in plan.get("draft", {}).get("steps", []) if s["id"] == request.step_id), None)
        decision = {"kind": "execute", "text": request.code, "language": request.language}
        approved = state.get("approved_code") == fingerprint(decision)
        if not approved:
            # Runtime consumes approved_code when recording an unknown outcome.
            # An exact backend-created record preserves that original approval;
            # the dispatch CAS separately forbids replay of submitted actions.
            approved = any(record.get("request") == request.model_dump(mode="json")
                           and record.get("result", {}).get("status") in {"unknown", "error", "success"}
                           for record in state.get("executions", []))
        if (not plan.get("approved") or plan.get("revision") != request.plan_revision or step is None
                or state.get("step_id") != request.step_id or state.get("decision") != decision
                or not approved
                or step["parameters"] != request.parameters):
            raise ConcurrentUpdate("Queued execution no longer matches its approved plan/code")
        if request.step_context is not None:
            from execution_steps import step_context

            if request.step_context != step_context(state):
                raise ConcurrentUpdate("Queued step inputs or attempt changed")
        from capability_authorization import verify_current_scope
        grant = await verify_current_scope(self.runtime, self.repository, request)
        permitted = set(grant.allowed_resource_ids) if grant else set(step["resource_ids"])
        if not grant:
            from types import SimpleNamespace

            from capability_resolver import normalize_inputs
            bound = await self.repository.task_resources(UserContext(user_id=request.owner_id), request.task_id)
            data, _ = normalize_inputs(SimpleNamespace(inputs=tuple(step.get('inputs', ())),
                depends_on=tuple(step.get('depends_on', ()))), bound,
                {s['id'] for s in plan['draft']['steps']})
            permitted.update(data)
            permitted.update(tool for skill in state.get("skill_manifest", [])
                             if skill["resource_id"] in step["skill_ids"] for tool in skill["tool_revisions"])
        if set(request.allowed_resource_ids) != permitted:
            raise InvalidResource("Queued execution capabilities differ from the approved step")
        if state.get("binding_revision") != request.binding_revision:
            raise ConcurrentUpdate("Execution binding is stale")
        context = UserContext(user_id=request.owner_id)
        current = await self.repository.task_binding_revision(context, request.task_id)
        if current != request.binding_revision:
            raise ConcurrentUpdate("Queued resource binding changed")
        records = {record.id: record for record in await self.repository.task_resources(context, request.task_id)}
        if grant:
            for ref in grant.references:
                if ref.id not in records:
                    records[ref.id] = await self.repository.get(context, ref.id, revision=ref.revision)
        required = permitted | set(step["skill_ids"])
        if not required <= records.keys():
            raise InvalidResource("A queued capability has been disabled or unbound")
        for resource_id in permitted:
            record = records[resource_id]
            binding = getattr(record.definition, "binding", None)
            if getattr(binding, "backend", None) == "mcp":
                service = await self.repository.get(context, binding.service_id)
                if not service.enabled or service.owner_id != record.owner_id:
                    raise InvalidResource("A queued MCP service has been disabled")
        # RunControl is the shared API cancellation contract, not a Celery signal.
        if (await RunControl(self.runtime).get(key))["cancel_requested"]:
            raise InvalidResource("Run cancellation requested")
        if grant is not None or request.input_admission is not None:
            from capability_authorization import approved_plan_view
            from execution_steps import verify_recovery_obligation
            approved = await approved_plan_view(self.runtime, key)
            if approved is not None:
                await verify_recovery_obligation(self.runtime, approved.scope, self.admission_executor)
            from execution import enforce_input_admission
            from types import SimpleNamespace
            # Authority belongs to this wrapper's configured SQL connection.
            # An execution adapter need not expose a Store itself. Preserve its
            # actual policy capabilities; never promote an old adapter to B2.
            consumer = self.admission_executor
            if isinstance(consumer, CeleryExecutor):
                consumer = consumer.control
            target = SimpleNamespace(store=self.runtime, resource_repository=self.repository,
                input_policy_versions=getattr(consumer, 'input_policy_versions', ()) if consumer is not None else self.input_policy_versions,
                isolated_input_paths=getattr(consumer, 'isolated_input_paths', False),
                settings=getattr(consumer, 'settings', None),
                skill_input_storage=getattr(consumer, 'skill_input_storage', None),
                require_input_policy=getattr(consumer, 'require_input_policy', False))
            await enforce_input_admission(target, request)


class CeleryPublisher:
    def __init__(self, app, settings):
        self.app, self.settings = app, settings

    async def __call__(self, key):
        from background_types import TASK_NAME

        # Kombu's producer is synchronous, with bounded transport timeouts.
        # A late successful publish is harmless: SQL remains the execution gate.
        await asyncio.to_thread(self.app.send_task, TASK_NAME, args=[key], task_id="compute-" + key,
                                queue=self.settings.queue, retry=False, ignore_result=True)


class CeleryExecutor:
    """API-side CodeExecutor. control implements environment metadata/query/stop.

    Deployment supplies the environment control interface; the real API uses
    DockerExecutor. Code submission runs through the independent consumer.
    """

    def __init__(self, *, store, control, publisher, settings, authorize):
        self.store, self.control, self.publisher = store, control, publisher
        self.settings, self.authorize = settings, authorize
        if isinstance(authorize, ExecutionAuthorization):
            authorize.admission_executor = control
            if hasattr(control, 'store'):
                control.resource_repository = authorize.repository

    def __getattr__(self, name):
        # Advertise only the optional capabilities the control really implements.
        if name in {'check_ready', 'planning_environment', 'languages', 'supports_managed_packages',
                    'supports_package_installation', 'dependency_backend', 'activate_dependencies',
                    'recovery_policy_versions', 'result_collection_idempotent', 'tool_call_policy_protocols'}:
            return getattr(self.control, name)
        raise AttributeError(name)

    @property
    def input_policy_versions(self):
        return getattr(self.control, 'input_policy_versions', ())

    @property
    def environment_policy(self):
        return self.control.environment_policy

    @environment_policy.setter
    def environment_policy(self, policy):
        self.control.environment_policy = policy

    async def prepare_run(self, **kwargs):
        return await self.control.prepare_run(**kwargs)

    def dependency_environment_id(self, ecosystem):
        return self.control.dependency_environment_id(ecosystem)

    async def verify_software(self, **kwargs):
        return await self.control.verify_software(**kwargs)

    async def prepare_step(self, **kwargs):
        method = getattr(self.control, "prepare_step", None)
        if callable(method):
            return await method(**kwargs)

    async def commit_step(self, **kwargs):
        method = getattr(self.control, "commit_step", None)
        if callable(method):
            return await method(**kwargs)

    @property
    def commit_step_idempotent(self):
        return not callable(getattr(self.control, 'commit_step', None)) or getattr(self.control, 'commit_step_idempotent', False) is True

    async def suspend_step(self, **kwargs):
        method = getattr(self.control, "suspend_step", None)
        if callable(method):
            return await method(**kwargs)

    async def describe(self, **kwargs):
        return await self.control.describe(**kwargs)

    @property
    def public_fetch_policies(self):
        return getattr(self.control,'public_fetch_policies',())

    def planning_environment(self):
        return self.control.planning_environment()

    async def assess(self, decision, plan, **kwargs):
        assess = getattr(self.control, "assess", None)
        if assess is None:
            return ("Execution control did not provide trusted action classification",)
        return await assess(decision, plan, **kwargs)

    def wait_timeout(self, request):
        return self.settings.queue_timeout_seconds + request.timeout_seconds + self.settings.cleanup_seconds + 1

    @property
    def max_execution_seconds(self):
        return self.settings.max_execution_seconds

    async def publish(self, row):
        key = row["key"]
        try:
            async with self.store.runtime.lease(scope_key("@compute-publish", key)):
                row = await self.store.get(key)
                if row["phase"] != "pending" or row["cancel_requested"]:
                    return False
                request = ExecutionRequest.model_validate(row["request"])
                try:
                    await self.authorize(request)
                except Exception as error:
                    await self.store.stop_before_start(key, result=rejected_execution(request, error, code="authorization_rejected"))
                    return False
                await asyncio.wait_for(self.publisher(key), self.settings.publish_timeout_seconds)
                await self.store.published(key)
                return True
        except ConcurrentUpdate:
            raise
        except Exception as error:
            await self.store.publish_failed(key, error)
            return False

    async def recover_pending(self, *, limit=20, owner_id=None, republish_unstarted=False):
        if republish_unstarted:
            await self.store.requeue_unstarted(owner_id=owner_id)
        count = 0
        for row in await self.store.pending(limit=limit, owner_id=owner_id):
            try:
                count += await self.publish(row)
            except ConcurrentUpdate as error:
                await self.store.publish_failed(row["key"], error)
        return count

    async def execute(self, request):
        request = ExecutionRequest.model_validate(request)
        row = await self.store.reserve(request)
        if result := await self.store.result(row):
            return result
        try:
            if request.timeout_seconds is None or request.timeout_seconds > self.settings.max_execution_seconds:
                raise InvalidResource("Execution exceeds the background server ceiling")
            packet=await self.store.runtime.capability_authority(scope_key(request.owner_id,request.task_id,request.run_id))
            policy_required=bool(packet and packet['scope'].get('input_policy'))
            if policy_required and 'input-policy/v1' not in getattr(self.authorize, 'input_policy_versions', ()):
                from execution import InputAdmissionError
                raise InputAdmissionError('Producer cannot verify this consumer policy capability', 'input_policy_unsupported')
            await self.authorize(request)
            if policy_required:
                from execution import enforce_input_admission
                await enforce_input_admission(self.control,request)
        except Exception as error:
            rejection = rejected_execution(request, error, code=getattr(error, 'code', 'authorization_rejected'))
            if await self.store.stop_before_start(row["key"], result=rejection):
                return rejection
            # A consumer won the CAS: no proof of non-submission remains.
            return execution_outcome(request, status="unknown", phase="dispatch", submission="unknown",
                code="dispatch_in_flight", summary="Authorization changed while the original consumer was active")
        if row["phase"] == "pending":
            await self.publish(row)
        while True:
            row = await self.store.get(row["key"])
            if result := await self.store.result(row):
                return result
            if time.time() - row["created"] >= self.settings.queue_timeout_seconds and not row["started"]:
                if await self.store.stop_before_start(row["key"], status="timeout"):
                    return await self.store.result(await self.store.get(row["key"]))
            # No AsyncResult.get() in the event loop. Cancellation of this await
            # only detaches the API; explicit cancel() is a separate operation.
            await asyncio.sleep(self.settings.poll_seconds)

    async def query(self, request):
        row = await self.store.get(self.store.key(request))
        if row["fingerprint"] != fingerprint(request.model_dump(mode="json")):
            raise ConcurrentUpdate("Background query differs from the saved request")
        if row["phase"] in {"running", "claimed"} and row["expires"] > time.time():
            return execution_outcome(request, status="unknown", phase="dispatch", submission="unknown",
                code="consumer_still_active", summary="Original consumer must retire before result reconciliation")
        result = await self.store.result(row)
        if result is not None and result.status != "unknown" and result.error_code != "collection_failed":
            await self.store.reconcile(row["key"], result)
            return result
        query = getattr(self.control, "query", None)
        if query is not None:
            actual = await query(request)
            if actual is not None:
                if actual.execution_id != request.execution_id:
                    raise ConcurrentUpdate("Recovered receipt belongs to another execution")
                await self.store.reconcile(row["key"], actual)
                return actual
        return result

    async def inspect_result(self, request):
        row = await self.store.get(self.store.key(request))
        if row["fingerprint"] != fingerprint(request.model_dump(mode="json")):
            raise ConcurrentUpdate("Inspection differs from original request")
        result = await self.store.result(row)
        if row["phase"] in {"running", "claimed"} and row["expires"] > time.time():
            return execution_outcome(request, status="unknown", phase="dispatch", submission="unknown",
                code="consumer_still_active", summary="Original consumer has not retired its execution token")
        if result is not None and result.status != "unknown" and result.error_code != "collection_failed":
            return result
        method = getattr(self.control, "inspect_result", None)
        return await method(request) if callable(method) else result

    async def repair_preflight(self, request, result):
        try:
            row = await self.store.get(self.store.key(request))
            if row["phase"] != "finished" or row["token"]:
                return False
        except ResourceNotFound:
            saved = await self.store.runtime.get_execution(request)
            if not saved or saved['result'] is None or saved['result'].get('submission_state') != 'not_submitted':
                return False
        await self.authorize(request)
        method = getattr(self.control, "repair_preflight", None)
        return bool(callable(method) and await method(request, result))

    async def public_access_failure(self, request, result):
        row = await self.store.get(self.store.key(request))
        if row['phase'] != 'finished' or row['token']:
            return None
        method = getattr(self.control, 'public_access_failure', None)
        return await method(request, result) if callable(method) else None

    async def assess_stopped_unknown(self, request, result):
        row = await self.store.get(self.store.key(request))
        if row["phase"] != "finished" or row["token"]:
            return ExecutionRetryAssessment(reason="Original dispatch has unresolved start eligibility")
        method = getattr(self.control, "assess_stopped_unknown", None)
        return await method(request, result) if callable(method) else ExecutionRetryAssessment()

    async def assess_retry(self, request, result):
        row = await self.store.get(self.store.key(request))
        if row["phase"] != "finished" or row["token"]:
            return ExecutionRetryAssessment(reason="Original dispatch still has unresolved start eligibility")
        method = getattr(self.control, "assess_retry", None)
        return await method(request, result) if callable(method) else ExecutionRetryAssessment()

    async def detach(self, **identity):
        """No remote stop: ownership/checkpoint settlement belongs to Runtime."""

    async def cancel(self, *, owner_id, task_id, run_id):
        identity = dict(owner_id=owner_id, task_id=task_id, run_id=run_id)
        rows = await self.store.for_run(**identity)
        for row in rows:
            await self.store.request_cancel(row["key"])
            await self.store.stop_before_start(row["key"])
        deadline = time.monotonic() + self.settings.cleanup_seconds
        while True:
            rows = await self.store.for_run(**identity)
            if all(row["phase"] == "finished" or (row["phase"] == "unknown" and row["stop_confirmed"]) for row in rows):
                # Also close an idle persistent Kernel left by a completed step.
                reply = await asyncio.wait_for(self.control.cancel(**identity), max(0.001, deadline - time.monotonic()))
                return reply if isinstance(reply, ExecutionStopResult) else ExecutionStopResult(status="unknown")
            if time.monotonic() >= deadline:
                return ExecutionStopResult(status="unknown")
            await asyncio.sleep(self.settings.poll_seconds)


class ExecutionConsumer:
    """One message handler. Worker pool slots and actual container limits are separate."""

    def __init__(self, *, store: BackgroundStore, backend, settings, authorize):
        self.store, self.backend, self.settings, self.authorize = store, backend, settings, authorize
        if isinstance(authorize, ExecutionAuthorization):
            authorize.admission_executor = backend
        if hasattr(backend, "store") and getattr(authorize, "repository", None) is not None:
            backend.resource_repository = authorize.repository
        self.run_control = RunControl(store.runtime)

    async def _watch(self, key, token, request):
        while True:
            await asyncio.sleep(self.settings.poll_seconds)
            await self.store.renew(key, token, self.settings.lease_seconds)
            row = await self.store.get(key)
            if row["cancel_requested"] or (await self.run_control.get(row["run_key"]))["cancel_requested"]:
                return "cancelled"
            if time.time() - row["started"] >= request.timeout_seconds:
                return "timeout"

    async def _stop(self, request, task):
        task.cancel()
        try:
            async with asyncio.timeout(self.settings.cleanup_seconds):
                reply = await self.backend.cancel(owner_id=request.owner_id,
                    task_id=request.task_id, run_id=request.run_id)
                await asyncio.gather(task, return_exceptions=True)
                return isinstance(reply, ExecutionStopResult) and reply.status == "stopped"
        except Exception as error:
            from execution_evidence import record_cleanup_failure
            record_cleanup_failure(None, error, source='Celery execution cancellation')
            return False

    async def handle(self, key):
        row = await self.store.get(key)
        if row["phase"] in {"finished", "unknown"}:
            return row["phase"]
        # Separate from the graph lease: graphs await compute and must not deadlock.
        async with self.store.runtime.lease(scope_key("@compute-run", row["run_key"])):
            token = await self.store.claim(key, self.settings.lease_seconds)
            if token is None:
                return "duplicate"
            request = ExecutionRequest.model_validate(row["request"])
            try:
                async with asyncio.timeout(self.settings.lease_seconds / 2):
                    if request.timeout_seconds is None or request.timeout_seconds > self.settings.max_execution_seconds:
                        raise InvalidResource("Execution exceeds this compute worker's ceiling")
                    packet=await self.store.runtime.capability_authority(scope_key(request.owner_id,request.task_id,request.run_id))
                    policy_required=bool(packet and packet['scope'].get('input_policy'))
                    if policy_required and ('input-policy/v1' not in getattr(self.backend, 'input_policy_versions', ())
                            or 'input-policy/v1' not in getattr(self.authorize, 'input_policy_versions', ())):
                        from execution import InputAdmissionError
                        raise InputAdmissionError('Worker does not support the approved input policy', 'input_policy_unsupported')
                    await self.authorize(request)
                    if policy_required:
                        from execution import enforce_input_admission
                        await enforce_input_admission(self.backend,request)
            except Exception as error:
                result = rejected_execution(request, error, code=getattr(error, 'code', 'authorization_rejected'))
                await self.store.finish(key, token, result, stopped=True)
                return "rejected"
            if not await self.store.start(key, token):
                return "cancelled"
            execution = asyncio.create_task(self.backend.execute(request))
            watch = asyncio.create_task(self._watch(key, token, request))
            stopped = False
            try:
                done, _ = await asyncio.wait((execution, watch), return_when=asyncio.FIRST_COMPLETED)
                if execution in done:
                    result = ExecutionResult.model_validate(execution.result())
                    if (await self.store.get(key))["cancel_requested"]:
                        stopped = await self._stop(request, execution)
                else:
                    reason = watch.result()
                    stopped = await self._stop(request, execution)
                    query = getattr(self.backend, "query", None)
                    actual = await asyncio.wait_for(query(request), self.settings.cleanup_seconds) if callable(query) else None
                    result = actual if actual is not None else execution_outcome(request,
                        status="unknown", phase="dispatch", submission="unknown", code="worker_"+reason,
                        summary="Original environment stopped; original submission/result still requires reconciliation" if stopped else
                            "Stop could not be confirmed; inspect original execution receipt")
                await self.store.finish(key, token, result, stopped=stopped)
                return result.status
            except BaseException as error:
                if not stopped:
                    stopped = await self._stop(request, execution)
                if isinstance(error, asyncio.CancelledError):
                    raise
                if not isinstance(error, Exception):
                    raise
                result = ExecutionResult(execution_id=request.execution_id, status="unknown",
                    summary="Background execution requires inspection: " + type(error).__name__)
                from execution_evidence import attach_exception
                result = await attach_exception(getattr(self.backend, 'artifacts', None), request, result, error, source='background worker')
                await self.store.finish(key, token, result, stopped=stopped)
                return "unknown"
            finally:
                watch.cancel()
                await asyncio.gather(watch, return_exceptions=True)
