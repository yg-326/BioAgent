"""Bounded API-local dispatch with shared SQL control and checkpointed recovery.

This is an API-local runner, not a distributed queue. Streaming clients only read
the durable feed: disconnecting a viewer never cancels the underlying run.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import aclosing, nullcontext
from dataclasses import dataclass

from agent_types import EXECUTION_RECOVERY_REASONS, AgentNotConfigured, PendingDecision, RunRequest
from api_contracts import TERMINAL_STATUSES
from capability_types import DependencyPreparationBlocked
from interaction_approval import normalize_approval
from resources import ConcurrentUpdate, InvalidResource, ResourceNotFound
from runtime_store import TaskOwnerRow, scope_key
from state_contracts import StateContractError, require_state


@dataclass
class Job:
    context: object
    request: RunRequest
    task: asyncio.Task | None = None
    started: bool = False
    token: str = ""
    lease_lost: bool = False
    history: tuple = ()


class QueueFull(Exception):
    pass


def project_run_status(state, control):
    """Pure public projection, shared by detail and batched directory queries."""
    if state.get("terminal"):
        status = state["status"]
        if status not in TERMINAL_STATUSES:
            raise InvalidResource("Committed run has an invalid terminal status")
        return status
    if control.get("active"):
        if control.get("cancel_requested") or control.get("phase") == "stopping":
            return "cancelling"
        if control.get("phase") == "pausing":
            return "pausing"
        if control.get("phase") == "resuming":
            return "running"
        if control.get("phase") in {"queued", "running"}:
            return control["phase"]
    # No valid dispatch lease: approval, recovery, preflight or interrupted work.
    # A saved result alone cannot declare an uncommitted run terminal.
    return "paused" if control.get("phase") in {"paused", "pausing"} and state.get("error_code") == "user_paused" else "blocked"


def continuation_options(state, *, status, pending, cancel_requested, runtime, recovery=None):
    """Control-flow eligibility only; never query an executor or call a model."""
    if state.get("terminal"):
        return {"available_actions": ["new_run_draft"], "recovery_reason": None}
    if status not in {"blocked", "paused"}:
        return {"available_actions": [] if cancel_requested else
                (["pause", "cancel"] if status in {"queued", "running"} and runtime.checkpointer is not None else ["cancel"]),
                "recovery_reason": None}
    if cancel_requested or state.get("error_code") == "cancellation_unconfirmed":
        return {"available_actions": ["cancel"], "recovery_reason": None}
    if recovery is not None and recovery.kind == "blocked":
        return {"available_actions": ["cancel"], "recovery_reason": {
            "code": recovery.code, "message": recovery.message, "retryable": False}}
    if pending is not None:
        return {"available_actions": ["decision", "cancel"], "recovery_reason": None}
    from environment_contracts import FailureKind
    environment_codes = {'environment_' + kind.value for kind in FailureKind}
    if state.get("error_code") == "dependency_preparation_required" or state.get('error_code') in environment_codes:
        supported = recovery is not None and recovery.kind in {"checkpoint", "bootstrap", "model", "pause"}
        actions = ["ordinary_resume"] if supported else []
        return {"available_actions": actions + ["cancel"],
            "recovery_reason": {"code": state['error_code'], "retryable": supported,
                "message": "依赖准备或核验未完成；修复配置／恢复原环境后重试，不会重新提交已完成的分析代码。"}}
    records = state.get("executions", ())
    if (recovery is not None and recovery.kind == "execution") or state.get("error_code") == "execution_result_processing" or (records and records[-1]["result"]["status"] == "unknown"):
        supported = runtime.checkpointer is not None and callable(getattr(runtime.executor, "query", None))
        code = state.get("error_code")
        if not supported:
            code = "execution_query_unsupported"
        elif code not in EXECUTION_RECOVERY_REASONS or code == "execution_query_unsupported":
            code = "execution_result_pending"
        message, retryable = EXECUTION_RECOVERY_REASONS[code]
        return {"available_actions": (["execution_recovery"] if supported and retryable else []) + ["cancel"],
                "recovery_reason": {"code": code, "message": message, "retryable": supported and retryable}}
    resumable = recovery is not None and recovery.kind in {"checkpoint", "bootstrap", "model", "pause"}
    reason = None
    if recovery is not None and recovery.code == 'step_commit_pending':
        reason = {'code': 'step_commit_pending', 'message': '恢复原成功结果的提交，不重新计算。', 'retryable': True}
    if recovery is not None and recovery.kind in {"bootstrap", "model"}:
        reason = {"code": "startup_initialization_required" if recovery.kind == "bootstrap" else "model_timeout",
            "message": "继续初始化原运行，不会重复提交已有检查点输入。" if recovery.kind == "bootstrap" else
                       "从原失败检查点重试模型操作；已完成上游步骤保留。", "retryable": True}
    if state.get('error_code') == 'budget_exhausted':
        reason = {'code': 'budget_exhausted', 'retryable': resumable,
                  'message': ('运行预算已耗尽，原始用量与预算凭据保留。已登记有限追加额度，可从原检查点恢复。'
                              if recovery is not None and recovery.code == 'budget_extension_pending' else
                              '运行预算已耗尽；请通过既有预算管理入口处理。刷新或重新规划不会增加预算。')}
    return {"available_actions": (["ordinary_resume"] if resumable else []) + ["cancel"], "recovery_reason": reason}


class JobManager:
    def __init__(self, services):
        self.services = services
        self.jobs = {}
        self.slots = asyncio.Semaphore(services.settings.max_active_runs) if services.settings.local_limits_enabled else nullcontext()
        self.admission = asyncio.Lock()
        self.closing = False
        self.control = services.control

    async def assert_task_idle(self, context, task_id):
        if any(job.context.user_id == context.user_id and job.request.task_id == task_id
               and job.request.mode != "answer" for job in self.jobs.values()):
            raise ConcurrentUpdate("Task already has a queued or running analysis")
        async with self.services.store.sessions() as session:
            owner = await session.get(TaskOwnerRow, scope_key(context.user_id, task_id))
            if owner is not None:
                raise ConcurrentUpdate("Task has an unfinished run; resume or cancel it first")

    def check_capabilities(self, context, request):
        user = self.services.for_user(context)
        capabilities = self.services.capabilities(context)
        if not capabilities["chat"]["available"]:
            if self.services.account_models:
                raise AgentNotConfigured("请先在账号设置中配置自己的模型 API；当前不会使用离线模型或项目统一密钥")
            raise AgentNotConfigured("Chat models unavailable; check /v1/capabilities and DEEPSEEK_API_KEY")
        if request.mode != "answer" and not capabilities["execution"]["available"]:
            raise AgentNotConfigured("An isolated code executor has not been configured")
        if request.update_working_memory and user.agent.memory is None:
            raise AgentNotConfigured("Working Memory SQL service is unavailable")
        if request.persist_memory and (not capabilities["memory"]["persistence_available"] or user.agent.memory.system.extractor is None):
            raise AgentNotConfigured("保存记忆需要可用的 Memory 和当前账号已配置的模型 API")
        if request.compare_plans and user.models is None:
            raise AgentNotConfigured("Plan comparison requires a real structured-output model")
        if (request.mode != "answer" and user.models is None and request.plan is None
                and getattr(user.runtime.models, "planner_chain", None) is None):
            raise InvalidResource("Lite mode requires an explicit plan; /v1/demo/setup supplies one")
        limits, settings = request.limits, self.services.settings
        execution_ceiling = getattr(self.services.executor, "max_execution_seconds", None) or settings.max_execution_seconds
        execution_ceiling = min(settings.max_execution_seconds, execution_ceiling)
        if settings.local_limits_enabled:
            test_limits = settings.local_docker_test_limits
            if test_limits is None:
                exceeds_counts = (limits.max_generations is None or limits.max_executions is None
                    or limits.max_model_calls is None or limits.max_model_calls > settings.max_model_calls)
                run_ceiling = settings.max_run_seconds
            else:
                exceeds_counts = any(ceiling is not None and (value is None or value > ceiling)
                    for value, ceiling in ((limits.max_generations, test_limits.max_generations),
                                           (limits.max_executions, test_limits.max_executions),
                                           (limits.max_model_calls, test_limits.max_model_calls)))
                run_ceiling = test_limits.run_timeout_seconds
            if (not limits.enforce_limits or exceeds_counts or limits.run_timeout_seconds > run_ceiling
                    or limits.execution_timeout_seconds > execution_ceiling
                    or (test_limits is not None and limits.model_timeout_seconds > test_limits.model_timeout_seconds)):
                raise InvalidResource("Requested run limits exceed server ceilings")
        return user

    async def submit(self, context, request):
        if request.rag_mode != "off" or request.rag_run_id is not None:
            raise InvalidResource("Standalone retrieval is retired. Select Know-how for new tasks.")
        settings = self.services.settings
        if not settings.local_limits_enabled:
            request = request.model_copy(update={"limits": request.limits.unlimited()})
        else:
            defaults = settings.local_docker_test_limits.run_defaults() if settings.local_docker_test_limits else {}
            defaults["max_input_chars"] = settings.default_run_input_chars
            request = request.model_copy(update={"limits": request.limits.model_copy(update={
                name: value for name, value in defaults.items() if name not in request.limits.model_fields_set})})
        request = normalize_approval(request)
        user = self.check_capabilities(context, request)
        key = scope_key(context.user_id, request.task_id, request.run_id)
        async with self.admission:
            self._capacity()
            if request.mode != "answer":
                await self.assert_task_idle(context, request.task_id)
            history = await self.services.http_store.history(context, request,
                max_chars=min(20000, request.limits.max_input_chars // 3) if request.limits.max_input_chars is not None else 20000)
            state = user.runtime.initial_state(request, history)
            require_state(state, node="prepare")
            token = await self.services.http_store.reserve(key, state,
                {"request": request.model_dump(mode="json"), "models": user.runtime.model_snapshot}, control=self.control)
            try:
                await self.emit(key, "queued", request, summary="运行已保存，等待执行")
                self._spawn(key, context, request, token=token, history=history)
            except BaseException:
                await self.control.release(key, token)
                raise
        return await self.view(context, request.task_id, request.run_id)

    def _capacity(self):
        if self.closing:
            raise QueueFull("Service is shutting down")
        if self.services.settings.local_limits_enabled and len(self.jobs) >= self.services.settings.max_active_runs + self.services.settings.max_queued_runs:
            raise QueueFull("Local run queue is full; retry later")

    def _spawn(self, key, context, request, *, token, resume=None, history=()):
        job = Job(context, request, token=token, history=history)
        self.jobs[key] = job
        job.task = asyncio.create_task(self._work(key, job, resume), name=f"bioagent-{key[:12]}")

    async def emit(self, key, kind, request, *, summary="", data=None):
        return await self.services.http_store.append(key, {"type": kind, "task_id": request.task_id,
            "run_id": request.run_id, "summary": summary, "node": "", "data": data or {}})

    async def _work(self, key, job, resume):
        runtime = self.services.for_user(job.context).runtime
        runtime.workflow.pause_control = self.control
        monitor = asyncio.create_task(self._monitor(key, job, runtime))
        try:
            async with self.slots, self.services.run_slot(job.context):
                await self.control.running(key, job.token)
                job.started = True
                await runtime.initialize()
                events = runtime.astream(job.request, history=job.history) if resume is None else runtime.astream_resume(
                    task_id=job.request.task_id, run_id=job.request.run_id, **resume)
                async with aclosing(events):
                    async for event in events:
                        await self.services.http_store.append(key, event.model_dump(mode="json"))
                state = await self.services.store.load(key)
                if state.get("terminal"):
                    await runtime._cancel_executor(job.request)
                    await runtime._record_cleanup(state)
        except asyncio.CancelledError:
            if not job.lease_lost and (await self.control.get(key))["cancel_requested"]:
                await self._stop(job.context, job.request)
            raise
        except StateContractError as error:
            # The immutable input/checkpoint and executor receipts remain the
            # recovery evidence. Never call _result on malformed State here.
            logging.getLogger(__name__).warning("State contract diagnostic: %s", error)
            await self.emit(key, "paused", job.request, summary="状态字段需要核对；已保留检查点和执行回执",
                data={"error_code": error.public_code, "diagnostics": error.diagnostics()})
        except Exception as error:
            from execution_evidence import exception_text
            logging.getLogger(__name__).warning("HTTP run stopped task=%s run=%s:\n%s",
                job.request.task_id, job.request.run_id, exception_text(error))
            try:
                # The stream has released its graph lease. Reacquire it and
                # verify this dispatch before writing an HTTP failure projection.
                # A stale worker must not terminate a newer continuation.
                async with runtime._claim(key):
                    await self.control.renew(key, job.token)
                    state = await self.services.store.load(key)
                    if not state.get("terminal"):
                        from admission import AdmissionUnavailable
                        from model_control import ModelQueueFull

                        status = "blocked" if isinstance(error, (ConcurrentUpdate, AdmissionUnavailable, ModelQueueFull, DependencyPreparationBlocked)) else "failed"
                        result = runtime._result(state, status=status, error_code=getattr(error, "public_code", type(error).__name__))
                        state.update(status=status, error_code=result.error_code, result=result.model_dump(mode="json"))
                        if status == "failed":
                            result = await runtime._commit_terminal(state, runtime._config(job.request.task_id, job.request.run_id))
                        else:
                            await self.services.store.save(key, state, reason="http_interrupted")
                        await self.emit(key, "paused" if status == "blocked" else "failed", job.request,
                                        data={"result": result.model_dump(mode="json")})
            except ConcurrentUpdate:
                logging.getLogger(__name__).warning("HTTP failure projection skipped: run/dispatch ownership changed")
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            try:
                await self.control.release(key, job.token)
            finally:
                self.jobs.pop(key, None)

    async def _monitor(self, key, job, runtime):
        renewed = time.monotonic()
        try:
            while True:
                await asyncio.sleep(self.control.poll_seconds)
                if time.monotonic() - renewed >= self.control.ttl / 3:
                    await self.control.renew(key, job.token)
                    renewed = time.monotonic()
                if (await self.control.get(key))["cancel_requested"]:
                    cancelled = await runtime.cancel_local(task_id=job.request.task_id, run_id=job.request.run_id)
                    if not cancelled:
                        job.task.cancel()
                    return
        except asyncio.CancelledError:
            raise
        except Exception as error:
            from execution_evidence import exception_text
            logging.getLogger(__name__).warning('Dispatch monitor failed key=%s:\n%s', key, exception_text(error))
            job.lease_lost = True
            job.task.cancel()

    async def view(self, context, task_id, run_id):
        state = await self.services.owned_state(context, task_id, run_id)
        key = scope_key(context.user_id, task_id, run_id)
        control = await self.control.get(key)
        latest = await self.services.http_store.latest(key)
        dependency = await self.services.http_store.dependency_progress(key)
        if dependency is not None and not self.services.settings.local_limits_enabled:
            dependency = {**dependency, "limits_enabled": False, "timeout_seconds": None}
        result = state.get("result") or (latest or {}).get("data", {}).get("result")
        status = project_run_status(state, control)
        if control["active"] and not state.get("terminal"):
            result = None
        if result:
            from result_projection import validate_result_source
            result = validate_result_source(state, result).model_dump(mode='json')
        pending = (result or {}).get("pending_decision") or state.get("pending_decision")
        if state.get("terminal") or control["active"] or control["cancel_requested"]:
            pending = None
        runtime = self.services.for_user(context).runtime
        recovery = await runtime.inspect_recovery(task_id=task_id, run_id=run_id) if status in {"blocked", "paused"} else None
        if recovery is not None:
            pending = recovery.pending_decision if recovery.kind == "decision" else None
        from recovery_policy import recovery_pending_view
        pending = recovery_pending_view(state, pending)
        options = continuation_options(state, status=status, pending=pending,
            cancel_requested=control["cancel_requested"], runtime=runtime, recovery=recovery)
        from knowledge_view import run_knowledge
        knowledge = run_knowledge(state)
        rag_progress = await self.services.http_store.rag_progress(key)
        if rag_progress:
            knowledge = {**(knowledge or {'query':state['request']['query'], 'source':'step-evidence', 'confirmed':False, 'documents':[]}),
                'processing':rag_progress}
        return {"task_id": task_id, "run_id": run_id, "status": status, "terminal": bool(state.get("terminal")),
                "knowledge": knowledge,
                "memory": await self.services.memory_view(context, state, result),
                "last_node": (latest or {}).get("node") if control["active"] and (latest or {}).get("node") else state.get("last_node", ""),
                "dependency_preparation": dependency, "event_sequence": (latest or {}).get("sequence", 0),
                "pending_decision": pending, "result": result,
                "cancel_requested": control["cancel_requested"],
                "resumable": any(action in options["available_actions"] for action in
                                 ("ordinary_resume", "execution_recovery", "decision")), **options}

    async def retry_memory(self, context, task_id, run_id):
        state = await self.services.owned_state(context, task_id, run_id)
        if not state.get("terminal"):
            raise ConcurrentUpdate("分析运行尚未结束，请等待已有记忆保存操作完成")
        memory = self.services.memory
        if memory is None or not memory.retrieval_available:
            raise AgentNotConfigured("Memory 检索服务尚未就绪；现有分析结果保留")
        recorded = (state.get("result") or {}).get("memory_write") or {}
        if not recorded.get("episode_id") and recorded.get("status") != "unknown":
            raise InvalidResource("本次运行没有可重试的记忆索引")
        episode = await memory.repository.run_episode(context, task_id, run_id)
        if episode is None:
            raise ResourceNotFound("Memory episode not found")
        await memory.repository.queue_profile(memory.profile, context=context, memory_id=episode.id)
        await memory.repository.retry_index(context, episode.id, memory.profile)
        self.services.memory_wakeup.set()
        return await self.view(context, task_id, run_id)

    async def resume(self, context, task_id, run_id, *, decision=None, recover_execution=False):
        state = await self.services.owned_state(context, task_id, run_id)
        request = RunRequest.model_validate(state["request"])
        key = scope_key(context.user_id, task_id, run_id)
        if state.get("terminal"):
            return await self.view(context, task_id, run_id)
        if sum((decision is not None, recover_execution)) > 1:
            raise InvalidResource("Recovery and decision submission are separate operations")
        view = await self.view(context, task_id, run_id)
        action = ("decision" if decision is not None else "execution_recovery" if recover_execution else
                  "ordinary_resume")
        if action not in view["available_actions"]:
            reason = view["recovery_reason"]
            raise ConcurrentUpdate(reason["message"] if reason else "This continuation is not available; refresh run state")
        user = self.check_capabilities(context, request)
        pending = view["pending_decision"]
        if decision is not None:
            if pending is None:
                raise ConcurrentUpdate("Run has no pending decision")
            pending = PendingDecision.model_validate(pending)
            if (decision.decision_id, decision.fingerprint) != (pending.id, pending.fingerprint):
                raise ConcurrentUpdate("Decision is stale or belongs to another run")
            # The current checkpoint can own a newer pending gate than the SQL
            # projection after an interrupted projection write. Validate the
            # same backend-selected identity returned by view(), not a stale
            # or absent pending_decision in the public task snapshot.
            await user.runtime.workflow.validate_decision(
                {**state, 'pending_decision': pending.model_dump(mode='json')}, decision)
        if pending is not None and decision is None and not recover_execution:
            raise ConcurrentUpdate("Submit the pending decision to continue")
        # Verify checkpoint configuration before accepting a queued continuation.
        await self.services.store.open_run(key, {"request": state["request"], "models": user.runtime.model_snapshot})
        async with self.admission:
            self._capacity()
            if key in self.jobs:
                raise ConcurrentUpdate("Run is already queued or active")
            token = await self.control.claim(key, resume_pause=view["status"] == "paused")
            self._spawn(key, context, request, token=token,
                resume={"decision": decision, "recover_execution": recover_execution})
        return await self.view(context, task_id, run_id)

    async def pause(self, context, task_id, run_id):
        state = await self.services.owned_state(context, task_id, run_id)
        view = await self.view(context, task_id, run_id)
        if view["terminal"] or view["status"] in {"pausing", "paused"}:
            return view
        if "pause" not in view["available_actions"]:
            raise ConcurrentUpdate("This run is not actively running; use its existing continuation action")
        request = RunRequest.model_validate(state["request"])
        key = scope_key(context.user_id, task_id, run_id)
        await self.control.request_pause(key)
        await self.emit(key, "progress", request, summary="已请求暂停；当前操作结束并保存后暂停后续步骤")
        return await self.view(context, task_id, run_id)

    async def cancel(self, context, task_id, run_id):
        state = await self.services.owned_state(context, task_id, run_id)
        request = RunRequest.model_validate(state["request"])
        key = scope_key(context.user_id, task_id, run_id)
        if state.get("terminal"):
            from result_projection import validate_result_source
            return validate_result_source(state)
        await self.control.request_cancel(key)
        deadline = time.monotonic() + self.services.settings.cancel_wait_seconds
        while True:
            state = await self.services.owned_state(context, task_id, run_id)
            if state.get("terminal"):
                from result_projection import validate_result_source

                if await self.inflight(key) and time.monotonic() < deadline:
                    await asyncio.sleep(self.control.poll_seconds)
                    continue
                return validate_result_source(state)
            control = await self.control.get(key)
            if not control["active"]:
                try:
                    token = await self.control.claim(key, stopping=True)
                except ConcurrentUpdate:
                    pass  # Another worker is already settling this cancellation.
                else:
                    try:
                        return await self._stop(context, request)
                    except ConcurrentUpdate:
                        pass  # The previous graph lease may still be expiring.
                    finally:
                        await self.control.release(key, token)
            if time.monotonic() >= deadline:
                return await self.view(context, task_id, run_id)
            await asyncio.sleep(self.control.poll_seconds)

    async def _stop(self, context, request):
        runtime = self.services.for_user(context).runtime
        key = scope_key(context.user_id, request.task_id, request.run_id)
        result = await runtime.astop(task_id=request.task_id, run_id=request.run_id)
        kind = ("cancelled" if result.status == "cancelled" else "completed" if result.status in {"complete", "partial"}
                else "paused" if result.status == "blocked" else "failed")
        await self.emit(key, kind, request,
                        data={"result": result.model_dump(mode="json")})
        return result

    async def wait(self, context, task_id, run_id):
        key = scope_key(context.user_id, task_id, run_id)
        await self.services.owned_state(context, task_id, run_id)
        while await self.inflight(key):
            await asyncio.sleep(self.control.poll_seconds)
        return await self.view(context, task_id, run_id)

    async def inflight(self, key):
        return (await self.control.get(key))["active"]

    async def close(self):
        self.closing = True
        jobs = list(self.jobs.items())
        tasks = [job.task for _, job in jobs]
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for key, job in jobs:
            # A task cancelled before its coroutine starts cannot run finally.
            if key in self.jobs:
                await self.control.release(key, job.token)
        self.jobs.clear()
