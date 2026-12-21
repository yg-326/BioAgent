"""Authenticated async run/resume API and filtered workflow events for future FastAPI use."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sys
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, aclosing, asynccontextmanager, nullcontext
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.types import Command

from admission import AdmissionUnavailable
from agent_llm import AgentModels
from agent_types import (
    AgentError,
    AgentNotConfigured,
    AgentState,
    ExecutionRecord,
    ExecutionRecoveryBlocked,
    ModelSnapshot,
    PendingDecision,
    RecoveryRoute,
    RunArtifact,
    RunEvent,
    RunRequest,
    RunResult,
    TaskPlan,
    UserDecision,
    utcnow,
)
from agent_workflow import AgentWorkflow
from capability_types import DependencyPreparationBlocked, KnowledgeContextTooLarge
from execution import ExecutionStopResult
from interaction_approval import matches_recorded_request, normalize_approval
from media import ArtifactManager
from model_control import ModelCallGate, ModelCallTimeout, ModelQueueFull, model_call_gate
from output import OutputService
from planning import PlanValidationFailed, fingerprint
from prompts import TokenCounter
from rag_types import RAGReviewRequired
from reporting import ReportExporter
from resources import ConcurrentUpdate, InvalidResource, ResourceNotFound
from result_projection import build_run_result, validate_result_source
from run_budget import CallScope, call_scope, configure_model, refresh_budget
from runtime_store import RECOVERY_KEY, RuntimeStore, decode_state, encode_state, scope_key
from state_contracts import StateContractError, repair_diagnostics, require_state

if TYPE_CHECKING:
    from bioagent1 import BioAgent1
    from execution import CodeExecutor
    from rag import RAGWorkflow

LeaseFactory = Callable[[str], AbstractAsyncContextManager]


class AgentRuntime:
    """Services are injected; no DB setup, models, containers or MCP services are created here.

    A persistent Checkpointer must be paired with a cross-process lease_factory.
    The lease must remain owned for the entire stream, including slow consumers.
    No Checkpointer means fresh, ephemeral runs only; recovery is unavailable.
    Model API configuration (including stop tokens) remains the caller's responsibility.
    """

    MAX_OPERATION_RECOVERIES = 2
    MODEL_REENTRY_NODES = frozenset({"answer", "generate", "plan", "step_review", "review", "context_answer"})

    @staticmethod
    def _model_timeout_error(error):
        return isinstance(error, ModelCallTimeout) or (isinstance(error, str) and error.startswith("ModelCallTimeout("))

    @staticmethod
    def _repair_projection_target(value):
        from execution_steps import repair_projection
        counter, count, attempt, _ = repair_projection(value)
        return counter, count, attempt


    async def _checkpoint_view(self, config):
        snapshot = await self.graph.aget_state(config)
        raw = await self.checkpointer.aget_tuple(snapshot.config if snapshot.metadata is not None else config)
        return raw, snapshot

    async def _pending_checkpoint(self, saved, raw, snapshot):
        """Recognize completed tasks awaiting a superstep commit, never replay them.

        get_state().next omits tasks whose writes are already durable. The raw
        tuple is needed to distinguish this from an actually ended graph.
        """
        if raw is None or snapshot.next or not snapshot.tasks or saved.get('terminal'):
            return None
        state = dict(snapshot.values)
        if state.get('status') not in {'running','complete','partial'} or state.get('terminal'):
            return None
        tasks = {t.id:t for t in snapshot.tasks}
        if any(t.error or t.interrupts for t in tasks.values()):
            return None
        writes = {tid:[] for tid in tasks}
        for tid, channel, value in raw.pending_writes:
            if tid not in tasks or channel in {'__error__','__interrupt__','__resume__'}:
                return None
            writes[tid].append((channel,value))
        targets = set()
        for tid, items in writes.items():
            values = dict(items)
            branches = {key.removeprefix('branch:to:') for key in values if key.startswith('branch:to:')}
            if (not branches or not branches <= self.graph.nodes.keys()
                    or values.get('last_node') != tasks[tid].name):
                return None
            targets.update(branches)
        require_state(state)
        for name in ('owner_id','request','plan','steps','executions','execution_count',
                     'capability_scope_ref','final_capability_scope','pending_decision','decision','approved_code'):
            if encode_state({name:state.get(name)}) != encode_state({name:saved.get(name)}):
                raise ConcurrentUpdate('Pending checkpoint differs from durable '+name)
        if state.get('plan', {}).get('approved'):
            from capability_authorization import approved_plan_view
            view = await approved_plan_view(self.store, self._key(state['request']['task_id'],state['request']['run_id']))
            if (state['plan'] != view.plan.model_dump(mode='json')
                    or state.get('capability_scope_ref') != view.approval_ref.model_dump(mode='json')):
                raise ConcurrentUpdate('Pending checkpoint approval changed')
        before = {r['request']['execution_id'] for r in raw.checkpoint.get('channel_values', {}).get('executions', ())}
        from execution_steps import verified_execution_facts
        for value in state.get('executions', ()):
            if value['request']['execution_id'] in before:
                continue
            record = ExecutionRecord.model_validate(value)
            original, _ = await verified_execution_facts(self.store, state, record)
            if original.status == 'unknown' or original.submission_state == 'unknown':
                raise ConcurrentUpdate('Pending checkpoint execution is unresolved')
            for artifact in record.result.artifacts:
                await self.artifacts.verify(artifact, owner_id=state['owner_id'],
                    task_id=state['request']['task_id'],run_id=state['request']['run_id'])
        return RecoveryRoute(kind='checkpoint', code='checkpoint_pending_writes',
            checkpoint_id=raw.config['configurable']['checkpoint_id'],
            operation_id=fingerprint({'checkpoint':raw.config,'writes':encode_state(state),
                'tasks':sorted(tasks),'targets':sorted(targets)}))

    async def _scope_commit_recovery(self, state, config):
        """A separately committed scope must survive failure of the following checkpoint."""
        if self.store is None or self.checkpointer is None:
            return None
        from capability_persistence import restore_projection
        key = self._key(state['request']['task_id'], state['request']['run_id'])
        try:
            packet = await self.store.capability_authority(key)
            snapshot = await self.graph.aget_state(config)
            raw = await self.checkpointer.aget_tuple(config)
            persisted_ref = raw.checkpoint.get('channel_values', {}).get('capability_scope_ref') if raw else None
            if packet and persisted_ref != packet['reference']:
                logging.getLogger(__name__).warning('Scope SQL/checkpoint disagreement: next=%s, persisted=%s, authoritative=%s',
                    snapshot.next, persisted_ref, packet['reference'])
            if (packet is None or packet.get('origin_node') not in {'plan_gate', 'await_decision', 'dependency_prepare'} or
                    persisted_ref == packet['reference']):
                return None
            return await restore_projection(self.store, key, dict(snapshot.values)), packet['origin_node']
        except Exception as error:
            from execution_evidence import record_cleanup_failure
            record_cleanup_failure(None, error, source='scope reconciliation')
            return None  # The original failure remains visible; no guessed reconstruction.

    async def _upgrade_legacy_capability(self, state, config, *, decision=None, projection_as_node=None):
        if (self.store is None or not hasattr(self.agent, 'repository') or
                state.get('resource_contract_protocol') or not state.get('plan')):
            return state
        key = self._key(state['request']['task_id'], state['request']['run_id'])
        activity = await self.store.execution_activity(state['owner_id'], state['request']['task_id'], state['request']['run_id'])
        if activity['unresolved']:
            raise ConcurrentUpdate('Reconcile the original execution IDs before upgrading resource contracts')
        updated = {**state, 'resource_contract_protocol': 'capability/v1'}
        if not state['plan'].get('approved'):
            await self.graph.aupdate_state(config, updated, as_node=projection_as_node)
            return updated
        from capability_persistence import restore_projection
        from capability_resolver import build_scope
        scope = build_scope(state, await self.workflow._resources(state))
        try:
            await self.store.migrate_capability_scope(key, scope)
        except InvalidResource as error:
            if decision is not None:
                raise ConcurrentUpdate('Legacy scope requires final validation before consuming the old decision; resume without a decision') from error
            # A new approval is distinct from representation migration. Preserve old SQL journals/receipts.
            plan = TaskPlan.model_validate(state['plan'])
            updated.update(await self.workflow._plan_revision_reset(state))
            updated.update(plan=plan.model_copy(update={'revision': plan.revision + 1, 'approved': False,
                'approval_actor': None}).model_dump(mode='json'),
                plan_history=[*state.get('plan_history', []), state['plan']],
                pending_decision=None, approved_code=None, decision=None, dependency_receipt={},
                warnings=[*state.get('warnings', []), '旧授权无法证明逐步等价，已形成新版方案并返回统一最终校验。'])
            await self.store.save(key, updated, reason='legacy_capability_revalidation')
            await self.graph.aupdate_state(config, updated, as_node='plan')
            return updated
        updated = await restore_projection(self.store, key, updated)
        await self.graph.aupdate_state(config, updated, as_node=projection_as_node)
        return updated

    async def recover_knowledge_plan(self, *, task_id, run_id):
        """Operator-authorized, pre-execution representation repair; never auto-approve."""
        from capability_contracts import digest
        from knowledge_view import resolve_model_knowledge_refs
        if self.store is None or self.checkpointer is None:
            raise ConcurrentUpdate('Durable recovery is required')
        key = self._key(task_id, run_id)
        async with self._claim(key):
            saved = await self.store.load(key)
            if (saved['owner_id'], saved['request']['task_id'], saved['request']['run_id']) != (
                    self.agent.context.user_id, task_id, run_id):
                raise ResourceNotFound('Run not found')
            marker = saved.get('_runtime_recovery', {}).get('knowledge_plan')
            if marker and marker['phase'] == 'ready':
                return marker
            await self.workflow._check_binding(saved)
            # Check real current document facts; no lookup of "latest" as a replacement.
            packet = saved.get('document_review') or saved.get('capability_selection', {}).get('documents', {})
            for source in packet.get('documents', ()):
                if source['id'] in packet.get('excluded_ids', ()):
                    continue
                record = await self.agent.repository.get(self.agent.context, source['id'])
                if (not record.enabled or record.revision != source['revision']
                        or record.definition.artifact.sha256 != source['sha256']):
                    raise ConcurrentUpdate('Confirmed knowledge document changed')
                await self.agent.storage.verify(record.definition.artifact, owner_id=record.owner_id)
            config = self._config(task_id, run_id)
            if marker is None:
                original = TaskPlan.model_validate(saved['plan'])
                repaired = resolve_model_knowledge_refs(saved, original.draft)
                await self.workflow._final_validation(saved, original.model_copy(update={'draft': repaired}))
                proof = None
                async for snapshot in self.graph.aget_state_history(config):
                    if (snapshot.values.get('plan') == saved['plan'] and any(
                            t.name == 'plan_gate' and 'Knowledge reference is outside' in str(t.error)
                            for t in snapshot.tasks)):
                        proof = snapshot.config['configurable']['checkpoint_id']
                        break
                if proof is None:
                    raise ConcurrentUpdate('Original failed knowledge validation checkpoint is missing')
                saved = await self.store.reopen_knowledge_plan(key, saved, proof)
                marker = saved['_runtime_recovery']['knowledge_plan']
            if marker['phase'] != 'checkpoint_pending' or digest(TaskPlan.model_validate(saved['plan'])) != marker['plan_digest']:
                raise ConcurrentUpdate('Knowledge recovery plan changed')
            # Repeated projection after a saver failure is safe: no approval or execution occurs here.
            await self.graph.aupdate_state(config, {**saved, 'status': 'running', 'error_code': None}, as_node='plan')
            recovery = deepcopy(saved['_runtime_recovery'])
            recovery['knowledge_plan']['phase'] = 'ready'
            await self.store.write_recovery(key, recovery)
            return recovery['knowledge_plan']

    async def inspect_recovery(self, *, task_id, run_id):
        """Read-only eligibility. The command repeats this under the Runtime lease.

        Empty values are not evidence that a checkpoint is absent. Raw input
        checkpoints and failed pending tasks retain their own identities.
        """
        def blocked(code, message, **identity):
            return RecoveryRoute(kind="blocked", code=code, message=message, **identity)

        if self.store is None or self.checkpointer is None:
            return blocked("checkpoint_unavailable", "此运行没有持久恢复能力。")
        key = self._key(task_id, run_id)
        try:
            saved = await self.store.load(key)
            require_state(saved)
        except StateContractError as error:
            return blocked(error.public_code, str(error))
        request = saved.get("request", {})
        if (saved.get("owner_id"), request.get("task_id"), request.get("run_id")) != (
                self.agent.context.user_id, task_id, run_id):
            raise ResourceNotFound("Run not found")
        if saved.get("terminal"):
            return RecoveryRoute(kind="terminal")
        if not isinstance(saved.get(RECOVERY_KEY, {}), dict):
            return blocked("recovery_operation_invalid", "恢复记录形状不可核验；运行事实保留，未执行任何恢复操作。")
        if saved.get('_runtime_recovery', {}).get('environment_recovery', {}).get('phase') == 'checkpoint_pending':
            return blocked('environment_checkpoint_pending', '环境恢复日志已保存，需完成原检查点同步后继续。')
        if saved.get('_runtime_recovery', {}).get('knowledge_plan', {}).get('phase') == 'checkpoint_pending':
            return blocked('knowledge_plan_checkpoint_pending', '知识计划恢复已提交；需完成原检查点同步后继续。')
        immutable = await self.store.run_config(key)
        if not matches_recorded_request(immutable.get("request"), request) or not self._models_match(immutable.get("models")):
            return blocked("immutable_configuration_changed", "运行输入或模型配置与原始快照不一致，请先恢复原配置。")
        if saved.get("error_code") == "cancellation_unconfirmed":
            return blocked("cancellation_unconfirmed", "原执行停止尚未确认，请先核对或重试取消。")
        control = saved.get(RECOVERY_KEY, {})
        if control and (control.get("version") != 1 or control.get("stage") not in {"registered", "ready"}):
            return blocked("recovery_version_unsupported", "运行恢复协议版本不受支持。")
        try:
            raw, snapshot = await self._checkpoint_view(self._config(task_id, run_id))
            activity = await self.store.execution_activity(saved["owner_id"], task_id, run_id)
        except Exception as error:
            from execution_evidence import record_cleanup_failure
            record_cleanup_failure(None, error, source="recovery inspection")
            return blocked("checkpoint_unavailable", "检查点或执行记录暂不可读；未重新执行任何操作。")
        state = dict(snapshot.values)
        from budget_extensions import continuation, checkpoint_state
        if await continuation(self.store, key, saved, raw, snapshot) is not None:
            state = checkpoint_state(raw)
        if saved.get('error_code') == 'capability_checkpoint_pending':
            packet = await self.store.capability_authority(key)
            persisted_ref = raw.checkpoint.get('channel_values', {}).get('capability_scope_ref') if raw else None
            if packet and packet.get('origin_node') in {'plan_gate', 'await_decision', 'dependency_prepare'} and persisted_ref != packet['reference']:
                if activity['unresolved']:
                    return blocked('capability_execution_reconciliation_required', '先核对原执行回执，再同步资源批准检查点。')
                return RecoveryRoute(kind='checkpoint', code='capability_projection_sync')
        from execution_steps import execution_repair_records
        try:
            repairs = execution_repair_records(saved)
        except StateContractError as error:
            return blocked("recovery_operation_invalid", str(error))
        for value in repairs.values():
            from execution_steps import repair_operation
            try:
                repair_operation(value.get("operation"))
                operation = value["operation"]
            except StateContractError as error:
                return blocked("recovery_operation_invalid", str(error))
            if operation['plan_revision'] < state.get('plan', {}).get('revision', 0):
                continue  # Immutable operation from an earlier plan, never a current retry.
            if operation.get('kind') == 'public_plan_revision':
                if value['phase'] == 'completed':
                    return RecoveryRoute(kind='checkpoint', code='execution_repair_projection_required')
                return blocked('execution_repair_reconciliation_required', '外部资源计划修订尚未完成持久核验。')
            current = state.get("steps", {}).get(operation["step_id"], {})
            try:
                counter, count, attempt = self._repair_projection_target(value)
            except StateContractError as error:
                return blocked("recovery_operation_invalid", str(error))
            if value["phase"] == "reserved" and count is None:
                return blocked("execution_repair_reconciliation_required",
                    "人工重试仅记录了目标 attempt，操作尚未完成；不能虚构消耗或继续提交。")
            if ((count is not None and current.get(counter, 0) < count)
                    or (attempt is not None and current.get("attempt", 1) < attempt)):
                if value["phase"] == "reserved" and operation.get("action") != "repair_result":
                    return blocked("execution_repair_reconciliation_required", "修复操作在持久日志中尚未完成；禁止重复应用或提交。")
                if value["phase"] == "completed":
                    return RecoveryRoute(kind="checkpoint", code="execution_repair_projection_required")
        legacy_retrieval = {"rag_route", "rag_prepare", "rag_retrieve", "recovery_diagnose"}
        pending_retrieval = state.get("pending_decision") or saved.get("pending_decision") or {}
        if (legacy_retrieval.intersection(snapshot.next) or pending_retrieval.get("kind") in {"rag_query", "rag_evidence"}
                or pending_retrieval.get("payload", {}).get("reason_code") in {
                    "rag_retrieval_failed", "rag_document_processing_failed", "rag_constraint_conflict"}):
            return blocked("historical_retrieval_read_only", "旧检索检查点仅供查看，已有批准证据和执行回执保留。")
        if state:
            try:
                require_state(state, node=snapshot.next[0] if snapshot.next else None)
            except StateContractError as error:
                return blocked(error.public_code, str(error))
        if any(isinstance(t.error, StateContractError) or (
                isinstance(t.error, str) and t.error.startswith("StateContractError(")) for t in snapshot.tasks):
            from budget_extensions import resolved_refusal_diagnostic
            if not await resolved_refusal_diagnostic(self.store, state, snapshot.tasks):
                return blocked("state_contract_invalid", "节点输出未满足State契约；原回执保留，需要核对字段诊断后继续。")
        if state.get("error_code") == "cancellation_unconfirmed":
            return blocked("cancellation_unconfirmed", "原执行停止尚未确认。")
        if state.get("error_code") == "execution_repair_reconciliation_required":
            return blocked("execution_repair_reconciliation_required", "修复操作未核实，保留原计数与执行记录，禁止重复提交。")
        from execution_steps import unresolved_unknowns
        unknown = (not state.get('pending_decision') and
            (await unresolved_unknowns(self.store,state) or state.get("error_code") == "execution_result_processing"))
        if unknown:
            if callable(getattr(self.executor, "query", None)):
                return RecoveryRoute(kind="execution")
            return blocked("execution_query_unsupported", "执行结果未知，当前执行器不支持查询原回执。")
        try:
            missing_execution = await self._unobserved_execution(state, snapshot)
        except ConcurrentUpdate as error:
            from execution_evidence import exception_text
            logging.getLogger(__name__).warning('Execution observation mismatch task=%s run=%s:\n%s',
                task_id,run_id,exception_text(error))
            return blocked('execution_observation_mismatch', '原 SQL 执行与待接收节点不能唯一匹配，保留原件并阻止重新计算。')
        if missing_execution is not None:
            return RecoveryRoute(kind='execution', code='execution_observation_pending')
        pending_gate = state.get('pending_decision') or {}
        review_gate = pending_gate.get('execution_recovery') or {}
        # The original unknown remains unresolved until the user's budgeted
        # disposition. It must not hide that exact, checkpointed review gate.
        # Other pending decisions and other unresolved receipts remain blocked.
        stopped_unknown_gate = (
            pending_gate.get('kind') == 'recovery'
            and pending_gate.get('plan_revision') == state.get('plan', {}).get('revision')
            and pending_gate.get('step_id') == state.get('step_id')
            and review_gate.get('status') == 'ready'
            and review_gate.get('stopped') and review_gate.get('risk_known')
            and review_gate.get('review_digest')
            and 'stopped_unknown_correctable' in review_gate.get('failure_codes', ())
            and review_gate.get('execution_id') == pending_gate.get('execution_id')
            and set(activity.get('unresolved_execution_ids', ())) == {pending_gate.get('execution_id')})
        if activity["unresolved"] and not stopped_unknown_gate:
            return blocked("execution_reconciliation_required", "持久执行记录尚未解决，不能普通重跑。")
        if saved.get('error_code') == 'step_commit_pending':
            reference = control.get('commit_recovery')
            if (reference is None or self._commit_reference(snapshot) != reference
                    or self._commit_reference(snapshot, values=saved) != reference):
                return blocked('step_commit_changed', '提交来源已变化，保留原计算回执，禁止重新计算。')
            failure = control.get('commit_failure', {})
            working_capacity = (failure.get('error_type') == 'MemoryBudgetExceeded'
                and any('max_working_chars' in str(task.error) for task in snapshot.tasks if task.error))
            if not failure.get('retryable') and not working_capacity:
                return blocked('step_commit_requires_diagnosis', '提交错误需要诊断；不会重放原计算。')
            commit = getattr(self.executor, 'commit_step', None)
            if callable(commit) and getattr(self.executor, 'commit_step_idempotent', False) is not True:
                return blocked('step_commit_unverified', '执行端未声明可幂等恢复提交；原计算不会重放。')
            try:
                _, _, records, issues, _ = await self.workflow._validate_step_completion(state)
                if issues or not records or records[-1].result.status != 'success':
                    return blocked('step_commit_invalid', '原成功回执或产物不满足提交要求。')
                if working_capacity:
                    progress = deepcopy(state["steps"])
                    progress[state["step_id"]]["status"] = "complete"
                    from memory_types import MemoryBudgetExceeded
                    try:
                        await self.workflow._project_working(state, progress, validate_only=True)
                    except MemoryBudgetExceeded:
                        return blocked("step_commit_capacity_insufficient",
                            "当前工作状态仍超过实际容量；未重新计算或重写原提交错误。")
                    except (AgentNotConfigured, ConcurrentUpdate, InvalidResource, OSError):
                        return blocked("step_commit_capacity_unverified",
                            "当前工作状态或容量尚不可独立核验；未提交或重新计算。")
            except (ConcurrentUpdate, InvalidResource, OSError):
                return blocked('step_commit_invalid', '原批准、回执或产物需要核对；未重新计算。')
            return RecoveryRoute(kind='checkpoint', code='step_commit_pending', node='step_commit')
        if control.get("stage") == "registered":
            if activity["receipts"] or activity["environment"] or activity["graph_calls"]:
                return blocked("startup_side_effects_unresolved", "启动证明与已有执行活动冲突，需要对账。")
            try:
                seed = await self.store.recovery_seed(key)
            except (ConcurrentUpdate, ResourceNotFound):
                return blocked("startup_seed_invalid", "原始启动快照缺失或校验失败。")
            if raw is not None:
                if not snapshot.next or not set(snapshot.next) <= {"__start__", "prepare"}:
                    return blocked("startup_checkpoint_conflict", "启动阶段与检查点位置冲突。")
                values = state if state else raw.checkpoint["channel_values"].get("__start__")
                if not isinstance(values, dict) or fingerprint(encode_state(values)) != fingerprint(encode_state(seed)):
                    return blocked("startup_checkpoint_conflict", "检查点输入与已登记快照不一致。")
            return RecoveryRoute(kind="bootstrap", checkpoint_id=raw.config["configurable"]["checkpoint_id"] if raw else None)
        if raw is None or not state:
            return blocked("startup_reconciliation_required", "没有可验证的启动证明或业务检查点，禁止自动初始化。")
        if not snapshot.next:
            try:
                pending = await self._pending_checkpoint(saved, raw, snapshot)
            except (ConcurrentUpdate, InvalidResource, StateContractError, OSError):
                return blocked('checkpoint_pending_mismatch', '待结算检查点与原授权、回执或产物不一致；未重放。')
            if pending is not None:
                # A completed gate can durably produce a pending decision before
                # the next superstep creates its original approval interrupt.
                return pending
        if state.get("pending_decision"):
            if any(self._model_timeout_error(t.error) for t in snapshot.tasks):
                return blocked("model_operation_reconciliation_required", "确认节点中的混合操作失败，不能重新消费原确认。")
            if not any(t.interrupts for t in snapshot.tasks) and snapshot.next != ("await_decision",):
                return blocked("decision_checkpoint_missing", "待确认状态没有对应的检查点中断。")
            return RecoveryRoute(kind="decision", pending_decision=state["pending_decision"])
        if any(isinstance(i.value, dict) and i.value.get("kind") == "user_pause"
               for t in snapshot.tasks for i in t.interrupts):
            return RecoveryRoute(kind="pause")
        from budget_extensions import continuation
        extension = await continuation(self.store, key, saved, raw, snapshot)
        if extension is not None:
            return RecoveryRoute(kind="checkpoint", code="budget_extension_pending", node="generate")
        if not snapshot.next:
            if state.get("result", {}).get("status") in {"complete", "partial", "failed", "cancelled"}:
                return RecoveryRoute(kind="checkpoint")  # Reconcile a missing SQL terminal journal only.
            return blocked("checkpoint_not_continuable", "图已结束且没有合法恢复入口；旧 blocked 结果不会当作恢复回放。")
        failed = [t for t in snapshot.tasks if self._model_timeout_error(t.error)]
        for task in snapshot.tasks:
            if task.error:
                calls = await self.store.operation_calls(key, f'{task.name}:{task.id}')
                if any(call['status'] in {'pending', 'returned'} for call in calls):
                    return blocked('model_operation_reconciliation_required',
                        '原模型调用已返回或账本尚未完成；保留原调用，禁止重新请求。')
        if failed:
            if len(failed) != 1:
                return blocked("model_operation_ambiguous", "无法唯一识别失败的模型操作。")
            task = failed[0]
            checkpoint_id = raw.config["configurable"]["checkpoint_id"]
            namespace = f"{task.name}:{task.id}"
            identity = {"checkpoint_id": checkpoint_id, "task_id": task.id, "node": task.name,
                        "operation_id": fingerprint([key, namespace])}
            if control.get("version") != 1:
                return blocked("legacy_operation_reconciliation_required",
                    "旧运行缺少持久恢复记录，不能自动重试模型操作。", **identity)
            calls = await self.store.operation_calls(key, namespace)
            diagnosis_only = (task.name == "step_check" and state.get("contract_repair", {}).get("phase") == "diagnosis_ready"
                              and bool(state.get("executions"))
                              and state["contract_repair"].get("record_hash") == fingerprint(state["executions"][-1]))
            if (task.name not in self.MODEL_REENTRY_NODES and not diagnosis_only) or not calls or any(c["status"] not in {"error", "timeout"} for c in calls):
                return blocked("model_operation_reconciliation_required",
                    "该节点含已返回的模型调用或尚未验证的混合操作，不能自动重入。", **identity)
            failure = control.get("failure") or {}
            if failure.get("operation_id") == identity["operation_id"] and failure.get("attempts", 0) >= self.MAX_OPERATION_RECOVERIES:
                return blocked("operation_recovery_limit", "该失败操作已达到恢复次数上限。", **identity)
            return RecoveryRoute(kind="model", **identity)
        return RecoveryRoute(kind="checkpoint")

    @staticmethod
    def _commit_reference(snapshot, *, values=None):
        """Bind successful receipts to the original failed commit task, never a new attempt."""
        if snapshot.next != ('step_commit',):
            return None
        state = dict(snapshot.values) if values is None else values
        step = state.get('steps', {}).get(state.get('step_id'))
        plan = state.get('plan') or {}
        if not step or not plan.get('approved') or not step.get('execution_ids'):
            return None
        records = [r for r in state.get('executions', ()) if r['request']['execution_id'] in step['execution_ids']]
        if not records or records[-1]['result']['status'] != 'success':
            return None
        return {'step_id': state['step_id'], 'attempt': step['attempt'], 'plan_revision': plan['revision'],
                'plan_digest': fingerprint(plan), 'binding_revision': state['binding_revision'],
                'scope_reference': state.get('capability_scope_ref'), 'receipt_digest': fingerprint(records),
                'task_ids': [task.id for task in snapshot.tasks if task.name == 'step_commit']}

    async def _bootstrap(self, state, config):
        """Persist START and stop before business code. Never refeed existing input."""
        request = RunRequest.model_validate(state["request"])
        key = self._key(request.task_id, request.run_id)
        raw = await self.checkpointer.aget_tuple(config)
        boundary = await self.graph.aget_state(config) if raw is not None else None
        if boundary is None or boundary.next != ("prepare",):
            async for _ in self.graph.astream(None if raw is not None else state, config=config,
                    interrupt_before=["prepare"], durability="sync", stream_mode="updates"):
                pass
        raw, snapshot = await self._checkpoint_view(config)
        if raw is None or snapshot.next != ("prepare",) or not snapshot.values:
            raise ConcurrentUpdate("Graph bootstrap did not establish the prepare boundary")
        if fingerprint(encode_state(dict(snapshot.values))) != fingerprint(encode_state(state)):
            raise ConcurrentUpdate("Graph bootstrap input changed")
        saved = await self.store.load(key)
        control = dict(saved[RECOVERY_KEY], stage="ready", checkpoint_id=raw.config["configurable"]["checkpoint_id"])
        await self.store.write_recovery(key, control)
        await self.store.save(key, dict(snapshot.values), reason="graph_ready")
        return dict(snapshot.values)

    def __init__(
        self,
        agent: BioAgent1,
        *,
        llm: Any = None,
        answer_llm: Any = None,
        review_llm: Any = None,
        planner_llm: Any = None,
        capability_llm: Any = None,
        environment_manager=None,
        output_llm: Any = None,
        executor: CodeExecutor | None = None,
        rag_workflow: RAGWorkflow | None = None,
        token_counter: TokenCounter | None = None,
        checkpointer=None,
        lease_factory: LeaseFactory | None = None,
        pause_before_execution: bool = False,
        store: RuntimeStore | None = None,
        persistent: bool = True,
        history_llm: Any = None,
        model_snapshot: dict | None = None,
        role_token_counters: dict | None = None,
        model_gate: ModelCallGate | None = None,
        limits_enabled: bool = True,
    ):
        if store is None and persistent:
            store = RuntimeStore(agent.repository.engine)
        if persistent and checkpointer is None:
            from shared_checkpointer import SQLCheckpointSaver

            checkpointer = SQLCheckpointSaver(store)
        if store is not None and lease_factory is None:
            lease_factory = store.lease
        if checkpointer is not None and lease_factory is None:
            raise AgentNotConfigured("Checkpointed runs require an explicit cross-worker lease_factory")
        self.agent, self.executor = agent, executor
        if executor is not None and hasattr(executor, "store") and hasattr(agent, "repository"):
            executor.resource_repository = agent.repository
        self.checkpointer, self.lease_factory = checkpointer, lease_factory
        self.store = store
        self.model_gate = model_gate
        self.limits_enabled = limits_enabled
        self.model_snapshot = ModelSnapshot.model_validate(model_snapshot or {}).model_dump(mode="json")
        self.models = AgentModels(
            llm if llm is not None else agent.llm,
            answer_llm=answer_llm,
            review_llm=review_llm,
            planner_llm=planner_llm,
            model_snapshot=self.model_snapshot, role_token_counters=role_token_counters,
            token_counter=token_counter,
        )
        self.artifacts = ArtifactManager(agent.storage)
        self.output = OutputService(self.artifacts, llm=configure_model(output_llm, "output", self.model_snapshot),
            token_counter=(role_token_counters or {}).get("output", token_counter))
        self.reports = ReportExporter(self.artifacts, owner_id=agent.context.user_id)
        history_manager = None
        if history_llm is not None:
            from memory import HistoryCompactor
            from memory_llm import LangChainHistorySummarizer

            history_manager = HistoryCompactor(self.artifacts, LangChainHistorySummarizer(
                configure_model(history_llm, "history_summary", self.model_snapshot)))
        self.workflow = AgentWorkflow(
            agent, self.models, self.artifacts, self.output, executor=executor, rag=rag_workflow,
            store=store, history_manager=history_manager, model_snapshot=self.model_snapshot, model_gate=model_gate,
            capability_llm=configure_model(capability_llm, "rag_query", self.model_snapshot), dependencies=environment_manager,
            limits_enabled=limits_enabled,
        )
        self.graph = self.workflow.compile(
            checkpointer=checkpointer, pause_before_execution=pause_before_execution
        )
        self._active: dict[str, asyncio.Task] = {}
        self._cancel_requested: set[str] = set()
        self._cleanup_errors: dict[str, list[str]] = {}
        self._owner_loop = None
        self._sync_runner = None

    def _bind_loop(self):
        loop = asyncio.get_running_loop()
        if self._owner_loop is not None and self._owner_loop is not loop:
            raise AgentError("This runtime's DB/model clients belong to another event loop")
        self._owner_loop = loop

    async def initialize(self, *, create_tables: bool = False):
        """Call at application startup; DDL remains an explicit deployment step."""
        self._bind_loop()
        if self.store is not None:
            if create_tables:
                # Direct Runtime users also need the existing cancellation table
                # consumed by independent execution authorization. Register its
                # model before create_all, regardless of module import order.
                from run_control import RunControlRow  # noqa: F401
            await self.store.initialize(create_tables=create_tables)
        return self

    @asynccontextmanager
    async def model_call_scope(self, request: RunRequest):
        """Charge pre-run RAG/Memory operations to the same run budget.

        Use around existing RAGWorkflow calls. It does not approve evidence or
        start code execution; all RAG ownership/fingerprint checks stay intact.
        """
        self._bind_loop()
        if self.store is None:
            raise AgentNotConfigured("Durable call metering requires RuntimeStore")
        request = normalize_approval(request)
        key = self._key(request.task_id, request.run_id)
        async with self._claim(key):
            await self.store.open_run(key, {"request": request.model_dump(mode="json"), "models": self.model_snapshot})
            state = await self.store.load(key) or self._initial(self.agent.context.user_id, request, ())
            if not state.get("preflight", True) and state.get("event_sequence", 0):
                raise ConcurrentUpdate("Use workflow nodes for calls after the run has started")
            state["preflight"] = True
            scope = CallScope(self.store, key, request.limits if self.limits_enabled else request.limits.unlimited(), state, self.models.token_counter,
                              self.model_snapshot, self.models.role_token_counters)
            started = time.monotonic()
            try:
                with call_scope(scope), model_call_gate(self.model_gate):
                    yield
            finally:
                primary = sys.exception()
                try:
                    await self.store.add_active_time(key, time.monotonic() - started)
                    await refresh_budget(scope)
                    await self.store.save(key, state, reason="preflight_models")
                except Exception as error:
                    if primary is None:
                        raise
                    from execution_evidence import record_cleanup_failure

                    record_cleanup_failure(primary, error, source='preflight model scope settlement')

    def _key(self, task_id: str, run_id: str) -> str:
        return hashlib.sha256(
            json.dumps([self.agent.context.user_id, task_id, run_id], ensure_ascii=False).encode()
        ).hexdigest()

    def _config(self, task_id: str, run_id: str, limit: int = 256):
        return {"configurable": {"thread_id": self._key(task_id, run_id)}, "recursion_limit": limit}

    def _models_match(self, recorded):
        def comparable(snapshot):
            value = deepcopy(snapshot)
            if isinstance(value, dict):
                roles = value.get("roles", {})
                roles.pop("rag_compress", None)
                if not self.limits_enabled:
                    for role in roles.values():
                        role.pop("max_output_tokens", None)
            return value

        # The explicit operator policy supersedes output budgets, while model
        # identities, parameters and the original immutable SQL config stay exact.
        return comparable(recorded) == comparable(self.model_snapshot)

    def _recursion_limit(self, request):
        if not self.limits_enabled or not request.limits.enforce_limits or request.limits.max_generations is None:
            return float("inf")
        return 4 * request.limits.max_generations + 4 * request.limits.max_reviews + 20

    def _lease(self, key: str):
        return self.lease_factory(key) if self.lease_factory is not None else nullcontext()

    @asynccontextmanager
    async def _claim(self, key: str):
        async with self._lease(key):
            if key in self._active:
                raise ConcurrentUpdate("This run is already active in this runtime")
            self._active[key] = asyncio.current_task()
            try:
                yield
            finally:
                self._active.pop(key, None)
                self._cancel_requested.discard(key)

    @staticmethod
    def _initial(owner_id: str, request: RunRequest, history: Sequence[BaseMessage]) -> AgentState:
        messages = []
        for message in history:
            if not isinstance(message, (HumanMessage, AIMessage)):
                raise ValueError("History must be authenticated HumanMessage/AIMessage records")
            if isinstance(message, AIMessage) and (message.tool_calls or message.invalid_tool_calls):
                raise ValueError("Native tool-call history is incompatible with this execution protocol")
            messages.append(deepcopy(message))
        messages.append(HumanMessage(content=request.query))
        trace = [
            {
                "id": hashlib.sha256(f"{request.run_id}:input:{index}".encode()).hexdigest(),
                "type": message.type,
                "content": message.content,
            }
            for index, message in enumerate(messages)
            if isinstance(message.content, str) and message.content.strip()
        ]
        return AgentState(
            state_schema_version=1, terminal=False, preflight=False,
            context_protocol="step-scoped-v1", context_query={}, context_responses=[], context_query_count=0,
            step_knowledge={},
            capability_protocol="documents-v1", capability_selection={}, capability_ids=[], capability_conflicts=[],
            capability_choices={}, document_context="", dependency_receipt={},
            execution_protocol="step-sessions-v1",
            owner_id=owner_id,
            request=request.model_dump(mode="json"),
            messages=messages,
            trace=trace,
            event_sequence=0,
            last_node="",
            binding_revision=None,
            memory_context="",
            task_context="",
            working_revision=0,
            rag_context="",
            rag_reference=None,
            evidence={},
            resource_manifest=[],
            generations=0,
            execution_count=0,
            reviews=0,
            protocol_errors=0,
            decision=None,
            candidate="",
            executions=[],
            execution_reconciliations=[], execution_repair={},
            artifacts=[],
            warnings=[],
            usage={},
            status="running",
            error_code=None,
            started_at=utcnow().isoformat(),
            plan_history=[], steps={}, step_id=None, decisions=[], pending_decision=None,
            approved_code=None, skill_context="", skill_manifest=[], history_summary="", history_archives=[],
            budget={}, budget_warning_saved=False, budget_warning_emitted=False,
        )

    def _result(self, state: AgentState, *, status: str, error_code: str | None = None) -> RunResult:
        state = repair_diagnostics(state, require_state(state))
        if state.get("terminal") and state.get("result"):
            result = validate_result_source(state)
            if error_code is None:
                return result
            return result.model_copy(update={"status": status, "error_code": error_code})
        return build_run_result(state, status=status, error_code=error_code, finished_at=utcnow())

    def _event(self, state: AgentState, kind: str, *, node: str = "", summary: str = "", data=None):
        request = RunRequest.model_validate(state["request"])
        # Even sequences are committed node updates; odd sequences are boundary events.
        # A paused boundary precedes the next node, and cached terminal events keep IDs.
        count = state.get("event_sequence", 0)
        sequence = max(1, 2 * count + (0 if kind in {"progress", "artifact"} else 1))
        event_id = hashlib.sha256(
            f"{self._key(request.task_id, request.run_id)}:{sequence}:{kind}:{node}".encode()
        ).hexdigest()
        return RunEvent(
            id=event_id,
            sequence=sequence,
            task_id=request.task_id,
            run_id=request.run_id,
            type=kind,
            node=node,
            summary=summary,
            data=data or {},
        )

    def initial_state(self, request: RunRequest, history: Sequence[BaseMessage] = ()) -> AgentState:
        """Canonical new-run State for SDK and HTTP; never upgrades saved checkpoints."""
        request = normalize_approval(request)
        state = self._initial(self.agent.context.user_id, request, history)
        control=getattr(self.executor,'control',self.executor)
        if request.mode != 'answer' and getattr(control,'environment_manager_options',None) is not None:
            state['environment_protocol']='environment-spec/v1'
        if hasattr(self.agent, "repository") and state.get("state_schema_version") == 1 and request.mode != "answer":
            state["resource_contract_protocol"] = "capability/v1"
        return state

    async def arun(self, request: RunRequest, *, history: Sequence[BaseMessage] = ()) -> RunResult:
        async with aclosing(self.astream(request, history=history)) as events:
            async for event in events:
                if "result" in event.data:
                    return RunResult.model_validate(event.data["result"])
        raise AgentError("Run ended without a terminal result")

    async def astream(
        self, request: RunRequest, *, history: Sequence[BaseMessage] = ()
    ) -> AsyncIterator[RunEvent]:
        """Node-level events, not raw graph state or hidden reasoning. Close abandoned iterators."""
        self._bind_loop()
        if request.rag_mode != "off" or request.rag_run_id is not None:
            raise InvalidResource("Standalone retrieval is retired. Select Know-how for new tasks.")
        request = normalize_approval(request)
        state = self.initial_state(request, history)
        require_state(state, node="prepare")
        key = self._key(request.task_id, request.run_id)
        async with self._claim(key):
            config = self._config(
                request.task_id,
                request.run_id,
                self._recursion_limit(request),
            )
            if self.checkpointer is not None:
                if await self.checkpointer.aget_tuple(config) is not None:
                    raise ConcurrentUpdate("Run ID already exists; use aresume/astream_resume")
            if request.model_config_id != self.model_snapshot.get("id"):
                raise ConcurrentUpdate("Requested model configuration differs from the injected snapshot")
            if self.store is not None:
                await self.store.open_run(key, {"request": request.model_dump(mode="json"), "models": self.model_snapshot})
                saved = await self.store.load(key)
                if saved and not saved.get("preflight"):
                    raise ConcurrentUpdate("Run already has saved state; use resume")
                state = await self.store.register_start(key, state)
                if request.mode != "answer":
                    await self.store.claim_task(scope_key(state["owner_id"], request.task_id), key)
                await self.store.save(key, state, reason="started")
            yield self._event(state, "started", summary="运行已开始")
            initial = state
            if self.store is not None and self.checkpointer is not None:
                try:
                    state = await self._bootstrap(state, config)
                except Exception as error:
                    raise ConcurrentUpdate("Graph startup is incomplete; inspect and resume the original run") from error
                initial = None
            async with aclosing(self._drive(state, config, initial=initial)) as events:
                async for event in events:
                    yield event

    async def aresume(self, *, task_id: str, run_id: str, decision: UserDecision | None = None,
                      recover_execution: bool = False) -> RunResult:
        async with aclosing(self.astream_resume(task_id=task_id, run_id=run_id, decision=decision,
                                              recover_execution=recover_execution)) as events:
            async for event in events:
                if "result" in event.data:
                    return RunResult.model_validate(event.data["result"])
        raise AgentError("Resume ended without a terminal result")

    async def astream_resume(self, *, task_id: str, run_id: str, decision: UserDecision | None = None,
                             recover_execution: bool = False) -> AsyncIterator[RunEvent]:
        """Call only after the application has authorized continuation of this exact run."""
        self._bind_loop()
        if self.checkpointer is None:
            raise AgentNotConfigured("Resume is unavailable without a Checkpointer")
        key = self._key(task_id, run_id)
        async with self._claim(key):
            config = self._config(task_id, run_id)
            if self.store is not None:
                await self._sync_execution_repairs(key, config)
            if self.store is not None:
                try:
                    saved = await self.store.load(key)
                except ResourceNotFound:
                    saved = {}
                if saved.get("terminal"):
                    require_state(saved)
                    saved_request = RunRequest.model_validate(saved["request"])
                    if (saved.get("owner_id"), saved_request.task_id, saved_request.run_id) != (
                        self.agent.context.user_id, task_id, run_id
                    ):
                        raise ResourceNotFound("Run not found")
                    for item in saved.get("artifacts", []):
                        await self.artifacts.verify(RunArtifact.model_validate(item), owner_id=saved["owner_id"],
                                                   task_id=task_id, run_id=run_id)
                    await self._sync_terminal_checkpoint(saved, config)
                    result = validate_result_source(saved)
                    yield self._event(saved, "completed" if result.status in {"complete", "partial"} else "failed",
                                      data={"result": result.model_dump(mode="json")})
                    return
            route = None
            if self.store is not None:
                route = await self.inspect_recovery(task_id=task_id, run_id=run_id)
                if route.kind == "blocked" and not (recover_execution and route.code == "execution_query_unsupported"):
                    raise ConcurrentUpdate(route.message)
                if route.code == 'execution_observation_pending' and not recover_execution:
                    raise ConcurrentUpdate('Original SQL execution requires recover_execution=true; code was not resubmitted')
                resume_models = (await self.store.run_config(key))["models"]
                if route.kind == "bootstrap":
                    if decision is not None or recover_execution:
                        raise ConcurrentUpdate("Startup continuation does not accept a decision or execution replay")
                    seed = await self.store.recovery_seed(key)
                    await self.store.open_run(key, {"request": seed["request"], "models": resume_models})
                    if seed["request"]["mode"] != "answer":
                        await self.store.claim_task(scope_key(seed["owner_id"], task_id), key)
                    try:
                        await self._bootstrap(seed, config)
                    except Exception as error:
                        raise ConcurrentUpdate("Graph startup reconciliation is incomplete") from error
                elif route.kind == "model":
                    if decision is not None or recover_execution:
                        raise ConcurrentUpdate("Model operation recovery is separate from approval/execution recovery")
                if route.code == 'capability_projection_sync':
                    if decision is not None or recover_execution:
                        raise ConcurrentUpdate('Scope projection synchronization does not consume a new approval or execution request')
                    recovery = await self._scope_commit_recovery(await self.store.load(key), config)
                    if recovery is None:
                        raise ConcurrentUpdate('Scope checkpoint synchronization is not currently provable')
                    projection, origin = recovery
                    await self.graph.aupdate_state(config, projection, as_node=origin)
            snapshot = await self.graph.aget_state(config)
            state = dict(snapshot.values)
            if self.store is not None:
                from capability_persistence import restore_projection
                reconciled = await restore_projection(self.store, key, state)
                if reconciled != state:
                    await self.graph.aupdate_state(config, reconciled)
                    state = reconciled
            if route is not None and route.code == "budget_extension_pending":
                from budget_extensions import checkpoint_state
                raw_extension, _ = await self._checkpoint_view(config)
                state = checkpoint_state(raw_extension)
            require_state(state, node=snapshot.next[0] if snapshot.next else None)
            if not state or state.get("owner_id") != self.agent.context.user_id:
                raise ResourceNotFound("Run not found")
            request = RunRequest.model_validate(state["request"])
            if (request.task_id, request.run_id) != (task_id, run_id):
                raise ResourceNotFound("Run not found")
            await self.workflow._check_binding(state)
            await self.workflow._rag_packet(request, state.get("binding_revision"), reference=state.get("rag_reference"))
            await self.workflow._validate_completed_steps(state)
            for item in state.get("artifacts", []):
                await self.artifacts.verify(RunArtifact.model_validate(item), owner_id=state["owner_id"],
                    task_id=request.task_id, run_id=request.run_id)
            if recover_execution:
                if decision is not None:
                    raise ValueError("Execution recovery and a user decision are separate operations")
                if state.get("pending_decision"):
                    raise ConcurrentUpdate("Submit the pending decision before execution recovery")
                try:
                    state = await self._recover_execution(state, config)
                except ExecutionRecoveryBlocked as error:
                    result = self._result(state, status="blocked", error_code=error.code)
                    update = {"status": "blocked", "error_code": error.code, "result": result.model_dump(mode="json")}
                    state.update(update)
                    try:
                        if not route or route.code != 'execution_observation_pending':
                            await self.graph.aupdate_state(config, update)
                    except Exception as checkpoint_error:
                        # The existing checkpoint still contains the same unknown
                        # execution. SQL remains authoritative for the public pause.
                        from execution_evidence import record_cleanup_failure
                        record_cleanup_failure(error, checkpoint_error, source='recovery pause checkpoint')
                    if self.store is not None:
                        await self.store.save(key, state, reason=error.code)
                    yield self._event(state, "paused", summary=error.message,
                                      data={"result": result.model_dump(mode="json")})
                    return
                snapshot = await self.graph.aget_state(config)
            elif (await __import__('execution_steps').unresolved_unknowns(self.store,state)
                  and not state.get("pending_decision")):
                raise ConcurrentUpdate("Unknown execution requires recover_execution=true; code was not resubmitted")
            # Receiving a receipt already projected the existing execute node.
            # Preserve that exact continuation when upgrading only its resource representation;
            # default origin inference can select the old persist node and discard the next task.
            # A representation-only checkpoint update replaces pending tasks and
            # their interrupts. Defer legacy migration while an approval/pause
            # interrupt owns continuation; consume that original interrupt first.
            interrupted = any(task.interrupts for task in snapshot.tasks)
            upgraded = state if interrupted else await self._upgrade_legacy_capability(
                state, config, decision=decision, projection_as_node="execute" if recover_execution else None)
            if upgraded != state:
                state = upgraded
                snapshot = await self.graph.aget_state(config)
            if self.store is not None:
                # Validation may fill defaults added after this run was saved.
                # Compare the original request shape, preserving immutable config.
                await self.store.open_run(key, {"request": state["request"], "models": resume_models})
                if request.mode != "answer" and (snapshot.next or (route and route.code == 'checkpoint_pending_writes')):
                    await self.store.claim_task(scope_key(state["owner_id"], task_id), key)
            budget_continuation = route is not None and route.code == "budget_extension_pending"
            pending_continuation = route is not None and route.code == 'checkpoint_pending_writes'
            if pending_continuation:
                if decision is not None or recover_execution or 'checkpoint_id' in config.get('configurable', {}):
                    raise ConcurrentUpdate('Pending writes require ordinary head continuation, not replay or another decision')
                head, current = await self._checkpoint_view(config)
                proof = await self._pending_checkpoint(await self.store.load(key), head, current)
                if proof != route:
                    raise ConcurrentUpdate('Pending checkpoint head or evidence changed')
            if not snapshot.next and state.get("result") and not budget_continuation and not pending_continuation:
                result = validate_result_source(state)
                if result.status == "blocked":
                    raise ConcurrentUpdate("Ended blocked checkpoint has no continuation")
                if self.store is not None:
                    result = await self._commit_terminal(state, config)
                kind = "completed" if result.status in {"complete", "partial"} else "failed"
                yield self._event(state, kind, data={"result": result.model_dump(mode="json")})
                return
            config["recursion_limit"] = self._recursion_limit(request)
            initial = None
            if budget_continuation:
                if decision is not None or recover_execution:
                    raise ConcurrentUpdate('Budget continuation is separate from approval or execution recovery')
                # Exact checkpoint and finite SQL grant were revalidated under the Runtime lease.
                await self.graph.aupdate_state(config,
                    {"status": "running", "error_code": None, "result": {}}, as_node="context_prepare")
                snapshot = await self.graph.aget_state(config)
                if snapshot.next != ("generate",):
                    raise ConcurrentUpdate('Budget checkpoint did not schedule the original generation boundary')
                state = dict(snapshot.values)
            manual_pause = any(
                isinstance(item.value, dict) and item.value.get("kind") == "user_pause"
                for task in snapshot.tasks for item in task.interrupts
            )
            if manual_pause:
                if decision is not None or recover_execution:
                    raise ConcurrentUpdate("Resume the paused run without a decision or execution recovery")
                initial = Command(resume={"continue": True})
            if state.get("pending_decision") and not pending_continuation:
                pending = PendingDecision.model_validate(state["pending_decision"])
                if decision is None:
                    yield self._event(state, "paused", summary="等待对此版本流程或结果的决定",
                        data={"result": self._result(state, status="blocked").model_dump(mode="json"),
                              "decision": pending.model_dump(mode="json")})
                    return
                decision = UserDecision.model_validate(decision)
                if (decision.decision_id, decision.fingerprint) != (pending.id, pending.fingerprint):
                    raise ConcurrentUpdate("Decision is stale or belongs to another result")
                await self.workflow.validate_decision(state, decision)
                initial = Command(resume=decision.model_dump(mode="json"))
            elif decision is not None:
                raise ValueError("This run has no pending user decision")
            if route is not None and route.kind == "model":
                saved = await self.store.load(key)
                control = dict(saved[RECOVERY_KEY])
                previous = control.get("failure") or {}
                attempts = previous.get("attempts", 0) if previous.get("operation_id") == route.operation_id else 0
                control["failure"] = {**route.model_dump(exclude={"kind", "code", "message", "pending_decision"}), "attempts": attempts + 1}
                await self.store.write_recovery(key, control)
            async with aclosing(self._drive(state, config, initial=initial)) as events:
                async for event in events:
                    yield event

    async def _sync_execution_repairs(self, key, config):
        """Project finished SQL repair operations before replaying a graph task."""
        try:
            saved = await self.store.load(key)
        except ResourceNotFound:
            return
        if saved.get("terminal"):
            return
        snapshot = await self.graph.aget_state(config)
        state = dict(snapshot.values)
        if not state:
            return
        from execution_steps import execution_repair_records
        operations = execution_repair_records(saved)
        for value in operations.values():
            from execution_steps import repair_operation
            repair_operation(value.get("operation"))
            operation = value["operation"]
            if operation['plan_revision'] < state.get('plan', {}).get('revision', 0):
                continue  # Immutable operation from an earlier plan, never a current retry.
            if operation.get('kind') == 'public_plan_revision':
                if value['phase'] != 'completed':
                    continue
                from planning import fingerprint

                if (state.get('plan', {}).get('revision') != operation['plan_revision']
                        or state.get('binding_revision') != operation['binding_revision']
                        or (operation.get('source_plan_digest') and
                            fingerprint(state['plan']['draft']) != operation['source_plan_digest'])):
                    raise ConcurrentUpdate('External resource revision no longer matches its original plan')
                update = decode_state(value['update'])
                if (update['plan']['revision'] != operation['target_plan_revision']
                        or fingerprint(update['plan']['draft']) != operation['target_plan_digest']):
                    raise ConcurrentUpdate('External resource revision differs from its durable projection')
                await self.graph.aupdate_state(config, update, as_node='public_plan_revision')
                state.update(update)
                await self.store.save(key, state, reason='execution_repair_reconciled')
                continue
            current = state.get("steps", {}).get(operation["step_id"], {})
            from execution_steps import repair_projection
            counter, count, attempt, node = repair_projection(value)
            if value["phase"] != "completed" or (current.get(counter, 0) >= count
                    and current.get("attempt", 1) >= attempt):
                continue
            if (not state.get("executions") or state["executions"][-1]["request"]["execution_id"] != operation["execution_id"]
                    or state.get("plan", {}).get("revision") != operation["plan_revision"]
                    or state.get("binding_revision") != operation["binding_revision"]):
                raise ConcurrentUpdate("Repair projection differs from its original execution/approval")
            update = decode_state(value["update"])
            update["result"] = {}
            for step_id, progress in update.get("steps", {}).items():
                retained = state.get("steps", {}).get(step_id, {})
                for counter_name in ("repairs", "result_repairs"):
                    if counter_name in retained:
                        progress[counter_name] = max(progress.get(counter_name, 0), retained[counter_name])
            if "planner_retry" in state:
                from recovery_policy import preserved_planner_retry
                update["planner_retry"] = {**update.get("planner_retry", {}), **preserved_planner_retry(state)}
            await self.graph.aupdate_state(config, update, as_node=node)
            state.update(update)
            await self.store.save(key, state, reason="execution_repair_reconciled")

    async def _unobserved_execution(self, state, snapshot):
        if self.store is None or snapshot.next != ('execute',):
            return None
        from agent_types import ExecutionRequest

        request = RunRequest.model_validate(state['request'])
        observed = {value['request']['execution_id'] for value in state.get('executions', ())}
        matches = [ExecutionRequest.model_validate(value) for value in await self.store.execution_requests(
            state['owner_id'], request.task_id, request.run_id) if value['execution_id'] not in observed]
        if not matches:
            return None
        if len(matches) != 1 or not state.get('approved_code'):
            raise ConcurrentUpdate('Original execution cannot be uniquely bound to the approved pending node')
        candidate, _ = self.workflow._execution_candidate(state)
        original = matches[0]
        # The producer candidate predates consumer-issued admission seals.
        # Match every producer field, including the environment Binding itself.
        # This only identifies a receipt: _recover_unobserved_execution still
        # verifies BOTH original seals through ExecutionAuthorization before
        # querying or receiving anything, without modifying the SQL request.
        seals = {'input_admission': None, 'environment_admission': None}
        if original.model_copy(update=seals) != candidate.model_copy(update=seals):
            raise ConcurrentUpdate('Original execution differs from the approved pending node')
        return original

    async def _recover_unobserved_execution(self, state, config, execution):
        from celery_execution import ExecutionAuthorization

        await ExecutionAuthorization(self.store, self.agent.repository, admission_executor=self.executor)(execution)
        original = await self.store.get_execution(execution)
        metadata = await self.store.environment(scope_key(execution.owner_id, execution.task_id, execution.run_id))
        if metadata is not None and (original['environment'].get('run_key') != scope_key(
                execution.owner_id, execution.task_id, execution.run_id)
                or original['environment'].get('config_hash') != metadata['config_hash']):
            raise ConcurrentUpdate('Unobserved execution environment differs from the pinned SQL identity')
        try:
            actual = await asyncio.wait_for(self.executor.query(execution), 30)
        except PermissionError:
            raise
        except (OSError, TimeoutError) as error:
            raise ExecutionRecoveryBlocked('execution_query_unavailable') from error
        if actual is None:
            raise ExecutionRecoveryBlocked('execution_result_pending')
        if actual.execution_id != execution.execution_id:
            raise ConcurrentUpdate('Recovered Observation belongs to another execution')
        if actual.status not in {'success', 'error', 'unknown'} and not (actual.status in {'timeout', 'cancelled'}
                and actual.submission_state in {'submitted', 'not_submitted'}):
            raise ExecutionRecoveryBlocked('execution_result_not_resumable')
        saved = await self.store.get_execution(execution)
        if not saved or saved['result'] != actual.model_dump(mode='json'):
            raise ConcurrentUpdate('Recovered Observation differs from the original SQL receipt')
        for artifact in actual.artifacts:
            await self.artifacts.verify(artifact, owner_id=execution.owner_id, task_id=execution.task_id,
                run_id=execution.run_id)
        seeded = {**state, 'execution_count': state['execution_count'] + 1,
            'executions': [*state.get('executions', ()), ExecutionRecord(
                request=execution, result=actual, observation='').model_dump(mode='json')]}
        update = await self.workflow.receive_execution(seeded, execution, actual, recovered=True)
        update['execution_count'] = seeded['execution_count']
        update['result'] = {}
        await self.graph.aupdate_state(config, update, as_node='execute')
        observed = {**state, **update}
        if actual.status == 'unknown':
            # Project the verified original SQL observation before assessing its
            # private effect closure; never change the original receipt.
            await self.store.save(self._key(execution.task_id,execution.run_id), observed,
                reason='original_unknown_observed')
            return await self._review_stopped_unknown(observed, config, ExecutionRecord.model_validate(
                next(r for r in observed['executions'] if r['request']['execution_id']==execution.execution_id)))
        return observed

    async def _review_stopped_unknown(self, state, config, record):
        review = await self.workflow._recovery_review(state, record.request.execution_id, check=True)
        if (review.status != 'ready' or 'stopped_unknown_correctable' not in review.failure_codes
                or state['steps'][state['step_id']]['repairs'] >= RunRequest.model_validate(state['request']).limits.max_step_repairs):
            raise ExecutionRecoveryBlocked('execution_result_pending')
        pending = self.workflow._pending(state, 'recovery',
            {'reason_code':'execution_retry_required','original_error':review.original_error},
            execution_id=record.request.execution_id)
        pending = pending.model_copy(update={'execution_recovery':review,
            'options':self.workflow._recovery_options(review)})
        update = {'pending_decision':pending.model_dump(mode='json'), 'result':{},
            'decision_next':'await_decision','status':'running','error_code':None}
        await self.graph.aupdate_state(config,update,as_node='execute')
        state.update(update)
        if self.store is not None:
            # Publish only after the original approval checkpoint exists. A
            # crash between these writes is read through that checkpoint, and
            # the decision consumer repeats the original independent review.
            await self.store.save(self._key(record.request.task_id, record.request.run_id), state,
                reason='stopped_unknown_review_ready')
        return state

    async def _recover_execution(self, state, config):
        snapshot = await self.graph.aget_state(config)
        missing = await self._unobserved_execution(state, snapshot)
        if missing is not None:
            return await self._recover_unobserved_execution(state, config, missing)
        if not state.get("executions") or state.get("status") != "blocked":
            raise ValueError("This run has no unknown execution to recover")
        record = ExecutionRecord.model_validate(state["executions"][-1])
        if record.result.status != "unknown" and state.get("error_code") != "execution_result_processing":
            raise ValueError("This run has no unknown execution to recover")
        if not callable(getattr(self.executor, "query", None)):
            raise ExecutionRecoveryBlocked("execution_query_unsupported")
        inspection = None
        inspect_result = getattr(self.executor, "inspect_result", None)
        if callable(inspect_result):
            try:
                inspection = await asyncio.wait_for(inspect_result(record.request), 30)
            except (OSError, TimeoutError) as error:
                raise ExecutionRecoveryBlocked("execution_query_unavailable") from error
            if inspection is not None and inspection.execution_id != record.request.execution_id:
                raise ConcurrentUpdate("Inspection belongs to another execution")
            if inspection is not None and inspection.status == "unknown":
                return await self._review_stopped_unknown(state, config, record)
        processing = (state.get("error_code") == "execution_result_processing" or record.result.error_code == "collection_failed"
            or (inspection is not None and inspection.execution_phase == "collection"))
        if processing:
            update = await self.workflow.repair_execution_result(state, known_result=inspection)
            update["result"] = {}
            await self.graph.aupdate_state(config, update, as_node="execute")
            state.update(update)
            return state
        try:
            async with asyncio.timeout(30):
                actual = await self.executor.query(record.request) if inspection is None else inspection
        except PermissionError:
            raise
        except (TimeoutError, OSError) as error:
            raise ExecutionRecoveryBlocked("execution_query_unavailable") from error
        if actual is not None and actual.execution_id != record.request.execution_id:
            raise ConcurrentUpdate("Recovered receipt belongs to another execution")
        if actual is not None and actual.status == "unknown":
            return await self._review_stopped_unknown(state, config, record)
        if actual is None:
            raise ExecutionRecoveryBlocked("execution_result_pending")
        if actual.status not in {"success", "error"} and not (
                actual.status in {"timeout", "cancelled"} and actual.submission_state in {"submitted", "not_submitted"}):
            raise ExecutionRecoveryBlocked("execution_result_not_resumable")
        for artifact in actual.artifacts:
            await self.artifacts.verify(artifact, owner_id=state["owner_id"], task_id=record.request.task_id,
                                        run_id=record.request.run_id)
        update = await self.workflow.receive_execution(state, record.request, actual, recovered=True)
        update["result"] = {}
        # Route as a completed execute node, never submit the original code again.
        await self.graph.aupdate_state(config, update, as_node="execute")
        state.update(update)
        return state

    async def _cancel_executor(self, request: RunRequest):
        if self.executor is None:
            environment = await self.store.environment(self._key(request.task_id, request.run_id)) if self.store else None
            if environment and environment.get("status") not in {"stopped", "released"}:
                self._cleanup_errors.setdefault(self._key(request.task_id, request.run_id), []).append("ExecutorUnavailable")
                return False
            return True
        # Cleanup has its own small bound and survives the first caller cancellation.
        task = asyncio.create_task(
            self.executor.cancel(
                owner_id=self.agent.context.user_id, task_id=request.task_id, run_id=request.run_id
            )
        )
        try:
            reply = await asyncio.wait_for(asyncio.shield(task), timeout=10)
            if not isinstance(reply, ExecutionStopResult) or reply.status != "stopped":
                self._cleanup_errors.setdefault(self._key(request.task_id, request.run_id), []).append("StopUnconfirmed")
                return False
            return True
        except BaseException as error:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            key = self._key(request.task_id, request.run_id)
            self._cleanup_errors.setdefault(key, []).append(type(error).__name__)
            from execution_evidence import record_cleanup_failure
            record_cleanup_failure(None, error, source="executor cleanup")
            return False

    async def _detach_executor(self, request: RunRequest):
        """Background computations outlive an API waiter; direct executors retain cleanup."""
        detach = getattr(self.executor, "detach", None)
        if callable(detach):
            await detach(owner_id=self.agent.context.user_id, task_id=request.task_id, run_id=request.run_id)
        else:
            await self._cancel_executor(request)

    async def _record_cleanup(self, state, *, persist=True):
        """Record safe error categories in both the result and SQL audit snapshots."""
        request = RunRequest.model_validate(state["request"])
        key = self._key(request.task_id, request.run_id)
        errors = self._cleanup_errors.pop(key, [])
        if not errors:
            return
        notices = [f"executor_cleanup_failed:{name}" for name in errors]
        state["warnings"] = list(dict.fromkeys([*state.get("warnings", []), *notices]))
        if state.get("result"):
            result = validate_result_source(state)
            state["result"] = result.model_copy(update={
                "warnings": tuple(dict.fromkeys([*result.warnings, *notices]))
            }).model_dump(mode="json")
        if persist and self.store is not None:
            await self.store.save(key, state, reason="executor_cleanup_failed")
            if state.get("terminal"):
                await self._sync_terminal_checkpoint(state, self._config(request.task_id, request.run_id))

    async def astop(self, *, task_id: str, run_id: str) -> RunResult:
        """Explicitly stop a paused/blocked run and release its task ownership.

        Active work in another worker must receive the application's cancellation
        signal first; the shared lease prevents concurrent cleanup and execution.
        Stop remains possible after resources have been revoked.
        """
        self._bind_loop()
        key = self._key(task_id, run_id)
        running = self._active.get(key)
        if running is not None:
            if running is asyncio.current_task():
                raise AgentError("Close the active event stream before stopping it")
            self._cancel_requested.add(key)
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
        async with self._claim(key):
            config = self._config(task_id, run_id)
            if self.store is not None:
                saved = await self.store.load(key)
                if saved.get("terminal") and saved.get("owner_id") == self.agent.context.user_id:
                    await self._sync_terminal_checkpoint(saved, config)
                    return validate_result_source(saved)
            state = dict((await self.graph.aget_state(config)).values) if self.checkpointer is not None else await self.store.load(key) if self.store is not None else {}
            if not state and self.store is not None:
                state = await self.store.load(key)
            if not state or state.get("owner_id") != self.agent.context.user_id:
                raise ResourceNotFound("Run not found")
            request = RunRequest.model_validate(state["request"])
            stopped = await self._cancel_executor(request)
            return await self._settle_cancel(state, config, stopped)

    async def _settle_cancel(self, state, config, stopped):
        if stopped:
            return await self._commit_terminal(state, config, status="cancelled", error_code="user_cancelled")
        result = self._result(state, status="blocked", error_code="cancellation_unconfirmed")
        state.update(status="blocked", error_code=result.error_code, result=result.model_dump(mode="json"))
        await self._record_cleanup(state, persist=False)
        if self.store is not None:
            request = RunRequest.model_validate(state["request"])
            await self.store.save(self._key(request.task_id, request.run_id), state, reason="cancellation_unconfirmed")
        return validate_result_source(state)

    async def _sync_terminal_checkpoint(self, state, config):
        if self.checkpointer is None:
            return
        try:
            snapshot = await self.graph.aget_state(config)
            if snapshot.next or not snapshot.values.get("terminal"):
                await self.graph.aupdate_state(config, state, as_node="persist")
        except Exception as error:
            # SQL terminal journal prevents replay even while the saver is unavailable.
            if self.store is None:
                raise
            from execution_evidence import record_cleanup_failure
            record_cleanup_failure(None, error, source='terminal checkpoint synchronization')

    async def _commit_terminal(self, state, config, *, status=None, error_code=None):
        await self._record_cleanup(state, persist=False)
        status = status or state.get("status", "failed")
        if status is None or status == "blocked":
            raise ValueError("A paused run must retain its task ownership")
        if state.get("result") and status == state.get("status") and error_code is None:
            result = validate_result_source(state)
        else:
            result = self._result(state, status=status, error_code=error_code)
        result = result.model_copy(update={"pending_decision": None})
        state.update(status=result.status, error_code=result.error_code, pending_decision=None,
                     terminal=True, result=result.model_dump(mode="json"))
        request = RunRequest.model_validate(state["request"])
        if self.store is not None:
            state.update(await self.store.finish_run(self._key(request.task_id, request.run_id), state))
        await self._sync_terminal_checkpoint(state, config)
        return validate_result_source(state)

    async def _drive(self, state: AgentState, config, *, initial):
        request = RunRequest.model_validate(state["request"])
        finished = False
        key = self._key(request.task_id, request.run_id)
        try:
            # Each node enforces remaining active time. Client reading/user review time is excluded.
            async with nullcontext():
                durability = {"durability": "sync"} if self.checkpointer is not None else {}
                async for stream_kind, update in self.graph.astream(initial, config=config, stream_mode=["updates", "custom"], **durability):
                    if stream_kind == "custom":
                        if isinstance(update, dict) and isinstance(update.get("dependency"), dict):
                            packet = update["dependency"]
                            event = self._event(state, "progress", node="dependency_prepare",
                                summary=packet.get("message", "正在准备分析依赖"), data=update)
                            yield event.model_copy(update={"id": hashlib.sha256((event.id + repr(packet)).encode()).hexdigest()})
                        continue
                    for node, values in update.items():
                        if node == "__interrupt__":
                            continue
                        if not isinstance(values, dict):
                            continue
                        state.update(values)
                        if state.get("budget_warning_saved") and not state.get("budget_warning_emitted"):
                            claimed = await self.store.claim_warning(key) if self.store is not None else True
                            state["budget_warning_emitted"] = True
                            if claimed and self.store is not None:
                                await self.store.save(key, state, reason="budget_warning_emitted")
                            if claimed:
                                yield self._event(state, "warning", summary="运行预算接近或低于5%；当前进度已保存",
                                    data={"budget": state.get("budget", {})})
                        yield self._event(
                            state,
                            "progress",
                            node=node,
                            summary={
                                "prepare": "上下文已准备",
                                "answer": "直接回答已生成",
                                "generate": "本轮生成已完成",
                                "context_prepare": "当前步骤资料与执行视图已准备",
                                "context_query": "只读补充查询进度已保存",
                                "context_answer": "当前步骤问题解释已返回分析流程",
                                "execute": "执行结果已接收",
                                "review": "结果评审已完成",
                                "finalize": "输出已整理",
                                "persist": "记忆处理已完成",
                                "plan": "规划阶段进度已保存",
                                "plan_gate": "流程确认策略已检查",
                                "capability_select": "知识资料与所需能力筛选进度已保存",
                                "dependency_prepare": "分析依赖已准备",
                                "await_decision": "用户决定已校验",
                                "select_step": "下一执行节点已选择",
                                "code_gate": "代码审批范围已检查",
                                "step_check": "实际执行与必要产物已检查",
                                "step_review": "节点自动评审已完成",
                                "step_commit": "节点状态已推进",
                            }.get(node, node),
                            data={
                                "generations": state.get("generations", 0),
                                "executions": state.get("execution_count", 0),
                                "artifact_ids": [item["id"] for item in state.get("artifacts", [])],
                                "step_id": state.get("step_id"),
                                "plan_revision": state.get("plan", {}).get("revision"),
                            },
                        )
                if self.checkpointer is not None:
                    snapshot = await self.graph.aget_state(config)
                    if snapshot.next:
                        state.update(snapshot.values)
                        manual_pause = any(
                            isinstance(item.value, dict) and item.value.get("kind") == "user_pause"
                            for task in snapshot.tasks for item in task.interrupts
                        )
                        code = "user_paused" if manual_pause else "user_decision_required"
                        result = self._result(
                            state, status="blocked", error_code=code
                        )
                        if manual_pause and self.store is not None:
                            state.update(status="blocked", error_code=code, result=result.model_dump(mode="json"))
                            await self.store.save(key, state, reason=code)
                        finished = True
                        yield self._event(
                            state,
                            "paused",
                            summary="已在安全边界暂停；当前结果和检查点已保存" if manual_pause else "等待应用确认后继续",
                            data={"result": result.model_dump(mode="json"), "next": list(snapshot.next),
                                  "decision": state.get("pending_decision")},
                        )
                        return
                result = self._result(state, status=state.get("status", "failed"))
                if result.status in {"complete", "partial", "cancelled", "failed"}:
                    result = await self._commit_terminal(state, config)
                finished = True
                kind = "completed" if result.status in {"complete", "partial"} else "paused" if result.status == "blocked" else "failed"
                yield self._event(state, kind, data={"result": result.model_dump(mode="json")})
        except asyncio.CancelledError as primary:
            async def settle():
                if key in self._cancel_requested:
                    stopped = await self._cancel_executor(request)
                    await self._settle_cancel(state, config, stopped)
                else:
                    await self._detach_executor(request)
                    if self.store is not None:
                        # API shutdown does not request cancellation of independent compute.
                        state.update(status="blocked", error_code="interrupted")
                        await self._record_cleanup(state, persist=False)
                        await self.store.save(key, state, reason="interrupted")

            cleanup = asyncio.create_task(settle())
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            try:
                cleanup.result()
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary, error, source='runtime cancellation settlement')
                self._cleanup_errors.setdefault(key, []).append(type(error).__name__)
            finished = True
            raise
        except GeneratorExit as primary:
            if finished:
                raise
            try:
                await self._detach_executor(request)
                await self._record_cleanup(state, persist=False)
                if self.store is not None:
                    state.update(status="blocked", error_code="stream_closed")
                    await self.store.save(key, state, reason="stream_closed")
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary, error, source='runtime stream close settlement')
            finished = True
            raise
        except ModelCallTimeout as error:
            if getattr(error, 'model_call_finalization', None):
                result = self._result(state, status='blocked', error_code='model_operation_reconciliation_required')
                state.update(status='blocked', error_code=result.error_code, result=result.model_dump(mode='json'))
                save_failed = False
                if self.store is not None:
                    try:
                        await self.store.save(key, state, reason='model_operation_reconciliation_required')
                    except Exception as save_error:
                        from execution_evidence import record_cleanup_failure
                        record_cleanup_failure(error, save_error, source='model timeout reconciliation checkpoint')
                        save_failed = True
                finished = True
                if save_failed:
                    raise
                yield self._event(state, 'paused', summary='原模型调用账本未确认；未重新请求模型',
                    data={'result': result.model_dump(mode='json')})
                return
            settlement_failed = False
            try:
                # Do not finalize/clean the environment: the failed task still owns
                # its original input checkpoint and no new code has been approved.
                snapshot = await self.graph.aget_state(config)
                state.update(snapshot.values)
                route = await self.inspect_recovery(task_id=request.task_id, run_id=request.run_id)
                if self.store is not None and route.operation_id:
                    saved = await self.store.load(key)
                    control = dict(saved.get(RECOVERY_KEY, {}))
                    if control.get("version") == 1:
                        previous = control.get("failure") or {}
                        attempts = previous.get("attempts", 0) if previous.get("operation_id") == route.operation_id else 0
                        control["failure"] = {**route.model_dump(exclude={"kind", "code", "message"}), "attempts": attempts}
                        await self.store.write_recovery(key, control)
                if self.store is not None:
                    state["budget"] = await self.store.budget(key)
                    state["usage"] = state["budget"]["usage"]
                result = self._result(state, status="blocked", error_code="model_timeout")
                state.update(status="blocked", error_code="model_timeout", result=result.model_dump(mode="json"))
                if self.store is not None:
                    await self.store.save(key, state, reason="model_timeout")
                finished = True
                yield self._event(state, "paused", summary="模型操作超时，失败检查点已保留",
                                  data={"result": result.model_dump(mode="json"), "recovery": route.model_dump()})
            except Exception as settlement_error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(error, settlement_error, source='runtime model timeout settlement')
                settlement_failed = True
                finished = True
            if settlement_failed:
                raise
        except StateContractError:
            # A bad State is not proof that a node had no side effects. Do not
            # finalize it, fabricate a result, or automatically replay that node.
            raise
        except Exception as error:
            from execution_evidence import exception_chain, record_cleanup_failure
            if any(getattr(source, 'model_call_finalization', None)
                   for source in exception_chain(error, classification=True)):
                result = self._result(state, status='blocked', error_code='model_operation_reconciliation_required')
                state.update(status='blocked', error_code=result.error_code, result=result.model_dump(mode='json'))
                save_failed = False
                if self.store is not None:
                    try:
                        await self.store.save(key, state, reason='model_operation_reconciliation_required')
                    except Exception as save_error:
                        record_cleanup_failure(error, save_error, source='model reconciliation checkpoint')
                        save_failed = True
                finished = True
                if save_failed:
                    raise
                yield self._event(state, 'paused', summary='原模型调用账本未确认；未重新请求模型',
                    data={'result': result.model_dump(mode='json')})
                return
            if self.store is not None and self.checkpointer is not None:
                snapshot = await self.graph.aget_state(config)
                commit_reference = self._commit_reference(snapshot)
                if commit_reference is not None:
                    state.update(snapshot.values)
                    saved = await self.store.load(key)
                    control = {**saved[RECOVERY_KEY], 'commit_recovery': commit_reference,
                               'commit_failure': {'error_type': type(error).__name__,
                                                  'retryable': isinstance(error, (OSError, TimeoutError))}}
                    await self.store.write_recovery(key, control)
                    result = self._result(state, status='blocked', error_code='step_commit_pending')
                    state.update(status='blocked', error_code='step_commit_pending', result=result.model_dump(mode='json'))
                    await self.store.save(key, state, reason='step_commit_pending')
                    finished = True
                    yield self._event(state, 'paused', summary='计算已成功，提交未完成；保留原回执，不重新执行计算。',
                                      data={'result': result.model_dump(mode='json')})
                    return
            committed_scope = await self._scope_commit_recovery(state, config)
            if committed_scope is not None:
                projection, origin = committed_scope
                state.update(projection)
                try:
                    await self.graph.aupdate_state(config, projection, as_node=origin)
                except Exception as checkpoint_error:
                    record_cleanup_failure(error, checkpoint_error, source='scope checkpoint synchronization')
                result = self._result(state, status="blocked", error_code="capability_checkpoint_pending")
                state.update(status="blocked", error_code=result.error_code, result=result.model_dump(mode="json"))
                await self.store.save(key, state, reason="capability_checkpoint_pending")
                finished = True
                yield self._event(state, "paused", summary="资源批准已提交；等待同步检查点后继续",
                    data={"result": result.model_dump(mode="json")})
                return
            from environment_contracts import EnvironmentError
            if isinstance(error, EnvironmentError):
                from execution_evidence import exception_facts, exception_text
                artifact = await self.workflow._save_planner_evidence(state, 'environment-exception.json',
                    {'facts':exception_facts(error), 'traceback':exception_text(error)}, failure=error)
                state['warnings'] = [*state.get('warnings', []), error.public_code + ': ' + str(error)[:2000],
                                     'environment_exception_artifact:' + artifact['id']]
            capacity_blocked = isinstance(error, (AdmissionUnavailable, ModelQueueFull, DependencyPreparationBlocked, EnvironmentError))
            if isinstance(error, (DependencyPreparationBlocked, KnowledgeContextTooLarge, PlanValidationFailed)):
                state["warnings"] = list(state.get("warnings", [])) + [str(error)[:2000]]
            from execution_evidence import exception_text

            logging.getLogger(__name__).warning("Run failure evidence retained task=%s run=%s: %s",
                request.task_id, request.run_id, exception_text(error))
            try:
                if not capacity_blocked:
                    await self._cancel_executor(request)
                await self._record_cleanup(state, persist=False)
            except Exception as cleanup_error:
                record_cleanup_failure(error, cleanup_error, source="runtime failure cleanup")
            status = "blocked" if capacity_blocked or isinstance(error, (RAGReviewRequired, ConcurrentUpdate)) else "failed"
            if self.store is not None:
                state["budget"] = await self.store.budget(key)
                state["usage"] = state["budget"]["usage"]
            error_code = getattr(error, "public_code", type(error).__name__)
            result = self._result(state, status=status, error_code=error_code)
            state.update(status=status, error_code=error_code, result=result.model_dump(mode="json"))
            if status == "failed" and request.persist_memory:
                # Same writer and run identity as graph persistence; memory
                # failure cannot relabel the actual analysis outcome.
                state.update(await self.workflow.persist(state))
            if status != "blocked":
                result = await self._commit_terminal(state, config)
            elif self.store is not None:
                await self.store.save(key, state, reason="interrupted")
            finished = True
            yield self._event(
                state,
                "paused" if status == "blocked" else "failed",
                summary=("环境核验受阻（" + error.failure.kind.value + "）；原始证据已保存，未修改批准范围") if isinstance(error, EnvironmentError) else
                    "依赖准备未完成；修复环境后可从当前节点恢复" if isinstance(error, DependencyPreparationBlocked) else
                    str(error) if isinstance(error, PlanValidationFailed) else
                    "等待容量恢复后继续；当前节点和已完成结果已保留" if capacity_blocked else "运行中止；已保留本次已提交的结果",
                data={"result": result.model_dump(mode="json")},
            )
        finally:
            if not finished:
                primary = sys.exception()
                try:
                    await self._detach_executor(request)
                except Exception as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(primary, error, source='runtime final detach')
                    self._cleanup_errors.setdefault(key, []).append(type(error).__name__)

    def run(self, request: RunRequest, *, history: Sequence[BaseMessage] = ()) -> RunResult:
        """Sync entry for scripts/threads. Never block an already running API event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            if self._owner_loop is not None and self._owner_loop.is_running():
                return asyncio.run_coroutine_threadsafe(self.arun(request, history=history), self._owner_loop).result()
            if self._owner_loop is not None and self._owner_loop.is_closed():
                raise AgentError("Runtime owner loop is closed; create a runtime in the execution thread") from None
            if self._sync_runner is None:
                self._sync_runner = asyncio.Runner()
            return self._sync_runner.run(self.arun(request, history=history))
        raise AgentError("Use await runtime.arun() from an event loop")

    def close_sync(self):
        if self._sync_runner is not None:
            self._sync_runner.close()
            self._sync_runner = None

    async def cancel_local(self, *, task_id: str, run_id: str) -> bool:
        """Cancel a run owned by this runtime/loop. Cross-worker signalling belongs to the task layer."""
        key = self._key(task_id, run_id)
        task = self._active.get(key)
        if task is None:
            return False
        self._cancel_requested.add(key)
        task.cancel()
        return True
