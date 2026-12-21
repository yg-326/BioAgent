"""Finite, authenticated budget grants in the existing append-only save journal."""
from __future__ import annotations
import time
from sqlalchemy import select
from agent_types import ExecutionRecord, ExecutionResult, RunRequest
from api_contracts import BudgetExtensionBody, BudgetExtensionView
from capability_contracts import digest
from resources import ConcurrentUpdate, InvalidResource
from runtime_store import CallRow, RunRow, RunSaveRow, encode_state, scope_key, sql_operation


async def read_extensions(store, key):
    async with store.sessions() as session:
        rows = (await session.scalars(select(RunSaveRow).where(
            RunSaveRow.key == key, RunSaveRow.reason == 'budget_extension').order_by(RunSaveRow.revision))).all()
        if len(rows) > 2:
            raise ConcurrentUpdate('Budget extension journal exceeds its finite scope')
        run = await session.get(RunRow, key)
        records = []
        for row in rows:
            record = row.state
            view = BudgetExtensionView.model_validate(record['budget_extension'])
            body = BudgetExtensionBody.model_validate(record['request'])
            if (run is None or view.original_config_digest != digest(run.config)
                    or scope_key(view.owner_id, view.task_id, view.run_id) != key
                    or view.owner_id != run.state.get('owner_id') or view.request_id != body.request_id
                    or view.max_model_calls != body.max_model_calls or view.max_executions != body.max_executions
                    or view.max_generations != body.max_generations
                    or view.execution_only != body.execution_only
                    or (not view.execution_only and (view.node != "generate"
                        or view.max_model_calls > 40 or view.max_executions > 19))
                    or (view.max_generations is not None and view.max_generations > 28)):
                raise ConcurrentUpdate('Budget extension differs from original SQL configuration')
            if view.execution_only:
                original = RunRequest.model_validate(run.config["request"]).limits
                previous_view = BudgetExtensionView.model_validate(records[-1]["budget_extension"]) if records else None
                model_ceiling = previous_view.max_model_calls if previous_view else original.max_model_calls
                execution_ceiling = previous_view.max_executions if previous_view else original.max_executions
                if (view.max_model_calls != model_ceiling or view.max_generations is not None
                        or execution_ceiling is None or not execution_ceiling < view.max_executions <= 150
                        or record.get("resume_budget_boundary") is not False):
                    raise ConcurrentUpdate("Execution-only grant changed another budget or its original ceiling")
            if records:
                previous = records[-1]['budget_extension']
                if (body.previous_request_id != previous['request_id']
                        or view.max_model_calls != previous['max_model_calls']
                        or view.max_executions < previous['max_executions']):
                    raise ConcurrentUpdate('Budget amendment chain changed')
            elif body.previous_request_id is not None:
                raise ConcurrentUpdate('Budget amendment has no original grant')
            records.append(record)
        return records


async def read_extension(store, key):
    records = await read_extensions(store, key)
    return records[-1] if records else None


async def effective_limits(store, key, limits):
    record = await read_extension(store, key)
    if record is None:
        return limits
    view = BudgetExtensionView.model_validate(record['budget_extension'])
    updates = {'max_model_calls': view.max_model_calls, 'max_executions': view.max_executions}
    if view.max_generations is not None:
        updates['max_generations'] = view.max_generations
    return limits.model_copy(update=updates)


def checkpoint_state(raw):
    from environment_agent import EnvironmentAgentState
    return {k:v for k,v in raw.checkpoint['channel_values'].items() if k in EnvironmentAgentState.__annotations__}


async def continuation(store, key, saved, raw, snapshot):
    record = await read_extension(store, key)
    if not record or raw is None or not record.get('resume_budget_boundary', True):
        return None
    grant = record['budget_extension']
    if (snapshot.next or raw.config['configurable']['checkpoint_id'] != grant['checkpoint_id']
            or saved.get('terminal') or saved.get('error_code') != 'budget_exhausted'
            or saved.get('pending_decision') or digest(encode_state(checkpoint_state(raw))) != record['checkpoint_digest']):
        return None
    return grant


async def proven_refusal(store, state):
    """Only a new authoritative negative receipt can resolve a missing-receipt diagnostic."""
    if not state.get('executions') or state['executions'][-1]['result']['status'] != 'unknown':
        return False
    record = ExecutionRecord.model_validate(state['executions'][-1])
    saved = await store.get_execution(record.request)
    if not saved or not saved.get('result'):
        return False
    result = ExecutionResult.model_validate(saved['result'])
    if (result.status != 'error' or result.submission_state != 'not_submitted'
            or result.execution_phase != 'preflight' or result.error_code != 'operator_duplicate_blocked'):
        return False
    key = scope_key(record.request.owner_id, record.request.task_id, record.request.run_id)
    packet = await store.capability_authority(key)
    binding = ((packet or {}).get('scope', {}).get('prepared') or {}).get('environment_binding')
    return bool(binding and record.request.capability_authority == packet['reference']
        and record.request.environment_binding_digest == digest(binding)
        and saved['environment'].get('run_key') == key
        and saved['environment'].get('execution_image') == binding['image'])


async def resolved_refusal_diagnostic(store, state, tasks):
    errors = [t for t in tasks if t.error]
    if not errors or not await proven_refusal(store, state):
        return False
    identifier = state['executions'][-1]['request']['execution_id']
    for task in errors:
        value = str(task.error)
        message = ('State contract invalid: executions.' + identifier + ': execution_receipt_missing '
                   '(expected original SQL receipt; reconcile the original execution; missing)')
        if task.name != 'finalize' or value not in {message, 'StateContractError(' + repr(message) + ')'}:
            return False
    return True


@sql_operation
async def append_extension(store, key, context, body, raw, snapshot, boundary):
    from run_control import RunControlRow, control_snapshot
    async with store.transaction() as session:
        await store.assert_fence(session, key)
        row = await session.get(RunRow, key, with_for_update=True)
        state = row.state
        if state.get('owner_id') != context.user_id:
            raise InvalidResource('Budget extension owner mismatch')
        if state.get('terminal') or (state.get('pending_decision') and not body.execution_only):
            raise ConcurrentUpdate('A terminal Run or pending decision cannot receive this extension')
        control = control_snapshot(await session.get(RunControlRow, key))
        if control['active'] or control['cancel_requested']:
            raise ConcurrentUpdate('Budget extension requires an idle uncancelled Run')
        existing = (await session.scalars(select(RunSaveRow).where(
            RunSaveRow.key == key, RunSaveRow.reason == 'budget_extension').order_by(RunSaveRow.revision))).all()
        if len(existing) >= 2:
            raise ConcurrentUpdate('Finite budget amendment capacity reached')
        amendment = bool(existing)
        if body.execution_only:
            # Same owner, SQL fence, idle control and append-only budget journal.
            # Approval changes only a cumulative ceiling; it never resumes a graph.
            original = RunRequest.model_validate(row.config["request"]).limits
            previous = BudgetExtensionView.model_validate(existing[-1].state["budget_extension"]) if existing else None
            model_ceiling = previous.max_model_calls if previous else original.max_model_calls
            execution_ceiling = previous.max_executions if previous else original.max_executions
            calls = (await session.scalars(select(CallRow).where(CallRow.run_key == key))).all()
            if (not original.enforce_limits or body.max_model_calls != model_ceiling
                    or execution_ceiling is None or not execution_ceiling < body.max_executions <= 150
                    or body.max_generations is not None
                    or body.expected_model_calls != len(calls)
                    or body.expected_executions != state.get("execution_count", 0)
                    or any(call.status == "pending" for call in calls)
                    or body.previous_request_id != (previous.request_id if previous else None)):
                raise ConcurrentUpdate("Execution-only approval has stale witnesses or alters another ceiling")
            if raw is None or not snapshot.values:
                raise ConcurrentUpdate("Execution ceiling requires its original checkpoint")
            recorded = checkpoint_state(raw)
            for field in ("request", "plan", "steps", "executions", "execution_count", "capability_scope_ref"):
                if encode_state(recorded).get(field) != state.get(field):
                    raise ConcurrentUpdate("Budget approval checkpoint differs from original execution facts")
            view = BudgetExtensionView(execution_only=True, request_id=body.request_id,
                owner_id=context.user_id, task_id=state["request"]["task_id"], run_id=state["request"]["run_id"],
                original_config_digest=digest(row.config), checkpoint_id=raw.config["configurable"]["checkpoint_id"],
                node=state.get("last_node", ""), max_model_calls=body.max_model_calls,
                max_executions=body.max_executions, model_calls_before=len(calls),
                executions_before=state.get("execution_count", 0), approved_at=time.time(), reason=body.reason)
            record = {"budget_extension": view.model_dump(mode="json"), "request": body.model_dump(mode="json"),
                "checkpoint_digest": digest(encode_state(recorded)), "resume_budget_boundary": False,
                "boundary_checkpoint_id": None}
            row.revision += 1
            session.add(RunSaveRow(key=key, revision=row.revision, reason="budget_extension", state=record))
            return view
        if amendment:
            previous = existing[-1].state['budget_extension']
            if (body.previous_request_id != previous['request_id']
                    or body.max_model_calls != previous['max_model_calls']
                    or body.max_executions < previous['max_executions']
                    or body.max_generations is None or not await proven_refusal(store, state)):
                raise ConcurrentUpdate('Amendment requires the original grant and proven preflight refusal')
        elif body.previous_request_id is not None or state.get('error_code') != 'budget_exhausted':
            raise ConcurrentUpdate('Initial extension requires the original exhausted Run')
        request = RunRequest.model_validate(row.config['request']);limits = request.limits
        calls = (await session.scalars(select(CallRow).where(CallRow.run_key == key))).all()
        executions = state.get('execution_count', 0)
        if (not limits.enforce_limits or limits.max_model_calls is None or limits.max_executions is None
                or len(calls) != body.expected_model_calls or executions != body.expected_executions
                or body.max_model_calls <= limits.max_model_calls or body.max_executions < limits.max_executions
                or body.max_model_calls <= len(calls) or body.max_executions <= executions
                or any(c.status == 'pending' for c in calls)
                or (body.max_generations is not None and (limits.max_generations is None or body.max_generations < limits.max_generations))):
            raise ConcurrentUpdate('Stale witness or non-increasing finite ceilings')
        if raw is None or not snapshot.values or (snapshot.next and not amendment):
            raise ConcurrentUpdate('Original budget checkpoint is unavailable')
        if not amendment:
            if (boundary is None or boundary.values.get('last_node') != 'generate'
                    or boundary.values.get('error_code') != 'budget_exhausted'):
                raise ConcurrentUpdate('Only a budget-exhausted generation boundary is supported')
            for field in ('request', 'plan', 'steps', 'executions', 'execution_count', 'capability_scope_ref'):
                if encode_state(dict(boundary.values)).get(field) != state.get(field):
                    raise ConcurrentUpdate('Budget boundary execution or approval facts changed')
        view = BudgetExtensionView(request_id=body.request_id, owner_id=context.user_id,
            task_id=request.task_id, run_id=request.run_id, original_config_digest=digest(row.config),
            checkpoint_id=raw.config['configurable']['checkpoint_id'], node='generate',
            max_model_calls=body.max_model_calls, max_executions=body.max_executions, max_generations=body.max_generations,
            model_calls_before=len(calls), executions_before=executions, approved_at=time.time(), reason=body.reason)
        record = {'budget_extension':view.model_dump(mode='json'), 'request':body.model_dump(mode='json'),
            'checkpoint_digest':digest(encode_state(checkpoint_state(raw))), 'resume_budget_boundary':not amendment,
            'boundary_checkpoint_id':boundary.config['configurable']['checkpoint_id'] if boundary else None}
        row.revision += 1
        session.add(RunSaveRow(key=key, revision=row.revision, reason='budget_extension', state=record))
        return view


async def approve_extension(services, context, task_id, run_id, body):
    await services.owned_state(context, task_id, run_id)
    key = scope_key(context.user_id, task_id, run_id)
    if key not in services.settings.budget_extension_run_keys:
        raise InvalidResource('This Run is not operator-enabled for budget extension')
    runtime = services.for_user(context).runtime
    async with runtime._claim(key):
        records = await read_extensions(services.store, key)
        for old in records:
            previous = BudgetExtensionBody.model_validate(old['request'])
            if previous.request_id == body.request_id:
                if previous == body:
                    return BudgetExtensionView.model_validate(old['budget_extension'])
                raise ConcurrentUpdate('Budget request identity has different contents')
        if records and body.previous_request_id is None:
            raise ConcurrentUpdate('Run already has a different budget extension')
        if not body.execution_only and body.max_model_calls > services.settings.max_model_calls:
            raise InvalidResource('Budget extension exceeds server model-call ceiling')
        config = runtime._config(task_id, run_id)
        raw, snapshot = await runtime._checkpoint_view(config)
        boundary = None
        if not records and not body.execution_only:
            async for previous in runtime.graph.aget_state_history(config, limit=128):
                if previous.values.get('error_code') == 'budget_exhausted' and previous.values.get('last_node') == 'generate':
                    boundary = previous
                    break
        return await append_extension(services.store, key, context, body, raw, snapshot, boundary)
