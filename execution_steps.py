"""Current step results derived from existing receipts, never a second state store."""

from __future__ import annotations

from agent_types import ExecutionRecord, RunArtifact, StepExecutionContext, StepProgress, TaskPlan
from planning import fingerprint
from resources import ConcurrentUpdate
from execution import ExecutionRetryAssessment


def repair_operation(value):
    """Validate without adding defaults to historical SQL."""
    from agent_types import ExecutionRepairOperation
    from pydantic import ValidationError
    from state_contracts import StateContractError, StateIssue
    try:
        return ExecutionRepairOperation.model_validate(value)
    except ValidationError as error:
        raise StateContractError(tuple(StateIssue(
            "execution_repairs.operation." + ".".join(str(p) for p in item["loc"]),
            "recovery_operation_invalid", "a supported operation with recorded evidence", item["type"])
            for item in error.errors())) from error


def execution_repair_records(state):
    """Existing SQL journal, validated at each consumer boundary."""
    from runtime_store import RECOVERY_KEY
    from state_contracts import StateContractError, StateIssue
    control = state.get(RECOVERY_KEY, {})
    def invalid(path):
        raise StateContractError((StateIssue(path, "recovery_operation_invalid",
            "a recorded operation envelope", "invalid shape"),))
    if not isinstance(control, dict):
        invalid(RECOVERY_KEY)
    records = control.get("execution_repairs", {})
    if not isinstance(records, dict):
        invalid("execution_repairs")
    for identifier, entry in records.items():
        if not isinstance(entry, dict) or entry.get("phase") not in {"reserved", "completed"}:
            invalid("execution_repairs." + str(identifier))
        op = repair_operation(entry.get("operation"))
        if op.id != identifier:
            invalid("execution_repairs." + str(identifier) + ".id")
        if entry["phase"] == "completed" and not isinstance(entry.get("update"), dict):
            invalid("execution_repairs." + str(identifier) + ".update")
        repair_projection(entry)
    return records



def external_review_projection(state):
    """Original attempt identity for an unapproved external review.

    Read-only compatibility for a completed preparation which prematurely
    stamped the proposed revision. This creates neither authority nor a receipt.
    """
    repair = state.get('execution_repair') or {}
    plan = state.get('plan') or {}
    if plan.get('approved') or repair.get('phase') != 'public_revision_pending':
        return state
    entry = execution_repair_records(state).get(repair.get('operation_id'), {})
    op = entry.get('operation', {})
    source_id = op.get('spec', {}).get('source_execution_id')
    if entry.get('phase') != 'completed' or op.get('kind') != 'public_plan_revision' or not source_id:
        return state
    key = op.get('step_id')
    current = state.get('steps', {}).get(key, {})
    origin = entry.get('update', {}).get('external_revision_origin') or {}
    prior = origin.get('steps', {}).get(key, {})
    original_plan = origin.get('plan') or {}
    records = [r for r in state.get('executions', ()) if r['request']['execution_id'] == source_id]
    if len(records) != 1 or not prior or current.get('revision') == prior.get('revision'):
        return state
    record = ExecutionRecord.model_validate(records[0])
    req = record.request
    if (plan.get('revision') != op.get('target_plan_revision')
            or fingerprint(plan.get('draft')) != op.get('target_plan_digest')
            or fingerprint(original_plan.get('draft')) != op.get('source_plan_digest')
            or not original_plan.get('approved')
            or current.get('revision') != plan['revision']
            or req.plan_revision != op.get('plan_revision')
            or req.binding_revision != state.get('binding_revision') or req.step_id != key
            or (req.owner_id,req.task_id,req.run_id) != (state.get('owner_id'),
                state.get('request',{}).get('task_id'),state.get('request',{}).get('run_id'))
            or record.result.status != 'error' or req.execution_domain != 'public_fetch'
            or current.get('attempt') != prior.get('attempt')
            or current.get('execution_ids') != prior.get('execution_ids')
            or not current.get('execution_ids') or current['execution_ids'][-1] != source_id
            or req.step_context is None or req.step_context.attempt != current['attempt']
            or not isinstance(prior.get('revision'),int) or prior['revision'] > req.plan_revision):
        raise ConcurrentUpdate('External review projection differs from its original preparation evidence')
    return {**state,'steps':{**state['steps'],key:{**current,'revision':prior['revision']}}}


def stopped_unknown_dispositions(state, *, receipts=None):
    """Existing SQL operation journal: effect closure is not a computation result."""
    from agent_types import ExecutionResult
    rows = receipts if receipts is not None else state.get('executions', ())
    records = {r['request']['execution_id']: r for r in rows if r.get('result')}
    result = {}
    for value in execution_repair_records(state).values():
        op = value['operation']
        if (value['phase'] != 'completed' or op.get('kind') != 'execution_retry'
                or op.get('action') != 'regenerate'
                or op.get('unknown_disposition') != 'stopped-private-offline/v1'):
            continue
        record = records.get(op.get('execution_id'))
        if (record is None or record['result']['status'] != 'unknown'
                or record['request'] != op.get('source_request')
                or fingerprint(execution_facts(ExecutionResult.model_validate(record['result']))) != op.get('source_fact_digest')
                or (receipts is not None and fingerprint(record['result']) != op.get('source_result_digest'))
                or record['request'].get('execution_domain', 'offline') != 'offline'):
            raise ConcurrentUpdate('Stopped unknown disposition differs from its original receipt')
        if op.get('target_attempt') != record['request']['step_context']['attempt'] + 1:
            raise ConcurrentUpdate('Stopped unknown disposition has a different attempt')
        result[op['execution_id']] = op
    return result


async def unresolved_unknowns(store, state):
    """Unmodified unknown receipts lacking an independently recorded effect disposition."""
    if not any(r['result']['status'] == 'unknown' for r in state.get('executions', ())):
        return []
    saved = await store.load(__import__('runtime_store').scope_key(
        state['owner_id'], state['request']['task_id'], state['request']['run_id'])) if store else state
    closed = stopped_unknown_dispositions(saved)
    return [r for r in state.get('executions', ()) if r['result']['status'] == 'unknown'
            and r['request']['execution_id'] not in closed]


def repair_projection(value):
    """Known operation semantics; never invent a missing historical counter."""
    from runtime_store import decode_state
    from state_contracts import StateContractError, StateIssue
    def invalid(field, expected):
        raise StateContractError((StateIssue("execution_repairs." + field,
            "recovery_projection_unverifiable", expected, "missing or invalid"),))
    op = repair_operation(value.get("operation"))
    phase = value.get("phase")
    if phase not in {"reserved", "completed"}:
        invalid("phase", "reserved or completed")
    counter = op.counter or "repairs"
    action = "resubmit" if op.kind == "code_repair_round" else op.action
    node = "await_decision" if action == "plan_revision" else "execute" if action == "repair_result" else "step_check"
    if phase == "completed":
        update = decode_state(value.get("update", {}))
        if op.kind in {"public_plan_revision", "recovery_plan_revision"}:
            plan = update.get("plan") or {}
            if (plan.get("revision") != op.target_plan_revision or not isinstance(plan.get("draft"), dict)
                    or fingerprint(plan["draft"]) != op.target_plan_digest):
                invalid("update.plan", "the recorded target plan revision and digest")
        target = update.get("steps", {}).get(op.step_id, {})
        count, attempt = target.get(counter), target.get("attempt")
        if type(count) is not int or count < 0 or type(attempt) is not int or attempt < 1:
            invalid("update.steps." + op.step_id, "recorded target counter and attempt")
        if op.target_attempt is not None and attempt != op.target_attempt:
            invalid("target_attempt", "the completed step projection")
        if op.round is not None and op.kind != "code_repair_round" and count != op.round:
            invalid("round", "the completed counter, unchanged for non-consuming transitions")
        return counter, count, attempt, node
    if op.round is None:
        if op.kind != "execution_retry" or op.target_attempt is None:
            invalid("round", "recorded reservation or a non-consuming execution retry")
        return counter, None, op.target_attempt, node
    return counter, op.round, op.target_attempt, node


class CorrectedExecutionRetryAssessment(ExecutionRetryAssessment):
    """Additional backend evidence, separate from permission to replay old code."""
    safe_for_corrected_attempt: bool = False

EXECUTION_FACTS = ('execution_id', 'status', 'stdout', 'stderr', 'execution_phase', 'submission_state', 'error_code')


async def verify_recovery_obligation(store, scope, executor):
    """Independent SQL receipt and backend retry check for execution-linked revisions.

    Neither a model declaration, a State 'passed' marker nor a new plan erases
    the original execution's reconciliation/repetition obligation.
    """
    from agent_types import ExecutionRequest, ExecutionResult
    from execution import ExecutionRetryAssessment
    from runtime_store import RECOVERY_KEY, scope_key
    if store is None:
        if scope.recovery_obligation is not None:
            raise ConcurrentUpdate('Recovery obligation requires SQL authority')
        return
    state = await store.load(scope_key(scope.owner_id, scope.task_id, scope.run_id))
    operations = [entry for entry in execution_repair_records(state).values()
        if entry['operation'].get('kind') == 'recovery_plan_revision'
        and entry['operation']['target_plan_revision'] <= scope.plan_revision]
    if not operations:
        if scope.recovery_obligation is not None:
            raise ConcurrentUpdate('Recovery obligation has no authoritative SQL operation')
        return
    if 'execution-recovery/v1' not in getattr(executor, 'recovery_policy_versions', ()):
        raise ConcurrentUpdate('Execution consumer does not support execution-recovery/v1')
    last = max(operations, key=lambda e:e['operation']['target_plan_revision'])['operation']
    obligation = scope.recovery_obligation
    if (obligation is None or obligation.operation_id != last['id']
            or obligation.source_execution_id != last['execution_id']
            or obligation.source_receipt_digest != last['receipt']['result_digest']):
        raise ConcurrentUpdate('Recovery obligation was removed or changed')
    activity = await store.execution_activity(scope.owner_id, scope.task_id, scope.run_id)
    if activity['unresolved']:
        raise ConcurrentUpdate('Reconcile original executions before recovery plan approval or submission')
    for entry in operations:
        op = entry['operation']
        if entry['phase'] != 'completed':
            raise ConcurrentUpdate('Recovery revision is not durably complete')
        request = ExecutionRequest.model_validate(op['source_request'])
        if (request.owner_id, request.task_id, request.run_id, request.execution_id) != (
                scope.owner_id, scope.task_id, scope.run_id, op['execution_id']):
            raise ConcurrentUpdate('Recovery original identity changed')
        saved = await store.get_execution(request)
        if not saved or saved['result'] is None:
            raise ConcurrentUpdate('Recovery original SQL receipt is missing')
        result = ExecutionResult.model_validate(saved['result'])
        if fingerprint(result) != op['receipt']['result_digest']:
            raise ConcurrentUpdate('Recovery original SQL receipt changed')
        if (result.status == 'error' and result.submission_state == 'not_submitted'
                and result.execution_phase in {'preflight','staging','dispatch'}):
            continue
        if (result.submission_state != 'submitted' or
                (result.status == 'unknown' and request.execution_id not in stopped_unknown_dispositions(state))):
            raise ConcurrentUpdate('Recovery original submission or outcome is unresolved')
        assess = getattr(executor, 'assess_retry', None)
        facts = ExecutionRetryAssessment.model_validate(await assess(request, result)) if callable(assess) else ExecutionRetryAssessment()
        if not (facts.stopped and facts.risk_known):
            raise ConcurrentUpdate('Backend cannot independently verify original stop and repetition risk')


def execution_facts(result):
    """Original calculation facts, excluding display decoration and appended archives."""
    return {name: getattr(result, name) for name in EXECUTION_FACTS}


def receipt_reference(record, original=None, *, source='result_snapshot'):
    return {'source': source, 'owner_id': record.request.owner_id, 'task_id': record.request.task_id,
        'run_id': record.request.run_id, 'step_id': record.request.step_id,
        'execution_id': record.request.execution_id,
        'attempt': record.request.step_context.attempt if record.request.step_context else None,
        'request_digest': fingerprint(record.request), 'result_digest': fingerprint(original or record.result)}


def compare_execution_facts(record, original, *, overlays=()):
    """A recorded collection operation may decorate facts, never change calculation output."""
    from state_contracts import StateContractError, StateIssue

    expected, actual = execution_facts(original), execution_facts(record.result)
    different = [name for name in expected if expected[name] != actual[name]]
    if not different:
        return
    # Only processing fields have a separate journal-backed interpretation.
    if (set(different) <= {'execution_phase', 'error_code'}
            and record.result.execution_phase == 'collection'
            and record.result.error_code in {'collection_failed', 'collection_required'}):
        for overlay in overlays:
            if overlay.request == record.request and execution_facts(overlay.result) == actual:
                return
    raise StateContractError(tuple(StateIssue(
        f'executions.{record.request.execution_id}.result.{name}', 'execution_receipt_mismatch',
        'the original durable calculation fact', type(actual[name]).__name__) for name in different))


def compare_execution_artifacts(record, original):
    """A projection preserves every SQL artifact and adds only scoped diagnostic files.

    Supplemental logs/raw evidence belong to the workflow view. They never
    become part of the executor's immutable receipt or grant retry authority.
    """
    from state_contracts import StateContractError, StateIssue

    expected = {artifact.id: artifact for artifact in original.artifacts}
    actual = {artifact.id: artifact for artifact in record.result.artifacts}
    issues = []
    path = f'executions.{record.request.execution_id}.result.artifacts'
    if len(actual) != len(record.result.artifacts):
        issues.append(StateIssue(path, 'execution_artifact_mismatch', 'unique artifact IDs', 'duplicate IDs'))
    for identifier, artifact in expected.items():
        if actual.get(identifier) != artifact:
            issues.append(StateIssue(path + '.' + identifier, 'execution_artifact_mismatch',
                'unchanged original SQL artifact', 'missing or changed'))
    request = record.request
    for identifier in actual.keys() - expected.keys():
        artifact = actual[identifier]
        if (artifact.role not in {'log', 'raw'} or
                (artifact.owner_id, artifact.task_id, artifact.run_id, artifact.execution_id) !=
                (request.owner_id, request.task_id, request.run_id, request.execution_id)):
            issues.append(StateIssue(path + '.' + identifier, 'execution_artifact_mismatch',
                'supplemental diagnostic artifact scoped to the same execution', 'invalid projection artifact'))
    if issues:
        raise StateContractError(tuple(issues))


def file_recovery_key(artifact):
    # Existing explicit file-recovery identity; Tool result call IDs stay separate.
    return fingerprint(['recovery-output', artifact.id])[:32]


def is_file_recovery(key, artifact):
    return key == file_recovery_key(artifact)


def artifact_file_location(artifact):
    from pathlib import PurePosixPath
    return '/inputs/' + fingerprint([artifact.id, artifact.original.sha256]) + PurePosixPath(artifact.original.filename).suffix


async def recovery_file_artifacts(store, state, request, step):
    """Existing file recovery extended over completed SQL retry ancestry."""
    from runtime_store import RECOVERY_KEY, decode_state, scope_key
    if store is None or request.step_context is None:
        return {}
    saved = await store.load(scope_key(request.owner_id, request.task_id, request.run_id))
    rows = [ExecutionRecord.model_validate(r) for r in state.get('executions', ())]
    by_id = {r.request.execution_id:r for r in rows}
    attempts = {request.step_context.attempt}
    operations = execution_repair_records(saved).values()
    changed = True
    while changed:
        changed = False
        for entry in operations:
            op = entry['operation']
            if (entry.get('phase') != 'completed' or op.get('kind') not in {'execution_retry','code_repair_round'}
                    or (op.get('step_id'),op.get('plan_revision'),op.get('binding_revision')) !=
                       (request.step_id,request.plan_revision,request.binding_revision)):
                continue
            source = by_id.get(op.get('execution_id'))
            update = decode_state(entry.get('update', {}))
            target = update.get('steps', {}).get(request.step_id, {}).get('attempt')
            if (source is None or source.request.step_context is None or target not in attempts
                    or update.get('execution_repair', {}).get('source_execution_id') != source.request.execution_id):
                continue
            q = source.request
            if ((q.owner_id,q.task_id,q.run_id,q.step_id,q.plan_revision,q.binding_revision,q.execution_domain) !=
                    (request.owner_id,request.task_id,request.run_id,request.step_id,request.plan_revision,request.binding_revision,request.execution_domain)
                    or q.parameters != request.parameters or q.step_context.inputs != request.step_context.inputs
                    or q.environment_binding_digest != request.environment_binding_digest
                    or q.capability_grant != request.capability_grant
                    or (source.result.status == 'unknown' and q.execution_id not in stopped_unknown_dispositions(saved))):
                continue
            parent = source.request.step_context.attempt
            if target != parent+1 or parent in attempts:
                continue
            await verified_execution_facts(store, state, source)
            attempts.add(parent); changed = True
    declared = {o.filename or o.name for o in step.outputs}
    selected = {}
    for row in rows:
        q = row.request
        if (q.step_context is None or q.step_context.attempt not in attempts
                or (q.owner_id,q.task_id,q.run_id,q.step_id,q.plan_revision,q.binding_revision,q.execution_domain) !=
                   (request.owner_id,request.task_id,request.run_id,request.step_id,request.plan_revision,request.binding_revision,request.execution_domain)
                or q.parameters != request.parameters or q.step_context.inputs != request.step_context.inputs
                or q.environment_binding_digest != request.environment_binding_digest
                or q.capability_grant != request.capability_grant or row.result.status != 'success'):
            continue
        facts, _ = await verified_execution_facts(store, state, row)
        if facts.status != 'success' or facts.error_code in {'collection_failed','collection_required'}:
            continue
        for artifact in facts.artifacts:
            name = artifact.title or artifact.original.filename
            if (artifact.role in {'log','raw','input'} or name not in declared
                    or (artifact.owner_id,artifact.task_id,artifact.run_id,artifact.execution_id) !=
                       (request.owner_id,request.task_id,request.run_id,q.execution_id)):
                continue
            prior = selected.get(name)
            if prior is None or q.step_context.attempt >= prior[0]:
                selected[name] = (q.step_context.attempt,artifact)
    return {file_recovery_key(a):a for _,a in selected.values()}


def current_execution_ids(state):
    """None means a pre-plan/legacy result, whose history remains readable."""
    steps = state.get("steps", {})
    if not steps:
        return None
    return {key for step in steps.values() for key in step.get("execution_ids", ())}


def current_records(state):
    ids = current_execution_ids(state)
    return [ExecutionRecord.model_validate(record) for record in state.get("executions", ())
            if ids is None or record["request"]["execution_id"] in ids]


def validated_step_records(state):
    """Resolve an approved step's receipts without trusting a cached pass flag.

    Legacy checkpoints have no step_context; their run identity, immutable
    request, binding, parameters and ordered current execution IDs still apply.
    New runs must additionally match the exact signature and attempt.
    """
    plan = TaskPlan.model_validate(state["plan"])
    step = next((s for s in plan.draft.steps if s.id == state.get("step_id")), None)
    if not plan.approved or step is None or plan.binding_revision != state.get("binding_revision"):
        raise ConcurrentUpdate("Step completion requires the current approved plan and binding")
    item = StepProgress.model_validate(state["steps"][step.id])
    if item.step_id != step.id:
        raise ConcurrentUpdate("Step progress belongs to another step")
    ids = item.execution_ids
    history = [ExecutionRecord.model_validate(record) for record in state.get("executions", ())]
    records = [record for record in history if record.request.execution_id in ids]
    if len(ids) != len(set(ids)) or tuple(r.request.execution_id for r in records) != ids:
        raise ConcurrentUpdate("Step execution receipts are missing, duplicated or reordered")
    request = state["request"]
    context = step_context(state) if state.get("execution_protocol") == "step-sessions-v1" else None
    for record in records:
        execution = record.request
        if ((execution.owner_id, execution.task_id, execution.run_id, execution.step_id) !=
                (state["owner_id"], request["task_id"], request["run_id"], step.id)
                or record.result.execution_id != execution.execution_id
                or execution.binding_revision != state["binding_revision"]
                or execution.parameters != step.parameters
                or not item.revision <= execution.plan_revision <= plan.revision
                or (context is not None and execution.step_context != context)):
            raise ConcurrentUpdate("Execution receipt does not match the current run, step or attempt")
    step_history = [r for r in history if r.request.step_id == step.id]
    if records and step_history[-1].request.execution_id != ids[-1]:
        raise ConcurrentUpdate("A newer step execution cannot be replaced by an older receipt")
    if context is not None:
        attempt_ids = tuple(r.request.execution_id for r in step_history if r.request.step_context == context)
        if attempt_ids != ids:
            raise ConcurrentUpdate("Current attempt has execution receipts outside its step progress")
    return step, item, records


def current_artifacts(state):
    """Retain history in state, exposing only current successful computational outputs."""
    records = current_records(state)
    current = {artifact.id for artifact in latest_artifacts(records)}
    return [RunArtifact.model_validate(a) for a in state.get("artifacts", ())
            if not a.get("execution_id") or a["id"] in current]


def latest_artifacts(records):
    latest = {}
    for record in records:
        if record.result.status != "success":
            continue
        for artifact in record.result.artifacts:
            key = (record.request.step_id, artifact.title or artifact.original.filename)
            latest[key] = artifact
    return tuple(latest.values())


def step_context(state):
    step_id = state.get("step_id")
    if step_id is None:
        return None
    step = next(item for item in state["plan"]["draft"]["steps"] if item["id"] == step_id)
    records = current_records(state)
    inputs = {}
    for dependency in step["depends_on"]:
        if state["steps"][dependency]["status"] != "complete":
            raise ValueError("A step cannot consume uncommitted upstream results")
        artifacts = {a.id: a for a in latest_artifacts([r for r in records if r.request.step_id == dependency])
                     if a.role not in {"log", "raw"}}
        explicit = set(step.get('inputs', ())) & artifacts.keys()
        if explicit and dependency not in step.get('inputs', ()):
            artifacts = {key: value for key, value in artifacts.items() if key in explicit}
        names = step.get('upstream_outputs', {}).get(dependency)
        if names is not None:
            selected = {key: value for key, value in artifacts.items()
                        if (value.title or value.original.filename) in names}
            if {value.title or value.original.filename for value in selected.values()} != set(names):
                raise ValueError('Approved upstream output selector has no committed artifact')
            artifacts = selected
        inputs[dependency] = tuple(artifacts.values())
    repair = state.get("contract_repair", {})
    recovery = {key: RunArtifact.model_validate(value) for key, value in repair.get("recovery_inputs", {}).items()}
    if repair.get("step_id") != step_id:
        recovery = {}
    if recovery and (repair.get("step_id") != step_id or repair.get("attempt") != state["steps"][step_id].get("attempt", 1)):
        raise ValueError("Recovery inputs belong to another step attempt")
    material = {"step": step, "binding": state["binding_revision"],
        "step_revision": state["steps"][step_id].get("revision", 1),
        "inputs": {key: [(a.id, a.original.sha256) for a in values] for key, values in inputs.items()}}
    if recovery:
        material["recovery_inputs"] = {key: (a.id, a.original.sha256) for key, a in recovery.items()}
    signature = fingerprint(material)
    return StepExecutionContext(step_id=step_id, signature=signature,
        attempt=state["steps"][step_id].get("attempt", 1), inputs=inputs, recovery_inputs=recovery)


def result_artifacts(result):
    """Report view with historical receipts retained separately for auditing."""
    from result_projection import result_view

    return result_view(result).artifacts


async def verified_execution_facts(store, state, record):
    """Validate the workflow projection and return the exact original SQL receipt.

    Backend safety checks consume this return value, never the projection with
    appended archives. No execution, receipt write or State replacement occurs.
    """
    from agent_types import ExecutionResult
    from agent_workflow import _request
    from runtime_store import scope_key
    from state_contracts import StateContractError
    from resources import ResourceNotFound
    from runtime_store import RECOVERY_KEY
    from state_contracts import StateIssue

    request = _request(state)
    if (record.request.owner_id, record.request.task_id, record.request.run_id) != (
            state['owner_id'], request.task_id, request.run_id):
        raise StateContractError((StateIssue('executions.' + record.request.execution_id + '.request',
            'execution_identity_mismatch', 'this authenticated run', 'mismatched'),))
    if store is None:
        return record.result, receipt_reference(record, source='single_process')
    try:
        saved = await store.get_execution(record.request)
    except ConcurrentUpdate as error:
        raise StateContractError((StateIssue('executions.' + record.request.execution_id + '.request',
            'execution_request_mismatch', 'the original durable request', 'mismatched'),)) from error
    if not saved or saved.get('result') is None:
        raise StateContractError((StateIssue('executions.' + record.request.execution_id,
            'execution_receipt_missing', 'original SQL receipt; reconcile the original execution', 'missing'),))
    original = ExecutionResult.model_validate(saved['result'])
    overlays = []
    operation_ids = []
    if execution_facts(original) != execution_facts(record.result):
        try:
            current = await store.load(scope_key(record.request.owner_id, record.request.task_id, record.request.run_id))
        except ResourceNotFound:
            current = {}
        for value in execution_repair_records(current).values():
            operation = value['operation']
            if (value['phase'] == 'completed' and operation.get('action') == 'repair_result'
                    and operation['execution_id'] == record.request.execution_id):
                for entry in value.get('update', {}).get('executions', ()):
                    candidate = ExecutionRecord.model_validate(entry)
                    if candidate.request == record.request:
                        overlays.append(candidate)
                        operation_ids.append(operation['id'])
    compare_execution_facts(record, original, overlays=overlays)
    compare_execution_artifacts(record, original)
    reference = receipt_reference(record, original, source='durable_sql')
    if operation_ids:
        reference['processing_operations'] = operation_ids
        reference['processing_facts'] = {'source': 'execution_repair_journal',
            'execution_phase': record.result.execution_phase, 'error_code': record.result.error_code}
    return original, reference

