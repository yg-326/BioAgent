"""SQL input admission rules, separate from CodeAct parsing and CLI protocols.

The digest seals this enforcement module. An old whole-file identity is usable
only with a reviewed equivalence proof pinned to these exact enforcement bytes.
This never rewrites a policy, scope, admission seal, request, or SQL receipt.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from resources import InvalidResource

INPUT_POLICY_PROTOCOL = 'input-policy/v1'
INPUT_RULESET_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
DOCKER_INPUT_RULESET = 'docker-runtime/v3'
DOCKER_INPUT_RULESETS = {DOCKER_INPUT_RULESET}


class InputAdmissionError(InvalidResource):
    def __init__(self, message, code='input_access_unverifiable', *, rule=None):
        self.code = code
        self.rule = rule
        self.call = None
        super().__init__(message)


def executor_input_policy(executor, *, approved=None):
    from capability_contracts import InputPolicy
    executor = getattr(executor, 'control', executor)
    if INPUT_POLICY_PROTOCOL not in getattr(executor, 'input_policy_versions', ()):
        if getattr(executor,'arbitrary_code',False):
            raise InputAdmissionError('Arbitrary-code backend has no verified input-policy capability','input_policy_unsupported')
        return None
    if approved is not None:
        return approved
    if not getattr(executor, 'isolated_input_paths', False):
        raise InputAdmissionError('Formal arbitrary code requires verified isolated Docker', 'input_policy_unsupported')
    return InputPolicy(ruleset=DOCKER_INPUT_RULESET,
        languages=tuple(getattr(executor, 'languages', ('python',))), ruleset_sha256=INPUT_RULESET_DIGEST)


def bash_input_keys(namespace, prefix=()):
    """Stable driver variable names; no program analysis."""
    return [path for key in sorted(namespace) for path in
        (bash_input_keys(namespace[key], (*prefix, key)) if isinstance(namespace[key], dict) else [(*prefix, key)])]


async def admit_code(request, policy, namespace, outputs, *, isolated=False):
    """Verify the approved domain capability, never infer safety from program shape.

    The Docker consumer independently stages and hashes the approved input closure,
    inspects actual mounts/network/UID/cgroups, and authorizes external Tool calls.
    Historical policies require reapproval; their semantics are never reinterpreted.
    """
    if not isolated or policy.ruleset != DOCKER_INPUT_RULESET:
        raise InputAdmissionError('Current runtime policy requires a new approved isolated scope', 'input_policy_unsupported')
    if getattr(request, 'code_repair_operation_id', None) is not None:
        raise InputAdmissionError('Historical candidate-specific permission is not the normal execution contract', 'input_policy_unsupported')
    if request.language not in policy.languages:
        raise InputAdmissionError('Language is outside SQL-approved runtime capabilities', 'input_policy_unsupported')
    _require_ruleset_identity(request, policy)


async def approved_previous_artifacts(store, state, request, step):
    from agent_types import ExecutionRecord
    from execution_steps import verified_execution_facts

    previous = {}
    output_names = {output.filename or output.name for output in step.outputs}
    for raw in state.get('executions', ()):
        record = ExecutionRecord.model_validate(raw)
        if (record.request.step_context != request.step_context or record.request.step_id != request.step_id
                or record.request.execution_id == request.execution_id or record.result.status != 'success'):
            continue
        original, _ = await verified_execution_facts(store, state, record)
        if original.error_code in {'collection_failed', 'collection_required'}:
            continue
        for artifact in original.artifacts:
            name = artifact.title or artifact.original.filename
            if artifact.role not in {'log', 'raw', 'input'} and name in output_names:
                previous[name] = artifact
    return previous


async def admission_inputs(store, request, view, repository, *, skill_storage=None):
    """Derive material from SQL and original receipts, never caller-provided paths."""
    from agent_types import ExecutionRecord
    from capability_contracts import digest
    from execution_steps import step_context, verified_execution_facts
    from runtime_store import scope_key
    state = await store.load(scope_key(request.owner_id, request.task_id, request.run_id))
    step = next(s for s in view.plan.draft.steps if s.id == request.step_id)
    if (request.parameters != step.parameters or request.plan_revision != view.plan.revision
            or request.binding_revision != view.plan.binding_revision or request.step_context != step_context(state)):
        raise InputAdmissionError('SQL approved parameters, step inputs or attempt changed', 'input_binding_changed')
    grant = view.scope.grant(request.step_id)
    from capability_resolver import logical_input_catalog
    from resources import UserContext
    refs = {r.id:r for r in grant.data_refs}
    records = await repository.task_resources(UserContext(user_id=request.owner_id), request.task_id)
    by_id = {r.id:r for r in records}
    aliases = {n:r.id for n,r in logical_input_catalog(records).items() if r.id in refs}
    aliases.update({n:i for n,i in grant.input_bindings.items() if i in refs and n not in refs})
    namespace = {n:by_id[i].definition.artifact.sha256 for n,i in aliases.items()}
    if skill_storage is not None and grant.skill_refs:
        from skills import approved_skill_files

        files = await approved_skill_files(repository, skill_storage, UserContext(user_id=request.owner_id), grant.skill_refs)
        if files:
            if 'skill' in namespace or 'skill' in grant.upstream_steps:
                raise InputAdmissionError('Skill attachments conflict with an approved input named skill', 'input_binding_changed')
            namespace['skill'] = {skill: {name: hashlib.sha256(data).hexdigest() for name, data in attachments.items()}
                                  for skill, attachments in files.items()}
    if request.step_context:
        needed = [a for values in request.step_context.inputs.values() for a in values]
        needed += list(request.step_context.recovery_inputs.values())
        originals = {}
        for raw in state.get('executions', ()):
            record = ExecutionRecord.model_validate(raw)
            if any(a.execution_id == record.request.execution_id for a in needed):
                original, _ = await verified_execution_facts(store, state, record)
                for artifact in original.artifacts:
                    originals[artifact.id] = artifact
        for artifact in needed:
            if artifact.id not in originals or originals[artifact.id] != artifact:
                raise InputAdmissionError('Input Artifact has no matching SQL original', 'input_binding_changed')
        for source, artifacts in request.step_context.inputs.items():
            namespace[source] = {a.title or a.original.filename:a.original.sha256 for a in artifacts}
        if request.step_context.recovery_inputs:
            if 'recovery' in namespace:
                raise InputAdmissionError('Recovery namespace conflicts with an approved input','input_binding_changed')
            namespace['recovery'] = {name:a.original.sha256 for name,a in request.step_context.recovery_inputs.items()}
        originals = await approved_previous_artifacts(store, state, request, step)
        previous = {name: artifact.original.sha256 for name, artifact in originals.items()}
        if previous:
            if 'previous' in namespace:
                raise InputAdmissionError('Previous-output namespace conflicts with an approved input','input_binding_changed')
            namespace['previous']=previous
    material = {'scope':view.scope.digest,'grant':grant.digest,'execution_id':request.execution_id,'language':request.language,
        'context':request.step_context.model_dump(mode='json') if request.step_context else None,
        'parameters':request.parameters,'inputs':namespace,'outputs':[o.model_dump(mode='json') for o in step.outputs]}
    return namespace, [o.filename or o.name for o in step.outputs], digest(material)


async def enforce_input_admission(executor, request, *, seal=False):
    from agent_types import InputAdmission
    from capability_authorization import approved_plan_view, verify_current_scope
    from capability_contracts import digest
    from runtime_store import scope_key
    key = scope_key(request.owner_id, request.task_id, request.run_id)
    packet = await executor.store.capability_authority(key)
    if packet is None:
        if request.capability_scope is not None or request.input_admission is not None or getattr(executor, 'require_input_policy', False):
            raise InputAdmissionError('Input admission requires SQL authority', 'input_policy_unsupported')
        return request  # Existing explicitly prepared private/direct mode; never classified as B2.
    view = await approved_plan_view(executor.store, key)
    policy = view.scope.input_policy
    if policy is None:
        if INPUT_POLICY_PROTOCOL in getattr(executor, 'input_policy_versions', ()):
            raise InputAdmissionError('Historical approval requires Plan Gate reapproval for B2', 'input_policy_unsupported')
        if request.input_admission is not None:
            raise InputAdmissionError('Request policy is absent from SQL approval', 'input_binding_changed')
        return request
    if policy.protocol not in getattr(executor, 'input_policy_versions', ()):
        raise InputAdmissionError('Consumer does not support the SQL approved policy', 'input_policy_unsupported')
    await verify_current_scope(executor.store, getattr(executor, 'resource_repository', None), request)
    namespace, outputs, intent = await admission_inputs(executor.store, request, view, executor.resource_repository,
        skill_storage=getattr(executor, 'skill_input_storage', None))
    expected = InputAdmission(policy_digest=policy.digest, code_digest=digest(request.code), input_digest=intent)
    if not seal and request.input_admission != expected:
        raise InputAdmissionError('Code, policy or input intent differs from the current SQL approval', 'input_binding_changed')
    await admit_scope_code(executor, request, view, namespace, outputs)
    return request.model_copy(update={'input_admission':expected}) if seal else request


async def admit_scope_code(executor, request, view, namespace, outputs):
    policy = view.scope.input_policy
    if policy is None:
        raise InputAdmissionError('Input policy is absent from SQL approval', 'input_policy_unsupported')
    isolated = policy.ruleset in DOCKER_INPUT_RULESETS
    if isolated and not getattr(executor, 'isolated_input_paths', False):
        raise InputAdmissionError('SQL approved input rules require isolated Docker', 'input_policy_unsupported')
    await admit_code(request, policy, namespace, outputs, isolated=isolated)


async def verify_staged_inputs(executor, request, namespace, output_dir, *, resolve_path=Path):
    """Check actual bytes after staging; the durable request remains unchanged."""
    if request.input_admission is None:
        return {}
    from capability_authorization import approved_plan_view
    from runtime_store import scope_key
    await enforce_input_admission(executor, request)
    view = await approved_plan_view(executor.store, scope_key(request.owner_id, request.task_id, request.run_id))
    expected, _, _ = await admission_inputs(executor.store, request, view, executor.resource_repository,
        skill_storage=getattr(executor, 'skill_input_storage', None))
    def flatten(values, prefix=''):
        result = {}
        for key, value in values.items():
            name = prefix + key
            if isinstance(value, dict): result.update(flatten(value, name + '/'))
            else: result[name] = value
        return result
    bound, hashes = flatten(namespace), flatten(expected)
    if set(bound) != set(hashes):
        raise InputAdmissionError('Staged input namespace differs from SQL bindings', 'input_staging_changed')
    for key, location in bound.items():
        path = resolve_path(location)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[key]:
            raise InputAdmissionError('Staged input content changed: ' + key, 'input_staging_changed')
    resolve_path(output_dir).joinpath(view.scope.input_policy.scratch_root).mkdir(parents=True, exist_ok=True)
    return hashes



def _require_ruleset_identity(request, policy):
    if policy.ruleset_sha256 == INPUT_RULESET_DIGEST:
        return
    # Backend-reviewed proofs, never supplied by the model, request or operator
    # configuration. Any enforcement edit invalidates their exact target hash.
    from execution import INPUT_RULESET_EQUIVALENCE
    proof = INPUT_RULESET_EQUIVALENCE.get(policy.ruleset_sha256)
    if (proof is None or proof['current_sha256'] != INPUT_RULESET_DIGEST
            or proof['protocol'] != policy.protocol or proof['ruleset'] != policy.ruleset
            or proof['equivalence'] != 'exact-input-enforcement/v1'):
        logging.getLogger(__name__).warning(
            'Input policy identity rejected execution=%s approved=%s current=%s',
            getattr(request,'execution_id',None),policy.ruleset_sha256,INPUT_RULESET_DIGEST)
        raise InputAdmissionError('Approved execution contract differs from this consumer', 'input_policy_unsupported')
    logging.getLogger(__name__).warning(
        'Input policy equivalence verified execution=%s approved=%s current=%s proof=%s; original SQL policy retained',
        getattr(request,'execution_id',None),policy.ruleset_sha256,INPUT_RULESET_DIGEST,proof['equivalence'])
