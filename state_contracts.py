"""Phase-specific State diagnostics, independent of graph scheduling and IO.

No defaults for identity, approval, resources or receipts. The only automatic
repair is an explicit warning about an unreadable warning list. It is not a
successful empty result, and never starts another execution attempt.
"""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from pydantic import ValidationError

from agent_types import (
    AgentState,
    CodeDecision,
    ContextQuery,
    ExecutionRecord,
    PendingDecision,
    ReviewSelection,
    RunArtifact,
    RunRequest,
    RunResult,
    StepProgress,
    TaskPlan,
)
from memory_types import MemoryReadReceipt
from resources import ConcurrentUpdate, UserContext

SCHEMA_VERSION = 1
CORE = frozenset({'owner_id', 'request', 'messages', 'trace', 'warnings', 'executions', 'artifacts',
    'status', 'started_at', 'event_sequence', 'usage', 'generations', 'execution_count', 'reviews', 'protocol_errors'})
PLAN_CONSUMERS = frozenset({'plan_gate', 'dependency_prepare', 'select_step', 'context_prepare',
    'context_query', 'context_answer', 'generate', 'code_gate', 'execute', 'step_check', 'step_review',
    'step_commit', 'review', 'final_gate', 'format_result', 'recovery_diagnose', 'public_plan_revision'})
ACTIVE_CONSUMERS = frozenset({'code_gate', 'execute', 'step_check', 'step_review', 'step_commit', 'recovery_diagnose', 'public_plan_revision'})
KNOWN_PROTOCOLS = {'context_protocol': 'step-scoped-v1', 'capability_protocol': 'documents-v1',
                   'execution_protocol': 'step-sessions-v1'}
FIELD_TYPES = get_type_hints(AgentState)


@dataclass(frozen=True)
class StateIssue:
    field_path: str
    code: str
    expected: str
    actual: str
    repairable: bool = False

    def as_dict(self):
        return asdict(self)


class StateContractError(ConcurrentUpdate):
    public_code = 'state_contract_invalid'

    def __init__(self, issues):
        self.issues = tuple(issues)
        super().__init__('State contract invalid: ' + '; '.join(
            f'{i.field_path}: {i.code} (expected {i.expected}; {i.actual})' for i in self.issues[:8]))

    def diagnostics(self):
        return [issue.as_dict() for issue in self.issues]


def _matches(value, annotation):
    if annotation is Any:
        return True
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, UnionType):
        return any(_matches(value, part) for part in args)
    if origin is list:
        return type(value) is list and all(_matches(v, args[0]) for v in value)
    if origin is dict:
        return type(value) is dict and all(_matches(k, args[0]) and _matches(v, args[1]) for k, v in value.items())
    if annotation in (str, int, bool, float, type(None)):
        return type(value) is annotation
    return isinstance(value, annotation)


def check_state(state, *, node=None, phase='entry'):
    """Return diagnostics only. Missing stage outputs are not automatically errors."""
    issues = []
    if not isinstance(state, dict):
        return (StateIssue('$', 'wrong_type', 'State dictionary', type(state).__name__),)

    def add(path, code, expected, value=None, *, missing=False, repairable=False):
        issues.append(StateIssue(path, code, expected,
            'Missing' if missing else 'Null' if value is None else type(value).__name__, repairable))

    for name in sorted(CORE - state.keys()):
        add(name, 'missing_field', 'required core field', missing=True)
    modern = 'state_schema_version' in state
    if modern and (type(state['state_schema_version']) is not int or state['state_schema_version'] != SCHEMA_VERSION):
        add('state_schema_version', 'unsupported_version', 'integer 1', state['state_schema_version'])
    if modern:
        for name in ('terminal', 'preflight'):
            if name not in state:
                add(name, 'missing_field', 'explicit boolean in schema v1', missing=True)
    for name, value in state.items():
        if name not in FIELD_TYPES:
            continue  # SQL recovery metadata is not a graph State field.
        if name in KNOWN_PROTOCOLS and not modern and value is None:
            continue  # Existing explicit old execution/context compatibility.
        if not _matches(value, FIELD_TYPES[name]):
            add(name, 'wrong_type', str(FIELD_TYPES[name]), value, repairable=name == 'warnings')
    for name, protocol in KNOWN_PROTOCOLS.items():
        if modern and name not in state:
            add(name, 'missing_protocol', protocol, missing=True)
        elif name in state and state[name] not in (protocol, None):
            add(name, 'unsupported_protocol', protocol, state[name])
    request = None

    def model(path, value, cls):
        try:
            # State is JSON-shaped except messages. JSON strict validation keeps
            # stored tuple arrays legal without coercing strings into approval,
            # version, attempt or identity values. Never dump back into State.
            return cls.model_validate_json(json.dumps(value), strict=True)
        except ValidationError as error:
            count_errors = [item for item in error.errors() if item['loc'] in {('repairs',), ('reviews',)}] if cls is StepProgress else []
            if count_errors:
                for item in count_errors:
                    add(path + '.' + item['loc'][0], item['type'], 'nonnegative integer count', item.get('input'))
            else:
                add(path, 'invalid_structure', cls.__name__, value)
            return None
        except (ValueError, TypeError):
            add(path, 'invalid_structure', cls.__name__, value)
            return None

    if isinstance(state.get('request'), dict):
        missing_identity = {'task_id', 'run_id'} - state['request'].keys()
        for name in sorted(missing_identity):
            add('request.' + name, 'missing_field', 'original run identity', missing=True)
        if not missing_identity:
            request = model('request', state['request'], RunRequest)
    if isinstance(state.get('owner_id'), str):
        model('owner_id', {'user_id': state['owner_id']}, UserContext)
    if 'memory_read' in state:
        model('memory_read', state['memory_read'], MemoryReadReceipt)
    if isinstance(state.get('started_at'), str):
        try:
            datetime.fromisoformat(state['started_at'])
        except ValueError:
            add('started_at', 'invalid_time', 'ISO timestamp', state['started_at'])
    if not isinstance(state.get('status'), str) or state['status'] not in {
            'running', 'complete', 'partial', 'failed', 'cancelled', 'blocked'}:
        add('status', 'invalid_status', 'known workflow status', state.get('status'))
    for name in ('event_sequence', 'generations', 'execution_count', 'reviews', 'protocol_errors', 'working_revision', 'context_query_count'):
        if type(state.get(name)) is int and state[name] < 0:
            add(name, 'out_of_range', 'nonnegative integer', state[name])
    if isinstance(state.get('usage'), dict) and any(type(v) is not int or v < 0 for v in state['usage'].values()):
        add('usage', 'invalid_usage', 'nonnegative integer counts', state['usage'])
    if isinstance(state.get('trace'), list):
        ids = []
        for index, item in enumerate(state['trace']):
            if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in ('id', 'type', 'content')):
                add(f'trace.{index}', 'invalid_structure', 'backend message id/type/content', item)
            else:
                ids.append(item['id'])
        if len(ids) != len(set(ids)):
            add('trace', 'duplicate_id', 'unique trace IDs', state['trace'])
    records = []
    for name, cls in (('executions', ExecutionRecord), ('artifacts', RunArtifact)):
        if not isinstance(state.get(name), list):
            continue
        for index, value in enumerate(state[name]):
            parsed = model(f'{name}.{index}', value, cls)
            if parsed is None:
                continue
            obj = parsed.request if name == 'executions' else parsed
            if request and (obj.owner_id, obj.task_id, obj.run_id) != (state.get('owner_id'), request.task_id, request.run_id):
                add(f'{name}.{index}', 'identity_mismatch', 'this authenticated run', value)
            if name == 'executions':
                records.append(parsed)
                if parsed.request.execution_id != parsed.result.execution_id:
                    add(f'{name}.{index}', 'receipt_mismatch', 'matching request/result ID', value)
    if len({r.request.execution_id for r in records}) != len(records):
        add('executions', 'duplicate_id', 'unique execution IDs', state.get('executions'))
    plan = None
    if 'plan' in state:
        plan = model('plan', state['plan'], TaskPlan)
    pending = model('pending_decision', state['pending_decision'], PendingDecision) if state.get('pending_decision') is not None else None
    from recovery_policy import is_planner_recovery
    planner_recovery = (pending is not None and pending.kind == 'recovery' and
        is_planner_recovery(pending.payload))
    legal_planner_recovery = (planner_recovery and pending.plan_revision == 0 and
        pending.step_id is None and pending.execution_id is None and
        state.get('decision_next') == 'await_decision' and
        pending.options in {('continue', 'stop'), ('continue', 'revise', 'stop'),
                            ('continue', 'revise', 'other', 'stop'), ('revise', 'other', 'stop')} and bool(pending.id) and bool(pending.fingerprint))
    legal_know_how_review = (pending is not None and pending.kind == "rag_documents"
        and pending.payload.get("reason_code") == "know_how_supplement"
        and pending.payload.get("consumer") == "planner" and pending.plan_revision == 0
        and pending.step_id is None and pending.execution_id is None
        and state.get("decision_next") == "await_decision" and bool(pending.id) and bool(pending.fingerprint))
    needs_plan = (request and request.mode != 'answer' and (node in PLAN_CONSUMERS or (phase == 'exit' and node == 'plan'))) or node == 'public_plan_revision'
    recovery_boundary = (node == 'plan' and phase == 'exit') or (node == 'await_decision' and phase == 'entry')
    if ('plan' not in state and planner_recovery and recovery_boundary and not legal_planner_recovery):
        add('pending_decision', 'invalid_planner_recovery', 'pre-plan recovery for this boundary', state['pending_decision'])
    if (needs_plan and 'plan' not in state and state.get('status') == 'running' and
            not (node == 'plan' and phase == 'exit' and (legal_planner_recovery or legal_know_how_review))):
        add('plan', 'missing_field', 'plan at this consumer', missing=True)
    scope_evidence = (state.get('planner_retry') or {}).get('revision_scope_evidence')
    if scope_evidence is not None:
        from planning import fingerprint
        if (not isinstance(scope_evidence,dict) or not isinstance(scope_evidence.get('targets'),list)
                or not scope_evidence['targets'] or any(not isinstance(i,str) for i in scope_evidence['targets'])
                or len(set(scope_evidence['targets']))!=len(scope_evidence['targets'])
                or plan is None or set(scope_evidence['targets'])-{step.id for step in plan.draft.steps}
                or scope_evidence.get('plan_digest')!=fingerprint(plan.draft)):
            add('planner_retry.revision_scope_evidence','invalid_revision_scope','current plan digest and exact step IDs',scope_evidence)
    if plan is not None:
        steps = state.get('steps')
        if not isinstance(steps, dict) or set(steps) != {s.id for s in plan.draft.steps}:
            add('steps', 'plan_progress_mismatch', 'exact plan step IDs', steps)
        else:
            for key, value in steps.items():
                if modern and isinstance(value, dict):
                    for name in sorted(StepProgress.model_fields.keys() - value.keys()):
                        add('steps.' + key + '.' + name, 'missing_field', 'original serialized step progress', missing=True)
                item = model('steps.' + key, value, StepProgress)
                if item and item.step_id != key:
                    add('steps.' + key, 'step_identity_mismatch', key, value)
                if item and not set(item.execution_ids) <= {r.request.execution_id for r in records}:
                    add('steps.' + key + '.execution_ids', 'missing_receipt', 'existing original receipts', value)
        if plan.binding_revision != state.get('binding_revision'):
            add('binding_revision', 'binding_mismatch', 'plan binding revision', state.get('binding_revision'))
        if isinstance(state.get('step_id'), str) and state['step_id'] not in {s.id for s in plan.draft.steps}:
            add('step_id', 'unknown_step', 'plan step', state['step_id'])
    _check_capability_projection(state, request, plan, model, add)
    _check_extension_state(state, plan, model, add, node=node, phase=phase)
    if phase == 'entry' and node in ACTIVE_CONSUMERS and state.get('status') == 'running':
        if plan is not None and (not plan.approved or plan.approval_actor is None):
            add('plan.approved', 'approval_missing', 'original plan approval and actor', state.get('plan'))
        if state.get('step_id') is None:
            add('step_id', 'missing_active_step', 'current step ID', state.get('step_id'))
    if phase == 'entry' and node in {'code_gate', 'execute'}:
        decision = model('decision', state.get('decision'), CodeDecision)
        if node == 'execute' and decision is not None:
            from planning import fingerprint
            if not state.get('approved_code') or state.get('approved_code') != fingerprint(state.get('decision')):
                add('approved_code', 'approval_mismatch', 'original approved code fingerprint', state.get('approved_code'))
    if phase == 'entry' and node == 'public_plan_revision':
        decision = model('decision', state.get('decision'), CodeDecision)
        if decision is not None and decision.kind != 'plan_revision':
            add('decision', 'wrong_control_command', 'plan_revision command', state.get('decision'))
    for name, cls in (('pending_decision', PendingDecision), ('review_selection', ReviewSelection)):
        if state.get(name) is not None:
            model(name, state[name], cls)
    if node == 'await_decision' and phase == 'entry' and state.get('pending_decision') is None:
        add('pending_decision', 'missing_decision', 'original pending decision', state.get('pending_decision'))
    if node == 'context_answer' and phase == 'entry':
        model('context_query', state.get('context_query'), ContextQuery)
    if node == 'format_result' and phase == 'entry' and 'format_feedback' not in state:
        add('format_feedback', 'missing_field', 'explicit formatting request (empty allowed)', missing=True)
    if node in {'step_check', 'step_review', 'final_gate'} and phase == 'entry' and 'review_selection' not in state:
        add('review_selection', 'missing_field', 'original review selection', missing=True)
    if node == 'persist' or state.get('terminal'):
        result = model('result', state.get('result'), RunResult)
        if result:
            from result_projection import validate_result_source
            try:
                validate_result_source(state, result)
            except ConcurrentUpdate:
                add('result', 'result_contract_invalid', 'original source protocol and consistent terminal facts', 'invalid')
        if result and request:
            if (result.owner_id, result.task_id, result.run_id, result.mode) != (
                    state.get('owner_id'), request.task_id, request.run_id, request.mode):
                add('result', 'identity_mismatch', 'this authenticated run and mode', state.get('result'))
            steps = state.get('steps', {})
            if (result.plan != plan or not isinstance(steps, dict) or {s.step_id: s for s in result.steps} != {
                    key: model('steps.' + key, value, StepProgress) for key, value in steps.items()}):
                add('result', 'projection_mismatch', 'the same plan and step progress', state.get('result'))
            if result.status != state.get('status'):
                add('result.status', 'status_mismatch', 'the same workflow status', result.status)
    return tuple(issues)


def _check_extension_state(state, plan, model, add, *, node=None, phase='entry'):
    """Validate serialized projections; SQL/Registry still own live authority."""
    from capability_contracts import ResourceRef
    from external_authorization import ExternalSchemaReview, ExternalToolEvidence
    from external_discovery import DiscoveryHistoryEntry, ExternalCandidate, ExternalGrantRef
    from skill_types import OperationSkillReference, SkillActivation
    catalog = state.get('external_candidates', {})
    if isinstance(catalog, dict):
        for handle, raw in catalog.items():
            if not isinstance(handle, str):
                continue  # The existing top-level field checker reports this.
            candidate = model('external_candidates.' + handle, raw, ExternalCandidate)
            if candidate is not None and candidate.handle != handle:
                add('external_candidates.' + handle, 'candidate_identity_mismatch', 'original exact candidate handle', raw)
    history = state.get('external_discovery_history', ())
    if isinstance(history, list):
        for index, raw in enumerate(history):
            model('external_discovery_history.' + str(index), raw, DiscoveryHistoryEntry)
    for field, cls in (('external_step_grants', ExternalGrantRef), ('external_step_resources', ResourceRef)):
        values = state.get(field, {})
        if not isinstance(values, dict):
            continue
        for step_id, raw in values.items():
            if not isinstance(step_id, str):
                continue
            rows = raw if field == 'external_step_resources' and isinstance(raw, list) else [raw]
            for index, value in enumerate(rows):
                ref = model(field + '.' + step_id + '.' + str(index), value, cls)
                if ref is not None and cls is ResourceRef and ref.owner_id not in {state.get('owner_id'), '@system'}:
                    add(field + '.' + step_id, 'foreign_resource', 'this owner or system resource', value)
    if plan is not None and plan.approved and phase == 'entry' and node in {
            'generate', 'context_prepare', 'context_query', 'code_gate', 'execute'}:
        active = next((s for s in plan.draft.steps if s.id == state.get('step_id')), None)
        scope = state.get('final_capability_scope')
        if active is not None and active.external_use is not None and isinstance(scope, dict):
            current = next((g for g in scope.get('grants', ()) if isinstance(g, dict) and g.get('step_id') == active.id), None)
            if current is not None:
                grants = state.get('external_step_grants')
                refs = state.get('external_step_resources')
                if not isinstance(grants, dict) or grants.get(active.id) != current.get('external_grant'):
                    add('external_step_grants.' + active.id, 'external_projection_mismatch', 'current approved external grant', grants)
                actual = refs.get(active.id, []) if isinstance(refs, dict) else []
                expected = current.get('external_refs', [])
                try:
                    same_refs = sorted(ResourceRef.model_validate(r).digest for r in actual) == sorted(
                        ResourceRef.model_validate(r).digest for r in expected)
                except (ValidationError, TypeError, ValueError):
                    same_refs = False  # The field-level checks above retain the invalid evidence.
                if not same_refs:
                    add('external_step_resources.' + active.id, 'external_projection_mismatch', 'current exact external references', refs)
    activations = {}
    skills = state.get('operation_skills', {})
    if isinstance(skills, dict):
        for role, entries in skills.items():
            if not isinstance(role, str):
                continue
            if role not in {'planner', 'main'}:
                add('operation_skills.' + role, 'invalid_role', 'planner or main', entries)
            if not isinstance(entries, dict):
                continue
            for name, raw in entries.items():
                if not isinstance(name, str):
                    continue
                path = 'operation_skills.' + role + '.' + name
                activation = model(path, raw, SkillActivation)
                if activation is None:
                    continue
                if (activation.owner_id != '@system' or activation.revision < 1 or activation.package.name != name
                        or activation.package.tool_refs or activation.package.environment_ids or activation.package.plan_template
                        or activation.tool_revisions):
                    add(path, 'operation_skill_identity_mismatch', 'instruction-only pinned system Skill', raw)
                if role == 'planner':
                    activations[name] = activation
    references = state.get('operation_skill_references', {})
    if isinstance(references, dict):
        for key, raw in references.items():
            if not isinstance(key, str):
                continue
            path = 'operation_skill_references.' + key
            reference = model(path, raw, OperationSkillReference)
            if reference is None:
                continue
            name, _, relative = key.partition('/')
            activation = activations.get(name)
            if (activation is None or relative not in activation.package.files or relative == 'SKILL.md'
                    or (reference.source.skill_id, reference.source.revision, reference.source.relative_path)
                    != (activation.resource_id, activation.revision, relative)):
                add(path, 'skill_reference_identity_mismatch', 'declared file of the pinned operation Skill', raw)
    # Old history may retain removed-step entries. They are typed above but are
    # never made current authority or required to exist in the revised plan.
    reviews = state.get('external_schema_reviews', {})
    if isinstance(reviews, dict):
        for sid, raw in reviews.items():
            if isinstance(sid, str):
                model('external_schema_reviews.' + sid, raw, ExternalSchemaReview)
    evidence = state.get('external_tool_evidence', {})
    if isinstance(evidence, dict):
        for handle, rows in evidence.items():
            if not isinstance(handle, str):
                continue
            if not isinstance(rows, list):
                add('external_tool_evidence.' + handle, 'wrong_type', 'observed Tool schema list', rows)
                continue
            for index, raw in enumerate(rows):
                model('external_tool_evidence.' + handle + '.' + str(index), raw, ExternalToolEvidence)
    origin = state.get('external_revision_origin')
    if isinstance(origin, dict) and origin:
        prior = model('external_revision_origin.plan', origin.get('plan'), TaskPlan)
        if prior is not None:
            rows = origin.get('steps')
            if not isinstance(rows, dict) or set(rows) != {s.id for s in prior.draft.steps}:
                add('external_revision_origin.steps', 'plan_progress_mismatch', 'original plan steps', rows)
            else:
                for sid, raw in rows.items():
                    model('external_revision_origin.steps.' + sid, raw, StepProgress)


def _check_capability_projection(state, request, plan, model, add):
    """Check snapshot consistency only. SQL/Registry still verify live authority."""
    from capability_contracts import (
        PROTOCOL,
        CapabilityApprovalRef,
        FinalCapabilityScope,
        PreparedReceipt,
        digest,
    )
    protocol = state.get('resource_contract_protocol')
    has_scope = 'final_capability_scope' in state
    has_reference = 'capability_scope_ref' in state
    if 'resource_contract_protocol' in state and protocol != PROTOCOL:
        add('resource_contract_protocol', 'unsupported_protocol', PROTOCOL, protocol)
    if protocol is None and (has_scope or has_reference):
        add('resource_contract_protocol', 'missing_protocol', PROTOCOL, missing=True)
    scope = model('final_capability_scope', state['final_capability_scope'], FinalCapabilityScope) if has_scope else None
    if protocol == PROTOCOL and plan is not None and plan.approved and not has_scope:
        add('final_capability_scope', 'missing_scope', 'final approved scope', missing=True)
    reference = None
    if has_reference and state['capability_scope_ref'] is not None:
        reference = model('capability_scope_ref', state['capability_scope_ref'], CapabilityApprovalRef)
        if not has_scope:
            add('final_capability_scope', 'missing_scope', 'scope for approval reference', missing=True)
    if scope is not None:
        if not has_reference:
            add('capability_scope_ref', 'missing_reference', 'SQL reference or explicit ephemeral None', missing=True)
        if request and (scope.owner_id, scope.task_id, scope.run_id) != (
                state.get('owner_id'), request.task_id, request.run_id):
            add('final_capability_scope', 'identity_mismatch', 'this run', state['final_capability_scope'])
        if reference and reference.digest != scope.digest:
            add('capability_scope_ref.digest', 'scope_digest_mismatch', 'exact scope digest', reference.digest)
        grants = {g.step_id: g for g in scope.grants}
        refs = {r.id: r for r in scope.resources}
        if len(grants) != len(scope.grants) or len(refs) != len(scope.resources) or any(
                refs.get(r.id) != r for g in scope.grants for r in g.references):
            add('final_capability_scope.grants', 'scope_grant_mismatch', 'unique grants within scope', state['final_capability_scope'])
        # An older scope may remain as history while a revised plan is unapproved.
        if plan is not None and plan.approved and (
                (scope.plan_revision, scope.binding_revision, scope.plan_digest) !=
                (plan.revision, plan.binding_revision, digest(plan.draft)) or
                set(grants) != {s.id for s in plan.draft.steps}):
            add('final_capability_scope', 'plan_scope_mismatch', 'same approved plan/revisions/step IDs', state['final_capability_scope'])
    receipt = None
    if state.get('prepared_capability_receipt'):
        receipt = model('prepared_capability_receipt', state['prepared_capability_receipt'], PreparedReceipt)
    if receipt is not None and request:
        if (receipt.owner_id, receipt.task_id, receipt.run_id) != (state.get('owner_id'), request.task_id, request.run_id):
            add('prepared_capability_receipt', 'identity_mismatch', 'this run', state['prepared_capability_receipt'])
        if scope is not None and plan is not None and plan.approved and scope.prepared != receipt:
            add('prepared_capability_receipt', 'scope_receipt_mismatch', 'receipt in approved scope', state['prepared_capability_receipt'])


def require_state(state, **profile):
    issues = check_state(state, **profile)
    fatal = tuple(i for i in issues if not i.repairable)
    if fatal:
        raise StateContractError(fatal)
    return issues


def repair_diagnostics(state, issues):
    """One explicit diagnostic repair, not an execution/Planner Repair loop."""
    if any(not issue.repairable for issue in issues):
        raise StateContractError(issues)
    if not issues:
        return state
    if any(issue.field_path != 'warnings' for issue in issues):
        raise StateContractError(issues)
    repaired = deepcopy(state)
    repaired['warnings'] = ['State diagnostic: warnings had an invalid type; the original warning list '
        'is unavailable and has not been reconstructed. See the original checkpoint.']
    return repaired
