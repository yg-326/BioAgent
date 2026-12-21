"""Evidence-driven, bounded output repair; correction never grants execution permission."""
from __future__ import annotations

import hashlib
import json
from contextvars import ContextVar
from copy import deepcopy
from itertools import count

from pydantic import ValidationError

planner_observer = ContextVar("planner_output_observer", default=None)
planner_repair_budget = ContextVar("planner_repair_budget", default=None)
user_requested_planning = ContextVar("user_requested_planning", default=False)


def is_planner_recovery(payload):
    return payload.get('recovery_origin') == 'planner' or payload.get('reason_code') == 'planner_output_invalid'


def preserved_planner_retry(state):
    """Retain consumed correction facts when invalidating a planning projection."""
    return {k: deepcopy(v) for k, v in state.get('planner_retry', {}).items() if k == 'repair_budget'}


def planner_revision_kind(state, payload):
    """A retry inherits the original request, not the UI card's generic kind."""
    retry = state.get('planner_retry') or {}
    original = (retry.get('pending') or {}).get('payload') or {}
    if (retry.get('reply') or {}).get('revision_mode') == 'global':
        return 'user'
    if original.get('revision_kind') in {'user','exception'}:
        return original['revision_kind']
    if retry.get('constraint_feedback') or retry.get('revision_scope_evidence'):
        return 'exception'
    if retry.get('pending'):
        return 'user'  # A failed user revision retains its original step/global intent.
    return payload.get('revision_kind', 'exception')


def planner_revision_issues(state, payload):
    retry = state.get('planner_retry') or {}
    original = (retry.get('pending') or {}).get('payload') or {}
    return (original.get('revision_issues') or (retry.get('constraint_feedback') or {}).get('issues')
            or payload.get('failure', {}).get('issues') or payload.get('diagnostics', {}).get('issues') or [])


def planning_failure(error=None, *, diagnostics=None, feedback=None):
    """Keep the business failure separate from why automatic correction stopped."""
    from capability_contracts import CapabilityConflict
    from environment_contracts import EnvironmentError
    from execution_evidence import exception_chain
    from output import StructuredOutputError
    from runtime_store import BudgetExhausted
    diagnostics, feedback = diagnostics or {}, feedback or {}
    def sources(value):
        for source in exception_chain(value, classification=True):
            yield source
            if isinstance(source, BaseExceptionGroup):
                for child in source.exceptions:
                    yield from sources(child)
    chain = list(sources(error)) if error is not None else []
    # A current parser failure is not the older semantic conflict in feedback.
    if diagnostics.get('schema_errors') or diagnostics.get('parser_error'):
        return {'code':'planner_output_invalid', 'message':str(error) if error else diagnostics.get('reason', ''),
                'issues':list(diagnostics.get('issues') or diagnostics.get('schema_errors') or [])}
    issues = diagnostics.get('issues') or feedback.get('issues') or []
    if not isinstance(issues, (list, tuple)):
        issues = []
    for source in reversed(chain):
        if isinstance(source, EnvironmentError):
            return {'code': source.public_code, 'message': str(source),
                    'failure': source.failure.model_dump(mode='json'), 'issues': list(issues)}
        if isinstance(source, CapabilityConflict):
            codes = [item.get('code') for item in source.conflicts]
            return {'code': next((c for c in codes if c), 'capability_conflict'),
                    'message': str(source), 'issues': getattr(source, 'issues', issues)}
        if isinstance(source, BudgetExhausted):
            return {'code': 'budget_exhausted', 'message': str(source), 'issues': list(issues)}
        if isinstance(source, (StructuredOutputError, ValidationError, json.JSONDecodeError)):
            return {'code': 'planner_output_invalid', 'message': str(source),
                    'issues': getattr(source, 'diagnostics', {}).get('issues', [])}
    # Historical handoffs retained structured issues even when their wrapper lost the type.
    codes = [item.get('code') for item in issues if isinstance(item, dict)]
    code = next((c for c in codes if c and ('conflict' in c or 'binding' in c)), None)
    failure = feedback.get('failure') or diagnostics.get('failure')
    if code is None and isinstance(failure, dict) and failure.get('kind'):
        code = 'environment_' + failure['kind']
    if code is None:
        code = ('planner_output_invalid' if any(isinstance(e, StructuredOutputError) for e in chain)
                or diagnostics.get('reason') in {'invalid_output', 'truncated', 'invalid_json', 'schema_validation_failed'}
                else 'plan_validation_failed')
    return {'code': code, 'message': str(error) if error else feedback.get('reason') or diagnostics.get('validation_error', ''),
            'issues': list(issues), **({'failure': failure} if failure else {})}


def recovery_pending_view(state, pending):
    """Read-only compatibility projection; retain the persisted decision identity."""
    if not pending or pending.get('kind') != 'recovery':
        return pending
    view = deepcopy(pending)
    payload = view['payload']
    if state.get('plan') and not payload.get('plan'):
        payload['plan'] = deepcopy(state['plan'])
    if not is_planner_recovery(payload):
        return view
    payload['recovery_origin'] = 'planner'
    retry = state.get('planner_retry') or {}
    diagnostics = payload.get('diagnostics') or {}
    failure = payload.get('failure') or planning_failure(diagnostics=diagnostics, feedback=retry.get('constraint_feedback'))
    payload['failure'] = failure
    payload['reason_code'] = failure['code']
    payload['selection'] = deepcopy({k: state.get(k) for k in
        ('capability_ids', 'capability_choices', 'capability_selection', 'binding_revision')})
    if not payload.get('automatic_repair'):
        automatic = diagnostics.get('automatic_repair') or {}
        payload['automatic_repair'] = {**automatic, 'reason': automatic.get('reason') or (
            diagnostics.get('reason') if diagnostics.get('reason') == 'planner_repair_budget_unavailable_or_exhausted'
            else (retry.get('repair_budget') or {}).get('reason')), 'budget': deepcopy(retry.get('repair_budget'))}
    payload['evidence_artifact_ids'] = list(dict.fromkeys([
        *payload.get('evidence_artifact_ids', []),
        *[a['id'] for a in state.get('artifacts', []) if a.get('original', {}).get('filename', '').startswith(('planner-', 'plan-constraint-'))],
        *[x for x in (payload.get('response_artifact_id'), diagnostics.get('exception_artifact_id'),
                     (retry.get('constraint_feedback') or {}).get('exception_artifact_id')) if x]]))
    payload['evidence_artifacts'] = [deepcopy(a) for a in state.get('artifacts', [])
                                   if a['id'] in payload['evidence_artifact_ids']]
    # A user-authored revision/request does not replenish automatic correction allowance.
    if 'revise' in view['options'] and 'other' not in view['options']:
        view['options'].insert(view['options'].index('revise') + 1, 'other')
    return view


class PlannerRepairBudget:
    """One ceiling shared by format and semantic correction, independent of Token budgets."""
    def __init__(self, maximum):
        self.maximum = maximum
        self.attempts = 0
        self.errors = {}
        self.reason = None

    def reserve(self, signature):
        if self.attempts >= self.maximum:
            self.reason = 'planner_repair_limit'
            return False
        if self.errors.get(signature, 0) >= 2:
            self.reason = 'planner_no_progress'
            return False
        self.attempts += 1
        self.errors[signature] = self.errors.get(signature, 0) + 1
        return True

    def snapshot(self):
        return {'maximum': self.maximum, 'attempts': self.attempts,
                'errors': dict(self.errors), 'reason': self.reason}

    @classmethod
    def restore(cls, value, maximum):
        """A continuation may lower the ceiling, never obtain a fresh allowance."""
        if (not isinstance(value, dict) or type(value.get('maximum')) is not int
                or type(value.get('attempts')) is not int or value['maximum'] < 0 or value['attempts'] < 0
                or not isinstance(value.get('errors'), dict)
                or any(not isinstance(k, str) or type(v) is not int or v < 0 for k,v in value['errors'].items())):
            raise ValueError('Planner repair budget evidence is unavailable or invalid')
        result = cls(min(maximum, value['maximum']))
        result.attempts, result.errors, result.reason = value['attempts'], dict(value['errors']), value.get('reason')
        return result


def output_error_signature(error, schema):
    """Ignore provider prose, rejected values and SDK duplication for repeated field errors."""
    diagnostics = getattr(error, 'diagnostics', {}) or {}
    source = error if isinstance(error, ValidationError) else getattr(error, '__cause__', None)
    if isinstance(source, ValidationError):
        errors = [(e['type'], list(e['loc']))
                  for e in source.errors(include_input=False)]
    else:
        errors = {'reason': diagnostics.get('reason'), 'field_path': diagnostics.get('field_path'),
                  'schema_errors': [(e.get('code'), e.get('field_path')) for e in diagnostics.get('schema_errors', ())]}
    return digest({'schema': schema.__name__, 'errors': errors})


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


async def reserve_correction(kind, original, failure, maximum=2):
    from run_budget import _scope
    scope = _scope.get()
    if scope is None:
        return True
    operation = digest({'kind': kind, 'input': original, 'node': scope.state.get('last_node')})
    return await scope.store.reserve_automatic_repair(scope.key, operation, digest(failure), maximum)


async def retry_read_only(call, *, kind, identity, maximum=2):
    """Retry explicitly selected read-only/idempotent nodes; never dispatch code."""
    import asyncio

    from model_control import ModelCallTimeout
    for attempt in range(maximum + 1):
        try:
            return await call()
        except (OSError, TimeoutError, ModelCallTimeout) as error:
            from execution_evidence import exception_chain
            if any(getattr(source, 'model_call_finalization', None)
                   for source in exception_chain(error, classification=True)):
                raise
            if (isinstance(error, (PermissionError, FileNotFoundError)) or attempt >= maximum
                    or not await reserve_correction(kind, identity, {'type': type(error).__name__, 'attempt': attempt}, maximum)):
                raise
            await asyncio.sleep(min(0.1 * 2 ** attempt, 1))


async def repair_model_output(chain, inputs, *, role, schema, messages=None, timeout=None,
                              validate=None, max_retries_override=None, max_repairs=None):
    """Correct invalid output with bounded retries and original scientific constraints."""
    from output import StructuredOutputError, structured_payload
    from run_budget import _scope, invoke_model

    scope = _scope.get()
    maximum = max_repairs if max_repairs is not None else (scope.limits.max_automatic_repairs if scope else 2)
    planner_budget = planner_repair_budget.get() if role == 'planner' else None
    if role == 'planner' and planner_budget is None:
        planner_budget = PlannerRepairBudget(maximum)
    operation = digest({'role': role, 'schema': schema.__name__, 'inputs': inputs,
                        'node': scope.state.get('last_node') if scope else None})
    current = deepcopy(inputs)
    seen = set()
    for attempt in count():
        observed = False
        try:
            template = getattr(chain, 'first', None)
            actual_messages = template.invoke(current).to_messages() if hasattr(template, 'format_messages') else messages
            raw = await invoke_model(chain, current, role=role, messages=actual_messages, timeout=timeout,
                                     max_retries_override=max_retries_override)
            observer = planner_observer.get() if role == 'planner' else None
            if observer is not None:
                await observer(raw)
                observed = True
            if isinstance(raw, dict) and 'raw' in raw:
                parsed, usage = structured_payload(raw, schema=schema)
            else:
                parsed, usage = raw, {}
            result = schema.model_validate(parsed)
            if validate:
                validate(result)
            return result, usage
        except (StructuredOutputError, ValidationError, InvalidModelReference) as error:
            raw_response = getattr(error, 'raw_response', None)
            observer = planner_observer.get() if role == 'planner' else None
            if observer is not None and not observed and raw_response is not None:
                await observer(raw_response)
            diagnostics = getattr(error, 'diagnostics', None) or str(error)
            signature = digest({'error': diagnostics, 'response': raw_response})
            if role == 'planner':
                if user_requested_planning.get():
                    raise  # One explicit user request, with no automatic correction charge or refill.
                if not planner_budget.reserve(output_error_signature(error, schema)):
                    if hasattr(error, 'diagnostics'):
                        error.diagnostics['automatic_repair'] = {
                            'reason': planner_budget.reason, 'repairs': planner_budget.attempts,
                            'maximum': planner_budget.maximum, 'same_error_maximum': 2}
                    raise
            else:
                if attempt >= maximum or signature in seen:
                    raise
                seen.add(signature)
                if scope and not await scope.store.reserve_automatic_repair(scope.key, operation, signature, maximum):
                    raise
            from model_context import rejected_value, repair_packet
            feedback = {'instruction': 'Correct only the invalid output using this Schema and validation feedback. '
                        'Preserve the original task, scientific methods, parameters, inputs and resource scope. '
                        'Return one complete valid value. Do not invent missing facts or execute anything.',
                        'schema': schema.model_json_schema(), 'diagnostics': diagnostics,
                        'rejected_response': rejected_value(raw_response) if role == 'planner' else raw_response}
            if role == 'planner':
                feedback.pop('schema')
                feedback['schema_name'] = schema.__name__
                feedback['schema_contract'] = 'Use the structured-output function schema already supplied with this call.'
            current = deepcopy(inputs)
            key = 'packet' if 'packet' in current else 'payload'
            original = current.get(key, '')
            try:
                packet = json.loads(original)
            except (ValueError, TypeError):
                packet = {'original_input': original}
            if not isinstance(packet, dict):
                packet = {'original_input': packet}
            if role == 'planner':
                packet = repair_packet(packet)
            current[key] = json.dumps({**packet, 'automatic_output_repair': feedback}, ensure_ascii=False, default=str)


class InvalidModelReference(ValueError):
    """A model selected an ID outside the supplied immutable candidate set."""


def safe_result_continuation(code):
    """Certify a tiny read/print-only Python program over validated saved values."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    allowed = (ast.Module, ast.Expr, ast.Assign, ast.Name, ast.Load, ast.Store, ast.Subscript,
               ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Call, ast.keyword, ast.Slice)
    assigned = set()
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            return False
        if isinstance(node, ast.Assign):
            if any(not isinstance(target, ast.Name) or target.id in {'print', 'len', '_bioagent_recovery_inputs'}
                   for target in node.targets):
                return False
            assigned.update(target.id for target in node.targets)
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in {'print', 'len'}):
            return False
    return bool(tree.body) and all(node.id in assigned | {'print', 'len', '_bioagent_recovery_inputs'}
                                   for node in ast.walk(tree) if isinstance(node, ast.Name))
