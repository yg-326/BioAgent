"""Pure result construction and selection. No IO, mutation, cache or stored view.

Runtime/ArtifactManager retain external receipt and file verification. This module
selects from the exact same supplied snapshot for packets, citations and reports.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from agent_types import ExecutionRecord, RunArtifact, RunRequest, RunResult, StepProgress, TaskPlan
from resources import ConcurrentUpdate, InvalidResource

Purpose = Literal["report", "review"]


@dataclass(frozen=True)
class ResultView:
    records: tuple[ExecutionRecord, ...]
    artifacts: tuple[RunArtifact, ...]
    current_records: tuple[ExecutionRecord, ...]
    committed_records: tuple[ExecutionRecord, ...]
    historical_records: tuple[ExecutionRecord, ...]


def validate_result_source(state, value=None):
    """Validate cached result provenance using the original owned State, not its self-label."""
    raw = state.get('result') if value is None else value
    result = RunResult.model_validate(raw)
    from execution_steps import external_review_projection
    original_progress = state.get('steps', {})
    state = external_review_projection(state)
    if ({s.step_id:s.model_dump(mode='json') for s in result.steps} == original_progress
            and state.get('steps', {}) != original_progress):
        # Only rebase the cached view of this exact, journal-proven pending
        # review. Native receipts and strict result_view remain unchanged.
        result = result.model_copy(update={'steps':tuple(StepProgress.model_validate(v)
            for v in state['steps'].values())})
    source = state.get('request')
    if not isinstance(source, dict) or not {'task_id', 'run_id'} <= source.keys():
        raise ConcurrentUpdate('Result source has no original run identity')
    request = RunRequest.model_validate(source)
    if (result.owner_id, result.task_id, result.run_id, result.mode) != (
            state.get('owner_id'), request.task_id, request.run_id, request.mode):
        raise ConcurrentUpdate('Cached result belongs to a different run or mode')
    if state.get('state_schema_version') == 1:
        expected = 'answer-v1' if request.mode == 'answer' else 'planned-v1'
        if result.result_protocol != expected or result.execution_protocol != state.get('execution_protocol'):
            raise ConcurrentUpdate('A new run cannot adopt legacy result semantics')
        plan = TaskPlan.model_validate(state['plan']) if state.get('plan') is not None else None
        progress = {key: StepProgress.model_validate(value) for key, value in state.get('steps', {}).items()}
        if (result.plan != plan or {s.step_id: s for s in result.steps} != progress
                or result.binding_revision != state.get('binding_revision')):
            raise ConcurrentUpdate('Cached result differs from its authoritative plan, steps or binding')
        if state.get('terminal') and result.status != state.get('status'):
            raise ConcurrentUpdate('Cached result differs from its terminal source status')
    result_view(result)
    return result


def step_outcomes(result, view, original_facts=None):
    """Separate failed/not-executed facts from the existing scientific result selection."""
    from execution_steps import receipt_reference
    committed = {r.request.execution_id for r in view.committed_records}
    outcomes = []
    for progress in result.steps:
        members = [r for r in view.current_records if r.request.execution_id in progress.execution_ids]
        last = members[-1] if members else None
        facts, reference = ((original_facts or {}).get(last.request.execution_id,
            (last.result, receipt_reference(last))) if last else (None, None))
        is_committed = bool(last and last.request.execution_id in committed)
        outcomes.append({'step_id': progress.step_id, 'step_status': progress.status,
            'execution_status': facts.status if facts else None,
            'error_code': facts.error_code if facts else None, 'committed': is_committed,
            'usable_for_report': is_committed and last.result.status == 'success',
            'receipt_reference': reference, 'processing_facts': reference.get('processing_facts') if reference else None})
    return outcomes


def _artifact_identity(artifact):
    from artifact_quality import content_issues

    # Preview availability can change after receipt creation. It is not a
    # replacement of the original computational file or its provenance.
    identity = artifact.model_dump(exclude={'preview', 'preview_status', 'preview_media_type', 'notes',
        'caption', 'width', 'height', 'frames', 'pages'})
    identity['content_issues'] = content_issues(artifact)
    return identity


def build_run_result(state, *, status, error_code=None, finished_at=None):
    """Project existing facts; never synthesize identity, approval or receipts."""
    from execution_steps import external_review_projection
    state = external_review_projection(state)
    source = state['request']
    if not isinstance(source, dict) or not {'task_id', 'run_id'} <= source.keys():
        raise ConcurrentUpdate("A result requires original task_id and run_id; identity cannot be defaulted")
    request = RunRequest.model_validate(source)
    execution_protocol = state.get("execution_protocol")
    if execution_protocol is None:
        if 'state_schema_version' in state:
            raise ConcurrentUpdate("A versioned State requires its original execution protocol")
        execution_protocol = 'legacy-v0'  # Known unversioned State profile, not result fallback.
    if execution_protocol not in {'legacy-v0', 'step-sessions-v1'}:
        raise ConcurrentUpdate("Unknown execution protocol in result source")
    data = {key: state[key] for key in ("owner_id", "candidate", "evidence", "warnings", "usage",
        "binding_revision", "rag_reference", "generations", "reviews", "budget", "resource_manifest",
        "memory_read", "pending_decision", "recovery_diagnostics") if key in state}
    # These collections are authoritative even when empty; None is not Empty.
    data.update(task_id=request.task_id, run_id=request.run_id, mode=request.mode, status=status,
        result_protocol="answer-v1" if request.mode == "answer" else "planned-v1",
        execution_protocol=execution_protocol,
        markdown=state.get("candidate", ""), error_code=error_code if error_code is not None else state.get("error_code"),
        plan=state.get("plan"), steps=tuple(state.get("steps", {}).values()),
        executions=tuple(state["executions"]), artifacts=tuple(state["artifacts"]),
        user_messages=tuple(item["content"] for item in state["trace"] if item["type"] == "human"),
        started_at=datetime.fromisoformat(state["started_at"]),
        finished_at=finished_at or datetime.fromisoformat(state["started_at"]))
    result = RunResult.model_validate(data)
    if result.status == 'complete':
        result_view(result)  # Transient partial projections still undergo full checks at consumption.
    return result


def result_view(result: RunResult, *, purpose: Purpose = "report") -> ResultView:
    if purpose not in {"report", "review"}:
        raise ValueError("Unknown result projection purpose")
    if ((result.result_protocol == "answer-v1" and result.mode != "answer")
            or (result.result_protocol == "planned-v1" and result.mode == "answer")):
        raise ConcurrentUpdate("Result protocol does not match its run mode")
    if result.result_protocol == 'planned-v1' and result.execution_protocol == 'unclassified':
        raise ConcurrentUpdate("A planned result requires explicit original execution semantics")
    if result.result_protocol == 'legacy-v0' and result.execution_protocol == 'step-sessions-v1':
        raise ConcurrentUpdate('Modern execution cannot claim legacy result semantics')
    completing = result.result_protocol == 'planned-v1' and result.status == 'complete'
    if completing and (result.plan is None or not result.plan.approved or result.plan.approval_actor is None or not result.steps):
        raise ConcurrentUpdate('Complete analysis requires its approved plan and committed steps')
    identity = (result.owner_id, result.task_id, result.run_id)
    seen = set()
    for record in result.executions:
        req = record.request
        if ((req.owner_id, req.task_id, req.run_id) != identity
                or req.execution_id != record.result.execution_id or req.execution_id in seen):
            raise ConcurrentUpdate("Result receipt identity is inconsistent")
        seen.add(req.execution_id)
    artifacts = {}
    for artifact in (*result.artifacts, *(a for r in result.executions for a in r.result.artifacts)):
        if (artifact.owner_id, artifact.task_id, artifact.run_id) != identity:
            raise InvalidResource("Result artifact belongs to another run")
        if artifact.id in artifacts and _artifact_identity(artifacts[artifact.id]) != _artifact_identity(artifact):
            raise ConcurrentUpdate("Result contains conflicting artifact identities")
        artifacts[artifact.id] = artifact
    if result.mode == "answer":
        if result.executions or result.steps or result.plan is not None:
            raise ConcurrentUpdate("An answer cannot silently adopt analysis execution history")
        return ResultView((), (), (), (), ())
    if result.plan is None or not result.steps:
        if result.result_protocol == "legacy-v0" and result.plan is None and not result.steps:
            # Explicit compatibility only. These remain historical, not committed.
            return ResultView(result.executions, result.artifacts, (), (), result.executions)
        if (result.result_protocol == "planned-v1" and result.plan is None and not result.steps
                and not result.executions and all(a.role == "log" and a.source == "output"
                    and a.execution_id is None for a in result.artifacts)):
            # Pre-plan diagnostics remain in the audit directory, never scientific results.
            return ResultView((), (), (), (), ())
        if result.executions or result.artifacts or result.steps or result.plan is not None:
            raise ConcurrentUpdate("Analysis results require a plan/step mapping or explicit legacy protocol")
        return ResultView((), (), (), (), ())
    plan = result.plan
    progress = {step.step_id: step for step in result.steps}
    if (len(progress) != len(result.steps) or set(progress) != {s.id for s in plan.draft.steps}
            or plan.binding_revision != result.binding_revision):
        raise ConcurrentUpdate("Result plan, progress and resource binding differ")
    current, committed, selected, eligible = [], [], [], []
    from execution_steps import validated_step_records

    receipt_state = {'owner_id': result.owner_id, 'request': {'task_id': result.task_id, 'run_id': result.run_id},
        'binding_revision': result.binding_revision, 'plan': plan.model_dump(mode='json'),
        'steps': {s.step_id: s.model_dump(mode='json') for s in result.steps},
        'executions': [r.model_dump(mode='json') for r in result.executions]}
    used_ids = set()
    from planning import process_issues

    for step in plan.draft.steps:
        item = progress[step.id]
        if completing and item.status != 'complete':
            raise ConcurrentUpdate('Complete analysis contains an uncommitted step: ' + step.id)
        ids = item.execution_ids
        members = tuple(r for r in result.executions if r.request.execution_id in ids)
        if len(ids) != len(set(ids)) or used_ids.intersection(ids) or tuple(r.request.execution_id for r in members) != ids:
            raise ConcurrentUpdate("Current step receipts are missing, duplicated or reordered")
        used_ids.update(ids)
        if plan.approved and members:
            scoped = {**receipt_state, 'step_id': step.id}
            if result.execution_protocol == 'step-sessions-v1' or any(r.request.step_context is not None for r in members):
                scoped['execution_protocol'] = 'step-sessions-v1'
            contexts = [r.request.step_context for r in members if r.request.step_context is not None]
            if contexts and contexts[0].recovery_inputs:
                original = contexts[0]
                for artifact in original.recovery_inputs.values():
                    origin = next((r for r in result.executions if r.request.execution_id == artifact.execution_id), None)
                    if ((artifact.owner_id, artifact.task_id, artifact.run_id) != identity
                            or origin is None or origin.request.step_id != step.id):
                        raise ConcurrentUpdate("Recovery input has no original receipt in this run and step")
                # Adapt the exact input references already carried by the original
                # execution request to step_context's existing pure signature check.
                # No approval, repair authorization or missing context is invented.
                scoped['contract_repair'] = {'step_id': original.step_id, 'attempt': original.attempt,
                    'recovery_inputs': {k: a.model_dump(mode='json') for k, a in original.recovery_inputs.items()}}
            validated_step_records(scoped)
        for record in members:
            req = record.request
            if (req.step_id != step.id or req.binding_revision != plan.binding_revision
                    or req.parameters != step.parameters or not item.revision <= req.plan_revision <= plan.revision
                    or (req.step_context is not None and (req.step_context.step_id != step.id
                        or req.step_context.attempt != item.attempt))):
                raise ConcurrentUpdate("Current receipt does not match its step, parameters or attempt")
            for artifact in record.result.artifacts:
                if artifact.execution_id != req.execution_id and not (
                        artifact.execution_id is None and req.step_context is None):
                    raise ConcurrentUpdate("Computational artifact belongs to another execution")
        step_history = [r for r in result.executions if r.request.step_id == step.id]
        if members and step_history[-1].request.execution_id != ids[-1]:
            raise ConcurrentUpdate("A newer step attempt cannot be hidden by an old receipt")
        current.extend(members)
        process_failures = process_issues(step, list(members))
        if item.status == "complete":
            if process_failures or item.process_issues:
                raise ConcurrentUpdate("A committed result has unmet process requirements")
            if plan.approved:
                committed.extend(members)
        chosen = item.status == "complete" and plan.approved
        if purpose == "review":
            chosen = plan.approved
        if chosen:
            selected.extend(members)
            if members and members[-1].result.status == "success" and not process_failures and not item.process_issues:
                eligible.extend(r for r in members if r.result.status == "success")
    latest = {}
    for record in eligible:
        for artifact in record.result.artifacts:
            if artifact.role not in {"log", "raw", "input", "report"}:
                latest[(record.request.step_id, artifact.title or artifact.original.filename)] = artifact
    available = {a.id: a for a in result.artifacts}
    if any(a.id not in available or _artifact_identity(available[a.id]) != _artifact_identity(a)
           for a in latest.values()):
        raise ConcurrentUpdate("Selected receipt artifact is missing from the result audit directory")
    selected_artifacts = tuple(available[a.id] for a in latest.values())
    return ResultView(tuple(selected), selected_artifacts, tuple(current), tuple(committed),
        tuple(r for r in result.executions if r.request.execution_id not in used_ids))


def validate_result_citations(result, *, purpose: Purpose = "report", view=None):
    view = result_view(result, purpose=purpose) if view is None else view
    evidence = set(re.findall(r"\[evidence:([^\]\n]+)\]", result.markdown or result.candidate))
    artifacts = set(re.findall(r"\[artifact:([^\]\n]+)\]", result.markdown or result.candidate))
    if not evidence <= result.evidence.keys() or not artifacts <= {a.id for a in view.artifacts}:
        raise ConcurrentUpdate("Report cites historical, uncommitted or unavailable results")
