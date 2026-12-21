"""Plan validation and process checks. The model proposes; backend advances steps."""

from __future__ import annotations

import hashlib
import json
from pathlib import PurePosixPath, PureWindowsPath

from jsonschema import ValidationError as SchemaValidationError

from agent_types import ExecutionRecord, PlanDraft, StepProgress, TaskPlan
from artifact_quality import content_issues
from resources import InvalidResource
from tool_adapter import schema_validator


class PlanParameterError(SchemaValidationError):
    """Report all step parameter errors together, retaining JSON Schema semantics."""

    def __init__(self, issues):
        self.issues = issues
        super().__init__('Plan parameter validation failed: ' + '; '.join(
            f"{item['step_id']} at {item['field_path']}: {item['message']}" for item in issues))


class PlanValidationFailed(InvalidResource):
    """A model draft remained invalid after bounded repair, before approval."""

    public_code = "plan_validation_failed"

    def __init__(self, reason: str, *, attempts: int, issues=None):
        self.issues = list(issues or ())
        self.reason = reason.splitlines()[0][:350]
        super().__init__(f"分析方案校验失败（规划尝试 {attempts} 次）：{self.reason}。该版方案尚未提交执行。")


def complete_model_dependencies(draft: PlanDraft, records) -> tuple[PlanDraft, list[str]]:
    """Make explicit step inputs scheduling dependencies in an unapproved model draft.

    Do not infer from prose, filenames, unknown/future steps or ambiguous resource
    IDs. The unchanged strict validator still checks every reference afterwards.
    User-authored plans and Skill templates must not pass through this function.
    """
    from capability_resolver import bind_logical_inputs
    draft = bind_logical_inputs(draft, records)
    resource_ids = {record.id for record in records}
    preceding = set()
    steps, notices = [], []
    for step in draft.steps:
        missing = tuple(dict.fromkeys(ref for ref in step.inputs
            if ref in preceding and ref not in resource_ids and ref not in step.depends_on))
        if missing:
            steps.append(step.model_copy(update={"depends_on": (*step.depends_on, *missing)}))
            notices.append(f"方案步骤 {step.id} 已按输入引用补齐前序依赖：{', '.join(missing)}。请在方案确认时核对。")
        else:
            steps.append(step)
        preceding.add(step.id)
    return draft.model_copy(update={"steps": tuple(steps)}) if notices else draft, notices


def fingerprint(value) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def validate_plan(draft: PlanDraft, records, *, skill_ids: tuple[str, ...] = (), committed_inputs=None, binding_context=None, checks_out=None):
    from public_fetch import validate_step
    binding_issues = []
    causes = []
    def reject(index, step, field, reason, actual=None, allowed=()):
        binding_issues.append(dict(code='invalid_plan_binding',step_id=step.id,
            field_path=['steps',index,field],actual=actual,allowed=list(allowed),reason=reason))
    for index, step in enumerate(draft.steps):
        try:
            validate_step(step)
        except InvalidResource as error:
            causes.append(error)
            reject(index,step,'public_fetch',str(error))
    from capability_resolver import normalize_inputs
    from plan_repair import output_reference_issues
    issues = output_reference_issues(draft)
    binding_issues.extend(issues)
    resources = {item.id: item for item in records}
    preceding = set()
    previous_steps = {}
    parameter_issues = []
    for index, step in enumerate(draft.steps):
        try:
            normalize_inputs(step, records, {s.id for s in draft.steps}, committed_inputs)
        except InvalidResource as error:
            causes.append(error)
            reject(index,step,'inputs',str(error),list(step.inputs))
        if not set(step.resource_ids) <= resources.keys():
            reject(index,step,'resource_ids','Unbound resources',list(step.resource_ids),resources)
        if not set(step.skill_ids) <= set(skill_ids):
            reject(index,step,'skill_ids','Inactive Skills',list(step.skill_ids),skill_ids)
        # normalize_inputs owns resource aliases and rejects ambiguous/unknown identities.
        if not (set(step.inputs) & preceding) <= set(step.depends_on):
            reject(index,step,'depends_on','Missing preceding dependencies',list(step.depends_on),preceding)
        for source, names in step.upstream_outputs.items():
            if source not in previous_steps or source not in step.inputs or source not in step.depends_on:
                reject(index,step,'upstream_outputs','Missing preceding input/dependency',source,previous_steps)
                continue
            declared = {output.filename or output.name for output in previous_steps[source].outputs}
            if not names or len(set(names)) != len(names) or not set(names) <= declared:
                reject(index,step,'upstream_outputs','Unknown or duplicate output',list(names),declared)
        if step.parameter_schema is not None:
            for error in schema_validator(step.parameter_schema).iter_errors(step.parameters):
                causes.append(error)
                parameter_issues.append(dict(code='parameter_schema_validation', step_id=step.id,
                    field_path=['steps', index, 'parameters', *error.absolute_path],
                    schema_path=list(error.absolute_schema_path), validator=error.validator,
                    message=error.message, actual=error.instance, allowed=[]))
        for output in step.outputs:
            if output.filename:
                path = PurePosixPath(output.filename)
                if path.is_absolute() or PureWindowsPath(output.filename).drive or ".." in path.parts or "\\" in output.filename:
                    reject(index,step,'outputs','Output must be a relative workspace path',output.filename)
        preceding.add(step.id)
        previous_steps[step.id] = step
    if checks_out is not None:
        checks_out['plan'] = {'status':'checked'}
    if binding_context is not None:
        from types import SimpleNamespace
        from external_authorization import plan_uses
        from knowledge_view import validate_knowledge_refs
        view = SimpleNamespace(draft=draft)
        for name, check in (('knowledge',validate_knowledge_refs), ('external',plan_uses)):
            try:
                check(binding_context, view)
            except InvalidResource as error:
                if not getattr(error, 'issues', None):
                    raise  # Authority/technical failures are not model correction input.
                causes.append(error)
                binding_issues.extend(error.issues)
            if checks_out is not None:
                checks_out[name] = {'status':'checked'}
    if binding_issues:
        error = InvalidResource('Plan bindings invalid: ' + str(binding_issues))
        error.issues = binding_issues + parameter_issues
        error.validation_checks = dict(checks_out or {})
        if causes:
            raise error from ExceptionGroup('Plan binding validation failures', causes)
        raise error
    if parameter_issues:
        raise PlanParameterError(parameter_issues) from ExceptionGroup('Plan parameter validation failures', causes)


def ready_step(plan: TaskPlan, progress: dict[str, dict]) -> str | None:
    for step in plan.draft.steps:
        item = StepProgress.model_validate(progress[step.id])
        if item.status == "complete":
            continue
        if all(progress[key]["status"] == "complete" for key in step.depends_on):
            return step.id
        return None
    return None


MISSING_REQUIRED_ARTIFACT = "Required artifact is missing: "


def mandatory_process_issues(step, records: list[ExecutionRecord]) -> tuple[str, ...]:
    """Completion invariants. Planner checks can never disable these rules."""
    if not records:
        return ("No actual execution receipt for this step",)
    issues = []
    last = records[-1].result
    if last.status != "success":
        issues.append("Last execution did not succeed")
    current = {a.title or a.original.filename: a for record in records if record.result.status == "success"
               for a in record.result.artifacts}
    for artifact in current.values():
        for issue in content_issues(artifact):
            issues.append(f"Artifact content check failed: {artifact.original.filename}: {issue}")
    # Successful chunks in the *validated current attempt* may jointly supply
    # outputs. Logs/raw traces cannot substitute for approved deliverables.
    filenames = {a.title or a.original.filename for a in current.values() if not content_issues(a)
                 and getattr(a, "role", "result") not in {"log", "raw", "input"}
                 }
    unsuccessful_filenames = {a.title or a.original.filename for record in records if record.result.status != "success"
                 for a in record.result.artifacts}
    for output in step.outputs:
        expected = output.filename or output.name
        if output.required and expected not in filenames:
            if expected in unsuccessful_filenames:
                issues.append(f"Required artifact exists only in an unsuccessful execution: {expected}")
            else:
                issues.append(MISSING_REQUIRED_ARTIFACT + expected)
    return tuple(issues)


def process_issues(step, records: list[ExecutionRecord]) -> tuple[str, ...]:
    """Preserve the existing API; optional checks only add to mandatory rules.

    Legacy execution_success/required_artifacts entries remain valid plan
    fields, but their absence no longer removes completion invariants.
    """
    issues = list(mandatory_process_issues(step, records))
    if records and "nonempty_observation" in step.checks:
        last = records[-1].result
        if not (last.stdout or last.stderr or last.summary or last.artifacts):
            issues.append("Execution returned no observation or artifact")
    return tuple(issues)


def merge_revision(old, proposed, progress, *, target=None, explicit=False, protected=(), recovery=False, targets=()):
    """Apply a logical proposal without letting it redefine prior execution facts."""
    original = {s.id: s for s in old.draft.steps}
    candidates = {s.id: s for s in proposed.steps}
    roots = set(targets) | ({target} if target else set())
    if roots - original.keys():
        raise InvalidResource('Unknown revision targets')
    fixed = set(protected) | {k for k, v in progress.items()
        if v.get("execution_ids") or v["status"] != "pending" or v.get("attempt", 1) > 1}
    if target and target not in original:
        raise InvalidResource("Unknown revision target")
    if (fixed | (set(original) if roots else set())) - candidates.keys():
        raise InvalidResource("Revision removed a protected or out-of-scope step")
    added = candidates.keys() - original.keys()
    if not explicit:
        for key in added:
            new_step = candidates[key].model_dump(exclude={"id", "goal"})
            if any(new_step == original[k].model_dump(exclude={"id", "goal"})
                   for k in fixed & original.keys()):
                raise InvalidResource("Reuse the original execution instead of renaming a step")
    if roots:
        required = set(roots)
        for step in reversed(proposed.steps):
            if step.id in required:
                required.update(set(step.depends_on) & added)
        if added - required:
            raise InvalidResource("Local revision added unrelated steps")
    def target_environment(spec):
        if spec is None:
            return None
        return spec.model_copy(update={"requirements": tuple(
            requirement for requirement in spec.requirements
            if not requirement.steps or target in requirement.steps)})

    target_environment_changed = bool(recovery and target and
        target_environment(old.draft.environment_spec) != target_environment(proposed.environment_spec))
    merged, affected = [], set()
    for step in proposed.steps:
        prior = original.get(step.id)
        if prior is not None:
            downstream = bool(set(prior.depends_on) & affected)
            editable = (not roots or step.id in roots or downstream)
            if step.id in fixed and not explicit and step.id not in roots:
                editable = False
            if (recovery or targets) and step.id not in roots and not downstream:
                editable = False
            if progress[step.id]["status"] == "complete" and not explicit:
                editable = False
            if not editable or prior == step:
                step = prior
        if step != prior or affected.intersection(step.depends_on) or (step.id == target and target_environment_changed):
            affected.add(step.id)
        merged.append(step)
    value = proposed.model_dump(mode="json")
    value["steps"] = merged
    if roots:
        value.update(goal=old.draft.goal, limitations=old.draft.limitations)
        prior_spec, proposed_spec = old.draft.environment_spec, proposed.environment_spec
        if prior_spec is not None and roots != original.keys():
            # A shared/global requirement is still an obligation of unaffected work.
            # Per-step requirements may change with their associated dependency IDs.
            def relevant(requirement):
                uses = set(requirement.steps)
                if not uses:
                    uses = {step.id for step in proposed.steps if requirement.key in step.dependency_ids}
                return bool(uses) and uses <= (affected | roots)
            if proposed_spec is None and not getattr(proposed, 'environment_needs', None):
                value['environment_spec'] = prior_spec.model_dump(mode='json')
            elif proposed_spec is not None:
                retained = [r for r in prior_spec.requirements if not relevant(r)]
                changed = [r for r in proposed_spec.requirements if relevant(r)]
                value['environment_spec'] = prior_spec.model_copy(update={
                    'requirements':tuple(retained+changed)}).model_dump(mode='json')
    return type(proposed).model_validate(value), affected


def revised_progress(old: TaskPlan, new: PlanDraft, progress: dict, *,
                     affected=None, new_attempts=(), recovery_steps=()) -> dict:
    if affected is None:
        _, affected = merge_revision(old, new, progress, explicit=True)
    result = {}
    for step in new.steps:
        key = step.id
        if key not in progress:
            item = StepProgress(step_id=key, revision=old.revision + 1)
        elif key not in affected:
            result[key] = progress[key]
            continue
        else:
            item = StepProgress.model_validate(progress[key])
            advance = key in new_attempts
            if not advance and (item.execution_ids or item.status in {"blocked", "complete", "awaiting_review"}):
                raise InvalidResource("Executed step requires a verified revision transition")
            item = item.model_copy(update=dict(revision=old.revision + 1,
                attempt=item.attempt + int(advance), repairs=item.repairs + int(key in recovery_steps),
                status="pending", execution_ids=(), process_issues=(), user_accepted=False))
        result[key] = item.model_dump(mode="json")
    return result
