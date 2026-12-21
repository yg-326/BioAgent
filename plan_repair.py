"""Deterministic output references and progress-aware planning diagnostics."""
from collections import Counter
from pathlib import PurePosixPath

from resources import InvalidResource


def output_key(value):
    return str(PurePosixPath(value)).casefold()


def output_reference_issues(draft):
    issues, previous = [], {}
    def issue(code, step, path, actual, allowed=(), source=None):
        issues.append(dict(code=code, step_id=step.id, field_path=path,
                           actual=actual, allowed=list(allowed), source_step=source))
    for index, step in enumerate(draft.steps):
        keys = [o.filename or o.name for o in step.outputs]
        duplicates = [k for k, n in Counter(map(output_key, keys)).items() if n > 1]
        if duplicates:
            issue('duplicate_output_filename', step, ['steps', index, 'outputs'], duplicates)
        for source, names in step.upstream_outputs.items():
            path = ['steps', index, 'upstream_outputs', source]
            upstream = previous.get(source)
            allowed = [o.filename or o.name for o in upstream.outputs] if upstream else []
            if upstream is None or source not in step.inputs or source not in step.depends_on:
                issue('missing_upstream_dependency', step, path, list(names), allowed, source)
                continue
            if not names:
                issue('empty_output_selection', step, path, [], allowed, source)
            if len(set(map(output_key, names))) != len(names):
                issue('duplicate_output_selection', step, path, list(names), allowed, source)
            for number, name in enumerate(names):
                if name not in allowed:
                    issue('unknown_upstream_output', step, [*path, number], name, allowed, source)
                elif not any((o.filename or o.name) == name and o.required for o in upstream.outputs):
                    required = [o.filename or o.name for o in upstream.outputs if o.required]
                    issue('optional_output_selected_as_required', step, [*path, number], name, required, source)
        previous[step.id] = step
    return issues


class OutputReferenceError(InvalidResource):
    def __init__(self, issues):
        self.issues = issues
        super().__init__('Upstream output references invalid: ' + str(issues))


def normalize_output_references(draft):
    """Only exact, unambiguous aliases in the explicitly selected source step."""
    previous, steps, changes = {}, [], []
    for index, step in enumerate(draft.steps):
        selectors = dict(step.upstream_outputs)
        for source, names in selectors.items():
            upstream = previous.get(source)
            if upstream is None:
                continue
            aliases = {}
            for number, output in enumerate(upstream.outputs):
                for alias in {output.name, output.filename or output.name}:
                    aliases.setdefault(alias, []).append((number, output.filename or output.name))
            normalized = []
            for number, name in enumerate(names):
                choices = aliases.get(name, [])
                canonical = choices[0][1] if len(choices) == 1 else name
                normalized.append(canonical)
                if canonical != name:
                    changes.append(dict(field_path=['steps', index, 'upstream_outputs', source, number],
                                        before=name, after=canonical))
            selectors[source] = tuple(normalized)
        updated = step.model_copy(update={'upstream_outputs': selectors})
        steps.append(updated)
        previous[step.id] = updated
    result = draft.model_copy(update={'steps': tuple(steps)})
    # A canonical name colliding with another output's alias is also ambiguous.
    issues = output_reference_issues(result)
    for index, step in enumerate(result.steps):
        for source, names in step.upstream_outputs.items():
            upstream = previous.get(source)
            if upstream:
                for number, name in enumerate(names):
                    matching = [o for o in upstream.outputs if name in {o.name, o.filename or o.name}]
                    if len(matching) > 1:
                        issues.append(dict(code='ambiguous_output_alias', step_id=step.id,
                            field_path=['steps', index, 'upstream_outputs', source, number],
                            actual=name, allowed=[o.filename or o.name for o in upstream.outputs], source_step=source))
    if issues:
        error = OutputReferenceError(issues)
        error.normalized = result
        error.normalizations = changes
        raise error
    return result, changes


def violations(failures):
    """Stable across prose edits and step reordering; retain invalid values."""
    from recovery_policy import digest
    return {digest({'candidate': f['candidate'], 'code': i['code'], 'step': i.get('step_id'),
                    'path': i['field_path'][2:] if i['field_path'][:1] == ['steps'] else i['field_path'],
                    'actual': i.get('actual'), 'allowed': sorted(i.get('allowed', []), key=digest)})
            for f in failures for i in f['issues']}


def made_progress(before, after):
    # Strictly fewer unchanged violations; moving/renaming an error isn't progress.
    return bool(before) and after < before


def field_diff(before, after, path=()):
    if isinstance(before, dict) and isinstance(after, dict):
        return [d for k in sorted(before.keys() | after.keys())
                for d in field_diff(before.get(k), after.get(k), (*path, k))]
    if isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        return [d for i, (a, b) in enumerate(zip(before, after, strict=True)) for d in field_diff(a, b, (*path, i))]
    return [] if before == after else [dict(field_path=list(path), before=before, after=after)]


def issue_rows(values):
    """Read the existing candidate/issue wrappers, retaining leaf field evidence."""
    for value in values or ():
        if not isinstance(value, dict):
            continue
        if isinstance(value.get('code'), str) and isinstance(value.get('field_path'), (list, tuple)):
            yield value
        yield from issue_rows(value.get('issues', ()))


def revision_targets(draft, issues, *, step_id=None):
    """Derive bounded roots from structural evidence, never from exception prose."""
    steps = {step.id: step for step in draft.steps}
    targets = {step_id} if step_id in steps else set()
    for issue in issue_rows(issues):
        if issue.get('step_id') in steps:
            targets.add(issue['step_id'])
        if issue.get('source_step') in steps:
            targets.add(issue['source_step'])
        path = issue['field_path']
        if not issue.get('step_id') and len(path)>1 and path[0]=='steps' and type(path[1]) is int and 0<=path[1]<len(draft.steps):
            targets.add(draft.steps[path[1]].id)
        if path and path[0] in {'environment_spec','environment_needs'}:
            spec=draft.environment_spec
            if spec and len(path)>2 and path[1]=='requirements' and type(path[2]) is int and 0<=path[2]<len(spec.requirements):
                requirement=spec.requirements[path[2]]
                targets.update(requirement.steps or steps.keys())
            else:
                targets.update(step.id for step in draft.steps if step.environment_ref=='run')
    if not targets:
        error=InvalidResource('Revision scope is not evidenced; specify local step IDs or explicitly request global replanning')
        error.issues=[dict(code='revision_scope_unresolved',field_path=['revision_mode'],actual=None,
                           allowed=['local','global'],reason=str(error))]
        raise error
    return tuple(step.id for step in draft.steps if step.id in targets)


def revision_diagnostics(before, after, before_issues, after_issues, *, before_checks=None,
                         after_checks=None, issue_checks=None, out_of_scope=()):
    """Compare existing violations/diffs without treating unreached checks as passed."""
    before_issues, after_issues = list(issue_rows(before_issues)), list(issue_rows(after_issues))
    def signature(issue):
        return next(iter(violations([{'candidate':0,'issues':[issue]}])))
    old={signature(i):i for i in before_issues};new={signature(i):i for i in after_issues}
    changes=field_diff(before,after)
    checked_before=before_checks or {};checked_after=after_checks or {}
    def check(issue):
        if issue_checks and issue['code'] in issue_checks:return issue_checks[issue['code']]
        code=issue['code']
        return ('selection' if code=='plan_selection_conflict' else 'compile' if code in {
            'invalid_resource_reference','ambiguous_resource_reference','missing_tool_call_policy',
            'missing_tool_call_rule','duplicate_tool_reference','unknown_logical_input','ambiguous_logical_input',
            'inactive_step_skill','incompatible_resource_kind','derived_service_dependency','invalid_tool_argument_binding'}
            else 'knowledge' if 'knowledge' in code
                else 'external' if 'external' in code else 'environment' if 'environment' in code else 'plan')
    def reached(phase,checks):return checks.get(phase,{}).get('status')=='checked'
    def changed(issue):
        path=list(issue['field_path'])
        return any(d['field_path'][:len(path)]==path or path[:len(d['field_path'])]==d['field_path'] for d in changes)
    introduced=[];discovered=[];unverified=[]
    for key,issue in new.items():
        if key in old:continue
        if changed(issue):introduced.append(issue)
        elif not reached(check(issue),checked_before):
            # Unchanged owning step AND dependencies prove this was pre-existing.
            sid=issue.get('step_id');b={s['id']:s for s in before.get('steps',[])};a={s['id']:s for s in after.get('steps',[])}
            refs={sid}|set((a.get(sid) or {}).get('depends_on',[]))
            if sid and all(b.get(k)==a.get(k) for k in refs):discovered.append(issue)
            else:unverified.append(issue)
        else:introduced.append(issue)
    resolved=[issue for k,issue in old.items() if k not in new and reached(check(issue),checked_after)]
    remaining=[issue for k,issue in old.items() if k in new]
    not_checked=[dict(check=name,**value) for name,value in checked_after.items() if value.get('status')!='checked']
    report={'resolved':resolved,'remaining':remaining,'introduced':introduced,'newly_discovered':discovered,
            'origin_unverified':unverified,'not_checked':not_checked,'out_of_scope':list(out_of_scope),'changes':changes}
    report['progress']=bool(resolved) and not (introduced or unverified or out_of_scope)
    return report
