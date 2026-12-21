"""Deterministic rules over trusted snapshots; no database, installer, model or approval writes."""
from capability_contracts import (
    CapabilityConflict,
    CommittedArtifactRef,
    FinalCapabilityScope,
    PreparedReceipt,
    RequirementSource,
    ResourceRef,
    StepCapabilityGrant,
    digest,
    isolated_python_tool,
)
from resources import InvalidResource, ResourceKind, ResourceSummary


def logical_input_catalog(records):
    """Registry-owned handles for the exact task binding; never model-generated IDs."""
    import keyword
    import re
    from pathlib import Path
    candidates = {}
    for record in records:
        if record.kind != ResourceKind.DATA or getattr(record.definition, 'purpose', 'analysis') not in {'analysis', 'both'}:
            continue
        artifact = getattr(record.definition, 'artifact', None)
        if artifact is None:
            continue
        name = Path(artifact.filename).stem
        name = re.sub(r'[^A-Za-z0-9_]', '_', name).strip('_')
        if not name or not name[0].isalpha() or keyword.iskeyword(name) or name in {
                'function', 'repeat', 'next', 'TRUE', 'FALSE', 'NULL', 'NA', 'NaN', 'Inf',
                'NA_integer_', 'NA_real_', 'NA_complex_', 'NA_character_', 'previous', 'recovery'}:
            name = 'input_' + name
        candidates.setdefault(name, []).append(record)
    result = {}
    for name, group in candidates.items():
        for record in group:
            handle = name if len(group) == 1 else name + '_' + digest(record.id)[:12]
            if handle in result:
                raise InvalidResource('Ambiguous registry input handle')
            result[handle] = ResourceRef.from_record(record)
    return result


def logical_resource_catalog(records):
    """Planner handles for all resource kinds; file inputs retain their handles."""
    import re
    result = logical_input_catalog(records)
    groups = {}
    for record in records:
        if record.kind == ResourceKind.DATA:
            continue
        name = record.kind.value + '_' + re.sub(r'[^A-Za-z0-9_]', '_', record.definition.name)
        groups.setdefault(name, []).append(record)
    for name, group in groups.items():
        for record in group:
            handle = name if len(group) == 1 and name not in result else name + '_' + digest(record.id)[:12]
            if handle in result:
                raise InvalidResource('Ambiguous registry resource handle')
            result[handle] = ResourceRef.from_record(record)
    return result


def logical_resource_manifest(records, *, for_model=False, skill_ids=()):
    """One prompt projection across selection, planning, revision and preparation.

    HTTP ResourceSummary remains unchanged. Identity stays in backend projections;
    model-facing catalogs expose only handles and descriptive metadata.
    """
    records = [r for r in records if getattr(r.definition, 'know_how_schema', None) is None]
    handles = {ref.id: name for name, ref in logical_resource_catalog(records).items()}
    data = {ref.id: name for name, ref in logical_input_catalog(records).items()}
    result = []
    for record in records:
        if for_model and record.kind == ResourceKind.SKILL and record.id not in skill_ids:
            continue  # Unselected step Skills are not Planner binding candidates.
        row = ResourceSummary.from_record(record).model_dump(mode='json')
        if record.id in handles:
            row['resource_handle'] = handles[record.id]
        if record.id in data:
            row['input_handle'] = data[record.id]
            artifact = record.definition.artifact
            row.update(filename=artifact.filename, sha256=artifact.sha256, purpose=record.definition.purpose)
            if record.definition.public_data is not None:
                row['public_data_provenance']=record.definition.public_data.model_dump(mode='json')
        if for_model:
            row['selectable_fields'] = (['inputs', 'resource_handles'] if 'input_handle' in row else
                ['resource_handles', 'tool_calls.calls[].tool'] if record.kind == ResourceKind.TOOL else
                ['resource_handles'] if record.kind == ResourceKind.SOFTWARE else
                ['skill_handles'] if record.kind == ResourceKind.SKILL and record.id in skill_ids else [])
            row['binding_condition'] = ('Activated step Skill only; operation Skills use skill_requests names'
                if record.kind == ResourceKind.SKILL else 'Service dependency is derived from selected Tool bindings'
                if record.kind == ResourceKind.MCP_SERVICE else 'Select only the fields advertised by this record')
            row.pop('id', None)
            row.pop('revision', None)
            if record.kind == ResourceKind.TOOL:
                row['isolated_tool_eligible'] = isolated_python_tool(record)
        result.append(row)
    return result


def plan_compilation(draft, records, binding_revision):
    from capability_contracts import PlanCompilation
    by_id = {r.id: r for r in records}
    identifiers = {i for step in draft.steps for i in (*step.resource_ids, *step.skill_ids)}
    identifiers.update(ref.id for step in draft.steps for ref in step.input_refs.values())
    identifiers.update(value for step in draft.steps for value in step.inputs if value in by_id)
    if not identifiers <= by_id.keys():
        raise InvalidResource('Compiled binding contains an unavailable resource')
    fields = ('id', 'inputs', 'depends_on', 'resource_ids', 'skill_ids', 'input_refs', 'upstream_outputs',
              'parameters', 'parameter_schema', 'outputs', 'dependency_ids')
    material = {'binding_revision': binding_revision,
        'steps': [{**{name: step.model_dump(mode='json').get(name) for name in fields},
            **({'tool_calls': step.tool_calls.model_dump(mode='json')} if step.tool_calls is not None else {})}
            for step in draft.steps],
        'resources': [ResourceRef.from_record(by_id[i]).model_dump(mode='json') for i in sorted(identifiers)]}
    if draft.environment_spec is not None:
        material['environment_spec'] = draft.environment_spec.model_dump(mode='json')
        material['environment_refs'] = {s.id: s.environment_ref for s in draft.steps}
    return PlanCompilation(binding_revision=binding_revision, binding_digest=digest(material))


def logical_skill_manifest(records, activations):
    handles = {ref.id: name for name, ref in logical_resource_catalog(records).items()}
    return [{'resource_handle': handles[item['resource_id']],
        **{key: item['package'].get(key) for key in ('name', 'compatibility', 'instructions', 'files', 'environment_ids')},
        'tool_handles': [handles[key] for key in item.get('tool_revisions', {}) if key in handles]}
        for item in activations if item['resource_id'] in handles]


def logical_precheck(report, records, *, permitted=None):
    """Project typed resource references; leave observed scientific values intact."""
    import json

    from data_precheck import prompt_precheck
    handles = {ref.id: name for name, ref in logical_input_catalog(records).items()}
    allowed = set(handles) if permitted is None else set(handles) & set(permitted)
    selected = {**(report or {}), 'files': [row for row in (report or {}).get('files', ()) if row['resource_id'] in allowed],
        'sample_relationships': [row for row in (report or {}).get('sample_relationships', ())
            if {row['left_resource_id'], row['right_resource_id']} <= allowed]}
    encoded = prompt_precheck(selected)
    if not encoded:
        return ''
    value = json.loads(encoded)
    for row in value['files']:
        row['input_handle'] = handles[row.pop('resource_id')]
        row.pop('revision', None)
        row.pop('sha256', None)
    for row in value['sample_relationships']:
        for side in ('left', 'right'):
            row[side + '_input_handle'] = handles[row.pop(side + '_resource_id')]
    if 'prompt_omitted_resource_ids' in value:
        value['prompt_omitted_input_handles'] = [handles[i] for i in value.pop('prompt_omitted_resource_ids')]
    if permitted is not None:
        value.pop('files_not_inspected', None)
    return json.dumps(value, ensure_ascii=False)


def map_tool_policy(policy, tool_identity, resource_identity):
    """Compile/project resource tokens only at explicitly bound argument pointers."""
    from copy import deepcopy
    raw = deepcopy(policy.model_dump(mode='json'))
    for rule in raw['calls']:
        rule['tool'] = tool_identity(rule['tool'])
        for pointer, original in list(rule['resource_bindings'].items()):
            resolved = resource_identity(original)
            rule['resource_bindings'][pointer] = resolved
            keys = [part.replace('~1','/').replace('~0','~') for part in pointer.lstrip('/').split('/')]
            arguments = rule['arguments']
            try:
                node = arguments['value'] if arguments['mode']=='exact' else arguments['schema']
                for key in keys[:-1]:
                    node = (node[int(key)] if isinstance(node,list) else node[key]) if arguments['mode']=='exact' else node['properties'][key]
                if arguments['mode']=='exact':
                    key = int(keys[-1]) if isinstance(node,list) else keys[-1]
                    if node[key] == original:
                        node[key] = resolved
                else:
                    leaf = node['properties'][keys[-1]]
                    if leaf.get('const') == original:
                        leaf['const'] = resolved
                    if 'enum' in leaf:
                        leaf['enum'] = [resolved if value==original else value for value in leaf['enum']]
            except (KeyError,TypeError,IndexError,ValueError):
                # Runtime requires every bound pointer to be present; compilation
                # never creates missing values or invents an argument Schema.
                pass
    return raw


def logical_plan_view(draft, records, *, artifact_steps=None, historical_records=()):
    """Read-only model view; exact identities remain in the compiled plan and SQL."""
    handles = {ref.id: name for name, ref in logical_resource_catalog(records).items()}
    unavailable = []
    referenced = {i for s in draft.steps for i in (*s.resource_ids, *s.skill_ids)}
    referenced.update(ref.id for s in draft.steps for ref in s.input_refs.values())
    for record in historical_records:
        if record.id in referenced and record.id not in handles:
            handle = 'unavailable_' + digest(record.id)[:12]
            handles[record.id] = handle
            unavailable.append({'handle':handle, 'name':record.definition.name,
                'registry_ref':ResourceRef.from_record(record).model_dump(mode='json'),
                'selectable':False, 'reason':'Historical plan reference is outside the current selection'})
    artifact_steps = artifact_steps or {}
    steps = []
    for step in draft.steps:
        value = step.model_dump(mode='json', exclude={'resource_ids', 'skill_ids', 'input_refs'})
        value['resource_handles'] = [handles[i] for i in step.resource_ids]
        value['skill_handles'] = [handles[i] for i in step.skill_ids]
        value['inputs'] = [handles[step.input_refs[i].id] if i in step.input_refs else
            handles.get(i, artifact_steps.get(i, i)) for i in step.inputs]
        if step.tool_calls is not None:
            value['tool_calls'] = map_tool_policy(step.tool_calls,
                lambda value:handles.get(value,value),lambda value:handles.get(value,value))
        steps.append(value)
    view = {'goal': draft.goal, 'limitations': list(draft.limitations), 'steps': steps}
    if unavailable:
        view['unavailable_resource_references'] = unavailable
    if draft.environment_spec is not None:
        view['environment_spec'] = draft.environment_spec.model_dump(mode='json')
    return view


def canonical_resource_reference(value, allowed, catalog, records, *, step_id, field_path):
    if value in allowed:
        return value
    matches = [h for h in allowed if value in {catalog[h].id,
        next(r.definition.name for r in records if r.id == catalog[h].id)}]
    if len(matches) == 1:
        return matches[0]
    known = catalog.get(value)
    code = 'ambiguous_resource_reference' if matches else 'invalid_resource_reference'
    reason = 'Use one exact accessible reference of the required type and activation state'
    if known is not None and known.kind == 'skill':
        code = 'inactive_step_skill' if 'skill_handles' in field_path else 'incompatible_resource_kind'
        reason = ('Step Skill is not activated in request.skill_ids; operation guidance grants no capability'
            if 'skill_handles' in field_path else 'Skills belong only in the activated skill_handles field')
    elif known is not None and known.kind == 'mcp_service':
        code, reason = 'derived_service_dependency', 'Select a Tool; its service identity is supplied by the backend'
    error = InvalidResource(reason)
    error.issues = [dict(code=code, step_id=step_id, field_path=list(field_path),
                        actual=value, allowed=sorted(allowed), reason=reason)]
    raise error


def compile_model_plan(proposal, records, *, binding_revision, skill_ids=(), artifacts=None, environment_context=None, binding_context=None, initial_issues=(), initial_causes=(), checks_out=None):
    """Compile logical model requirements; the legacy ID adapter is never model authority."""
    from agent_types import CompiledPlan, ModelPlanProposal, PlanDraft, PlanStep
    from planning import complete_model_dependencies, validate_plan
    proposal = ModelPlanProposal.model_validate(proposal)
    checks = checks_out if checks_out is not None else {}
    checks.update(compile={'status':'checked'}, plan={'status':'not_checked','reason':'Requires compiled bindings'},
        environment={'status':'not_checked','reason':'Requires compiled bindings and trusted preflight'})
    catalog = logical_resource_catalog(records)
    inputs = logical_input_catalog(records)
    # Exact identities only, resolved within this immutable task catalog. No fuzzy
    # matching, provider selection, activation or authorization is performed here.
    binding_issues, conversions, rewritten = list(initial_issues), [], []
    causes = list(initial_causes)
    def issue(code, step, path, actual, allowed, reason):
        binding_issues.append(dict(code=code, step_id=step.id, field_path=path,
            actual=actual, allowed=sorted(allowed), reason=reason))
    def canonical(value, allowed, step, path):
        try:
            resolved = canonical_resource_reference(value, allowed, catalog, records,
                step_id=step.id, field_path=path)
        except InvalidResource as error:
            binding_issues.extend(error.issues)
            return value
        if resolved != value:
            conversions.append(dict(field_path=path, before=value, after=resolved))
        return resolved
    for index, step in enumerate(proposal.steps):
        patch = {}
        mapped_inputs = []
        for number, value in enumerate(step.inputs):
            if value not in inputs and value not in {s.id for s in proposal.steps}:
                matches = [h for h,r in inputs.items() if value in {r.id,
                    next(record.definition.name for record in records if record.id == r.id)}]
                if len(matches) == 1:
                    conversions.append(dict(field_path=['steps',index,'inputs',number],before=value,after=matches[0]))
                    value = matches[0]
            mapped_inputs.append(value)
        patch['inputs'] = tuple(dict.fromkeys(mapped_inputs))
        for field, kinds in [('resource_handles', {'tool','software','data'}), ('skill_handles', {'skill'})]:
            allowed = {h for h,r in catalog.items() if r.kind in kinds and (r.kind != 'skill' or r.id in skill_ids)}
            patch[field] = tuple(dict.fromkeys(canonical(v, allowed, step, ['steps',index,field,n])
                for n,v in enumerate(getattr(step,field))))
        selected_tools = {h for h in patch['resource_handles'] if h in catalog and catalog[h].kind == 'tool'}
        if step.tool_calls:
            rules = []
            for number, rule in enumerate(step.tool_calls.calls):
                path = ['steps',index,'tool_calls','calls',number,'tool']
                rules.append(rule.model_copy(update={'tool':canonical(rule.tool,selected_tools,step,path)}))
                allowed_bindings = set(patch['inputs']) & set(inputs)
                for source in proposal.steps[:index]:
                    if source.id in patch['inputs']:
                        allowed_bindings.update(source.id+'/'+(o.filename or o.name) for o in source.outputs)
                allowed_bindings.update('tool_outputs/'+next(r.definition.name for r in records if r.id==catalog[h].id)+'/'+(o.filename or o.name)
                    for h in selected_tools for o in step.outputs)
                for pointer, reference in rule.resource_bindings.items():
                    if reference not in allowed_bindings:
                        issue('invalid_tool_argument_binding',step,
                            ['steps',index,'tool_calls','calls',number,'resource_bindings',pointer],reference,
                            allowed_bindings,'Argument file must be explicitly selected by this step')
            patch['tool_calls'] = step.tool_calls.model_copy(update={'calls':tuple(rules)})
            used = {r.tool for r in rules}
            if len(used) != len(rules):
                issue('duplicate_tool_reference',step,['steps',index,'tool_calls','calls'],
                    [r.tool for r in rules],selected_tools,'Exact aliases refer to the same Tool; declare one call rule')
            if selected_tools - used:
                issue('missing_tool_call_rule',step,['steps',index,'tool_calls'],sorted(selected_tools-used),
                    selected_tools,'Every selected Tool needs a call rule')
        elif len(selected_tools)>1:
            issue('missing_tool_call_policy',step,['steps',index,'tool_calls'],None,selected_tools,
                'Multiple Tools require an explicit call policy')
        if step.id in {'previous','recovery'}:
            issue('reserved_step_identity',step,['steps',index,'id'],step.id,[], 'Executor-owned namespace')
        rewritten.append(step.model_copy(update=patch))
    proposal = proposal.model_copy(update={'steps':tuple(rewritten)})
    # Report the complete binding problem in one correction, rather than
    # spending one model call on each mistaken output-name-as-input alias.
    previous_steps = {}
    for index, step in enumerate(proposal.steps):
        allowed = sorted(set(inputs) | set(previous_steps))
        for number, name in enumerate(step.inputs):
            unknown = name not in inputs and name not in previous_steps
            ambiguous = name in inputs and name in previous_steps
            if unknown or ambiguous:
                suggestions = [{'source_step': source.id, 'output': output.filename or output.name}
                    for source in previous_steps.values() for output in source.outputs
                    if name in {output.name, output.filename or output.name}]
                binding_issues.append(dict(code='unknown_logical_input' if unknown else 'ambiguous_logical_input',
                    step_id=step.id, field_path=['steps', index, 'inputs', number], actual=name,
                    allowed=allowed, source_suggestions=suggestions,
                    instruction='Use the explicit producer step in inputs and depends_on; select its declared file through upstream_outputs. Suggestions are not automatic bindings.'))
        previous_steps[step.id] = step
    from plan_repair import output_reference_issues
    deferred_output_issues = output_reference_issues(proposal)
    for index, step in enumerate(proposal.steps):
        if step.parameter_schema is not None:
            from tool_adapter import schema_validator
            for problem in schema_validator(step.parameter_schema).iter_errors(step.parameters):
                issue('parameter_schema_validation',step,['steps',index,'parameters',*problem.absolute_path],
                    problem.instance,[],problem.message)
    if binding_context is not None:
        from types import SimpleNamespace
        from external_authorization import plan_uses
        from knowledge_view import validate_knowledge_refs
        projected = []
        for step in proposal.steps:
            raw = step.model_dump(exclude={'resource_handles','skill_handles'})
            raw.update(resource_ids=step.resource_handles, skill_ids=step.skill_handles)
            if step.knowledge_refs:
                from knowledge_view import knowledge_index
                sources = {r['document_id']:r for r in knowledge_index(binding_context)}
                raw['knowledge_refs'] = [dict(r.model_dump(),
                    revision=r.revision or sources.get(r.document_id,{}).get('revision'),
                    sha256=r.sha256 or sources.get(r.document_id,{}).get('sha256')) for r in step.knowledge_refs]
            projected.append(PlanStep.model_validate(raw))
        view = SimpleNamespace(draft=SimpleNamespace(steps=projected))
        for name, check in (('external',plan_uses), ('knowledge',validate_knowledge_refs)):
            try:
                check(binding_context, view)
            except InvalidResource as error:
                if not getattr(error,'issues',None):
                    raise
                binding_issues.extend(error.issues)
                causes.append(error)
            checks[name] = {'status':'checked'}
    if proposal.environment_needs is not None:
        ctx = environment_context or {}
        available = ctx.get('source_policies', ())
        name = proposal.environment_needs.source_policy_id
        matches = [p for p in available if not name or p['id']==name]
        if len(matches)!=1 or not ctx.get('default_policy_digest'):
            binding_issues.append(dict(code='invalid_environment_source',field_path=['environment_needs','source_policy_id'],
                actual=name,allowed=[p['id'] for p in available],reason='Select one operator-provided source policy; backend policy context is required'))
    if binding_issues:
        binding_issues.extend(deferred_output_issues)
        error = InvalidResource('Logical input bindings invalid: ' + str(binding_issues))
        error.issues = binding_issues
        error.normalizations = conversions
        error.validation_checks = dict(checks)
        if causes:
            raise error from ExceptionGroup('Model binding validation failures', causes)
        raise error
    if proposal.environment_needs is not None:
        from environment_contracts import EnvironmentSpec, Origin, Requirement, RuntimeRequirement, SourcePolicy, digest
        if proposal.environment_spec is not None:
            raise InvalidResource('Choose semantic environment_needs or a legacy environment_spec, not both')
        context = environment_context or {}
        policies = [p for p in context.get('source_policies', ()) if not proposal.environment_needs.source_policy_id
                    or p['id'] == proposal.environment_needs.source_policy_id]
        if len(policies) != 1 or not context.get('default_policy_digest'):
            raise InvalidResource('Select an available environment source policy; backend context is required')
        needs = proposal.environment_needs
        origin = Origin(kind='model', reference='compiled-semantic-environment', source_digest=digest(needs))
        spec = EnvironmentSpec(source_policy=SourcePolicy.model_validate(policies[0]),
            default_policy_digest=context['default_policy_digest'],
            runtimes=tuple(RuntimeRequirement(language=lang, origin=origin, strength='soft') for lang in needs.languages),
            requirements=tuple(Requirement(**p.model_dump(), origin=origin, strength='soft') for p in needs.packages))
        proposal = proposal.model_copy(update={'environment_spec': spec, 'environment_needs': None})
    preceding = {}
    steps = []
    compilation_notices = []
    compilation_notices.extend('Exact resource reference normalized: ' + str(item) for item in conversions)
    for step in proposal.steps:
        # New proposals must not shadow executor-owned maps. Do not rename
        # handles or revalidate/upgrade historical approved bindings here.
        if step.id in {'previous', 'recovery'} or (set(step.inputs) | set(step.resource_handles)) & {'previous', 'recovery'}:
            raise InvalidResource('Input handles and step IDs must not use reserved namespaces: previous, recovery')
        for value in step.inputs:
            if value not in inputs and value not in preceding:
                raise InvalidResource('Unknown logical input handle or preceding step: ' + value[:128])
            if value in inputs and value in preceding:
                raise InvalidResource('Ambiguous logical input / step identity')
        def resolve(handles, kinds):
            values = []
            for handle in handles:
                ref = catalog.get(handle)
                if ref is None or ref.kind not in kinds:
                    raise InvalidResource('Unknown or incompatible logical resource handle: ' + handle[:128])
                values.append(ref.id)
            return tuple(values)
        resource_ids = resolve(step.resource_handles, {'tool', 'software', 'data'})
        skills = resolve(step.skill_handles, {'skill'})
        value = step.model_dump(exclude={'resource_handles', 'skill_handles'})
        if step.external_use is not None:
            if step.public_fetch is not None:
                raise InvalidResource('An external candidate cannot supply its own approved public_fetch policy')
            if step.execution_domain != 'offline':
                compilation_notices.append('Deferred external execution domain until scoped authorization: ' + step.id)
            # The model expresses intent. Only public_step/mcp_step, after the
            # existing authorization gate, can materialize execution authority.
            value['execution_domain'] = 'offline'
        value.update(resource_ids=resource_ids, skill_ids=skills,
            input_refs={name: inputs[name] for name in step.inputs if name in inputs})
        tools = {catalog[handle].id for handle in step.resource_handles if catalog[handle].kind == 'tool'}
        if len(tools) > 1 and step.tool_calls is None:
            raise InvalidResource('Multiple Tools in a model step require explicit tool_calls with approved argument domains and budgets')
        if step.tool_calls is not None:
            policy = map_tool_policy(step.tool_calls,lambda value:resolve((value,),{'tool'})[0],
                lambda value:inputs[value].id if value in inputs else value)
            for rule in policy['calls']:
                if rule['tool'] not in resource_ids:
                    raise InvalidResource('Tool call policy must use a selected tool capability')
            if tools != {rule['tool'] for rule in policy['calls']}:
                raise InvalidResource('Every selected Tool in a model step needs an explicit call rule')
            value['tool_calls'] = policy
        steps.append(PlanStep.model_validate(value))
        preceding[step.id] = step
    if proposal.environment_spec is not None and any(r.origin.kind != 'model' for r in (
            *proposal.environment_spec.requirements, *proposal.environment_spec.runtimes)):
        raise InvalidResource('Model environment proposals cannot claim user/document provenance')
    draft, notices = complete_model_dependencies(PlanDraft(goal=proposal.goal, steps=tuple(steps),
        limitations=proposal.limitations, environment_spec=proposal.environment_spec), records)
    notices = [*compilation_notices, *notices]
    from plan_repair import normalize_output_references
    draft, changes = normalize_output_references(draft)
    notices.extend('Output reference normalized: ' + str(change) for change in changes)
    validate_plan(draft, records, skill_ids=skill_ids, committed_inputs=artifacts,
                  binding_context=binding_context, checks_out=checks)
    return CompiledPlan(draft=draft, compilation=plan_compilation(draft, records, binding_revision)), notices


def bind_logical_inputs(draft, records):
    """Pin handles to trusted refs before Plan Gate; old ID plans keep shape."""
    catalog = logical_input_catalog(records)
    resource_catalog = logical_resource_catalog(records)
    by_id = {record.id for record in records}
    def identity(value):
        if value in by_id:
            if value in resource_catalog and resource_catalog[value].id != value:
                raise InvalidResource('Ambiguous Resource / Handle identity')
            return value
        return resource_catalog[value].id if value in resource_catalog else value
    steps = []
    for step in draft.steps:
        refs = dict(step.input_refs)
        for name in step.inputs:
            if name in catalog and name != catalog[name].id:
                if name in refs and refs[name] != catalog[name]:
                    raise InvalidResource('Input handle differs from registry binding')
                refs[name] = catalog[name]
        identifiers = tuple(identity(value) for value in step.resource_ids)
        skills = tuple(identity(value) for value in step.skill_ids)
        policy = step.tool_calls
        if policy is not None:
            from capability_contracts import ToolCallsPolicy
            policy = ToolCallsPolicy.model_validate(map_tool_policy(policy,identity,identity))
        steps.append(step.model_copy(update={'input_refs': refs, 'resource_ids': identifiers, 'skill_ids': skills,'tool_calls':policy})
            if refs != step.input_refs or identifiers != step.resource_ids or skills != step.skill_ids or policy != step.tool_calls else step)
    return draft.model_copy(update={'steps': tuple(steps)}) if tuple(steps) != draft.steps else draft


def execution_input_paths(request, records, locations):
    """Use verified staging paths after independent execution-end C10 admission."""
    permitted = set(request.allowed_resource_ids)
    mapping = {name: ref.id for name, ref in logical_input_catalog(records).items() if ref.id in permitted}
    if request.capability_scope is not None:
        verify_scope_request(request.capability_scope, request, records)
        scope = FinalCapabilityScope.model_validate(request.capability_scope)
        for name, identifier in scope.grant(request.step_id).input_bindings.items():
            if identifier in permitted and identifier in locations:
                if name in mapping and mapping[name] != identifier:
                    raise InvalidResource('Ambiguous execution input handle')
                mapping[name] = identifier
    result = {}
    by_id = {record.id: record for record in records if record.id in permitted}
    for name, identifier in mapping.items():
        if identifier not in by_id or by_id[identifier].kind != ResourceKind.DATA:
            raise InvalidResource('Input handle is outside the DATA grant')
        if identifier not in locations:
            raise InvalidResource('Approved input has no verified staged path')
        result[name] = locations[identifier]
    if request.capability_scope is not None and FinalCapabilityScope.model_validate(request.capability_scope).input_policy is not None:
        result = {name:path for name,path in result.items() if name not in by_id}
    return result


def execution_input_namespace(data_paths, upstream):
    """One consumer shape over native maps and Docker artifact descriptors."""
    from agent_types import ExecutionInputBindings
    if set(data_paths) & set(upstream):
        raise InvalidResource('Data handles conflict with upstream step names')
    result = dict(data_paths)
    for step, files in upstream.items():
        if isinstance(files, dict):
            result[step] = dict(files)
        elif isinstance(files, (list, tuple)):
            mapped = {}
            for artifact in files:
                name, location = artifact['filename'], artifact['location']
                if name in mapped:
                    raise InvalidResource('Ambiguous upstream filename in input bindings')
                mapped[name] = location
            result[step] = mapped
        else:
            raise InvalidResource('Unsupported upstream input binding shape')
    return ExecutionInputBindings.model_validate(result).root


def normalize_inputs(step, records, step_ids, artifacts=None):
    """One interpretation for planning, grants and staging; ambiguous identities are rejected."""
    by_id = {r.id: r for r in records}
    artifacts = artifacts or {}
    data, upstream = set(), set(step.depends_on)
    explicit = getattr(step, 'input_refs', {})
    if set(explicit) - set(step.inputs):
        raise InvalidResource('Input mapping contains an unused alias')
    for value in step.inputs:
        if value in artifacts:
            if value in by_id or value in step_ids or value in explicit:
                raise InvalidResource('Ambiguous Artifact / Resource / Step identity')
            origin = artifacts[value].step_id
            if origin not in step.depends_on:
                raise InvalidResource('Committed Artifact requires its preceding step dependency')
            upstream.add(origin)
            continue
        if value in explicit:
            reference = explicit[value]
            record = by_id.get(reference.id)
            if record is None or ResourceRef.from_record(record) != reference or not record.enabled:
                raise InvalidResource('Input mapping ResourceRef is unavailable or changed')
            if value in step_ids or (value in by_id and value != reference.id):
                raise InvalidResource('Ambiguous input alias cannot override an existing identity')
            value = reference.id
        if value in by_id and value in step_ids:
            raise InvalidResource("Ambiguous Step / Resource input identity")
        if value in step_ids:
            if value not in step.depends_on:
                raise InvalidResource("Step input requires an explicit preceding dependency")
            upstream.add(value)
        elif value in by_id:
            if by_id[value].kind != ResourceKind.DATA:
                raise InvalidResource("Only DATA resources may be used as resource inputs")
            data.add(value)
        else:
            raise InvalidResource("Input references an unbound DATA resource or uncommitted artifact: " + value[:128])
    return tuple(sorted(data)), tuple(sorted(upstream))


def committed_inputs(state):
    """Only current committed successful receipts supply Artifact identities."""
    from execution_steps import current_records, latest_artifacts
    result = {}
    identity = (state['owner_id'], state['request']['task_id'], state['request']['run_id'])
    eligible = []
    for record in current_records(state):
        req = record.request
        progress = state.get('steps', {}).get(req.step_id, {})
        if progress.get('status') != 'complete' or record.result.status != 'success':
            continue
        if record.result.execution_id != req.execution_id or req.execution_id not in progress.get('execution_ids', ()):
            raise InvalidResource('Committed receipt is not assigned to its claimed step')
        if (req.owner_id, req.task_id, req.run_id) != identity or req.binding_revision != state['binding_revision']:
            raise InvalidResource('Committed receipt has a different execution identity')
        eligible.append(record)
        for artifact in latest_artifacts([record]):
            if artifact.role in {'log', 'raw'}:
                continue
            if (artifact.owner_id, artifact.task_id, artifact.run_id) != identity or artifact.execution_id != req.execution_id:
                raise InvalidResource('Committed artifact identity does not match its receipt')
            result[artifact.id] = CommittedArtifactRef(id=artifact.id, owner_id=artifact.owner_id,
                task_id=artifact.task_id, run_id=artifact.run_id, execution_id=req.execution_id,
                step_id=req.step_id, sha256=artifact.original.sha256)
    latest_ids = {artifact.id for artifact in latest_artifacts(eligible)}
    return {key: ref for key, ref in result.items() if key in latest_ids}


def build_scope(state, records, *, prepared=None, input_policy=None, public_fetch_policies=()):
    from agent_types import TaskPlan
    from capability_types import PackageRequirement
    plan = TaskPlan.model_validate(state["plan"])
    if plan.compilation is not None and plan.compilation != plan_compilation(plan.draft, records, plan.binding_revision):
        raise InvalidResource('Compiled plan binding digest or revision changed')
    request = state["request"]
    identity = (state["owner_id"], request["task_id"], request["run_id"])
    if plan.draft.environment_spec is not None:
        from environment_contracts import EnvironmentIntent
        environment_intent = EnvironmentIntent.model_validate(state.get('environment_intent') or {})
        if (environment_intent.spec_digest != plan.draft.environment_spec.digest
                or any(s.environment_ref != 'run' for s in plan.draft.steps)):
            raise InvalidResource('Environment intent or step reference differs from plan')
    elif state.get('environment_intent') is not None:
        raise InvalidResource('Environment intent requires a compiled environment plan')
    by_id = {r.id: r for r in records}
    if len(by_id) != len(records):
        raise InvalidResource("Duplicate resource identity")
    for r in records:
        if r.owner_id not in {identity[0], "@system"} or not r.enabled:
            raise InvalidResource("Inaccessible or disabled resource")
    prepared = PreparedReceipt.model_validate(prepared.model_dump() if isinstance(prepared, PreparedReceipt) else prepared) if prepared else None
    if prepared and ((prepared.owner_id, prepared.task_id, prepared.run_id) != identity
            or prepared.plan_revision != plan.revision):
        raise InvalidResource("Prepared receipt identity differs from approved run")
    if prepared:
        for ref in prepared.resources:
            if ref.id not in by_id or ResourceRef.from_record(by_id[ref.id]) != ref:
                raise InvalidResource("Prepared receipt resource revision changed")
        step_ids = {s.id for s in plan.draft.steps}
        if set(prepared.step_bindings) - step_ids:
            raise InvalidResource("Prepared receipt names an unknown step")
    sources = []
    hard_versions = {}
    for item in state.get("capability_selection", {}).get("document_requirements", ()):
        source = RequirementSource.model_validate(item)
        if source.source_kind != "document_requirement":
            raise InvalidResource("Invalid document requirement provenance")
        requirement = PackageRequirement(ecosystem=source.ecosystem, name=source.name, version=source.version)
        key = (source.ecosystem, source.name.casefold())
        previous = hard_versions.get(key)
        if source.version is not None and previous is not None and not requirement.matches_version(previous.version):
            raise CapabilityConflict([{'code': 'document_requirement_conflict', 'requirements': [
                previous.model_dump(mode='json'), source.model_dump(mode='json')],
                'options': ['Use compatible documents', 'Revise the method and its dependency declarations', 'Stop']}])
        if source.version is not None:
            hard_versions[key] = source
        declared = any(source.ecosystem + ':' + source.name in step.dependency_ids for step in plan.draft.steps)
        used_ids = {identifier for step in plan.draft.steps for identifier in step.resource_ids}
        used = any(r.id in used_ids and ((r.kind == ResourceKind.SOFTWARE and
            getattr(r.definition, 'package_name', '').casefold() == source.name.casefold()) or
            (r.kind == ResourceKind.TOOL and source.ecosystem == 'tool' and r.definition.name == source.name)) for r in records)
        if not declared and not used:
            raise CapabilityConflict([{'code': 'document_dependency_has_no_applicable_step',
                'requirement': source.model_dump(mode='json'),
                'options': ['Declare the dependency on the steps that use this method', 'Use a compatible method', 'Stop']}])
        for r in records:
            if source.ecosystem == 'tool':
                if r.kind != ResourceKind.TOOL:
                    continue
            elif r.kind != ResourceKind.SOFTWARE:
                continue
            elif (source.ecosystem == 'r') != (r.definition.environment_id in {'r', 'local-r', 'seurat-pilot'}):
                continue
            name = getattr(r.definition, "package_name", None) if r.kind == ResourceKind.SOFTWARE else r.definition.name
            if (name and name.casefold() == source.name.casefold() and source.version is not None and
                    (r.definition.version is not None or r.kind == ResourceKind.TOOL) and
                    not requirement.matches_version(r.definition.version)):
                raise CapabilityConflict([{"code": "version_conflict", "resource_id": r.id,
                    "selected_version": r.definition.version, "requirement": source.model_dump(mode="json"),
                    "options": ["Change the user selection explicitly", "Use a compatible document or method",
                        "Revise the plan to remove the dependency", "Stop execution"]}])
        sources.append(source)
    grants = []
    artifacts = committed_inputs(state)
    skills = {s["resource_id"]: s for s in state.get("skill_manifest", ())}
    for step in plan.draft.steps:
        data, upstream = normalize_inputs(step, records, {s.id for s in plan.draft.steps}, artifacts)
        identifiers = set(step.resource_ids) | set(data)
        for skill_id in step.skill_ids:
            if skill_id not in skills:
                raise InvalidResource("Unknown or unapproved skill")
            identifiers.update(skills[skill_id].get("tool_revisions", ()))
            if skill_id in by_id:
                identifiers.add(skill_id)
        if prepared:
            prepared_ids = set(prepared.step_bindings.get(step.id, ()))
            if not prepared_ids <= {ref.id for ref in prepared.resources}:
                raise InvalidResource("Prepared step binding references an unreceipted tool")
            # Binding is explicit and must match a declared requirement, never broadcast to all steps.
            for identifier in prepared_ids:
                r = by_id[identifier]
                names = {"tool:" + r.definition.name, "tool:" + r.id}
                if r.kind == ResourceKind.SOFTWARE:
                    env = r.definition.environment_id
                    names.add(("r:" if env in {"r", "local-r", "seurat-pilot"} else "python:") + r.definition.package_name)
                selected_software = r.kind == ResourceKind.SOFTWARE and any(
                    i in by_id and by_id[i].kind == ResourceKind.SOFTWARE and
                    by_id[i].definition.package_name == r.definition.package_name and
                    by_id[i].definition.environment_id == r.definition.environment_id for i in step.resource_ids)
                if not names.intersection(step.dependency_ids) and not selected_software:
                    raise InvalidResource("Prepared tool lacks an approved applicable step dependency")
            identifiers.update(prepared_ids)
        absent = identifiers - by_id.keys()
        if absent:
            raise InvalidResource("Step references unbound resources: " + ", ".join(sorted(absent)))
        for identifier in tuple(identifiers):
            binding = getattr(by_id[identifier].definition, "binding", None)
            if getattr(binding, "backend", None) == "mcp":
                if binding.service_id not in by_id or by_id[binding.service_id].owner_id != by_id[identifier].owner_id:
                    raise InvalidResource("Missing or mismatched MCP service identity")
                identifiers.add(binding.service_id)
        refs = [ResourceRef.from_record(by_id[i]) for i in sorted(identifiers)]
        tool_calls = None
        if step.tool_calls is not None:
            from capability_contracts import ToolCallGrant, ToolCallsGrant
            tools = {ref.id: ref for ref in refs if ref.kind == 'tool'}
            allowed_data = {ref.id for ref in refs if ref.kind == 'data'}
            tool_outputs = {f'tool_outputs/{by_id[rule.tool].definition.name}/{output.filename or output.name}'
                for rule in step.tool_calls.calls if rule.tool in tools
                and by_id[rule.tool].definition.binding.backend == 'python' for output in step.outputs}
            logical = logical_input_catalog(records)
            rules = []
            for rule in step.tool_calls.calls:
                if rule.tool not in tools:
                    raise InvalidResource('Tool call policy refers to an unapproved tool')
                if rule.max_calls is None and not isolated_python_tool(by_id[rule.tool]):
                    raise InvalidResource('Tool calls require an explicit limit unless the binding supports offline isolation')
                bindings = {}
                for pointer, resource in rule.resource_bindings.items():
                    resource = logical[resource].id if resource in logical else resource
                    upstream_name = resource.split('/', 1)[0]
                    if resource not in tool_outputs and resource not in allowed_data and resource not in set(step.inputs).intersection(artifacts) and not (
                            '/' in resource and upstream_name in upstream and '..' not in resource.split('/')):
                        raise InvalidResource('Tool argument resource is outside the approved step inputs')
                    bindings[pointer] = resource
                rules.append(ToolCallGrant(tool_ref=tools[rule.tool], max_calls=rule.max_calls,
                    arguments=rule.arguments, resource_bindings=bindings))
            tool_calls = ToolCallsGrant(protocol=step.tool_calls.protocol,
                max_calls_per_step_attempt=step.tool_calls.max_calls_per_step_attempt, calls=tuple(rules))
        from public_fetch import compile_grant
        fetch = compile_grant(step, public_fetch_policies)
        if fetch is not None and any(r.kind != 'software' for r in refs):
            raise InvalidResource('Public fetch may select only approved software, never DATA, Tool, Skill or MCP')
        external_grant = state.get('external_step_grants', {}).get(step.id)
        if fetch is not None and fetch.policy.dynamic and external_grant is None:
            raise InvalidResource('Dynamic public fetch has no approved external resource')
        if step.external_use is not None and external_grant is None:
            raise InvalidResource('External resource requires user authorization before execution')
        external_refs = tuple(ResourceRef.model_validate(value)
                              for value in state.get('external_step_resources', {}).get(step.id, ()))
        if external_refs and (external_grant is None or not set(ref.id for ref in external_refs) <= identifiers
                or any(ref != ResourceRef.from_record(by_id[ref.id]) for ref in external_refs)):
            raise InvalidResource('External MCP resource revision differs from its step authorization')
        grants.append(StepCapabilityGrant(step_id=step.id, tool_calls=tool_calls, external_grant=external_grant,
            external_refs=external_refs,
            execution_domain=step.execution_domain, public_fetch=fetch, data_refs=tuple(r for r in refs if r.kind == "data"),
            tool_refs=tuple(r for r in refs if r.kind == "tool"), software_refs=tuple(r for r in refs if r.kind == "software"),
            skill_refs=tuple(r for r in refs if r.kind == "skill"), service_refs=tuple(r for r in refs if r.kind == "mcp_service"),
            upstream_steps=upstream, artifact_ids=tuple(sorted(i for i in step.inputs if i in artifacts)),
            artifact_refs=tuple(artifacts[i] for i in sorted(step.inputs) if i in artifacts),
            input_bindings={value: step.input_refs[value].id if value in step.input_refs else value
                for value in step.inputs}))
    resources = {ref.id: ref for grant in grants for ref in grant.references}
    return FinalCapabilityScope(owner_id=identity[0], task_id=identity[1], run_id=identity[2],
        plan_revision=plan.revision, binding_revision=plan.binding_revision, plan_digest=digest(plan.draft),
        resources=tuple(resources[i] for i in sorted(resources)), grants=tuple(grants),
        sources=tuple(sources), prepared=prepared, compilation=plan.compilation,
        input_policy=input_policy if input_policy is not None else (state.get('final_capability_scope') or {}).get('input_policy'),
        environment_intent=state.get('environment_intent'),
        recovery_obligation=(state.get('execution_repair') or {}).get('revision_obligation')
            or (state.get('final_capability_scope') or {}).get('recovery_obligation'),
        user_pins=tuple(ResourceRef.model_validate(p) for p in state.get("capability_selection", {}).get("user_pins", ())))


def verify_scope_request(scope, request, records):
    """Called after an independent authority lookup; request-carried scope is not approval evidence."""
    scope = FinalCapabilityScope.model_validate(scope.model_dump() if isinstance(scope, FinalCapabilityScope) else scope)
    if ((request.owner_id, request.task_id, request.run_id, request.plan_revision, request.binding_revision) !=
            (scope.owner_id, scope.task_id, scope.run_id, scope.plan_revision, scope.binding_revision)):
        raise InvalidResource("Execution scope identity or revision changed")
    grant = scope.grant(request.step_id)
    if request.execution_domain != grant.execution_domain:
        raise InvalidResource('Execution domain differs from approved step')
    if request.execution_domain == 'public_fetch':
        from public_fetch import request_grant
        request_grant(request)
    if request.capability_grant != grant.digest or tuple(sorted(request.allowed_resource_ids)) != grant.allowed_resource_ids:
        raise InvalidResource("Execution grant was changed or expanded")
    if request.capability_scope != scope.model_dump(mode="json"):
        raise InvalidResource("Execution scope differs from authoritative approval")
    by_id = {r.id: r for r in records}
    for ref in grant.references:
        if ref.id not in by_id or not by_id[ref.id].enabled or ResourceRef.from_record(by_id[ref.id]) != ref:
            raise InvalidResource("Execution resource identity, enabled state or exact revision changed")
    if grant.upstream_steps:
        if request.step_context is None or set(request.step_context.inputs) != set(grant.upstream_steps):
            raise InvalidResource('Execution lacks the approved committed step inputs')
        actual = {a.id: (step, a) for step, values in request.step_context.inputs.items() for a in values}
        for ref in grant.artifact_refs:
            if ref.id not in actual:
                raise InvalidResource('Approved committed Artifact is missing')
            step, item = actual[ref.id]
            if (step, item.original.sha256, item.execution_id, item.owner_id, item.task_id, item.run_id) != (
                    ref.step_id, ref.sha256, ref.execution_id, ref.owner_id, ref.task_id, ref.run_id):
                raise InvalidResource('Committed Artifact was changed or remapped')
    return grant


def repair_execution_projection(scope, request, authority):
    """Bounded repair of an omitted projection only; call BEFORE creating any execution receipt.

    The caller must load the scope/authority from SQL and independently revalidate
    the returned request. Submitted/unknown requests must be queried unchanged.
    """
    scope = FinalCapabilityScope.model_validate(scope.model_dump() if isinstance(scope, FinalCapabilityScope) else scope)
    if (request.owner_id, request.task_id, request.run_id, request.plan_revision, request.binding_revision) != (
            scope.owner_id, scope.task_id, scope.run_id, scope.plan_revision, scope.binding_revision):
        raise InvalidResource('Identity or version conflict requires approval; projection repair is unavailable')
    grant = scope.grant(request.step_id)
    if not set(request.allowed_resource_ids) <= set(grant.allowed_resource_ids):
        raise InvalidResource('Repair cannot remove an unapproved resource silently')
    if request.capability_scope not in (None, scope.model_dump(mode='json')) or request.capability_authority not in (None, authority):
        raise InvalidResource('Scope version conflict cannot be repaired as a transport omission')
    repaired = request.model_copy(update={'allowed_resource_ids': grant.allowed_resource_ids,
        'capability_scope': scope.model_dump(mode='json'), 'capability_grant': grant.digest, 'capability_authority': authority})
    changed = [k for k, v in repaired.model_dump(mode='json').items() if request.model_dump(mode='json').get(k) != v]
    return repaired, {'code': 'approved_projection_restored', 'fields': changed,
        'scope_digest': scope.digest, 'grant_digest': grant.digest} if changed else None
