"""Read-only task inventory derived from bindings, progress and current receipts.

This projection neither stages files nor grants access. SQL approvals and the
executor's input mapping remain the authority for every actual read.
"""


def task_data_catalog(state, *, records=None):
    from capability_resolver import logical_resource_manifest

    request = state['request']
    manifest = logical_resource_manifest(records) if records is not None else state.get('resource_manifest', ())
    plan = state.get('plan', {}).get('draft', {})
    steps = plan.get('steps', ())
    active_id = state.get('step_id')
    active = next((s for s in steps if s['id'] == active_id), {})
    progress = state.get('steps', {})
    scope = state.get('final_capability_scope') or {}
    grants = scope.get('grants', ())
    grant = next((g for g in grants if g['step_id'] == active_id), {})
    approved = bool(state.get('plan', {}).get('approved')) and scope.get('plan_revision') == state.get('plan', {}).get('revision')
    permitted = {ref['id'] for ref in grant.get('data_refs', ())} if approved else set()
    selected = set(request.get('input_resource_ids', ()))
    selected.update(ref['id'] for g in grants for ref in g.get('data_refs', ()))
    raw = []
    for row in manifest:
        if row.get('kind') != 'data' or not row.get('input_handle'):
            continue
        if selected and row['id'] not in selected:
            continue
        handle = next((name for name, target in grant.get('input_bindings', {}).items()
                       if target == row['id']), row['input_handle'])
        raw.append({'handle': handle, 'name': row['name'], 'description': row.get('description', ''),
                    'source': 'task_input', 'state': 'registered', 'revision': row.get('revision'),
                    'version': row.get('version'), 'sha256': row.get('sha256'),
                    'readable_in_active_step': row['id'] in permitted})

    latest = {}
    for record in state.get('executions', ()):
        req, result = record['request'], record['result']
        producer = req.get('step_id')
        item = progress.get(producer, {})
        if req['execution_id'] not in item.get('execution_ids', ()) or result.get('status') != 'success':
            continue
        if any(req.get(key) != expected for key, expected in (
                ('owner_id', state.get('owner_id')), ('task_id', request['task_id']), ('run_id', request['run_id']))):
            continue
        context = req.get('step_context') or {}
        if context and context.get('attempt') != item.get('attempt', 1):
            continue
        for artifact in result.get('artifacts', ()):
            if artifact.get('role') in {'log', 'raw', 'input'}:
                continue
            if any(artifact.get(key) != req.get(key) for key in ('owner_id', 'task_id', 'run_id', 'execution_id')):
                continue
            name = artifact.get('title') or artifact['original']['filename']
            latest[producer, name] = (req, artifact)

    outputs = []
    declared = {(s['id'], o.get('filename') or o['name']): o for s in steps for o in s.get('outputs', ())}
    for producer, name in sorted(declared.keys() | latest.keys()):
        item = progress.get(producer, {})
        found = latest.get((producer, name))
        committed = bool(found) and item.get('status') == 'complete'
        same_attempt = bool(found) and producer == active_id and item.get('status') != 'complete'
        readable = False
        mapping = None
        if approved and same_attempt:
            readable, mapping = True, ['previous', name]
        elif approved and committed and producer in grant.get('upstream_steps', ()):
            selectors = active.get('upstream_outputs', {}).get(producer)
            selected_ids = set(grant.get('artifact_ids', ()))
            explicit_only = selected_ids and producer not in active.get('inputs', ())
            readable = (selectors is None or name in selectors) and (not explicit_only or found[1]['id'] in selected_ids)
            if readable:
                mapping = [producer, name]
        row = {'name': name, 'producer_step': producer, 'source': 'step_output',
               'description': declared.get((producer, name), {}).get('description', ''),
               'state': 'committed' if committed else 'produced_uncommitted' if found else 'not_produced',
               'readable_in_active_step': bool(readable)}
        if found:
            req, artifact = found
            row['execution_domain']=req.get('execution_domain','offline')
            row.update(execution_id=req['execution_id'], attempt=(req.get('step_context') or {}).get('attempt'),
                       sha256=artifact['original']['sha256'], artifact_id=artifact['id'])
        if mapping:
            row['input_mapping'] = mapping
        outputs.append(row)
    return {'task_id': request['task_id'], 'run_id': request['run_id'], 'raw_inputs': raw, 'outputs': outputs,
            'authority': 'Metadata only. Read only injected inputs. Registered but unreadable data require a validated recovery plan revision; never scan host paths.'}
