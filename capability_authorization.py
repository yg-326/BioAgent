"""Independent, current-state verification shared by all execution boundaries."""
from capability_contracts import FinalCapabilityScope
from capability_resolver import verify_scope_request
from resources import ConcurrentUpdate, InvalidResource, UserContext
from runtime_store import scope_key


async def approved_plan_view(store, key):
    """Read the protected approval projection, never a State-supplied approval label."""
    from agent_types import ApprovedPlanView, TaskPlan
    packet = await store.capability_authority(key)
    if packet is None:
        raise InvalidResource('Approved plan requires an authoritative SQL approval')
    scope = FinalCapabilityScope.model_validate(packet['scope'])
    raw_plan = packet.get('projection', {}).get('plan')
    if raw_plan is None and scope.compilation is None:
        # Older protected approvals may omit a projection. The SQL plan still
        # must match the exact immutable scope; no caller/State fallback.
        raw_plan = (await store.load(key)).get('plan')
    plan = TaskPlan.model_validate(raw_plan)
    if plan.approval_actor != packet['actor']:
        raise ConcurrentUpdate('SQL approved plan projection differs from its protected scope')
    return ApprovedPlanView(plan=plan, scope=scope, approval_ref=packet['reference'])


async def verify_current_scope(store, repository, request):
    key = scope_key(request.owner_id, request.task_id, request.run_id)
    packet = await store.capability_authority(key)
    if packet is None:
        if request.capability_scope is not None:
            raise InvalidResource("Request has no authoritative SQL capability approval")
        return None
    if repository is None:
        raise InvalidResource("Independent resource verification is not configured")
    if request.capability_authority != packet['reference']:
        raise ConcurrentUpdate("Request carries an expired capability approval")
    scope = FinalCapabilityScope.model_validate(packet['scope'])
    from capability_contracts import digest
    if scope.environment_intent is not None or request.environment_binding_digest is not None:
        from environment_authorization import verify_environment_request
        await verify_environment_request(store, request, scope)
    state = await store.load(key)
    plan = state.get('plan', {})
    if not plan.get('approved') or digest(plan.get('draft')) != scope.plan_digest:
        raise ConcurrentUpdate('Current plan no longer matches its SQL scope approval')
    if scope.compilation is not None and plan.get('compilation') != scope.compilation.model_dump(mode='json'):
        raise ConcurrentUpdate('Compiled plan metadata differs from its SQL approval')
    context = UserContext(user_id=request.owner_id)
    if await repository.task_binding_revision(context, request.task_id) != scope.binding_revision:
        raise ConcurrentUpdate("Current task binding differs from capability approval")
    records = {r.id: r for r in await repository.task_resources(context, request.task_id)}
    for source in scope.sources:
        if source.source_kind == 'document_requirement':
            doc = records.get(source.source_id)
            if (doc is None or doc.revision != source.source_revision or
                    getattr(doc.definition, 'artifact', None) is None or doc.definition.artifact.sha256 != source.source_digest):
                raise InvalidResource('Document dependency provenance is stale or unavailable')
    prepared = {r.id: r for r in scope.prepared.resources} if scope.prepared else {}
    step_scope = scope.grant(request.step_id)
    external = {ref.id: ref for ref in step_scope.external_refs}
    if external and step_scope.external_grant is None:
        raise InvalidResource('External MCP resources have no approval')
    for reference in step_scope.references:
        if reference.id in prepared:
            current = await repository.get(context, reference.id)
            if current.revision != reference.revision:
                raise ConcurrentUpdate("Prepared resource is stale")
            records[current.id] = current
        elif reference.id in external:
            head = await repository.get(context, reference.id)
            current = await repository.get(context, reference.id, revision=reference.revision)
            from capability_contracts import ResourceRef
            if not head.enabled or reference != external[reference.id] or ResourceRef.from_record(current) != reference:
                raise ConcurrentUpdate('External MCP resource changed or was disabled')
            records[current.id] = current
        elif reference.id not in records:
            raise InvalidResource("Approved resource was disabled or unbound")
    grant = verify_scope_request(scope, request, list(records.values()))
    if grant.external_grant is not None:
        from external_authorization import validate_public_use, verify_grant

        use = await verify_grant(store, request.owner_id, request.task_id, grant.external_grant)
        if grant.public_fetch:
            validate_public_use(use, grant.public_fetch)
    for ref in grant.software_refs:
        definition = records[ref.id].definition
        if definition.package_name and ref.version is None:
            actual = [records[r.id].definition for r in grant.software_refs if r.version is not None and
                r.id in prepared and records[r.id].definition.package_name == definition.package_name and
                records[r.id].definition.environment_id == definition.environment_id]
            if not actual:
                raise InvalidResource('Package execution requires an exact verified prepared version')
    return grant


async def original_execution_approval(store, request):
    """Read immutable approval evidence for a SQL-anchored historical receipt.

    This cannot authorize new execution: all dispatch still uses current scope.
    """
    from capability_persistence import authority
    from agent_types import ApprovedPlanView, TaskPlan
    key = scope_key(request.owner_id, request.task_id, request.run_id)
    saved = await store.get_execution(request)
    if not saved or saved.get('result') is None or request.capability_authority is None:
        raise InvalidResource('Original execution requires a durable receipt and approval')
    packet = await authority(store, key, reference=request.capability_authority)
    if packet is None or packet['scope'] != request.capability_scope:
        raise InvalidResource('Original SQL approval differs from execution scope')
    scope = FinalCapabilityScope.model_validate(packet['scope'])
    if (scope.owner_id, scope.task_id, scope.run_id, scope.plan_revision, scope.binding_revision) != (
            request.owner_id, request.task_id, request.run_id, request.plan_revision, request.binding_revision):
        raise InvalidResource('Original SQL approval belongs to another execution identity')
    if scope.grant(request.step_id).digest != request.capability_grant:
        raise InvalidResource('Original SQL step grant changed')
    plan = TaskPlan.model_validate(packet['projection']['plan'])
    if plan.approval_actor != packet['actor']:
        raise InvalidResource('Original SQL plan actor changed')
    return ApprovedPlanView(plan=plan, scope=scope, approval_ref=packet['reference']), packet['projection']


async def independently_authorize(executor, request):
    """Endpoints reread SQL/Registry, rather than trusting the producer's request object."""
    if request.capability_scope is None:
        # A stripped scope cannot downgrade a protected run to the legacy protocol.
        packet = await executor.store.capability_authority(scope_key(request.owner_id, request.task_id, request.run_id))
        if packet is not None:
            raise InvalidResource("Protected run cannot execute a legacy capability request")
        return
    scope = FinalCapabilityScope.model_validate(request.capability_scope)
    policy = scope.grant(request.step_id).tool_calls
    if policy is not None and policy.protocol not in getattr(executor, 'tool_call_policy_protocols', ()):
        raise InvalidResource('This executor cannot enforce the approved Tool call policy')
    from celery_execution import ExecutionAuthorization
    await ExecutionAuthorization(executor.store, getattr(executor, 'resource_repository', None), admission_executor=executor)(request)
    if request.execution_domain == 'public_fetch':
        verify=getattr(executor,'_verify_public_policy',None)
        if not callable(verify): raise InvalidResource('Execution consumer does not support public-fetch/v1')
        await verify(request)
    scope = FinalCapabilityScope.model_validate(request.capability_scope)
    repository = executor.resource_repository
    for ref in scope.grant(request.step_id).software_refs:
        record = await repository.get(UserContext(user_id=request.owner_id), ref.id, revision=ref.revision)
        if record.definition.executable:
            verify = getattr(executor, 'verify_software', None)
            fact = await verify(owner_id=request.owner_id, task_id=request.task_id, run_id=request.run_id,
                resource=record) if callable(verify) else {'status': 'unverified'}
            state = await executor.store.load(scope_key(request.owner_id, request.task_id, request.run_id))
            prior = state.get('dependency_receipt', {}).get('verification', {}).get('resource:' + ref.id)
            from execution import require_cli_evidence
            require_cli_evidence(prior, fact)
