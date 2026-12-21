"""User decisions authorizing external destinations, scoped to the existing SQL run."""
from __future__ import annotations

from datetime import UTC, datetime

from pydantic import Field, model_validator
from sqlalchemy import JSON, DateTime, String, select
from sqlalchemy.orm import Mapped, mapped_column

from external_discovery import ExternalCandidate, ExternalGrantRef
from resources import ConcurrentUpdate, InvalidResource, ResourceNotFound, StrictModel
from runtime_store import RunRow, RuntimeBase, scope_key


class ExternalMCPReviewRequired(InvalidResource):
    def __init__(self, candidate_id, tools, *, step_id=None, schema_digest=None):
        super().__init__('Discovered MCP operations or arguments require a revised confirmation')
        self.candidate_id = candidate_id
        self.step_id, self.schema_digest = step_id, schema_digest
        self.tools = [{'name': tool.name, 'required_fields': tool.input_schema.get('required', []),
                       'available_fields': list(tool.input_schema.get('properties', {}))[:32],
                       'input_schema': tool.input_schema, 'output_schema': tool.output_schema}
                      for tool in tools[:30] if isinstance(tool.input_schema, dict)]


class ExternalAuthorizationRejected(InvalidResource):
    code = 'external_authorization_rejected'


class ExternalMCPUnavailable(InvalidResource):
    code = 'external_mcp_unavailable'


class ExternalMCPAccessDenied(ExternalMCPUnavailable):
    code = 'external_mcp_access_denied'


def mcp_connection_failure(error, message):
    """Classify structured remote HTTP refusal before a Tool is invoked."""
    from execution_evidence import exception_chain
    pending, seen = [error], set()
    while pending:
        for source in exception_chain(pending.pop(), classification=True):
            if id(source) in seen:
                continue
            seen.add(id(source))
            if isinstance(source, BaseExceptionGroup):
                pending.extend(source.exceptions)
            status = getattr(getattr(source,'response',None),'status_code',None)
            if type(status) is int and status in {401,403}:
                failure = ExternalMCPAccessDenied('The approved MCP endpoint refused access (HTTP ' + str(status) + ')')
                failure.status_code = status
                return failure
    return ExternalMCPUnavailable(message)


class ExternalMCPSchemaChanged(InvalidResource):
    code = 'external_mcp_schema_changed'


class ExternalUse(StrictModel):
    """Server-projected scope shown to the user before creating an authority."""

    candidate: ExternalCandidate
    operations: tuple[str, ...] = Field(min_length=1, max_length=8)
    transmitted_fields: tuple[str, ...] = Field(max_length=16)
    purpose: str = ''
    schema_digest: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$', exclude_if=lambda value: value is None)
    request_binding: dict | None = Field(default=None, exclude_if=lambda value: value is None)
    redirect_hosts: tuple[str, ...] = Field(default=(), max_length=8, exclude_if=lambda value:not value)

    @model_validator(mode='after')
    def additional_destinations(self):
        from external_discovery import validate_redirect_hosts
        validate_redirect_hosts(self.redirect_hosts)
        if self.redirect_hosts and (self.candidate.kind != 'public_fetch'
                or self.operations != ('download',) or self.request_binding is not None
                or set(self.transmitted_fields) != {'public_url'}):
            raise ValueError('Additional destinations apply only to public download scopes without a payload')
        return self

    @property
    def digest(self):
        from public_fetch import digest
        scope = [self.candidate.kind, self.candidate.url, self.candidate.source_record.split('@', 1)[0],
                 self.operations, self.transmitted_fields]
        if self.request_binding is not None:
            scope.append(self.request_binding)
        if self.redirect_hosts:
            scope.append(sorted(self.redirect_hosts))
        return digest([*scope, self.schema_digest] if self.schema_digest else scope)

    def covers(self, other):
        return (self.candidate.kind, self.candidate.url, self.candidate.source_record.split('@', 1)[0]) == (
            other.candidate.kind, other.candidate.url, other.candidate.source_record.split('@', 1)[0]
        ) and set(other.redirect_hosts) <= set(self.redirect_hosts) and self.request_binding == other.request_binding and set(other.operations) <= set(self.operations) and set(other.transmitted_fields) <= set(self.transmitted_fields) and (
            not other.schema_digest or self.schema_digest == other.schema_digest)

    @property
    def review_id(self):
        return 'external_' + self.digest[:24]


def validate_public_use(use, grant):
    """One exact public-operation contract for SQL admission and proxy renewal."""
    api = grant.spec.api_request
    operation = 'request:' + api.method if api else 'download'
    if (use.candidate.kind != 'public_fetch' or operation not in use.operations
            or grant.spec.urls != (use.candidate.url,)
            or not set(grant.spec.redirect_hosts) <= set(use.redirect_hosts)):
        raise InvalidResource('Public execution differs from its authorized resource or operation')
    if api:
        if (use.request_binding != api.model_dump(mode='json')
                or set(use.transmitted_fields) != set(api.input.fields)):
            raise InvalidResource('API data scope changed after authorization')
    elif use.request_binding is not None or set(use.transmitted_fields) != {'public_url'}:
        raise InvalidResource('Public download differs from its authorized data scope')


def external_plan_projection(state, plan=None):
    """Current derived references only; immutable scopes/receipts retain history."""
    from agent_types import TaskPlan
    raw = plan if plan is not None else state.get('plan')
    current = raw if isinstance(raw, TaskPlan) else TaskPlan.model_validate(raw) if raw else None
    previous_raw = state.get('plan')
    previous = TaskPlan.model_validate(previous_raw) if previous_raw else None
    prior_steps = {s.id: s for s in previous.draft.steps} if previous else {}
    grants, resources = {}, {}
    for step in current.draft.steps if current else ():
        prior = prior_steps.get(step.id)
        if step.external_use is None or prior is None or prior.external_use != step.external_use:
            continue
        if step.id in state.get('external_step_grants', {}):
            grants[step.id] = state['external_step_grants'][step.id]
        refs = state.get('external_step_resources', {}).get(step.id, ())
        # Unmaterialized/replaced Tools must reenter the existing materializer.
        tools = {r['id'] for r in refs if r.get('kind') == 'tool'}
        if tools and tools == set(step.resource_ids):
            resources[step.id] = refs
    return {'external_step_grants': grants, 'external_step_resources': resources}


class ExternalSchemaReview(StrictModel):
    tool: str = Field(min_length=1)
    digest: str = Field(pattern=r'^[0-9a-f]{64}$')


class ExternalToolEvidence(StrictModel):
    name: str = Field(min_length=1)
    required_fields: tuple[str, ...] = ()
    available_fields: tuple[str, ...] = ()
    input_schema: dict
    output_schema: dict | None = None


class ExternalGrantRow(RuntimeBase):
    __tablename__ = 'bioagent_external_grants'

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    task_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    decision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    use_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    use: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class ExternalGrantView(StrictModel):
    id: str
    task_id: str | None
    use: ExternalUse
    created_at: datetime


async def list_grants(store, owner_id):
    async with store.sessions() as session:
        rows = await session.scalars(select(ExternalGrantRow).where(
            ExternalGrantRow.owner_id == owner_id, ExternalGrantRow.revoked_at.is_(None))
            .order_by(ExternalGrantRow.created_at.desc(), ExternalGrantRow.id).limit(100))
        return [ExternalGrantView(id=row.id, task_id=row.task_id, use=row.use,
                                 created_at=row.created_at.replace(tzinfo=UTC))
                for row in rows if row.owner_id == owner_id]


def check_choices(pending, reply):
    approved = {}
    offered = {}
    entries = (pending.payload.get('external_resources_by_candidate', {}).get(reply.candidate_id, ())
               if reply.candidate_id else pending.payload.get('external_resources', ()))
    for raw in entries:
        use = ExternalUse.model_validate(raw['use'])
        if raw['id'] != use.review_id:
            raise ConcurrentUpdate('External review evidence changed')
        offered[raw['id']] = use
    for choice in reply.external_choices:
        if choice.candidate_id in approved or choice.candidate_id not in offered:
            raise InvalidResource('Choose each external resource from the current confirmation once')
        approved[choice.candidate_id] = choice.choice
    if set(approved) != set(offered):
        raise InvalidResource('Confirm or reject each displayed external resource')
    return [(offered[key], value) for key, value in sorted(approved.items())]


def review_resources(uses):
    return [{'id': use.review_id, 'candidate_handle': use.candidate.handle, 'use': use.model_dump(mode='json')} for use in uses]


async def record_choices(store, state, pending, reply):
    from public_fetch import digest

    choices = check_choices(pending, reply)
    if not choices:
        return ()
    if reply.action != 'accept' or pending.kind != 'plan':
        raise InvalidResource('External access must be authorized in the Plan Gate')
    owner_id = state['owner_id']
    task_id, run_id = (state['request'][name] for name in ('task_id', 'run_id'))
    key = scope_key(owner_id, task_id, run_id)
    refs = []
    async with store.transaction() as session:
        await store.assert_fence(session, key)
        row = await session.get(RunRow, key, with_for_update=True)
        current = (row.state.get('pending_decision') or {}) if row and not row.state.get('terminal') else {}
        if (current.get('id'), current.get('fingerprint')) != (pending.id, reply.fingerprint):
            raise ConcurrentUpdate('External resource decision changed before authorization')
        for use, choice in choices:
            if choice == 'reject':
                continue
            value = use.model_dump(mode='json')
            identifier = digest([key, pending.id, use.digest, choice])
            existing = await session.get(ExternalGrantRow, identifier)
            if existing is None:
                session.add(ExternalGrantRow(id=identifier, owner_id=owner_id,
                    task_id=task_id if choice == 'task' else None, decision_id=pending.id,
                    use_digest=use.digest, use=value, created_at=datetime.now(UTC).replace(tzinfo=None)))
            elif existing.revoked_at or existing.use != value or existing.owner_id != owner_id:
                raise ConcurrentUpdate('External authorization was revoked or changed')
            refs.append(ExternalGrantRef(id=identifier, digest=use.digest))
    return tuple(refs)


async def find_grant(store, owner_id, task_id, use):
    async with store.sessions() as session:
        rows = await session.scalars(select(ExternalGrantRow).where(ExternalGrantRow.owner_id == owner_id,
            ExternalGrantRow.task_id.in_([task_id]) | ExternalGrantRow.task_id.is_(None),
            ExternalGrantRow.revoked_at.is_(None)).order_by(ExternalGrantRow.created_at.desc()))
        for row in rows:
            saved = ExternalUse.model_validate(row.use)
            if row.owner_id == owner_id and row.task_id in (None, task_id) and saved.covers(use):
                return ExternalGrantRef(id=row.id, digest=row.use_digest)
    return None


async def verify_grant(store, owner_id, task_id, ref):
    ref = ExternalGrantRef.model_validate(ref)
    async with store.sessions() as session:
        row = await session.get(ExternalGrantRow, ref.id)
        if (row is None or row.owner_id != owner_id or row.task_id not in (None, task_id)
                or row.revoked_at or row.use_digest != ref.digest):
            raise ExternalAuthorizationRejected('External authorization is unavailable or revoked')
        use = ExternalUse.model_validate(row.use)
        if use.digest != ref.digest:
            raise ExternalAuthorizationRejected('External authorization scope has changed')
        return use


async def revoke_grant(store, owner_id, grant_id):
    async with store.transaction() as session:
        row = await session.get(ExternalGrantRow, grant_id, with_for_update=True)
        if row is None or row.owner_id != owner_id:
            raise ResourceNotFound('External authorization not found')
        if row.revoked_at is None:
            row.revoked_at = datetime.now(UTC).replace(tzinfo=None)


def registered_mcp_intents(proposal, records, *, issues=None, causes=None):
    """Project exact Registry choices into unapproved public intents, never grants."""
    from capability_resolver import canonical_resource_reference, logical_resource_catalog
    from external_discovery import ExternalCandidate, ExternalPlanUse
    from public_fetch import digest
    by_id = {record.id: record for record in records}
    catalog = logical_resource_catalog(records)
    candidates, steps = {}, []
    own_issues, own_causes = [], []
    allowed = {h for h, ref in catalog.items() if ref.kind in {'tool', 'software', 'data'}}
    for index, step in enumerate(proposal.steps):
        selected=[]
        for number, token in enumerate(step.resource_handles):
            try:
                handle = canonical_resource_reference(token, allowed, catalog, records,
                    step_id=step.id, field_path=['steps',index,'resource_handles',number])
            except InvalidResource:
                continue  # The compiler reports this exact field through the same resolver.
            selected.append(catalog[handle])
        dynamic = []
        for ref in selected:
            record = by_id[ref.id]
            binding = getattr(record.definition, 'binding', None)
            service = by_id.get(getattr(binding, 'service_id', None))
            if (getattr(binding, 'backend', None) == 'mcp' and service is not None
                    and service.definition.source.startswith('dynamic-mcp:')):
                dynamic.append((record, service))
        if not dynamic or step.external_use is not None:
            steps.append(step)
            continue
        tool, service = dynamic[0]
        policy = step.tool_calls
        parameters = step.parameters
        safe = len(dynamic) == len(selected) == len(step.resource_handles) == 1 and not any((step.inputs,step.depends_on,
            step.skill_handles,step.knowledge_refs,step.memory_requirements))
        if policy:
            safe = safe and len(policy.calls)==1 and policy.calls[0].arguments.mode=='exact' and policy.calls[0].max_calls==1
            try:
                call_handle = canonical_resource_reference(policy.calls[0].tool,
                    {h for h,ref in catalog.items() if ref.id==tool.id}, catalog, records,
                    step_id=step.id, field_path=['steps',index,'tool_calls','calls',0,'tool']) if len(policy.calls)==1 else None
            except InvalidResource:
                call_handle = None
            safe = safe and call_handle is not None
            if safe:
                values=policy.calls[0].arguments.value
                safe = not parameters or parameters==values
                parameters=values
        if not safe:
            error=InvalidResource('Registered dynamic MCP requires one independent exact public call')
            error.issues=[dict(code='invalid_external_binding',step_id=step.id,
                field_path=['steps',index,'resource_handles'],actual=list(step.resource_handles),allowed=[],
                reason='Keep this public operation independent; no implicit private input or multi-call authorization')]
            own_issues.extend(error.issues)
            own_causes.append(error)
            steps.append(step)
            continue
        if not tool.enabled or not service.enabled or tool.definition.binding.service_revision != service.revision:
            raise ConcurrentUpdate('Registered MCP identity is disabled or stale')
        candidate=ExternalCandidate(kind='mcp',channel='registered_mcp',source_record=service.definition.source.removeprefix('dynamic-mcp:'),
            name=tool.definition.name,url=str(service.definition.connection.url),evidence_url=str(service.definition.connection.url),
            description=tool.definition.description,tool_hints={'registered_tool_ids':(tool.id,),
                'schema_digest':(digest([tool.definition.input_schema,tool.definition.output_schema]),)})
        candidates[candidate.handle]=candidate.model_dump(mode='json')
        steps.append(step.model_copy(update={'resource_handles':(), 'tool_calls':None,'parameters':parameters,
            'external_use':ExternalPlanUse(candidate_id=candidate.handle,operation='mcp_list_and_call',
                purpose=step.goal[:250],remote_tool_name=tool.definition.binding.remote_name)}))
    if issues is not None:
        issues.extend(own_issues)
        if causes is not None: causes.extend(own_causes)
    elif own_issues:
        error = InvalidResource('Registered dynamic MCP bindings invalid')
        error.issues = own_issues
        raise error from ExceptionGroup('Registered MCP binding failures', own_causes)
    return proposal.model_copy(update={'steps':tuple(steps)}), candidates


def plan_uses(state, plan):
    from types import SimpleNamespace
    uses, issues = {}, []
    causes = []
    for index, step in enumerate(plan.draft.steps):
        intent = step.external_use
        local = []
        if intent is not None and state.get('steps',{}).get(step.id,{}).get('status') != 'complete':
            def add(field, actual, allowed, reason):
                local.append(dict(code='invalid_external_binding',step_id=step.id,
                    field_path=['steps',index,*field],actual=actual,allowed=list(allowed),reason=reason))
            raw = state.get('external_candidates',{}).get(intent.candidate_id)
            if raw is None or intent.candidate_id in state.get('external_exclusions',()):
                add(['external_use','candidate_id'],intent.candidate_id,
                    [h for h in state.get('external_candidates',{}) if h not in state.get('external_exclusions',())],
                    'Select a recorded, non-declined candidate')
            for field in ('input_refs','skill_ids','tool_calls','knowledge_refs','memory_requirements'):
                if getattr(step,field,None):
                    add([field],str(getattr(step,field)),[], 'External steps cannot inherit private capabilities or context')
            if intent.operation != 'api_request':
                for field in ('inputs','depends_on'):
                    if getattr(step,field,None):
                        add([field],list(getattr(step,field)),[], 'Independent external access cannot inherit private inputs')
            if raw is not None:
                candidate = ExternalCandidate.model_validate(raw)
                operations = ['download','api_request'] if candidate.kind=='public_fetch' else ['mcp_discover','mcp_list_and_call']
                if intent.operation not in operations:
                    add(['external_use','operation'],intent.operation,operations,'Operation must match candidate kind')
            if local:
                issues.extend(local)
                continue
        try:
            uses.update(_plan_uses(state, SimpleNamespace(draft=SimpleNamespace(steps=(step,)))))
        except InvalidResource as error:
            causes.append(error)
            issues.append(dict(code='invalid_external_binding', step_id=step.id,
                field_path=['steps',index,'external_use'], actual=step.external_use.model_dump(mode='json') if step.external_use else None,
                allowed=list(state.get('external_candidates',{})), reason=str(error)))
    if issues:
        error = InvalidResource('External bindings invalid: ' + str(issues))
        error.issues = issues
        if causes:
            raise error from ExceptionGroup('External binding validation failures', causes)
        raise error
    return uses


def _plan_uses(state, plan):
    uses = {}
    for step in plan.draft.steps:
        intent = step.external_use
        if intent is None or state.get('steps', {}).get(step.id, {}).get('status') == 'complete':
            continue
        if intent.candidate_id in state.get('external_exclusions', ()):
            raise InvalidResource('This external resource was declined for the current run')
        raw = state.get('external_candidates', {}).get(intent.candidate_id)
        if raw is None:
            raise InvalidResource('External resource has no discovery evidence in this run')
        candidate = ExternalCandidate.model_validate(raw)
        if candidate.handle != intent.candidate_id:
            raise InvalidResource('External candidate identity changed')
        api = intent.api_request if intent.operation == 'api_request' else None
        if api:
            binding = api.input
            if (tuple(step.inputs) != (binding.source_step,) or tuple(step.depends_on) != (binding.source_step,)
                    or step.upstream_outputs != {binding.source_step: (binding.filename,)} or step.parameters or step.resource_ids):
                raise InvalidResource('API binding must select only the declared upstream JSON payload')
        if (not api and (step.inputs or step.depends_on)) or step.input_refs or step.skill_ids or step.tool_calls or step.knowledge_refs or step.memory_requirements:
            raise InvalidResource('External access requires an independent step with no private inputs, Skills or memory')
        if api and candidate.kind == 'public_fetch' and step.outputs:
            operations = ('request:' + api.method,)
        elif intent.operation == 'download' and candidate.kind == 'public_fetch':
            if step.parameters or step.resource_ids or not step.outputs:
                raise InvalidResource('Public downloads require declared output files, without step arguments or other resources')
            operations = ('download',)
        elif intent.operation == 'mcp_list_and_call' and candidate.kind == 'mcp' and intent.remote_tool_name:
            operations = ('discover', 'tool:' + intent.remote_tool_name)
        elif intent.operation == 'mcp_discover' and candidate.kind == 'mcp' and not step.parameters:
            operations = ('discover',)
        else:
            raise InvalidResource('Selected external operation does not match its candidate')
        transmitted = tuple(sorted(api.input.fields)) if api else tuple(sorted(step.parameters)) if candidate.kind == 'mcp' else ('public_url',)
        schemas = state.get('external_schema_reviews', {})
        schema_digest = schemas.get(step.id, {}).get('digest') if schemas.get(step.id, {}).get('tool') == intent.remote_tool_name else None
        if candidate.channel == 'registered_mcp':
            schema_digest = (candidate.tool_hints.get('schema_digest') or (None,))[0]
        uses[step.id] = ExternalUse(candidate=candidate, operations=operations, transmitted_fields=transmitted,
                                    purpose=intent.purpose, schema_digest=schema_digest,
                                    request_binding=api.model_dump(mode='json') if api else None,
                                    redirect_hosts=intent.redirect_hosts)
    return uses


async def plan_grants(store, state, plan):
    uses = plan_uses(state, plan)
    task = state['request']['task_id']
    ready, missing = {}, {}
    for step_id, use in uses.items():
        ref = await find_grant(store, state['owner_id'], task, use)
        if ref is None:
            missing.setdefault(use.review_id, use)
        else:
            ready[step_id] = ref.model_dump(mode='json')
    return uses, ready, tuple(missing.values())


def public_step(step, use, policies):
    import re

    from public_fetch import PublicFetchSpec, compile_grant

    policy = next((policy for policy in policies if policy.dynamic), None)
    if policy is None:
        raise InvalidResource('Dynamic public egress is not configured on the executor')
    if step.resource_ids or step.external_use.operation not in {'download', 'api_request'}:
        raise InvalidResource('Public downloads cannot access other registered resources')
    dataset = use.candidate.source_record
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', dataset):
        dataset = step.external_use.candidate_id
    spec = PublicFetchSpec(policy_id=policy.id, dataset=dataset, urls=(use.candidate.url,),
        api_request=step.external_use.api_request, redirect_hosts=step.external_use.redirect_hosts)
    materialized = step.model_copy(update={'execution_domain': 'public_fetch', 'public_fetch': spec})
    compile_grant(materialized, policies)
    return materialized


def validate_mcp_parameters(step, schema):
    from tool_adapter import validate_argument_schema
    try:
        validate_argument_schema(step.parameters, schema, field_path=('parameters',), stage='planner.parameters')
    except InvalidResource as error:
        error.step_id = step.id
        for item in error.issues:
            item['step_id'] = step.id
        raise


async def mcp_step(agent, store, task_id, step, use, raw_ref, *, refresh=False):
    from mcp_adapter import local_tool_name
    from public_fetch import digest
    from resources import HTTPConnection, MCPServiceDefinition, ResourceKind, ToolDefinition

    ref = ExternalGrantRef.model_validate(raw_ref)
    authorized = await verify_grant(store, agent.context.user_id, task_id, ref)
    requested_schema = use.schema_digest or authorized.schema_digest
    tool_name = step.external_use.remote_tool_name
    if not tool_name and step.external_use.operation == 'mcp_discover':
        definition = MCPServiceDefinition(name='external_mcp_discovery', description=use.candidate.name,
            source='dynamic-mcp:' + use.candidate.source_record, connection=HTTPConnection(url=use.candidate.url))
        tools = await agent.mcp_manager.discover_authorized(store, agent.context.user_id, task_id, ref, definition)
        raise ExternalMCPReviewRequired(use.candidate.handle, tools)
    if 'tool:' + tool_name not in use.operations:
        raise InvalidResource('The requested MCP tool has not been approved')
    # Exact step arguments go through the existing CodeAct authorization. The
    # external grant governs which public fields may be sent across tasks.
    if step.tool_calls is not None or step.resource_ids or step.inputs or step.depends_on or step.skill_ids:
        raise InvalidResource('Use a separate step for the selected external MCP tool')
    if set(step.parameters) != set(use.transmitted_fields):
        raise InvalidResource('MCP parameters differ from the confirmed external data scope')
    identifier = 'mcp_' + digest([agent.context.user_id, use.candidate.url])[:40]
    if use.candidate.channel=='registered_mcp':
        expected=use.candidate.tool_hints.get('registered_tool_ids',())
        if len(expected)!=1:
            raise InvalidResource('Registered MCP intent must name one trusted Registry identity')
        selected_record=await agent.repository.get(agent.context,expected[0])
        binding=getattr(selected_record.definition,'binding',None)
        if not selected_record.enabled or getattr(binding,'backend',None)!='mcp' or binding.remote_name!=tool_name:
            raise ConcurrentUpdate('Selected Registry Tool is disabled or differs from the intended operation')
        identifier=binding.service_id

    definition = MCPServiceDefinition(name=identifier, description=use.candidate.name,
        source='dynamic-mcp:' + use.candidate.source_record, connection=HTTPConnection(url=use.candidate.url))
    async with store.lease(scope_key('@external-mcp-catalog', identifier)):
        try:
            service = await agent.repository.get(agent.context, identifier)
        except ResourceNotFound:
            service = None
        registered = []
        if service is not None:
            if (not service.enabled or not isinstance(service.definition, MCPServiceDefinition)
                    or service.definition.connection != definition.connection):
                raise InvalidResource('MCP service has been disabled or changed')
            registered = [record for record in await agent.repository.catalog(agent.context, kind=ResourceKind.TOOL, enabled=None)
                          if isinstance(record.definition, ToolDefinition) and record.definition.binding.backend == 'mcp'
                          and record.definition.binding.service_id == service.id
                          and record.definition.binding.service_revision == service.revision
                          and record.definition.binding.remote_name == tool_name
                          and (digest([record.definition.input_schema, record.definition.output_schema]) == requested_schema
                               if requested_schema else record.definition.name == local_tool_name(tool_name))]
            expected_ids = use.candidate.tool_hints.get('registered_tool_ids', ()) if use.candidate.channel=='registered_mcp' else ()
            if expected_ids:
                registered = [record for record in registered if record.id in expected_ids]
                if len(registered)!=1:
                    raise ConcurrentUpdate('Selected Registry MCP tool changed; do not substitute another registration')
        if registered and (len(registered) != 1 or not registered[0].enabled):
            raise InvalidResource('MCP registration has been disabled or is ambiguous')
        if not registered or refresh:
            tools = await agent.mcp_manager.discover_authorized(store, agent.context.user_id, task_id, ref, definition)
            selected = [tool for tool in tools if tool.name == tool_name]
            if len(selected) != 1:
                raise ExternalMCPReviewRequired(use.candidate.handle, tools) from None
            validate_mcp_parameters(step, selected[0].input_schema)
            schema_digest = digest([selected[0].input_schema, selected[0].output_schema])
            previous_schema = (digest([registered[0].definition.input_schema, registered[0].definition.output_schema])
                               if registered else None)
            if (requested_schema and requested_schema != schema_digest) or (refresh and not requested_schema and previous_schema != schema_digest):
                raise ExternalMCPReviewRequired(use.candidate.handle, selected, step_id=step.id, schema_digest=schema_digest)
            await verify_grant(store, agent.context.user_id, task_id, ref)
            if service is None:
                service, registered = await agent.repository.create_mcp_catalog(agent.context, definition,
                    lambda service_id: agent.mcp_manager.definitions(service_id, definition, selected, None),
                    catalog_id=identifier)
            else:
                aliases = {tool_name: local_tool_name(tool_name)[:100] + '_' + schema_digest[:16]} if requested_schema else None
                tools = agent.mcp_manager.definitions(service.id, definition, selected, aliases)
                tools = [item.model_copy(update={'binding': item.binding.model_copy(
                    update={'service_revision': service.revision})}) for item in tools]
                if not registered:
                    registered = await agent.repository.append_mcp_tools(agent.context, service, tools)
        if len(registered) != 1 or not registered[0].enabled:
            raise InvalidResource('MCP registration or its tool parameters changed after authorization')
        validate_mcp_parameters(step, registered[0].definition.input_schema)
        return step.model_copy(update={'resource_ids': (registered[0].id,)}), (service, registered[0])
