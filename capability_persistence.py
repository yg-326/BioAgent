"""Protected SQL authority, using the existing run and append-only save journal.

Install guards explicitly during deployment. Merely importing new Python code
does not make an old production schema safe to use.
"""
from sqlalchemy import event, select, text

from capability_contracts import AUTHORITY_KEY, PROTOCOL, FinalCapabilityScope
from resources import ConcurrentUpdate, InvalidResource


def register_writer(engine):
    if getattr(engine.sync_engine, '_capability_writer_registered', False):
        return
    engine.sync_engine._capability_writer_registered = True

    @event.listens_for(engine.sync_engine, 'checkout')
    def writer(connection, record, proxy):
        record.info['capability_authority_write'] = False
        if engine.dialect.name == 'sqlite':
            connection.create_function('capability_writer_protocol', 0, lambda: 1)
            connection.create_function('capability_authority_write', 0,
                lambda: int(record.info.get('capability_authority_write', False)))
        elif engine.dialect.name in {'mysql', 'mariadb'}:
            cursor = connection.cursor()
            try:
                cursor.execute('SET @bioagent_capability_writer = 1, @bioagent_capability_authority = 0')
            finally:
                cursor.close()


async def install_sqlite_guards(connection):
    # SQLite short circuits: legacy, unprotected runs retain their original protocol.
    await connection.execute(text('''CREATE TRIGGER IF NOT EXISTS bioagent_capability_writer_fence
        BEFORE UPDATE ON bioagent_runs
        WHEN json_extract(OLD.state, '$._capability_authority') IS NOT NULL
          OR json_extract(NEW.state, '$._capability_authority') IS NOT NULL
        BEGIN
          SELECT CASE WHEN capability_writer_protocol() != 1 THEN RAISE(ABORT, 'capability writer fenced') END;
          SELECT CASE WHEN json_extract(OLD.state, '$._capability_authority') IS NOT
                           json_extract(NEW.state, '$._capability_authority')
                     AND capability_authority_write() != 1
                      THEN RAISE(ABORT, 'capability authority is protected') END;
        END'''))
    await connection.execute(text('''CREATE TRIGGER IF NOT EXISTS bioagent_capability_journal_fence
        BEFORE UPDATE ON bioagent_run_saves
        WHEN OLD.reason IN ('capability_approval', 'capability_migration')
        BEGIN SELECT RAISE(ABORT, 'immutable capability approval'); END'''))
    for operation in ('INSERT', 'UPDATE'):
        await connection.execute(text(f'''CREATE TRIGGER IF NOT EXISTS bioagent_capability_receipt_{operation.lower()}
            BEFORE {operation} ON bioagent_execution_receipts
            WHEN EXISTS (SELECT 1 FROM bioagent_runs r WHERE
                json_extract(r.state, '$.owner_id') = json_extract(NEW.request, '$.owner_id')
                AND json_extract(r.state, '$.request.task_id') = json_extract(NEW.request, '$.task_id')
                AND json_extract(r.state, '$.request.run_id') = json_extract(NEW.request, '$.run_id')
                AND json_extract(r.state, '$._capability_authority') IS NOT NULL)
            BEGIN
              SELECT CASE WHEN capability_writer_protocol() != 1 THEN RAISE(ABORT, 'receipt writer fenced') END;
              SELECT CASE WHEN NEW.status IN ('reserved', 'running') AND NOT EXISTS (
                SELECT 1 FROM bioagent_runs r WHERE
                json_extract(r.state, '$.owner_id') = json_extract(NEW.request, '$.owner_id')
                AND json_extract(r.state, '$.request.task_id') = json_extract(NEW.request, '$.task_id')
                AND json_extract(r.state, '$.request.run_id') = json_extract(NEW.request, '$.run_id')
                AND json_extract(r.state, '$._capability_authority.digest') = json_extract(NEW.request, '$.capability_authority.digest')
                AND json_extract(r.state, '$._capability_authority.epoch') = json_extract(NEW.request, '$.capability_authority.epoch'))
                THEN RAISE(ABORT, 'receipt scope expired or missing') END;
            END'''))


async def install_mysql_guards(connection):
    """Explicit deployment DDL; session variables fence binaries without the new writer protocol."""
    existing = set((await connection.execute(text(
        'SELECT TRIGGER_NAME FROM information_schema.TRIGGERS WHERE TRIGGER_SCHEMA=DATABASE()'))).scalars())
    definitions = {
        'bioagent_capability_writer_fence': '''BEFORE UPDATE ON bioagent_runs FOR EACH ROW BEGIN
          IF JSON_EXTRACT(OLD.state, '$._capability_authority') IS NOT NULL OR
             JSON_EXTRACT(NEW.state, '$._capability_authority') IS NOT NULL THEN
            IF COALESCE(@bioagent_capability_writer,0) <> 1 THEN
              SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='capability writer fenced'; END IF;
            IF NOT (JSON_EXTRACT(OLD.state, '$._capability_authority') <=> JSON_EXTRACT(NEW.state, '$._capability_authority'))
              AND COALESCE(@bioagent_capability_authority,0) <> 1 THEN
              SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='capability authority is protected'; END IF;
          END IF; END''',
        'bioagent_capability_journal_fence': '''BEFORE UPDATE ON bioagent_run_saves FOR EACH ROW BEGIN
          IF OLD.reason IN ('capability_approval','capability_migration') THEN
            SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='immutable capability approval'; END IF; END'''}
    for operation in ('INSERT', 'UPDATE'):
        definitions['bioagent_capability_receipt_' + operation.lower()] = f'''BEFORE {operation} ON bioagent_execution_receipts FOR EACH ROW BEGIN
          IF EXISTS (SELECT 1 FROM bioagent_runs r WHERE
            JSON_EXTRACT(r.state,'$.owner_id') = JSON_EXTRACT(NEW.request,'$.owner_id') AND
            JSON_EXTRACT(r.state,'$.request.task_id') = JSON_EXTRACT(NEW.request,'$.task_id') AND
            JSON_EXTRACT(r.state,'$.request.run_id') = JSON_EXTRACT(NEW.request,'$.run_id') AND
            JSON_EXTRACT(r.state,'$._capability_authority') IS NOT NULL) THEN
            IF COALESCE(@bioagent_capability_writer,0) <> 1 THEN
              SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='receipt writer fenced'; END IF;
            IF NEW.status IN ('reserved','running') AND NOT EXISTS (SELECT 1 FROM bioagent_runs r WHERE
              JSON_EXTRACT(r.state,'$.owner_id') = JSON_EXTRACT(NEW.request,'$.owner_id') AND
              JSON_EXTRACT(r.state,'$.request.task_id') = JSON_EXTRACT(NEW.request,'$.task_id') AND
              JSON_EXTRACT(r.state,'$.request.run_id') = JSON_EXTRACT(NEW.request,'$.run_id') AND
              JSON_EXTRACT(r.state,'$._capability_authority.digest') = JSON_EXTRACT(NEW.request,'$.capability_authority.digest') AND
              JSON_EXTRACT(r.state,'$._capability_authority.epoch') = JSON_EXTRACT(NEW.request,'$.capability_authority.epoch')) THEN
              SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='receipt scope expired or missing'; END IF;
          END IF; END'''
    for name, body in definitions.items():
        if name not in existing:
            await connection.execute(text('CREATE TRIGGER ' + name + ' ' + body))


async def install_guards(connection):
    if connection.dialect.name == 'sqlite':
        await install_sqlite_guards(connection)
    elif connection.dialect.name in {'mysql', 'mariadb'}:
        await install_mysql_guards(connection)
    else:
        raise InvalidResource('Unsupported capability database fence')


MYSQL_GUARD_COUNT_SQL = "SELECT count(*) FROM information_schema.TRIGGERS WHERE TRIGGER_SCHEMA=DATABASE() AND TRIGGER_NAME IN ('bioagent_capability_writer_fence', 'bioagent_capability_journal_fence', 'bioagent_capability_receipt_insert', 'bioagent_capability_receipt_update')"


async def require_guards(store, session):
    dialect = store.engine.dialect.name
    if dialect == 'sqlite':
        count = await session.scalar(text("SELECT count(*) FROM sqlite_master WHERE type='trigger' AND name IN ('bioagent_capability_writer_fence', 'bioagent_capability_journal_fence', 'bioagent_capability_receipt_insert', 'bioagent_capability_receipt_update')"))
    elif dialect in {'mysql', 'mariadb'}:
        count = await session.scalar(text(MYSQL_GUARD_COUNT_SQL))
        if count != 4:
            from sqlalchemy.exc import DBAPIError
            try:
                count = await session.scalar(text('SELECT bioagent_capability_guard_count()'))
            except DBAPIError:
                raise InvalidResource('Install the read-only capability metadata reader for DML accounts') from None
    else:
        raise InvalidResource('Capability authority requires a supported database fence')
    if count != 4:
        raise InvalidResource('Install capability SQL fences before enabling the new contract')


async def privileged(session, enabled):
    connection = await session.connection()
    if connection.dialect.name == 'sqlite':
        connection.sync_connection.info['capability_authority_write'] = enabled
    else:
        await session.execute(text('SET @bioagent_capability_authority = ' + ('1' if enabled else '0')))


def protect_state(previous, incoming):
    incoming.pop(AUTHORITY_KEY, None)
    if AUTHORITY_KEY in previous:
        authority = previous[AUTHORITY_KEY]
        prior_plan, incoming_plan = previous.get('plan', {}), incoming.get('plan', {})
        if previous.get('terminal') and not incoming.get('terminal'):
            raise ConcurrentUpdate('Terminal protected run cannot be revived by a stale state save')
        if incoming_plan.get('revision', 0) < prior_plan.get('revision', 0):
            raise ConcurrentUpdate('State save would restore an older plan approval')
        if (incoming_plan.get('revision') == prior_plan.get('revision') and
                not prior_plan.get('approved') and incoming_plan.get('approved')):
            raise ConcurrentUpdate('Only the protected Plan Gate commit can approve this plan')
        if incoming.get('capability_scope_ref') != authority:
            raise ConcurrentUpdate('State carries a stale capability approval; reload SQL authority')
        from capability_contracts import digest
        if incoming.get('final_capability_scope') is not None and digest(incoming['final_capability_scope']) != authority['digest']:
            raise ConcurrentUpdate('State scope projection differs from protected approval')
        incoming[AUTHORITY_KEY] = authority
    return incoming


async def authority(store, key, session=None, *, reference=None):
    from runtime_store import RunRow, RunSaveRow
    if session is None:
        async with store.sessions() as opened:
            return await authority(store, key, opened, reference=reference)
    row = await session.get(RunRow, key)
    ref = reference if reference is not None and row is not None else row.state.get(AUTHORITY_KEY) if row else None
    if ref is None:
        return None
    saved = await session.get(RunSaveRow, (key, ref['record_revision']))
    if saved is None or saved.reason not in {'capability_approval', 'capability_migration'}:
        raise InvalidResource('Authoritative capability journal is unavailable')
    packet = saved.state['capability_scope_record']
    scope = FinalCapabilityScope.model_validate(packet['scope'])
    if scope.digest != ref['digest'] or packet['reference'] != ref:
        raise InvalidResource('Capability authority digest changed')
    return packet


async def restore_projection(store, key, state):
    """Reconcile completed SQL after checkpoint failure without new approval."""
    from capability_contracts import digest
    packet = await authority(store, key)
    if packet is None:
        return state
    scope = FinalCapabilityScope.model_validate(packet['scope'])
    if state.get('capability_scope_ref') == packet['reference'] and state.get('final_capability_scope') == packet['scope']:
        return state  # Current orchestration decisions/progress supersede the approval-time projection.
    plan = state.get('plan', {})
    if (plan.get('revision'), plan.get('binding_revision'), digest(plan.get('draft')),
            plan.get('compilation')) != (
            scope.plan_revision, scope.binding_revision, scope.plan_digest,
            scope.compilation.model_dump(mode='json') if scope.compilation is not None else None):
        current = await store.load(key)
        if not plan.get('approved') and current.get('plan') == plan:
            # A deliberately unapproved revision retains the old fact only as CAS ancestry.
            return {**state, 'capability_scope_ref': packet['reference']}
        raise ConcurrentUpdate('Checkpoint plan differs from SQL approval; explicit plan reconciliation required')
    return {**state, **packet.get('projection', {}), 'capability_scope_ref': packet['reference'],
        'final_capability_scope': packet['scope'], 'resource_contract_protocol': PROTOCOL}


async def approve(store, key, scope, *, actor, expected, migration=None, snapshot=None):
    from runtime_store import RunRow, RunSaveRow, scope_key
    scope = FinalCapabilityScope.model_validate(scope.model_dump() if isinstance(scope, FinalCapabilityScope) else scope)
    if actor not in {'user', 'policy'} or key != scope_key(scope.owner_id, scope.task_id, scope.run_id):
        raise InvalidResource('Invalid capability approval identity')
    async with store.transaction() as session:
        await store.assert_fence(session, key)
        await require_guards(store, session)
        row = await session.get(RunRow, key, with_for_update=True)
        if row is None or row.state.get('terminal'):
            raise InvalidResource('Approval run is absent or terminal')
        old = row.state.get(AUTHORITY_KEY)
        # Only retry of the same original CAS operation is idempotent; stale A cannot overwrite B.
        if old and old['digest'] == scope.digest:
            packet = await authority(store, key, session)
            if expected in (packet['expected'], old) and packet['actor'] == actor:
                return old
        if old != expected:
            raise ConcurrentUpdate('Capability approval CAS failed')
        if migration is not None:
            from capability_contracts import MigrationProof, digest
            from runtime_store import ReceiptRow
            proof = MigrationProof.model_validate(migration)
            fact = proof.original_approval
            original = await session.get(RunSaveRow, (key, fact.get('record_revision')))
            if (old is not None or fact.get('run_key') != key or original is None or
                    digest(original.state.get('plan')) != fact.get('digest') or
                    row.state.get('plan') != original.state.get('plan') or
                    proof.representation_digest != scope.digest or proof.resource_refs != scope.resources or
                    proof.step_ids != tuple(g.step_id for g in scope.grants)):
                raise InvalidResource('Migration proof no longer matches original approval and scope')
            legacy = original.state
            from capability_migration import approval_evidence
            if approval_evidence(legacy) != fact.get('evidence'):
                raise InvalidResource('Original approval evidence changed during migration')
            original_range = {}
            for step in legacy['plan']['draft']['steps']:
                allowed = set(step['resource_ids'])
                allowed.update(i for skill in legacy.get('skill_manifest', ()) if skill['resource_id'] in step['skill_ids']
                    for i in skill['tool_revisions'])
                if allowed != set(scope.grant(step['id']).allowed_resource_ids):
                    raise InvalidResource('Migration would change the original step range')
                original_range[step['id']] = sorted(allowed)
            if digest(original_range) != proof.original_scope_digest or legacy.get('dependency_receipt', {}).get('resources'):
                raise InvalidResource('Migration equivalence proof is not valid at commit')
            receipts = (await session.scalars(select(ReceiptRow).where(
                ReceiptRow.request['owner_id'].as_string() == scope.owner_id,
                ReceiptRow.request['task_id'].as_string() == scope.task_id,
                ReceiptRow.request['run_id'].as_string() == scope.run_id))).all()
            if any(r.result is None or r.result.get('status') == 'unknown' or
                    r.status in {'reserved', 'running', 'unknown'} for r in receipts):
                raise ConcurrentUpdate('Original execution must be reconciled before migration')
        prior = await authority(store, key, session) if old else None
        old_policy = FinalCapabilityScope.model_validate(prior['scope']).input_policy if prior else None
        if old_policy is not None and scope.input_policy != old_policy:
            raise InvalidResource('An approved input policy cannot be removed or replaced silently')
        if prior and old_policy is None and scope.input_policy is not None and actor != 'user':
            raise InvalidResource('Historical approval requires explicit plan reapproval for input policy')
        if prior and FinalCapabilityScope.model_validate(prior['scope']).compilation is not None and scope.compilation is None:
            raise InvalidResource('An approved compiled plan cannot discard its binding contract')
        if scope.prepared:
            if prior is None or (scope.prepared.intent_digest != old['digest'] and
                    scope.prepared != FinalCapabilityScope.model_validate(prior['scope']).prepared):
                raise InvalidResource('Prepared receipt lacks a current approved preparation intent')
            old_scope = FinalCapabilityScope.model_validate(prior['scope'])
            if old_scope.plan_digest != scope.plan_digest or old_scope.user_pins != scope.user_pins:
                raise InvalidResource('Preparation cannot change plan or user pins')
        revision = row.revision + 1
        ref = {'protocol': PROTOCOL, 'epoch': (old['epoch'] + 1) if old else 1,
            'record_revision': revision, 'digest': scope.digest}
        snapshot = snapshot or {}
        if scope.environment_intent is not None or (scope.prepared and scope.prepared.environment_binding):
            from environment_authorization import validate_environment_scope
            validate_environment_scope(scope, snapshot,
                FinalCapabilityScope.model_validate(prior['scope']) if prior else None)
        if scope.compilation is not None:
            from agent_types import ApprovedPlanView
            ApprovedPlanView(plan=snapshot.get('plan'), scope=scope, approval_ref=ref)
        protected_projection = {k: snapshot[k] for k in ('plan', 'capability_selection', 'capability_ids',
            'capability_choices', 'capability_conflicts', 'skill_manifest', 'dependency_receipt',
            'prepared_capability_receipt', 'resource_contract_protocol', 'pending_decision', 'decision_next',
            'environment_intent', 'environment_candidate', 'external_step_grants', 'external_step_resources') if k in snapshot}
        if row.state.get('external_retry_execution') and snapshot.get('external_retry_execution') is None:
            protected_projection.update({key: snapshot[key] for key in (
                'steps', 'plan_history', 'external_retry_execution', 'external_mcp_refresh_step', 'external_schema_reviews')
                if key in snapshot})
        packet = {'reference': ref, 'scope': scope.model_dump(mode='json'), 'actor': actor,
            'expected': expected, 'migration': migration, 'projection': protected_projection,
            'origin_node': snapshot.get('last_node'),
            'approval_evidence': {'policy': snapshot.get('request', {}).get('approval')} if actor == 'policy' else
                {'decision': next((d for d in reversed(snapshot.get('decisions', [])) if d.get('pending', {}).get('kind') == 'plan'), None)}}
        updated = {**row.state, **protected_projection, AUTHORITY_KEY: ref, 'capability_scope_ref': ref,
            'final_capability_scope': packet['scope']}
        await privileged(session, True)
        try:
            row.state, row.revision = updated, revision
            session.add(RunSaveRow(key=key, revision=revision, state={'capability_scope_record': packet},
                reason='capability_migration' if migration else 'capability_approval'))
            await session.flush()
        finally:
            await privileged(session, False)
        return ref
