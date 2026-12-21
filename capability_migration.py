"""Selective, append-only legacy representation migration. No installer or execution replay."""
from sqlalchemy import select

from capability_contracts import FinalCapabilityScope, MigrationProof, digest
from resources import ConcurrentUpdate, InvalidResource


def approval_evidence(state):
    """Prove approval provenance, rather than treating approved=True as a fact by itself."""
    from planning import fingerprint
    plan = state['plan']
    if plan.get('approval_actor') == 'policy':
        policy = state.get('request', {}).get('approval', {})
        if policy.get('plan') == 'automatic':
            return {'actor': 'policy', 'policy': policy}
    if plan.get('approval_actor') != 'user':
        raise InvalidResource('Original approval lacks verifiable policy provenance')
    for index, entry in enumerate(state.get('decisions', ())):
        pending, response = entry.get('pending', {}), entry.get('response', {})
        original = pending.get('payload', {}).get('plan')
        if (entry.get('actor') != 'user' or pending.get('kind') != 'plan' or not original or
                response.get('action') not in {'accept', 'continue'} or response.get('decision_id') != pending.get('id') or
                response.get('fingerprint') != pending.get('fingerprint')):
            continue
        expected = fingerprint({'owner':state['owner_id'], 'request':state['request'],
            'binding':state['binding_revision'], 'plan':original, 'step':pending.get('step_id'),
            'kind':'plan', 'payload':pending['payload'], 'execution_id':pending.get('execution_id'), 'decision_count':index})
        candidate = next((v['draft'] for v in pending['payload'].get('candidate_plans', ())
            if v['id'] == response.get('candidate_id')), original['draft'])
        if expected == pending['fingerprint'] == pending['id'] and digest(candidate) == digest(plan['draft']):
            return {'actor':'user', 'decision':entry}
    raise InvalidResource('Original approval lacks verifiable policy/decision provenance')


async def migrate_legacy_scope(store, key, scope):
    from runtime_store import ReceiptRow, RunSaveRow
    scope = FinalCapabilityScope.model_validate(scope.model_dump() if isinstance(scope, FinalCapabilityScope) else scope)
    existing = await store.capability_authority(key)
    if existing:
        if existing['scope'] == scope.model_dump(mode='json') and existing.get('migration'):
            return existing['reference']
        raise ConcurrentUpdate('Run already has a different authoritative representation')
    state = await store.load(key)
    evidence = approval_evidence(state)
    plan = state.get('plan', {})
    if (not plan.get('approved') or plan.get('approval_actor') not in {'user', 'policy'} or
            digest(plan.get('draft')) != scope.plan_digest or scope.prepared is not None):
        raise InvalidResource('Legacy approval is not sufficient for exact migration')
    async with store.sessions() as session:
        rows = (await session.scalars(select(RunSaveRow).where(RunSaveRow.key == key)
            .order_by(RunSaveRow.revision.desc()))).all()
        original = next((r for r in rows if r.state.get('plan') == plan), None)
        if original is None:
            raise InvalidResource('Original approval journal is unavailable')
        receipts = (await session.scalars(select(ReceiptRow).where(
            ReceiptRow.request['owner_id'].as_string() == scope.owner_id,
            ReceiptRow.request['task_id'].as_string() == scope.task_id,
            ReceiptRow.request['run_id'].as_string() == scope.run_id))).all()
        if any(r.status in {'reserved', 'running', 'unknown'} or r.result is None or
                r.result.get('status') == 'unknown' for r in receipts):
            raise ConcurrentUpdate('Reconcile original execution IDs before migrating a legacy run')
    manifest = {r['id']: r for r in state.get('resource_manifest', ())}
    for ref in scope.resources:
        summary = manifest.get(ref.id)
        if summary is None or (summary.get('revision'), summary.get('version')) != (ref.revision, ref.version):
            raise InvalidResource('Legacy exact resource version evidence is incomplete')
    original_range = {}
    for step in plan['draft']['steps']:
        allowed = set(step['resource_ids'])
        allowed.update(i for skill in state.get('skill_manifest', ()) if skill['resource_id'] in step['skill_ids']
            for i in skill['tool_revisions'])
        # Legacy Runtime broadcast prepared tools: this cannot establish a safe step-local receipt.
        if state.get('dependency_receipt', {}).get('resources'):
            raise InvalidResource('Legacy prepared resources require a new explicit approval')
        grant = scope.grant(step['id'])
        if allowed != set(grant.allowed_resource_ids):
            raise InvalidResource('Migration would change the original per-step resource range')
        original_range[step['id']] = sorted(allowed)
    proof = MigrationProof(original_approval={'run_key': key, 'record_revision': original.revision,
        'plan_revision': plan['revision'], 'actor': plan['approval_actor'], 'digest': digest(plan), 'evidence': evidence},
        original_scope_digest=digest(original_range), resource_refs=scope.resources,
        step_ids=tuple(g.step_id for g in scope.grants), representation_digest=scope.digest,
        equivalence='exact-resource-and-step-equivalence')
    return await store.approve_capability_scope(key, scope, actor=plan['approval_actor'], expected=None,
        migration=proof.model_dump(mode='json'), snapshot={**state, 'resource_contract_protocol': 'capability/v1'})
