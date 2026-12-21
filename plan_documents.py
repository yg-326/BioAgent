"""Explicit, authenticated document-to-plan handoff; grants no execution rights."""
import hashlib

from know_how import KnowHowService
from knowledge_view import document_context
from resources import DataDefinition, ConcurrentUpdate, InvalidResource


async def revision_documents(agent, state, references, *, task_pinned=False):
    if not references or len({r.id for r in references}) != len(references):
        raise InvalidResource('Select distinct exact document revisions for the plan change')
    packet = dict(state.get('document_review') or state.get("capability_selection", {}).get("documents") or {})
    documents = {d['id']: d for d in packet.get('documents', ())}
    for ref in references:
        record = await agent.repository.get(agent.context, ref.id)
        if not record.enabled or (not task_pinned and record.revision != ref.revision):
            raise ConcurrentUpdate('Revision document changed or was disabled; confirm its current version')
        if task_pinned and record.revision != ref.revision:
            record = await agent.repository.get(agent.context, ref.id, revision=ref.revision)
        definition = record.definition
        if not isinstance(definition, DataDefinition) or definition.know_how_schema is None:
            raise InvalidResource('Plan revision requires authorized Know-how documents')
        await agent.storage.verify(definition.artifact, owner_id=record.owner_id)
        record, manifest, text = await KnowHowService(agent).get(ref.id, revision=ref.revision)
        schemas = [s.model_dump(mode='json') for s in manifest.schemas]
        documents[ref.id] = {'id':ref.id, 'revision':ref.revision, 'name':definition.name,
            'sha256':definition.artifact.sha256, 'text':text, 'schemas':schemas,
            'tool_refs': sorted({tool for card in manifest.schemas for tool in card.tool_refs}),
            'text_sha256':hashlib.sha256(text.encode()).hexdigest()}
        current = await agent.repository.get(agent.context, ref.id)
        if not current.enabled or (not task_pinned and current.revision != ref.revision):
            raise ConcurrentUpdate('Revision document changed during parsing')
    excluded = [i for i in packet.get('excluded_ids', ()) if i not in {r.id for r in references}]
    context = document_context(list(documents.values()), excluded)
    packet.update(documents=list(documents.values()), excluded_ids=excluded, source='user-revision-documents',
                  query=packet.get("query", state.get("request", {}).get("query", "")), context=context)
    return {'document_review':packet, 'document_review_confirmed':True, 'document_context':context}
