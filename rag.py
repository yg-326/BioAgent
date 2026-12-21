"""Read-only validation of historical approved evidence and its task binding."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from know_how import KnowHowService
from rag_index import RAGIndex
from rag_types import RAGBudgetExceeded, RAGError, RAGReviewRequired, RAGRun, TextTokenCounter, digest, render_evidence
from resources import ConcurrentUpdate, DataDefinition, InvalidResource, ResourceNotFound

if TYPE_CHECKING:
    from bioagent1 import BioAgent1


def approval_digest(run: RAGRun, context: str) -> str:
    """Bind approved text to the query plan, source snapshot and reviewed exact spans."""
    value = {"plan": run.plan.model_dump(mode="json"), "selected": run.selected_subqueries,
                   "original": run.original_query, "request": run.search_request, "binding": run.binding_revision,
                   "profile": run.index_profile, "missing": run.missing_queries, "blocked": run.blocked_queries,
                   "scope": run.scope_keys, "sources": run.source_keys,
                   "evidence": [item.model_dump(mode="json", exclude_none=True) for item in run.evidence], "context": context}
    if run.read_mode != "legacy":
        value["read_mode"] = run.read_mode
    if run.step_identity:
        value.update(step_identity=run.step_identity, supplemental_sources=[r.model_dump(mode='json') for r in run.supplemental_sources])
    return digest(value)


def format_rag_context(run: RAGRun) -> str:
    """Include the confirmed retrieval scope and source-linked extracts as reference material."""
    plan = {"rewritten_query": run.plan.rewritten_query, "constraints": run.plan.constraints,
            "entities": run.plan.entities,
            "subqueries": [query.model_dump(mode="json") for query in run.plan.subqueries
                           if query.id in run.selected_subqueries]}
    return "Human-confirmed retrieval scope:\n" + json.dumps(plan, ensure_ascii=False) + "\n\n" + render_evidence(
        run.evidence, run.missing_queries, run.blocked_queries)


class RAGWorkflow:
    """Compatibility reader for stored evidence. New Know-how search uses the shared index."""

    def __init__(self, agent: BioAgent1, index: RAGIndex, *, include_know_how=True,
                 token_counter: TextTokenCounter | None = None):
        self.agent, self.index = agent, index
        if index.storage is None:
            index.storage = agent.storage
        self.include_know_how, self.token_counter = include_know_how, token_counter
        self.config = index.config
        if self.config.max_context_tokens is not None and token_counter is None:
            raise ValueError("Provide a text token_counter for max_context_tokens")

    async def _snapshot(self, task_id: str, supplemental_sources=()):
        """Read pinned knowledge and permitted Know-how; detect concurrent task rebinding."""
        binding = await self.agent.task_binding_revision(task_id)
        if binding == 0:
            raise RAGError("Prepare and resolve the task resources before using RAG")
        records = [record for record in await self.agent.task_resources(task_id)
                   if isinstance(record.definition, DataDefinition)
                   and record.definition.purpose in {"knowledge", "both"}
                   and (self.include_know_how or record.definition.know_how_schema is None)]
        for reference in supplemental_sources:
            current = await self.agent.repository.get(self.agent.context, reference.resource_id)
            if isinstance(current.definition, DataDefinition) and current.definition.know_how_schema is not None and not self.include_know_how:
                raise InvalidResource("Know-how evidence is disabled in the configured retrieval workflow")
            if (not current.enabled or current.owner_id != reference.owner_id or str(current.revision) != reference.revision
                    or not isinstance(current.definition, DataDefinition) or current.definition.purpose not in {'knowledge', 'both'}
                    or current.definition.artifact != reference.document_artifact):
                raise ConcurrentUpdate('Step evidence source was changed, disabled or lost authorization')
            expected = digest([current.owner_id, current.id, current.revision, current.definition.artifact.sha256])
            if reference.scope_key != expected:
                raise ConcurrentUpdate('Step evidence source scope differs from its approved version')
            await self.agent.storage.verify(current.definition.artifact, owner_id=current.owner_id)
            if any(record.id == current.id and record.revision != current.revision for record in records):
                raise ConcurrentUpdate('Supplement revision conflicts with the task-pinned document; explicit source review is required')
            if current.id not in {record.id for record in records}:
                records.append(current)
        if self.agent.config.commercial_mode:
            visible = []
            for record in records:
                if record.definition.know_how_schema is not None:
                    manifest = await KnowHowService(self.agent).manifest(record)
                    if any(marker in manifest.metadata.get("commercial_use", "")
                           for marker in ("❌", "Not Allowed", "Non-Commercial")):
                        if record.id in {source.resource_id for source in supplemental_sources}:
                            raise InvalidResource("Supplemental evidence is not permitted by the current commercial-use policy")
                        continue
                visible.append(record)
            records = visible
        documents = self.agent._prompt_know_how_documents() if self.include_know_how else []
        documents = [doc.model_copy(update={"content": self.agent.know_how_loader.documents[doc.id].get("content", doc.content)})
                     for doc in documents]
        if await self.agent.task_binding_revision(task_id) != binding:
            raise ConcurrentUpdate("Task resources changed while reading the RAG scope")
        scope = {record.id: digest([record.owner_id, record.id, record.revision, record.definition.artifact.sha256])
                 for record in records}
        scope.update({"know_how:" + doc.id: digest([self.agent.context.user_id, "know_how", doc.id,
                                                   doc.content, doc.metadata,
                                                   self.agent.know_how_loader.documents[doc.id].get("content_without_metadata")])
                      for doc in documents})
        return binding, records, documents, scope

    async def _validate_scope(self, run: RAGRun):
        """Recheck ownership, task binding, active resources, Know-how content/license and index profile."""
        if run.owner_id != self.agent.context.user_id:
            raise ResourceNotFound("RAG run not found")
        binding, _, _, scope = await self._snapshot(run.task_id, run.supplemental_sources)
        compatible = (run.read_mode == "legacy" and run.index_profile == self.index.legacy_profile) or (
            run.status == "ready" and run.index_profile in self.index.readable_profiles)
        if binding != run.binding_revision or (run.index_profile != self.index.profile and not compatible):
            raise ConcurrentUpdate("RAG task binding or index profile changed; create a new run")
        if tuple(sorted(scope.values())) != run.scope_keys:
            raise ResourceNotFound("RAG knowledge is no longer available; create a new run")

    async def get_run(self, run_id: str) -> RAGRun:
        """Return the current review packet only while its task knowledge remains authorized."""
        run = await self.index.get_run(self.agent.context, run_id)
        await self._validate_scope(run)
        return run

    async def get_history(self, run_id: str) -> tuple[RAGRun, ...]:
        """Expose versioned review decisions only after validating the current task scope."""
        await self.get_run(run_id)
        return await self.index.get_history(self.agent.context, run_id)

    async def _checked(self, run_id: str, expected_revision: int, status: str | None = None) -> RAGRun:
        """Guard every transition with an exact revision and required workflow state."""
        if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 1:
            raise ValueError("expected_revision must be a positive integer")
        run = await self.get_run(run_id)
        if run.revision != expected_revision:
            raise ConcurrentUpdate("RAG review is stale; read its current revision")
        if status is not None and run.status != status:
            raise RAGReviewRequired(f"Expected {status}; current RAG state is {run.status}")
        return run

    def _check_context_budget(self, context: str):
        """Count the complete formatted RAG text; never silently clip human-approved evidence."""
        if self.config.max_context_chars is not None and len(context) > self.config.max_context_chars:
            raise RAGBudgetExceeded("Reviewed RAG context exceeds max_context_chars; revise the selected spans")
        if self.config.max_context_tokens is not None:
            count = self.token_counter(context)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("text token_counter must return a nonnegative integer")
            if count > self.config.max_context_tokens:
                raise RAGBudgetExceeded("Reviewed RAG context exceeds max_context_tokens")

    async def get_approved_run(self, run_id: str, *, expected_revision: int) -> RAGRun:
        """Read the exact authorized evidence packet for orchestration and Output consumers."""
        run = await self._checked(run_id, expected_revision, "ready")
        if (run.query_confirmed_by != self.agent.context.user_id
                or run.evidence_confirmed_by != self.agent.context.user_id
                or run.approved_context != format_rag_context(run)
                or run.approved_digest != approval_digest(run, run.approved_context)):
            raise RAGReviewRequired("Evidence approval fingerprint is invalid")
        self._check_context_budget(run.approved_context)
        return run

