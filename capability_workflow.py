"""Run-local document/capability scope shared by planning and code generation."""

import asyncio
import hashlib
import json

from capability_resolver import logical_resource_manifest
from capability_selection import resolve_capabilities
from capability_types import (
    DependencyPreparationBlocked,
    InvalidCapabilitySelection,
)
from know_how import focused_spans, operation_schema_scope, operation_sections
from knowledge_view import InvalidKnowledgeQuery, document_context
from planning import fingerprint
from resources import ConcurrentUpdate, InvalidResource, ResourceKind, selection_key


class CapabilityWorkflow:

    async def _materialize_external_plan(self, state, plan):
        from capability_contracts import ResourceRef
        from capability_resolver import plan_compilation
        from external_authorization import external_plan_projection, mcp_step, plan_grants, public_step

        uses, ready, missing = await plan_grants(self.store, state, plan)
        if missing:
            raise InvalidResource('External operation must be confirmed before execution')
        projection = external_plan_projection(state, plan)
        grants = dict(projection['external_step_grants'])
        resources = dict(projection['external_step_resources'])
        steps = []
        for step in plan.draft.steps:
            if step.id not in uses:
                steps.append(step)
                continue
            use = uses[step.id]
            grants[step.id] = ready[step.id]
            if use.candidate.kind == 'public_fetch':
                step = public_step(step, use, getattr(self.executor, 'public_fetch_policies', ()))
            elif state.get('external_mcp_refresh_step') == step.id or not (resources.get(step.id) and step.resource_ids):
                refresh = state.get('external_mcp_refresh_step') == step.id
                if refresh and step.resource_ids:
                    expected = {value['id'] for value in resources.get(step.id, ()) if value['kind'] == 'tool'}
                    if set(step.resource_ids) != expected:
                        raise InvalidResource('Cannot refresh an unrelated MCP registration')
                    step = step.model_copy(update={'resource_ids': ()})
                step, records = await mcp_step(self.agent, self.store, state['request']['task_id'], step, use, ready[step.id], refresh=refresh)
                resources[step.id] = [ResourceRef.from_record(record).model_dump(mode='json') for record in records]
            steps.append(step)
        updates = {'external_step_grants': grants, 'external_step_resources': resources, 'external_mcp_refresh_step': None}
        draft = plan.draft.model_copy(update={'steps': tuple(steps)})
        if draft != plan.draft:
            # Materialization changes the plan representation even when the
            # proposal is still unapproved. Its prior plan-bound prepared
            # projection cannot authorize the new representation. SQL history
            # and reusable environment facts remain intact.
            updates['prepared_capability_receipt'] = {}
            if plan.approved:
                updates['plan_history'] = [*state.get('plan_history', ()), plan.model_dump(mode='json')]
                plan = plan.model_copy(update={'revision': plan.revision + 1, 'approved': False, 'approval_actor': None})
        records = await self._resources({**state, **updates, 'plan': plan.model_copy(update={'draft': draft}).model_dump(mode='json')})
        plan = plan.model_copy(update={'draft': draft, 'compilation': plan_compilation(draft, records, plan.binding_revision)})
        return plan, updates


    async def _final_validation(self, state, plan, selection=None, *, snapshot_out=None, pre_authorization=False):
        """Identical validation for policy, user confirmation and prepared materialization."""
        from capability_resolver import build_scope, committed_inputs
        from planning import PlanParameterError, validate_plan
        merged = {**state, **(selection or {}), "plan": plan.model_dump(mode="json")}
        # Read authoritative records and committed inputs before collecting pure
        # model errors. Revocation, owner, storage and receipt failures still stop.
        records = await self._resources(merged)
        committed = committed_inputs(state)
        errors, issues = [], []
        checks = {'scope': {'status':'not_checked','reason':'Plan prerequisites must pass'},
                  'skill_activation': {'status':'not_checked','reason':'Plan prerequisites must pass'}}
        if getattr(self, 'external_discovery_enabled', False):
            previous = {row['step_id']: row.get('public_fetch', {}).get('spec')
                        for row in (state.get('final_capability_scope') or {}).get('grants', ()) if row.get('public_fetch')}
            for index, step in enumerate(plan.draft.steps):
                if (step.public_fetch and not step.external_use
                        and step.public_fetch.model_dump(mode='json') != previous.get(step.id)):
                    issues.append(dict(code='unapproved_public_fetch',step_id=step.id,
                        field_path=['steps',index,'public_fetch'],actual=step.public_fetch.model_dump(mode='json'),
                        allowed=[],reason='New public downloads must select a discovered and user-approved candidate'))
        try:
            await self._validate_plan_selection(merged, plan, records)
        except InvalidResource as error:
            if not getattr(error,'issues',None): raise
            errors.append(error)
            issues.extend(error.issues)
        checks['selection'] = {'status':'checked'}
        try:
            validate_plan(plan.draft, records, skill_ids=tuple(state['request'].get('skill_ids', ())),
                committed_inputs=committed, binding_context=merged, checks_out=checks)
        except InvalidResource as error:
            if not getattr(error,'issues',None): raise
            errors.append(error)
            issues.extend(error.issues)
        # PlanParameterError is JSON Schema's existing exception, not InvalidResource.
        except PlanParameterError as error:
            errors.append(error)
            issues.extend(error.issues)
        if issues:
            from capability_contracts import CapabilityConflict
            conflicts = [c for error in errors if isinstance(error,CapabilityConflict) for c in error.conflicts]
            error = CapabilityConflict(conflicts) if conflicts else InvalidResource('Plan validation failed')
            error.issues = issues
            error.validation_checks = checks
            if errors: raise error from ExceptionGroup('Independent final plan checks', errors)
            raise error
        if not merged.get('capability_conflicts') and hasattr(self.agent, 'repository'):
            from skills import SkillService
            activations = await SkillService(self.agent).activate(state['request']['task_id'],
                tuple(state['request'].get('skill_ids', ())), records=records)
            merged['skill_manifest'] = [a.model_dump(mode='json') for a in activations]
        if snapshot_out is not None:
            snapshot_out.update(merged)
        if pre_authorization:
            # Pure proposal validation shares all preceding contracts, but may
            # not construct an executable Scope before external user approval.
            return None
        from execution import executor_input_policy
        from capability_contracts import FinalCapabilityScope
        prior_scope = state.get("final_capability_scope")
        approved_policy = FinalCapabilityScope.model_validate(prior_scope).input_policy if prior_scope else None
        policy = executor_input_policy(self.executor, approved=approved_policy)
        return build_scope(merged, records, prepared=merged.get("prepared_capability_receipt") or None,
            input_policy=policy, public_fetch_policies=getattr(self.executor,'public_fetch_policies',()))

    async def _validate_plan_selection(self, state, plan, records):
        """Confirmation preflight and final approval must report the same conflict."""
        missing = {i for step in plan.draft.steps for i in step.resource_ids} - {r.id for r in records}
        if missing:
            from capability_contracts import CapabilityConflict, ResourceRef
            candidates = {r.id: r for r in await self.agent.task_resources(state['request']['task_id'])}
            if missing <= candidates.keys():
                error = CapabilityConflict([{'code': 'plan_selection_conflict',
                    'planner_references': [ResourceRef.from_record(candidates[i]).model_dump(mode='json') for i in sorted(missing)],
                    'selected_ids': state.get('capability_ids', []),
                    'options': ['Revise the plan to use the final selection', 'Explicitly change the task selection', 'Stop execution']}])
                error.issues = [dict(code='plan_selection_conflict', step_id=step.id,
                    field_path=['steps', index, 'resource_ids'],
                    actual=sorted(set(step.resource_ids) & missing), allowed=sorted(r.id for r in records),
                    reason='Plan references differ from the final selection; revise the plan or explicitly change the selection')
                    for index, step in enumerate(plan.draft.steps) if set(step.resource_ids) & missing]
                raise error

    async def _approve_scope(self, state, plan, selection, *, actor, validate_only=False):
        snapshot = {}
        scope = await self._final_validation(state, plan, selection, snapshot_out=snapshot)
        from execution_steps import verify_recovery_obligation
        await verify_recovery_obligation(self.store, scope, self.executor)
        if validate_only:
            return {}
        if not state.get("resource_contract_protocol") and scope.input_policy is None:
            return {"plan": plan.model_copy(update={"approved": True, "approval_actor": actor}).model_dump(mode="json"),
                **(selection or {})}
        reference = None
        if scope.input_policy is not None and self.store is None:
            raise InvalidResource('Input admission requires durable SQL approval')
        if self.store is not None:
            from runtime_store import scope_key
            key = scope_key(scope.owner_id, scope.task_id, scope.run_id)
            reference = await self.store.approve_capability_scope(key, scope, actor=actor,
                expected=state.get("capability_scope_ref"), snapshot={**snapshot,
                    "pending_decision": None,
                    "decision_next": "dependency_prepare" if state.get("capability_selection") or plan.draft.environment_spec else "select_step",
                    "plan": plan.model_copy(update={"approved": True, "approval_actor": actor}).model_dump(mode="json")})
        # Ephemeral/offline workflows have no durable approval and cannot dispatch to a durable consumer.
        approved = plan.model_copy(update={"approved": True, "approval_actor": actor})
        return {"plan": approved.model_dump(mode="json"), "final_capability_scope": scope.model_dump(mode="json"),
            "capability_scope_ref": reference, "resource_contract_protocol": "capability/v1",
            "skill_manifest": snapshot.get("skill_manifest", []), **(selection or {})}

    async def _execution_knowledge(self, state, query, *, document_id=None, section_refs=(), expand_full=False):
        """Focus immutable approved sources, never silently substitute full text."""
        from agent_workflow import _request

        packet = state.get("document_review") or state.get("capability_selection", {}).get("documents", {})
        excluded = set(packet.get("excluded_ids", ()))
        sources = [dict(doc) for doc in packet.get("documents", ()) if doc["id"] not in excluded]
        for response in state.get("context_responses", ()):
            if (response.get("step_id") == state.get("step_id")
                    and response.get("plan_revision") == state.get("plan", {}).get("revision")):
                sources.extend({**doc, "step_supplement": True} for doc in response.get("knowledge_documents", ()))
        sources = list({doc["id"]: doc for doc in sources}.values())
        for doc in sources:
            if doc["id"].startswith("legacy:"):
                identifier = doc["id"].split(":", 1)[1]
                known = getattr(getattr(self.agent, "know_how_loader", None), "documents", {})
                if identifier not in known:
                    raise ConcurrentUpdate("Selected legacy Know-how is no longer available")
            elif hasattr(self.agent, "repository"):
                current = await self.agent.repository.get(self.agent.context, doc["id"])
                if not current.enabled:
                    raise ConcurrentUpdate("Selected Know-how has been disabled")
                pinned = await self.agent.repository.get(self.agent.context, doc["id"], revision=doc["revision"])
                if doc.get("sha256") != pinned.definition.artifact.sha256:
                    raise ConcurrentUpdate("Selected Know-how does not match its approved revision")
                await self.agent.storage.verify(pinned.definition.artifact, owner_id=pinned.owner_id)
                if hashlib.sha256(doc["text"].encode("utf-8")).hexdigest() != doc.get('text_sha256', doc["sha256"]):
                    raise ConcurrentUpdate("Cached Know-how text changed after document approval")
            doc["full_approved"] = True
        request = _request(state)
        evidence_runs = []
        if request.rag_run_id and self.rag is not None:
            evidence_runs.append(await self.rag.get_approved_run(request.rag_run_id, expected_revision=request.rag_revision))
        for response in state.get('context_responses', ()):
            if response.get('rag_reference') and response.get('step_id') == state.get('step_id'):
                ref = response['rag_reference']
                run = await self.rag.get_approved_run(ref['id'], expected_revision=ref['revision'])
                expected = {'run_id':request.run_id, 'step_id':state.get('step_id'), 'plan_revision':state['plan']['revision'],
                    'plan_digest':fingerprint(state['plan']['draft'])}
                if run.step_identity != expected:
                    raise ConcurrentUpdate('Supplement is not approved for this exact step and plan')
                evidence_runs.append(run)
        for run in evidence_runs:
            covered = {doc["id"] for doc in sources}
            for item in run.evidence:
                if item.source.resource_id in covered:
                    continue
                whole = len(item.spans) == 1 and item.spans[0].start == 0 and item.spans[0].end == len(item.parent_text)
                for span in item.spans:
                    sources.append({"id": item.parent_id, "revision": item.source.revision,
                        "name": item.source.document_id or item.parent_id, "text": item.parent_text[span.start:span.end],
                        "source_offset": item.parent_start + span.start, "full_approved": whole,
                        "approved_excerpt": item.source.kind != "know_how" or (run.read_mode == "focused" and not whole)})
        if document_id is not None:
            sources = [doc for doc in sources if doc["id"] == document_id]
            if not sources:
                raise InvalidKnowledgeQuery("Context query references a document outside approved evidence")
        active = next((step for step in state.get("plan", {}).get("draft", {}).get("steps", ())
                       if step["id"] == state.get("step_id")), {})
        references = active.get("knowledge_refs", ()) if document_id is None and not section_refs and not expand_full else ()
        if references:
            from agent_types import TaskPlan
            from knowledge_view import validate_knowledge_refs
            validate_knowledge_refs(state, TaskPlan.model_validate(state["plan"]))
            pinned = {ref["document_id"]: tuple(ref["section_refs"]) for ref in references}
            sources = [doc for doc in sources if doc["id"] in pinned or doc.get("approved_excerpt")
                       or doc.get("step_supplement")]
        else:
            pinned = {}
        snippets, gaps = [], []
        for doc in sources:
            text = doc["text"]
            selected_sections = pinned.get(doc["id"], section_refs)
            candidates, prerequisites = operation_schema_scope(query, doc.get("schemas", ()))
            if expand_full:
                if not doc["full_approved"]:
                    raise InvalidKnowledgeQuery("Full expansion cannot exceed the user's approved evidence spans")
                spans = ((0, len(text)),)
            elif doc.get("approved_excerpt") and not selected_sections:
                spans = ((0, len(text)),)  # Already-selected evidence, not a full-source fallback.
            else:
                try:
                    spans = await asyncio.to_thread(focused_spans, query, text,
                        section_refs=selected_sections, prerequisite_refs=prerequisites,
                        candidate_refs=candidates if not selected_sections else ())
                except InvalidResource:
                    spans = ()  # Report available version-local refs; never invent or fetch another document.
            if not spans:
                index = operation_sections(text)
                gaps.append({"document_id": doc["id"], "reason": "no_matching_operation", "section_count": len(index),
                    "sections": [{key: entry[key] for key in ("ref", "title", "path")} for entry in index[:20]],
                    "sections_omitted": max(0, len(index) - 20)})
            for start, end in spans:
                snippets.append({"document_id": doc["id"], "revision": doc.get("revision"),
                    "name": doc.get("name", doc["id"]), "start": doc.get("source_offset", 0) + start,
                    "end": doc.get("source_offset", 0) + end, "text": text[start:end], "explicit_full_expansion": expand_full})
        context = "\n\n".join(f"[know_how:{item['document_id']} revision:{item['revision']} range:{item['start']}:{item['end']}] {item['name']}\n{item['text']}"
                                for item in snippets)
        from knowledge_view import merge_knowledge_packets
        return merge_knowledge_packets([{"read_mode": "focused" if not expand_full else "explicit_full", "context": context,
            "sources": [{key: value for key, value in item.items() if key != "text"} for item in snippets],
            "gaps": gaps, "characters": len(context)}])

    async def _resources(self, state, *, candidates=False):
        from agent_workflow import _execution_resources, _request

        records = await self.agent.task_resources(_request(state).task_id)
        if state.get("capability_protocol") and state.get("capability_selection"):
            selection = state["capability_selection"]
            ids = (set(selection["ids"]) | set(selection.get('package_declaration_ids', ()))) if candidates else state["capability_ids"]
            absent = set(ids) - {r.id for r in records}
            if absent:
                raise ConcurrentUpdate("Selected task capabilities were revoked or disabled")
            records = [r for r in records if r.kind not in {ResourceKind.TOOL, ResourceKind.SOFTWARE} or r.id in ids]
            for reference in state.get("dependency_receipt", {}).get("resources", ()):
                current = await self.agent.repository.get(self.agent.context, reference["id"])
                if not current.enabled or current.revision != reference["revision"]:
                    raise ConcurrentUpdate("Prepared capability changed; the approved run cannot switch versions")
                if any(selection_key(r) == selection_key(current) for r in records) and not (
                        state.get('resource_contract_protocol') and current.kind == ResourceKind.SOFTWARE):
                    continue
                if current.id not in {r.id for r in records}:
                    records.append(current)
        if state.get('dependency_receipt',{}).get('environment'):
            for reference in state['dependency_receipt'].get('resources',()):
                if reference['id'] in {r.id for r in records}:continue
                current=await self.agent.repository.get(self.agent.context,reference['id'],revision=reference['revision'])
                if not current.enabled:
                    raise ConcurrentUpdate('Prepared environment software was disabled')
                records.append(current)
        from capability_contracts import ResourceRef

        from external_authorization import external_plan_projection
        projection = external_plan_projection(state)['external_step_resources']
        live_ids = {i for step in state.get('plan', {}).get('draft', {}).get('steps', ())
                    if state.get('steps', {}).get(step['id'], {}).get('status') != 'complete'
                    for i in step.get('resource_ids', ())}
        live_ids.update(ref['id'] for sid, refs in projection.items()
                        if state.get('steps', {}).get(sid, {}).get('status') != 'complete' for ref in refs)
        for sid, references in projection.items():
            historical = state.get('steps', {}).get(sid, {}).get('status') == 'complete'
            if historical:
                _, _, _, issues, _ = await self._validate_step_completion({**state, 'step_id': sid}, committed=True)
                if issues:
                    raise ConcurrentUpdate('Historical external step no longer has valid committed outputs')
            for value in references:
                ref = ResourceRef.model_validate(value)
                current = await self.agent.repository.get(self.agent.context, ref.id, revision=ref.revision)
                # Planning references and verified committed history are not new execution permission.
                live = not candidates and (not historical or ref.id in live_ids)
                head = await self.agent.repository.get(self.agent.context, ref.id) if live else None
                if (head is not None and not head.enabled) or ResourceRef.from_record(current) != ref:
                    raise ConcurrentUpdate('External tool or service was changed or disabled')
                if not any(r.id == current.id for r in records):
                    records.append(current)
        return _execution_resources(records)

    async def _planning_snapshot(self, state, *, records=None):
        """One pinned task directory for a proposal and all of its compilation passes.

        This snapshot is a planning view, not a capability approval. Only a
        digest is projected; the existing task binding owns revisions.
        """
        from capability_selection import planning_records, package_declarations, planning_choices
        from capability_contracts import ResourceRef
        task_id = state['request']['task_id']
        revision = state.get('binding_revision')
        if revision is not None and await self.agent.task_binding_revision(task_id) != revision:
            raise ConcurrentUpdate('Planning task directory revision changed')
        raw = list(records if records is not None else await self._resources(state, candidates=True))
        if any(not r.enabled or r.owner_id not in {state['owner_id'], '@system'} for r in raw):
            raise InvalidResource('Planning catalog contains a disabled or foreign resource')
        if revision is not None and await self.agent.task_binding_revision(task_id) != revision:
            raise ConcurrentUpdate('Planning task directory changed while taking its snapshot')
        selection = state.get('capability_selection', {})
        choices = planning_choices(raw, state.get('capability_choices'), selection.get('user_pins', ()))
        explicit = {p['id'] for p in selection.get('user_pins', ())}
        supplied = state['request'].get('plan') or {}
        explicit.update(i for s in supplied.get('steps', ()) for i in s.get('resource_ids', ()))
        if state.get('plan', {}).get('approved'):
            explicit.update(i for s in state['plan']['draft']['steps'] for i in s.get('resource_ids', ()))
        records = planning_records(raw, formal_environment=state.get('environment_protocol') == 'environment-spec/v1',
            explicit_ids=explicit, choices=choices)
        # Facts retain historical identities even when a pin limits selection.
        fact_choices = state.get('capability_choices', {})
        facts = package_declarations([r for r in raw if not fact_choices.get(selection_key(r))
                                      or fact_choices[selection_key(r)] == r.id])
        return {'records': records, 'reference_records': raw, 'package_declarations': facts,
            'digest': fingerprint({'binding_revision': state.get('binding_revision'),
                'records': [ResourceRef.from_record(r).model_dump(mode='json') for r in sorted(raw, key=lambda r:r.id)],
                'selectable': sorted(r.id for r in records), 'choices': choices,
                'package_declarations': facts})}

    async def _activate_dependencies(self, state):
        if state.get("dependency_receipt", {}).get("key"):
            if self.dependencies is None:
                raise DependencyPreparationBlocked("Restore the configured dependency manager before resuming")
            try:
                await self.dependencies.activate(self.executor, state["dependency_receipt"],
                    owner_id=state["owner_id"], task_id=state["request"]["task_id"], run_id=state["request"]["run_id"])
            except DependencyPreparationBlocked:
                raise
            except Exception as error:
                raise DependencyPreparationBlocked("Prepared package environment is unavailable; restore it before resuming") from error


    async def _check_step_dependencies(self, state, step):
        """An unrelated or optional recommendation is never an execution gate."""
        receipt = state.get("dependency_receipt", {})
        verification = receipt.get("verification", {})
        needed = set(step.get("dependency_ids", ()))
        for record in await self._resources(state):
            if record.id in step.get("resource_ids", ()) and record.kind == ResourceKind.SOFTWARE:
                definition = record.definition
                if definition.executable:
                    needed.add("resource:" + record.id)
                if definition.package_name:
                    language = "r" if definition.environment_id in {"r", "local-r", "seurat-pilot"} else "python"
                    needed.add(language + ":" + definition.package_name)
        legacy_requirements = {item["ecosystem"] + ":" + item["name"] for item in receipt.get("requirements", ())}
        failures = {name: verification[name] for name in needed if name in verification and verification[name]["status"] != "ready"}
        if (failures or (needed & legacy_requirements and not verification)) and self.dependencies is not None:
            # Reuse preparation and authorization on resume; never turn an
            # unverified import into a missing-package/install instruction.
            updates = await self.dependency_prepare({**state, "dependency_receipt": {}})
            state.update(updates)
            verification = state["dependency_receipt"].get("verification", {})
            failures = {name: verification[name] for name in needed if name in verification and verification[name]["status"] != "ready"}
        if failures:
            from package_installation import DependencyVerificationIncomplete
            # Recovery re-runs dependency preparation through the existing resume path.
            raise DependencyVerificationIncomplete(failures)

    def _scoped_environment(self, state, environment, records):
        """Interpreter identity stays visible; unrelated installed packages do not."""

        if not state.get("capability_selection") or not environment:
            return environment
        encoded = isinstance(environment, str)
        try:
            packet = json.loads(environment) if encoded else dict(environment)
        except (TypeError, ValueError):
            return environment
        names = {r.definition.package_name.casefold() for r in records
                 if r.kind == ResourceKind.SOFTWARE and r.definition.package_name}
        names.update(p["name"].casefold() for p in state["capability_selection"]["requirements"] if p["ecosystem"] != "tool")
        if "installed" in packet:
            packet["installed"] = {lang: {**item, "packages": {name: version for name, version in item.get("packages", {}).items()
                if name.casefold() in names}} for lang, item in packet["installed"].items()}
        packet["prepared_dependencies"] = state.get("dependency_receipt", {}).get("versions", {})
        return json.dumps(packet, ensure_ascii=False) if encoded else packet

    async def capability_select(self, state):
        from agent_workflow import _request

        request = _request(state)
        records = await self.agent.task_resources(request.task_id)
        metadata_reader = getattr(getattr(self.agent, "repository", None), "task_binding_metadata", None)
        binding_metadata = await metadata_reader(self.agent.context, request.task_id) if metadata_reader else None
        if state.get("plan"):
            from agent_types import PlanDraft

            request = request.model_copy(update={"plan": PlanDraft.model_validate(state["plan"]["draft"])})
        if request.plan is not None:
            from capability_resolver import bind_logical_inputs
            request = request.model_copy(update={'plan': bind_logical_inputs(request.plan, records)})
        if (request.review_documents or state.get("document_review_confirmed")) and not state.get("rag_reference"):
            if not state.get("document_review_confirmed"):
                from knowledge_view import document_packet

                if not self.can_interrupt:
                    from agent_types import AgentNotConfigured
                    raise AgentNotConfigured("Document confirmation requires a durable Checkpointer")
                documents = await self.capability_selector.documents(request, state, records, defer_budget_check=True)
                return {"document_review": documents, "document_review_confirmed": False,
                    "pending_decision": self._pending(state, "rag_documents", document_packet(documents)).model_dump(mode="json"),
                    "capability_next": "await_decision"}
            documents = dict(state["document_review"])
            documents["documents"] = [d for d in documents["documents"] if d["id"] not in documents.get("excluded_ids", [])]
            documents["context"] = document_context(documents["documents"])
        else:
            documents = await self.capability_selector.documents(request, state, records)
        try:
            selection_state = {**state, 'capability_selection': {**state.get('capability_selection', {}),
                'user_pins': (binding_metadata or {}).get('user_pins', ())}}
            selection = await self.capability_selector.select(request, selection_state, records, documents, executor=self.executor)
        except InvalidCapabilitySelection as error:
            if not self.can_interrupt:
                raise
            pending = self._pending(state, "recovery", {"reason_code": "capability_selection_invalid",
                "reason": "工具／软件筛选在一次定向纠正后仍返回非候选资源句柄；未激活资源、未执行分析。已保留确认的资料，可重试筛选或停止。",
                "invalid_id_count": len(error.invalid_ids),
                "invalid_ids": [value[:160] for value in error.invalid_ids[:20]],
                "invalid_ids_omitted": max(0, len(error.invalid_ids) - 20)})
            return {"pending_decision": pending.model_copy(update={"options": ("continue", "stop")}).model_dump(mode="json"),
                "capability_next": "await_decision"}
        pins = (binding_metadata or {}).get("user_pins", ())
        selection["user_pins"] = pins
        selection["ids"] = sorted(set(selection["ids"]) | {p["id"] for p in pins if p["kind"] in {"tool", "software"}})
        relevant_keys = {selection_key(r) for r in records if r.id in selection["ids"]}
        from capability_selection import planning_choices
        choices = planning_choices(records,
            {key: value for key, value in state.get("capability_choices", {}).items() if key in relevant_keys}, pins)
        chosen, conflicts = resolve_capabilities(records, selection["ids"], choices, request.plan)
        resolved = {r.id for r in chosen}
        # Planner can propose a specific conflict candidate, while approval
        # still displays all alternatives used by this task.
        scoped = [r for r in records if r.kind not in {ResourceKind.TOOL, ResourceKind.SOFTWARE} or r.id in selection["ids"]]
        return {"capability_selection": selection, "capability_ids": sorted(resolved),
            "capability_choices": choices,
            "capability_conflicts": conflicts, "document_context": documents["context"],
            "resource_manifest": logical_resource_manifest(scoped),
            "capability_next": "plan_gate" if state.get("plan") else "plan"}

    async def _resolve_approval(self, state, plan, choices=None, *, records=None):
        records = records if records is not None else await self.agent.task_resources(state["request"]["task_id"])
        from capability_selection import planning_choices
        choices = planning_choices(records, {**state.get('capability_choices', {}), **(choices or {})},
            state['capability_selection'].get('user_pins', ()))
        from agent_types import PlanDraft

        # Only an explicitly supplied user plan can preselect a provider. A
        # model-proposed resource ID cannot silently resolve a user choice.
        supplied = state["request"].get("plan")
        preset = PlanDraft.model_validate(supplied) if supplied else None
        preferred = {identifier for step in plan.draft.steps for identifier in step.resource_ids}
        pinned_keys = {selection_key(r) for r in records if r.id in
            {p['id'] for p in state['capability_selection'].get('user_pins', ())}}
        preferred -= {r.id for r in records if selection_key(r) in pinned_keys}
        chosen, conflicts = resolve_capabilities(records, state["capability_selection"]["ids"], choices, preset,
            equivalent_preferred_ids=preferred)
        return {"capability_ids": [r.id for r in chosen], "capability_choices": choices,
                "capability_conflicts": conflicts}

    async def dependency_prepare(self, state):
        from langgraph.config import get_stream_writer

        from agent_types import TaskPlan

        try:
            writer = get_stream_writer()
        except RuntimeError:
            writer = None  # Direct/offline callers have no graph event stream.

        last_progress = {}

        async def progress(packet):
            last_progress.update(packet)
            if writer is not None:
                writer({"dependency": dict(last_progress)})

        plan = TaskPlan.model_validate(state["plan"])
        if not plan.approved:
            raise DependencyPreparationBlocked("Dependency preparation requires an approved plan")
        if state.get('environment_protocol') == 'environment-spec/v1' and plan.draft.environment_spec is None:
            raise DependencyPreparationBlocked('New environment-mode runs cannot use legacy preparation')
        if state.get("capability_conflicts"):
            raise DependencyPreparationBlocked("Resolve task-relevant capability conflicts in the plan first")
        if plan.draft.environment_spec is not None:
            from capability_contracts import PreparedReceipt, ResourceRef, digest
            prepare = getattr(self.dependencies, 'prepare_environment', None)
            if not callable(prepare):
                raise DependencyPreparationBlocked('Opt-in EnvironmentManager is unavailable')
            receipt = await prepare(self.agent, self.executor, state, progress=progress)
            merged = {**state, 'dependency_receipt':receipt}
            records = await self._resources(merged)
            from environment_contracts import package_key
            requested = {r.key for r in plan.draft.environment_spec.requirements if r.strength == 'hard' or r.steps}
            refs = tuple(ResourceRef.from_record(r) for r in records if r.kind == ResourceKind.SOFTWARE
                         and r.definition.package_name and package_key(
                             'r' if r.definition.environment_id in {'r','local-r','seurat-pilot'} else 'python',
                             r.definition.package_name) in requested
                         and r.id in {p['id'] for p in receipt.get('resources',())})
            by_id={r.id:r for r in records}
            bindings={}
            for step in plan.draft.steps:
                applicable=[]
                for ref in refs:
                    record=by_id[ref.id]
                    language='r' if record.definition.environment_id in {'r','local-r','seurat-pilot'} else 'python'
                    if language+':'+record.definition.package_name in step.dependency_ids or any(
                            identifier in by_id and by_id[identifier].kind==ResourceKind.SOFTWARE and
                            by_id[identifier].definition.package_name==record.definition.package_name and
                            by_id[identifier].definition.environment_id==record.definition.environment_id
                            for identifier in step.resource_ids):
                        applicable.append(ref.id)
                if applicable:bindings[step.id]=tuple(applicable)
            prepared = PreparedReceipt(owner_id=state['owner_id'], task_id=state['request']['task_id'],
                run_id=state['request']['run_id'], plan_revision=plan.revision,
                intent_digest=state['capability_scope_ref']['digest'], resources=refs, step_bindings=bindings,
                backend=receipt['backend'], preparation_digest=digest(receipt),
                environment_binding=receipt['environment']['binding'])
            updates = {'dependency_receipt':receipt, 'prepared_capability_receipt':prepared.model_dump(mode='json')}
            updates.update(await self._approve_scope({**merged, **updates}, plan, {}, actor=plan.approval_actor))
            return updates
        raise DependencyPreparationBlocked('Historical plans require reconciliation; no legacy environment preparation is available')
