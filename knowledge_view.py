"""Bounded public projection of run-local document selection, never the catalog."""

from resources import InvalidResource


class InvalidKnowledgeQuery(InvalidResource):
    """The requested document or expansion is outside the approved evidence."""


def knowledge_index(state):
    """Reuse version-local original heading offsets; no second document store."""
    from know_how import operation_sections
    packet = state.get("document_review") or state.get("capability_selection", {}).get("documents", {})
    excluded = set(packet.get("excluded_ids", ()))
    return [{"document_id": doc["id"], "revision": doc.get("revision"), "sha256": doc.get("sha256"),
        "sections": [{key: item[key] for key in ("ref", "title", "path", "start", "end")}
                     for item in operation_sections(doc.get("text", ""))]}
        for doc in packet.get("documents", ()) if doc["id"] not in excluded]


def validate_knowledge_refs(state, plan):
    from resources import InvalidResource
    sources = {item["document_id"]: item for item in knowledge_index(state)}
    issues = []
    for index, step in enumerate(plan.draft.steps):
        for number, ref in enumerate(step.knowledge_refs):
            source = sources.get(ref.document_id)
            if source is None or (ref.revision, ref.sha256) != (source["revision"], source["sha256"]):
                issues.append(dict(code='invalid_knowledge_identity', step_id=step.id,
                    field_path=['steps',index,'knowledge_refs',number], actual=ref.model_dump(mode='json'),
                    allowed=list(sources), reason='Knowledge reference is outside the approved document/version/hash index'))
            elif not set(ref.section_refs) <= {item["ref"] for item in source["sections"]}:
                issues.append(dict(code='invalid_knowledge_section', step_id=step.id,
                    field_path=['steps',index,'knowledge_refs',number,'section_refs'], actual=list(ref.section_refs),
                    allowed=[i['ref'] for i in source['sections']], reason='Unknown version-local section'))
    if issues:
        error = InvalidResource('Knowledge bindings invalid')
        error.issues = issues
        raise error


def resolve_model_knowledge_refs(state, draft):
    """Complete model omissions from one confirmed snapshot, never from latest Registry."""
    from agent_types import KnowledgeSourceRef, TaskPlan
    from resources import InvalidResource
    if not any(step.knowledge_refs for step in draft.steps):
        return draft
    packet = state.get("document_review") or state.get("capability_selection", {}).get("documents", {})
    if not state.get("document_review_confirmed") and packet.get("source") != "approved-rag":
        raise InvalidResource("Knowledge citations require a confirmed document snapshot")
    index = knowledge_index(state)
    sources = {item['document_id']: item for item in index}
    if len(sources) != len(index):
        raise InvalidResource("Ambiguous document versions in confirmed knowledge index")
    steps = []
    for step in draft.steps:
        refs = []
        for ref in step.knowledge_refs:
            source = sources.get(ref.document_id)
            if source is None or source['revision'] is None or source['sha256'] is None:
                raise InvalidResource(f"Step {step.id}: knowledge identity is unavailable for {ref.document_id}")
            refs.append(KnowledgeSourceRef.model_validate({**ref.model_dump(),
                'revision': source['revision'] if ref.revision is None else ref.revision,
                'sha256': source['sha256'] if ref.sha256 is None else ref.sha256}))
        steps.append(step.model_copy(update={'knowledge_refs': tuple(refs)}))
    resolved = draft.model_copy(update={'steps': tuple(steps)})
    validate_knowledge_refs(state, TaskPlan(revision=1, binding_revision=1, draft=resolved))
    return resolved


def document_block(doc):
    return f"[document:{doc['id']}] {doc.get('name', doc['id'])}\n{doc.get('text', '')}"


def document_context(documents, excluded_ids=()):
    return "\n\n".join(document_block(doc) for doc in documents if doc['id'] not in excluded_ids)


def document_packet(packet, *, confirmed=False):
    selected = [doc for doc in packet.get('documents', []) if doc['id'] not in packet.get('excluded_ids', [])]
    selected_chars = sum(len(document_block(doc)) for doc in selected) + max(0, len(selected) - 1) * 2
    limit = packet.get('context_limit')
    return {"query": packet.get("query", ""), "source": packet.get("source", "document-selection"),
        "candidate_count": packet.get("candidate_count"), "method": packet.get("method"),
        **({"input_budget": {"max_chars": limit, "selected_chars": selected_chars,
                             "over_limit": limit is not None and selected_chars > limit}} if 'context_limit' in packet else {}),
        "confirmed": confirmed, "excluded_ids": packet.get("excluded_ids", []),
        "documents": [{"id": doc["id"], "name": doc.get("name", doc["id"]),
            "revision": doc.get("revision"), "sha256": doc.get("sha256"),
            "context_characters": len(document_block(doc)),
            "excerpt": doc.get("text", "")[:1200], "truncated": len(doc.get("text", "")) > 1200,
            "excluded": doc["id"] in packet.get("excluded_ids", [])} for doc in packet.get("documents", [])]}


def run_knowledge(state):
    packet = state.get("document_review") or state.get("capability_selection", {}).get("documents")
    scoped = state.get("context_protocol") == "step-scoped-v1" and bool(state.get("plan"))
    if not packet and not scoped:
        return None
    result = document_packet(packet or {"source": "step-context"}, confirmed=bool(state.get("document_review_confirmed") or
        (packet or {}).get("source") == "approved-rag"))
    if scoped:
        from prompts import flow_context
        knowledge = state.get("step_knowledge", {})
        result["step_context"] = {"step_id": state.get("step_id"), "plan_revision": state.get("plan", {}).get("revision"),
            "sources": knowledge.get("sources", []), "gaps": knowledge.get("gaps", []),
            "context_query_count": state.get("context_query_count", 0),
            "query_status": "querying" if state.get("last_node") == "context_query" else "available" if knowledge else "not_prepared",
            "knowledge_index": knowledge_index(state), "flow_context": flow_context(state)}
    return result


def knowledge_header(item):
    return (f"[know_how:{item['document_id']} revision:{item['revision']} "
            f"range:{item['start']}:{item['end']}] {item['name']}\n")


def merge_knowledge_packets(packets):
    """Merge verified original intervals; retain unrecognized legacy text intact."""
    from resources import InvalidResource
    groups, fallback, fallback_sources, gaps = {}, [], [], []
    explicit_full = False
    for packet in packets:
        explicit_full = explicit_full or packet.get("read_mode") == "explicit_full"
        context, cursor, parsed = packet.get("context", ""), 0, []
        for source in packet.get("sources", ()):
            if (not isinstance(source, dict) or not {"document_id", "revision", "name", "start", "end"} <= source.keys()
                    or type(source["start"]) is not int or type(source["end"]) is not int):
                parsed = None
                break
            header = knowledge_header(source)
            if cursor and context[cursor:cursor + 2] == "\n\n":
                cursor += 2
            size = source["end"] - source["start"]
            if size < 0 or not context.startswith(header, cursor):
                parsed = None
                break
            start = cursor + len(header)
            text = context[start:start + size]
            if len(text) != size:
                parsed = None
                break
            parsed.append({**source, "text": text})
            cursor = start + size
        if parsed is None or cursor != len(context):
            if context and context not in fallback:
                fallback.append(context)
                fallback_sources.extend(packet.get("sources", ()))
        else:
            for item in parsed:
                identity = (item["document_id"], item.get("revision"), item.get("sha256"))
                groups.setdefault(identity, []).append(item)
        for gap in packet.get("gaps", ()):
            if gap not in gaps:
                gaps.append(gap)
    merged = []
    for items in groups.values():
        current = None
        for item in sorted(items, key=lambda x: (x["start"], x["end"])):
            if current is None or item["start"] > current["end"]:
                if current is not None:
                    merged.append(current)
                current = dict(item)
                continue
            overlap = min(current["end"], item["end"]) - item["start"]
            offset = item["start"] - current["start"]
            if current["text"][offset:offset + overlap] != item["text"][:overlap]:
                raise InvalidResource("Approved knowledge intervals disagree at the same source identity")
            current["text"] += item["text"][overlap:]
            current["end"] = max(current["end"], item["end"])
            current["explicit_full_expansion"] = bool(current.get("explicit_full_expansion") or item.get("explicit_full_expansion"))
        if current is not None:
            merged.append(current)
    context = "\n\n".join([*(knowledge_header(i) + i["text"] for i in merged), *fallback])
    return {"read_mode": "explicit_full" if explicit_full or any(i.get("explicit_full_expansion") for i in merged) else "focused",
            "context": context, "sources": [{k: v for k, v in i.items() if k != "text"} for i in merged] + fallback_sources,
            "gaps": gaps, "characters": len(context)}
