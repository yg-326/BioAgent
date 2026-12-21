"""Versioned Know-how files using the existing resource catalog and file store.

Only small artifact references live in SQL. Full Markdown and selection Schemas
are immutable files. MCP refresh is explicit and never invokes generated code.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from uuid import uuid4

from know_how_types import KnowHowManifest, KnowHowSchema, KnowHowSource
from resources import (
    ConcurrentUpdate,
    DataDefinition,
    InvalidResource,
    ResourceKind,
    ResourceNotFound,
    ToolDefinition,
)


def read_utf8(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return stream.read()


def _fence(line, current):
    match = re.match(r"\s*(`{3,}|~{3,})(.*)$", line)
    if not match:
        return current, False
    marker = (match[1][0], len(match[1]))
    if current is None:
        return marker, True
    if marker[0] == current[0] and marker[1] >= current[1] and not match[2].strip():
        return None, True
    return current, True


def sections(text):
    """Original H1/H2 sections; fenced code headings never split a procedure."""
    starts, offset, fence = [0], 0, None
    for line in text.splitlines(keepends=True):
        fence, marker = _fence(line, fence)
        if not marker and fence is None and re.match(r"^#{1,2}\s+", line) and offset:
            starts.append(offset)
        offset += len(line)
    return tuple((start, end, text[start:end]) for start, end in zip(starts, [*starts[1:], len(text)], strict=True)
                 if end > start)


def structural_schemas(name, description, text):
    """Metadata/heading-only fallback. Never pretend an offline model inferred steps."""
    headings = []
    fence = None
    for line in text.splitlines():
        fence, marker = _fence(line, fence)
        if not marker and fence is None and (match := re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line)):
            headings.append(match[1])
    overview = next((body for _, _, body in sections(text) if re.match(r"##\s+(Overview|概述)", body)), None)
    if overview is None:
        overview = next((line.strip() for line in text.splitlines() if line.strip() and not line.startswith(("#", "---"))), "")
    summary = description[:2000] + "\n" + overview[:1800]
    # Each card stays small; a large heading tree becomes several selection cards.
    return tuple(KnowHowSchema(id=f"outline-{number // 40}", title=name, summary=summary,
                              section_refs=tuple(headings[number:number + 40]))
                 for number in range(0, max(1, len(headings)), 40))


def validate_schemas(schemas, text):
    index = operation_sections(text)
    headings = {ref for item in index for ref in (item["title"], item["path"], item["ref"])}
    for schema in schemas:
        if not (set(schema.section_refs) | set(schema.prerequisite_refs)) <= headings:
            raise InvalidResource("Know-how Schema references a section absent from the original document")


def operation_sections(text):
    """Version-local, addressable heading subtrees; never split fenced code."""
    entries, stack, offset, fence = [], [], 0, None
    for line in text.splitlines(keepends=True):
        fence, marker = _fence(line, fence)
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line) if not marker and fence is None else None
        if match:
            level, title = len(match[1]), match[2]
            while stack and stack[-1][0] >= level:
                stack.pop()
            path = " / ".join([item[1] for item in stack] + [title])
            entries.append({"ref": f"section:{offset}", "title": title, "path": path,
                            "level": level, "start": offset, "end": len(text), "body_end": len(text)})
            stack.append((level, title))
        offset += len(line)
    for number, entry in enumerate(entries):
        if number + 1 < len(entries):
            entry["body_end"] = entries[number + 1]["start"]
        entry["end"] = next((item["start"] for item in entries[number + 1:]
                             if item["level"] <= entry["level"]), len(text))
    return tuple(entries)


def operation_schema_scope(query, schemas):
    """Use existing child metadata to narrow operation lookup, without a model."""
    terms = set(re.findall(r"[A-Za-z0-9_.-]+|[\u3400-\u9fff]{2,}", query.casefold()))
    scored = []
    for schema in schemas:
        value = " ".join(str(schema.get(key, "")) for key in
                         ("title", "summary", "keywords", "inputs", "outputs", "tool_refs" )).casefold()
        score = sum(term in value for term in terms if len(term) > 1)
        if score:
            scored.append((score, schema))
    selected = [schema for _, schema in sorted(scored, key=lambda item: -item[0])[:2]]
    return (tuple(dict.fromkeys(ref for schema in selected for ref in schema.get("section_refs", ()))),
            tuple(dict.fromkeys(ref for schema in selected for ref in schema.get("prerequisite_refs", ()))))


def focused_spans(query, text, *, section_refs=(), prerequisite_refs=(), candidate_refs=()):
    """Read operation subtrees with prerequisites. No hit never means full text."""
    index = operation_sections(text)
    if not index:
        return ()  # No reliable operation boundary: require explicit full expansion.

    def matches(entry, refs):
        return bool(set(refs) & {entry["ref"], entry["title"], entry["path"]})

    terms = set(re.findall(r"[A-Za-z0-9]+(?:[_.-][A-Za-z0-9]+)*", query.casefold()))
    for phrase in re.findall(r"[\u3400-\u9fff]+", query):
        terms.update(phrase[index:index + 2] for index in range(len(phrase) - 1))
    terms -= {"step", "analysis", "method", "parameters", "outputs", "inputs", "execute", "workflow", "guide"}
    scope = [entry for entry in index if matches(entry, candidate_refs)]
    candidates = [entry for entry in index if not scope or any(
        parent["start"] <= entry["start"] < parent["end"] for parent in scope)]
    if section_refs:
        relevant = [entry for entry in candidates if matches(entry, section_refs)]
        if not all(any(matches(entry, (ref,)) for entry in relevant) for ref in section_refs):
            raise InvalidResource("Requested operation section does not exist in this document version")
    else:
        scored = []
        for entry in candidates:
            if entry["level"] == 1 and entry["body_end"] < entry["end"]:
                continue  # A document title is not a reason to return its entire subtree.
            body = text[entry["start"]:entry["body_end"]].casefold()
            heading = entry["title"].casefold()
            score = sum(5 * (term in heading) + (term in body) for term in terms if len(term) > 1)
            if score:
                scored.append((score, entry))
        relevant = [entry for _, entry in sorted(scored, key=lambda pair: (-pair[0], pair[1]["start"]))[:2]]
    if not relevant:
        return ()
    chosen = {(entry["start"], entry["end"]) for entry in relevant}
    shared = r"prerequis|requirement|warning|caution|limitation|assumption|best practice|overview|前置|注意|警告|适用|限制|概述|假设"
    for entry in index:
        if matches(entry, prerequisite_refs) or re.search(shared, entry["title"], re.I):
            end = entry["end"]
            if entry["level"] == 1 and not matches(entry, prerequisite_refs):
                end = entry["body_end"]  # A root "Overview" must not drag in every operation.
            chosen.add((entry["start"], end))
    # Merge adjacent sections without dropping a single original character.
    merged = []
    for start, end in sorted(chosen):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return tuple(merged)


class KnowHowService:
    def __init__(self, agent, *, index=None, extractor=None):
        self.agent, self.index, self.extractor = agent, index, extractor

    async def records(self):
        return tuple(record for record in await self.agent.repository.catalog(self.agent.context, kind=ResourceKind.DATA)
                     if record.definition.know_how_schema is not None)

    async def manifest(self, record):
        path = await self.agent.storage.verify(record.definition.know_how_schema, owner_id=record.owner_id)
        manifest = KnowHowManifest.model_validate_json(await asyncio.to_thread(path.read_text, encoding="utf-8"))
        if manifest.document_sha256 != record.definition.artifact.sha256:
            raise InvalidResource("Know-how Schema belongs to another document version")
        return manifest

    async def get(self, resource_id, *, revision=None):
        current = await self.agent.repository.get(self.agent.context, resource_id)
        if not current.enabled or not isinstance(current.definition, DataDefinition) or current.definition.know_how_schema is None:
            raise ResourceNotFound("Know-how document not found")
        record = current if revision is None else await self.agent.repository.get(self.agent.context, resource_id, revision=revision)
        if not record.enabled or record.definition.know_how_schema is None:
            raise ResourceNotFound("Know-how revision not found")
        manifest = await self.manifest(record)
        path = await self.agent.storage.verify(record.definition.artifact, owner_id=record.owner_id)
        if manifest.document_sha256 != record.definition.artifact.sha256:
            raise InvalidResource("Know-how Schema belongs to another document version")
        text = await asyncio.to_thread(read_utf8, path)
        await asyncio.to_thread(validate_schemas, manifest.schemas, text)
        return record, manifest, text

    async def search_bound(self, task_id, question, *, exclude=()):
        """Use only task-bound Selection Schemas. Prepare missing, matching documents on demand."""
        from rag_index import tokenize
        from rag_types import SourceDocument, digest

        records, manifests = {}, {}
        for record in await self.agent.task_resources(task_id):
            definition = record.definition
            if (record.id in exclude or not isinstance(definition, DataDefinition)
                    or definition.know_how_schema is None):
                continue
            if self.agent.config.commercial_mode:
                manifest = await self.manifest(record)
                if any(marker in manifest.metadata.get("commercial_use", "")
                       for marker in ("❌", "Not Allowed", "Non-Commercial")):
                    continue
                manifests[record.id] = manifest
            records[record.id] = record
        scopes = {identifier: digest([record.owner_id, identifier, record.revision, record.definition.artifact.sha256])
                  for identifier, record in records.items()}
        published = await self.index.published_sources(tuple(scopes.values())) if self.index is not None else {}
        terms = set(tokenize(question))
        candidates = []
        for identifier, record in records.items():
            if scopes[identifier] in published:
                continue
            manifest = manifests.get(identifier) or await self.manifest(record)
            text = " ".join([record.definition.name, *(card.search_text() for card in manifest.schemas)])
            score = len(terms & tokenize(text).keys())
            if score:
                candidates.append((score, identifier))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        if self.index is None:
            return [records[identifier] for _, identifier in candidates]
        self.index.storage = self.agent.storage
        for _, identifier in candidates[:self.index.config.max_rerank_candidates]:
            scope = scopes[identifier]
            record, manifest, text = await self.get(identifier, revision=records[identifier].revision)
            definition = record.definition
            source = SourceDocument(scope_key=scope, owner_id=record.owner_id, resource_id=identifier,
                revision=str(record.revision), document_id=definition.name, name=definition.name,
                description=definition.description, source=manifest.source.uri or definition.name,
                kind="know_how", text=text, selection_schemas=manifest.schemas, document_artifact=definition.artifact,
                schema_artifact=definition.know_how_schema,
                category_paths=tuple(sorted({path for card in manifest.schemas for path in card.category_paths})))
            key = await self.index.index_document(source)
            await self.index.publish_scope(scope, (key,))
            published[scope] = (key,)
        found = await self.index.search(tuple(key for keys in published.values() for key in keys), question)
        return [records[identifier] for identifier in dict.fromkeys(item.resource_id for item in found)]

    async def write(self, *, name, description, content, schemas=None, source=None, metadata=None,
                    annotations=None, resource_id=None, expected_revision=None, system=False,
                    from_refresh=False, category_paths=None):
        if not content.strip():
            raise InvalidResource("Know-how content must not be blank")
        current = previous = None
        if resource_id:
            current, previous, _ = await self.get(resource_id)
            self.agent.repository._assert_writable(current, self.agent.context)
            if current.revision != expected_revision:
                raise ConcurrentUpdate("Know-how document revision changed")
            owner = current.owner_id
        else:
            owner = self.agent._owner(system)
        effective_source = source or (previous.source if previous else KnowHowSource())
        await self.validate_source(effective_source)
        raw = content.encode("utf-8")
        checksum = hashlib.sha256(raw).hexdigest()
        if schemas is not None:
            cards = tuple(KnowHowSchema.model_validate(item) for item in schemas)
            mode = "provided"
        elif (previous is not None and checksum == previous.document_sha256
              and name == current.definition.name and description == current.definition.description):
            cards, mode = previous.schemas, previous.schema_mode
        elif self.extractor is not None:
            cards = await self.extractor.extract(name, description, content)
            mode = "llm"
        else:
            cards = await asyncio.to_thread(structural_schemas, name, description, content)
            mode = "structural"
        if category_paths is not None:
            cards = tuple(card.model_copy(update={"category_paths": tuple(category_paths)}) for card in cards)
        await asyncio.to_thread(validate_schemas, cards, content)
        if self.agent.storage.max_file_bytes is not None and len(raw) > self.agent.storage.max_file_bytes:
            raise InvalidResource("Know-how file exceeds the configured storage limit")
        manifest = KnowHowManifest(document_sha256=checksum, schemas=cards,
            schema_mode=mode,
            source=effective_source,
            locally_modified=bool(previous and not from_refresh),
            metadata=metadata if metadata is not None else previous.metadata if previous else {},
            annotations=annotations if annotations is not None else previous.annotations if previous else "")
        artifacts = []
        identifier = current.id if current else str(uuid4())
        target_revision = expected_revision + 1 if current else 1
        try:
            body = await self.agent.storage.save_bytes(owner, "know-how.md", raw)
            artifacts.append(body)
            schema_file = await self.agent.storage.save_bytes(owner, "know-how-schema.json", manifest.model_dump_json().encode())
            artifacts.append(schema_file)
            definition = DataDefinition(name=name, description=description,
                version=str(current.revision + 1) if current else "1", source="know_how",
                conflict_key=current.definition.conflict_key if current else "know_how:" + name,
                artifact=body, purpose="knowledge", format="md", know_how_schema=schema_file)
            if self.index is not None:
                from rag_types import SourceDocument, digest

                scope = digest([owner, identifier, target_revision, body.sha256])
                document = SourceDocument(scope_key=scope, owner_id=owner, resource_id=identifier,
                    revision=str(target_revision), document_id=name, name=name, description=description,
                    source=manifest.source.uri or name, kind="know_how", text=content, selection_schemas=cards,
                    document_artifact=body, schema_artifact=schema_file,
                    category_paths=tuple(sorted({path for card in cards for path in card.category_paths})))
                self.index.storage = self.agent.storage
                key = await self.index.index_document(document)
                await self.index.publish_scope(scope, (key,))
                # Queries cannot authorize this scope until the catalog CAS below
                # publishes the ready version. Existing tasks retain old bindings.
            if current:
                return await self.agent._replace_definition(current, definition, expected_revision)
            return await self.agent.manage_resource("create", resource_id=identifier, definition=definition, system=system)
        except BaseException:
            try:
                saved = await self.agent.repository.get(self.agent.context, identifier, revision=target_revision)
            except ResourceNotFound:
                saved = None
            except Exception:
                raise  # Unknown commit outcome: preserve immutable files.
            for artifact in artifacts:
                if saved is None or artifact not in (saved.definition.artifact, saved.definition.know_how_schema):
                    await self.agent.storage.discard_unregistered(artifact, owner_id=owner)
            raise

    async def refresh(self, resource_id, *, expected_revision, replace_local_changes=False):
        record, manifest, text = await self.get(resource_id)
        self.agent.repository._assert_writable(record, self.agent.context)
        if record.revision != expected_revision:
            raise ConcurrentUpdate("Know-how document revision changed")
        if manifest.locally_modified and not replace_local_changes:
            raise ConcurrentUpdate("Local document edits exist; explicitly choose whether to replace them")
        source = manifest.source
        content = await self.fetch_source(source)
        if (await self.agent.repository.get(self.agent.context, resource_id)).revision != expected_revision:
            raise ConcurrentUpdate("Know-how changed while waiting for the source")
        if content == text:
            return record
        return await self.write(name=record.definition.name, description=record.definition.description,
            content=content, source=source, metadata=manifest.metadata, annotations=manifest.annotations,
            resource_id=record.id, expected_revision=expected_revision, from_refresh=True)

    async def import_source(self, *, name, description, source, **kwargs):
        content = await self.fetch_source(source)
        return await self.write(name=name, description=description, content=content, source=source,
                                from_refresh=True, **kwargs)

    async def fetch_source(self, source):
        """MCP transports the full document; previews and generated answers aren't substituted."""
        if source.kind != "mcp":
            raise InvalidResource("This document has no configured MCP source")
        await self.validate_source(source)
        result = await self.agent.mcp_manager.call(self.agent.repository, self.agent.context,
            source.tool_id, source.arguments, revision=source.tool_revision)
        result = await self.agent.mcp_manager.read_result(self.agent.context, result)
        if result.is_error:
            raise InvalidResource("Know-how source returned a tool error; the previous version was retained")
        if source.content_path:
            value = result.structured_content
            for key in source.content_path:
                if not isinstance(value, dict) or key not in value:
                    raise InvalidResource("MCP response does not contain the configured document field")
                value = value[key]
            content = value
        else:
            content = "\n".join(block["text"] for block in result.content
                                if block.get("type") == "text" and isinstance(block.get("text"), str))
        if not isinstance(content, str) or not content.strip():
            raise InvalidResource("MCP source did not return a complete text document")
        return content

    async def validate_source(self, source):
        if source.kind != "mcp":
            return
        from tool_adapter import schema_validator

        record = await self.agent.repository.get(self.agent.context, source.tool_id)
        if not record.enabled or not isinstance(record.definition, ToolDefinition) or record.definition.binding.backend != "mcp":
            raise InvalidResource("Know-how sources require an enabled, registered MCP tool")
        if record.revision != source.tool_revision:
            raise ConcurrentUpdate("MCP source tool Schema changed; select its current revision explicitly")
        try:
            schema_validator(record.definition.input_schema).validate(source.arguments)
        except Exception as error:
            raise InvalidResource("Source arguments do not match the registered MCP tool Schema") from error
