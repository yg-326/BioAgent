"""BIOMNI-inspired resources and task-scoped Prompt composition.

Resources supply metadata and reloadable execution references. System, Memory,
and RAG text can be composed without running a model or building a LangGraph.
The optional AgentRuntime adds a Python/R/Bash generation-execution-feedback graph.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from langchain_core.tools import BaseTool
from pydantic import Field

from know_how_loader import KnowHowLoader
from mcp_adapter import MCPManager, MCPRegistration
from memory import MemorySystem
from prompts import (
    KnowHowDocument,
    PromptConfiguration,
    PromptContext,
    PromptTaskNotReady,
    TokenCounter,
    compose_prompt_inputs,
    create_prompt_template,
    generate_system_prompt,
    render_prompt,
)
from repository import ResourceRepository
from resources import (
    ConcurrentUpdate,
    DataDefinition,
    DataRegistration,
    Definition,
    InvalidResource,
    MCPServiceDefinition,
    ResourceKind,
    ResourceNotFound,
    ResourcePatch,
    ResourceSummary,
    SelectionPolicy,
    SkillDefinition,
    SoftwareDefinition,
    StdioConnection,
    StrictModel,
    ToolDefinition,
    UserContext,
    select_resources,
)
from storage import LocalStorage
from tool_adapter import (
    PythonToolAdapter,
    PythonToolRegistration,
    canonical_schema,
    check_schema,
    validate_source,
)


class BioAgentConfig(StrictModel):
    database_url: str  # Production: mysql+aiomysql://...; SQLite is for local development/tests.
    storage_root: Path
    database_pool_size: int = Field(default=5, ge=1, le=100)
    max_file_bytes: int | None = Field(default=256 * 1024 * 1024, ge=1)
    environment_ids: set[str] = Field(default_factory=set)
    know_how_dir: Path | None = None
    commercial_mode: bool = False


class BioAgent1:
    def __init__(
        self,
        config: BioAgentConfig,
        context: UserContext,
        *,
        repository: ResourceRepository | None = None,
        storage: LocalStorage | None = None,
        mcp_manager: MCPManager | None = None,
        llm: Any = None,
        know_how_loader: KnowHowLoader | None = None,
        memory_system: MemorySystem | None = None,
    ):
        self.config, self.context, self.llm = config, context, llm
        # A process-level memory service is injected; the user view captures authenticated identity.
        self.memory = memory_system.for_user(context) if memory_system is not None else None
        self._own_repository = repository is None
        self._own_mcp = mcp_manager is None
        self._own_storage = storage is None
        self._close_task: asyncio.Task | None = None
        self._default_models = None
        self.repository = repository or ResourceRepository(
            config.database_url, pool_size=config.database_pool_size
        )
        self.storage = storage or LocalStorage(config.storage_root, max_file_bytes=config.max_file_bytes)
        self.mcp_manager = mcp_manager or MCPManager(self.storage)
        self.tool_adapter = PythonToolAdapter(self.storage)
        # Each agent gets an independent document view; commercial filtering cannot affect another user.
        if know_how_loader is None:
            directory = config.know_how_dir or Path(__file__).parent / "know_how"
            self.know_how_loader = KnowHowLoader(str(directory))
        else:
            self.know_how_loader = copy.copy(know_how_loader)
            self.know_how_loader.documents = copy.deepcopy(know_how_loader.documents)
        if config.commercial_mode:
            self._filter_know_how_for_commercial_mode()
        self.configure()

    async def start(self, *, create_tables: bool = False):
        """Call during process startup; production schema setup is an explicit deployment operation."""
        await self.repository.initialize(create_tables=create_tables)
        return self

    async def close(self):
        """Finish owned-component cleanup even if the shutdown caller is cancelled."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_resources())
        await asyncio.shield(self._close_task)

    async def _close_resources(self):
        try:
            if self._own_mcp:
                await self.mcp_manager.close()
        finally:
            try:
                if self._default_models is not None:
                    await self._default_models.aclose()
            finally:
                try:
                    if self._own_storage:
                        await self.storage.wait_for_pending_writes()
                finally:
                    if self._own_repository:
                        await self.repository.close()

    def _owner(self, system: bool):
        return self.repository._owner(self.context, system)

    async def retrieve_memory(self, query: str, **kwargs) -> str:
        """Retrieve compact reference text; call memory.retrieve() for structured provenance/scores."""
        if self.memory is None:
            raise InvalidResource("No MemorySystem has been configured for this agent")
        return (await self.memory.retrieve(query, **kwargs)).to_prompt()

    async def persist_memory(self, trace, *, task_id: str, run_id: str, **kwargs):
        """Explicit async trace extraction. No implicit PDF hook, daemon thread or model initialization."""
        if self.memory is None:
            raise InvalidResource("No MemorySystem has been configured for this agent")
        return await self.memory.ingest(trace, task_id=task_id, run_id=run_id, **kwargs)

    async def _validate_definition(self, definition: Definition, owner_id: str, *, current=None):
        if isinstance(definition, SoftwareDefinition):
            if definition.environment_id not in self.config.environment_ids:
                raise InvalidResource("Software refers to an environment not configured for this deployment")
        elif isinstance(definition, DataDefinition):
            if definition.know_how_schema is None and definition.purpose != "analysis":
                raise InvalidResource("Register reference material through Know-how")
            await self.storage.verify(definition.artifact, owner_id=owner_id)
            if definition.know_how_schema is not None:
                from know_how_types import KnowHowManifest

                path = await self.storage.verify(definition.know_how_schema, owner_id=owner_id)
                manifest = KnowHowManifest.model_validate_json(await asyncio.to_thread(path.read_text, encoding="utf-8"))
                if definition.purpose != "knowledge" or definition.format != "md" or (
                        manifest.document_sha256 != definition.artifact.sha256):
                    raise InvalidResource("Know-how Schema must reference the exact Markdown document")
        elif isinstance(definition, SkillDefinition):
            from skills import parse_package

            path = await self.storage.verify(definition.artifact, owner_id=owner_id)
            package = await asyncio.to_thread(lambda: parse_package(path.read_bytes()))
            if (package.name != definition.name or package.description != definition.description
                    or package.tool_refs != definition.tool_refs
                    or package.environment_ids != definition.environment_ids
                    or package.compatibility != definition.compatibility):
                raise InvalidResource("Skill definition must match the parsed package metadata")
        elif isinstance(definition, ToolDefinition):
            check_schema(definition.input_schema)
            if definition.output_schema is not None:
                check_schema(definition.output_schema, require_object=False)
            binding = definition.binding
            if binding.backend == "python" and binding.args_schema is not None:
                check_schema(binding.args_schema)
                if canonical_schema(binding.args_schema) != canonical_schema(definition.input_schema):
                    raise InvalidResource("Persisted wrapper Schema must match the advertised input Schema")
            if (
                binding.backend == "python"
                and binding.args_schema_mode is not None
                and binding.args_schema is None
            ):
                raise InvalidResource("Persisted wrapper mode requires an argument Schema")
            if binding.backend == "python" and binding.artifact:
                path = await self.storage.verify(binding.artifact, owner_id=owner_id)
                code = await asyncio.to_thread(path.read_text, encoding="utf-8")
                validate_source(code, binding.entrypoint, definition.input_schema)
            elif binding.backend == "python":
                if current is None or current.definition.binding != binding:
                    raise InvalidResource("Module bindings must be registered through inspected callables")
            else:
                if current is None:
                    raise InvalidResource("Register MCP tool definitions through add_mcp discovery")
                previous = current.definition
                if (
                    previous.binding != binding
                    or previous.input_schema != definition.input_schema
                    or previous.output_schema != definition.output_schema
                ):
                    raise InvalidResource("MCP bindings and Schemas must match the discovered catalog")
                service = await self.repository.get(self.context, binding.service_id)
                if (
                    service.kind != ResourceKind.MCP_SERVICE
                    or service.owner_id != owner_id
                    or not service.enabled
                ):
                    raise InvalidResource("MCP tool does not belong to an available service")
        elif isinstance(definition, MCPServiceDefinition):
            if isinstance(definition.connection, StdioConnection) and owner_id != "@system":
                raise InvalidResource("User-added MCP services must use Streamable HTTP")
            if current is not None and definition.connection != current.definition.connection:
                raise InvalidResource(
                    "A changed MCP connection must be registered with a fresh discovered catalog"
                )

    async def manage_resource(
        self,
        operation: Literal["create", "get", "list", "update", "remove"],
        *,
        kind: ResourceKind | None = None,
        definition: Definition | None = None,
        resource_id: str | None = None,
        patch: ResourcePatch | None = None,
        expected_revision: int | None = None,
        revision: int | None = None,
        system: bool = False,
        offset: int = 0,
        limit: int = 100,
        enabled: bool | None = True,
    ):
        """One CRUD implementation for all resource types; thin public methods keep their names."""
        if operation == "create":
            if definition is None or (kind is not None and definition.kind != kind):
                raise InvalidResource("Supply a definition matching the resource kind")
            if definition.kind == ResourceKind.MCP_SERVICE:
                raise InvalidResource("Register MCP services with add_mcp so discovery is atomic")
            await self._validate_definition(definition, self._owner(system))
            return await self.repository.create(
                self.context, definition, system=system, resource_id=resource_id
            )
        if operation == "list":
            return await self.repository.list(
                self.context, kind=kind, offset=offset, limit=limit, enabled=enabled
            )
        if not resource_id:
            raise ValueError("resource_id is required")
        current = await self.repository.get(self.context, resource_id)
        if kind is not None and current.kind != kind:
            raise ResourceNotFound("Resource not found")
        if operation == "get":
            return (
                current
                if revision is None
                else await self.repository.get(self.context, resource_id, revision=revision)
            )
        if operation not in {"update", "remove"}:
            raise ValueError("Unknown resource operation")
        if expected_revision is None:
            raise ValueError("expected_revision is required for mutations")
        self.repository._assert_writable(current, self.context)
        actual_patch = ResourcePatch(enabled=False) if operation == "remove" else patch
        if actual_patch is None:
            raise ValueError("patch is required")
        if (
            actual_patch.enabled is True
            and isinstance(current.definition, ToolDefinition)
            and current.definition.binding.backend == "mcp"
        ):
            await self._validate_definition(current.definition, current.owner_id, current=current)
        if actual_patch.definition is not None:
            if actual_patch.definition.kind != current.kind:
                raise InvalidResource("A resource cannot change its kind")
            await self._validate_definition(actual_patch.definition, current.owner_id, current=current)
        return await self.repository.update(
            self.context, resource_id, actual_patch, expected_revision=expected_revision
        )

    async def _register(self, definition: Definition, *, system: bool = False):
        resource_id = str(uuid4())
        try:
            return await self.manage_resource(
                "create",
                kind=definition.kind,
                definition=definition,
                system=system,
                resource_id=resource_id,
            )
        except BaseException as primary:
            artifact = self._artifact(definition)
            if artifact:
                try:
                    await self._discard_if_unregistered(artifact, self._owner(system), resource_id, 1)
                except Exception as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(primary, error, source='resource registration cleanup')
            raise

    @staticmethod
    def _artifact(definition):
        if isinstance(definition, ToolDefinition) and definition.binding.backend == "python":
            return definition.binding.artifact
        return getattr(definition, "artifact", None)

    async def _discard_if_unregistered(self, artifact, owner_id, resource_id, revision):
        # A lost acknowledgement after COMMIT must not remove a successfully registered file.
        try:
            record = await self.repository.get(self.context, resource_id, revision=revision)
        except ResourceNotFound:
            record = None
        except Exception as error:
            from execution_evidence import record_cleanup_failure
            record_cleanup_failure(None, error, source='unregistered artifact reconciliation')
            return  # Preserve the file when the database outcome is uncertain.
        if record is None or self._artifact(record.definition) != artifact:
            await self.storage.discard_unregistered(artifact, owner_id=owner_id)

    async def _replace_definition(self, current, definition, expected_revision):
        try:
            if (
                isinstance(definition, ToolDefinition)
                and definition.binding.backend == "python"
                and definition.binding.module is not None
            ):
                # This private path receives a definition inspected by PythonToolAdapter.
                # Raw request definitions still cannot supply arbitrary module bindings.
                return await self.repository.update(
                    self.context,
                    current.id,
                    ResourcePatch(definition=definition),
                    expected_revision=expected_revision,
                )
            return await self.manage_resource(
                "update",
                kind=current.kind,
                resource_id=current.id,
                patch=ResourcePatch(definition=definition),
                expected_revision=expected_revision,
            )
        except BaseException as primary:
            artifact = self._artifact(definition)
            if artifact:
                try:
                    await self._discard_if_unregistered(
                        artifact, current.owner_id, current.id, expected_revision + 1
                    )
                except Exception as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(primary, error, source='resource replacement cleanup')
            raise

    async def add_tool(
        self,
        tool: Callable | BaseTool | PythonToolRegistration,
        *,
        name: str | None = None,
        description: str | None = None,
        version: str | None = None,
        conflict_key: str | None = None,
        system: bool = False,
    ):
        owner = self._owner(system)
        definition = await self.tool_adapter.prepare(
            tool,
            owner_id=owner,
            name=name,
            description=description,
            version=version,
            conflict_key=conflict_key,
            source="system" if system else "user",
        )
        # This binding was generated by inspecting the callable, not supplied through a request body.
        if definition.binding.module:
            return await self.repository.create(self.context, definition, system=system)
        return await self._register(definition, system=system)

    async def add_mcp(
        self, service: MCPServiceDefinition, *, aliases: dict[str, str] | None = None, system: bool = False
    ) -> MCPRegistration:
        owner = self._owner(system)
        await self._validate_definition(service, owner)
        tools = await self.mcp_manager.discover(owner, service)
        record, registered = await self.repository.create_mcp_catalog(
            self.context,
            service,
            lambda service_id: self.mcp_manager.definitions(service_id, service, tools, aliases),
            system=system,
        )
        return MCPRegistration(service=record, tools=registered)

    async def get_custom_tool(self, resource_id: str, *, revision: int | None = None):
        """Return the definition/reference, not an API-process-global Python function."""
        return await self.manage_resource(
            "get", kind=ResourceKind.TOOL, resource_id=resource_id, revision=revision
        )

    async def list_custom_tools(self):
        return [
            item
            for item in await self.repository.catalog(self.context, kind=ResourceKind.TOOL)
            if item.owner_id == self.context.user_id
        ]

    async def update_custom_tool(
        self,
        resource_id: str,
        patch: ResourcePatch | Callable | BaseTool | PythonToolRegistration,
        *,
        expected_revision: int,
    ):
        if not isinstance(patch, ResourcePatch):
            current = await self.get_custom_tool(resource_id)
            self.repository._assert_writable(current, self.context)
            version = current.definition.version
            if isinstance(patch, PythonToolRegistration) and "version" in patch.model_fields_set:
                version = patch.version
            definition = await self.tool_adapter.prepare(
                patch,
                owner_id=current.owner_id,
                name=current.definition.name,
                version=version,
                source=current.definition.source,
                conflict_key=current.definition.conflict_key,
            )
            definition = definition.model_copy(update={"conflict_key": current.definition.conflict_key})
            return await self._replace_definition(current, definition, expected_revision)
        return await self.manage_resource(
            "update",
            kind=ResourceKind.TOOL,
            resource_id=resource_id,
            patch=patch,
            expected_revision=expected_revision,
        )

    async def remove_custom_tool(self, resource_id: str, *, expected_revision: int):
        return await self.manage_resource(
            "remove", kind=ResourceKind.TOOL, resource_id=resource_id, expected_revision=expected_revision
        )

    async def _prepare_data(self, data: DataRegistration, owner: str):
        if data.purpose != "analysis":
            raise InvalidResource("Register reference material through Know-how")
        if data.path is not None:
            artifact = await self.storage.save_file(owner, data.path, filename=data.filename)
        else:
            content = data.content.encode(data.encoding) if isinstance(data.content, str) else data.content
            artifact = await self.storage.save_bytes(owner, data.filename, content)
        try:
            definition = DataDefinition(
                **data.model_dump(exclude={"path", "content", "filename", "format"}),
                artifact=artifact,
                format=data.format or Path(artifact.filename).suffix.lstrip(".").lower() or "binary",
            )
        except BaseException as primary:
            try:
                await self.storage.discard_unregistered(artifact, owner_id=owner)
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary, error, source='data registration artifact cleanup')
            raise
        return definition

    async def add_data(self, data: DataRegistration, *, system: bool = False):
        definition = await self._prepare_data(data, self._owner(system))
        return await self._register(definition, system=system)

    async def get_custom_data(self, resource_id: str, *, revision: int | None = None):
        return await self.manage_resource(
            "get", kind=ResourceKind.DATA, resource_id=resource_id, revision=revision
        )

    async def list_custom_data(self):
        return [
            item
            for item in await self.repository.catalog(self.context, kind=ResourceKind.DATA)
            if item.owner_id == self.context.user_id
        ]

    async def update_custom_data(
        self, resource_id: str, patch: ResourcePatch | DataRegistration, *, expected_revision: int
    ):
        if isinstance(patch, DataRegistration):
            current = await self.get_custom_data(resource_id)
            self.repository._assert_writable(current, self.context)
            if current.definition.know_how_schema is not None:
                raise InvalidResource("Update Know-how through its dedicated service to regenerate selection Schemas")
            definition = await self._prepare_data(patch, current.owner_id)
            return await self._replace_definition(current, definition, expected_revision)
        return await self.manage_resource(
            "update",
            kind=ResourceKind.DATA,
            resource_id=resource_id,
            patch=patch,
            expected_revision=expected_revision,
        )

    async def remove_custom_data(self, resource_id: str, *, expected_revision: int):
        return await self.manage_resource(
            "remove", kind=ResourceKind.DATA, resource_id=resource_id, expected_revision=expected_revision
        )

    async def get_data_content(
        self,
        resource_id: str,
        *,
        revision: int | None = None,
        as_documents: bool = False,
        preview: bool = False,
    ):
        current = await self.get_custom_data(resource_id)
        if not current.enabled:
            raise ResourceNotFound("Data has been disabled")
        record = current if revision is None else await self.get_custom_data(resource_id, revision=revision)
        if not record.enabled:
            raise ResourceNotFound("This data revision was disabled")
        if as_documents and preview:
            raise ValueError("Choose documents or preview")
        if as_documents:
            return await self.storage.load_documents(record.definition, owner_id=record.owner_id)
        if preview:
            return await self.storage.preview(record.definition, owner_id=record.owner_id)
        return await self.storage.verify(record.definition.artifact, owner_id=record.owner_id)

    async def add_software(self, software: SoftwareDefinition, *, system: bool = False):
        return await self._register(software, system=system)

    async def get_custom_software(self, resource_id: str, *, revision: int | None = None):
        return await self.manage_resource(
            "get", kind=ResourceKind.SOFTWARE, resource_id=resource_id, revision=revision
        )

    async def list_custom_software(self):
        return [
            item
            for item in await self.repository.catalog(self.context, kind=ResourceKind.SOFTWARE)
            if item.owner_id == self.context.user_id
        ]

    async def update_custom_software(self, resource_id: str, patch: ResourcePatch, *, expected_revision: int):
        return await self.manage_resource(
            "update",
            kind=ResourceKind.SOFTWARE,
            resource_id=resource_id,
            patch=patch,
            expected_revision=expected_revision,
        )

    async def remove_custom_software(self, resource_id: str, *, expected_revision: int):
        return await self.manage_resource(
            "remove", kind=ResourceKind.SOFTWARE, resource_id=resource_id, expected_revision=expected_revision
        )

    async def resource_summaries(self, *, task_id: str | None = None):
        """A catalog for discovery, or the pinned task definitions for future Prompt construction."""
        records = (
            await self.repository.catalog(self.context)
            if task_id is None
            else await self.repository.task_resources(self.context, task_id)
        )
        return [ResourceSummary.from_record(record) for record in records]

    async def prepare_task(
        self,
        task_id: str,
        policy: SelectionPolicy | None = None,
        *,
        expected_binding_revision: int | None = None,
    ):
        """Bind a discoverable catalog; resolve relevant capabilities during planning."""
        selection = select_resources(
            await self.repository.catalog(self.context), self.context, policy or SelectionPolicy()
        )
        if not selection.conflicts:
            selection.binding_revision = await self.repository.bind_task(
                self.context,
                task_id,
                selection.resources,
                expected_binding_revision=expected_binding_revision,
                user_pin_ids=tuple((policy.choices if policy else {}).values()),
            )
        return selection

    async def task_resources(self, task_id: str):
        return await self.repository.task_resources(self.context, task_id)

    async def task_binding_revision(self, task_id: str):
        return await self.repository.task_binding_revision(self.context, task_id)

    def _filter_know_how_for_commercial_mode(self):
        """Reuse BIOMNI's commercial-use marker rules on this instance's document view."""
        docs_to_remove = []
        for doc_id, doc in self.know_how_loader.documents.items():
            metadata = doc.get("metadata", {})
            commercial_use = metadata.get("commercial_use", "")
            if (
                "❌" in commercial_use
                or "Not Allowed" in commercial_use
                or "Non-Commercial" in commercial_use
            ):
                docs_to_remove.append(doc_id)
        for doc_id in docs_to_remove:
            self.know_how_loader.remove_document(doc_id)

    def configure(
        self,
        self_critic: bool = False,
        test_time_scale_round: int = 0,
        *,
        max_input_tokens: int | None = None,
        token_counter: TokenCounter | None = None,
    ):
        """Prepare immutable Prompt defaults and a reusable LangChain template only.

        Call at Agent setup. Request-specific overrides belong in
        build_prompt_inputs/build_agent_prompt, not a shared configure() call.
        No model call, resource selection, graph compilation, or review loop runs.
        """
        configuration = PromptConfiguration(
            self_critic=self_critic,
            test_time_scale_round=test_time_scale_round,
            max_input_tokens=max_input_tokens,
        )
        self.prompt_configuration = configuration
        self._prompt_token_counter = token_counter
        self.prompt_template = create_prompt_template()
        return self.prompt_template

    def _generate_system_prompt(
        self,
        resources,
        *,
        context: PromptContext | None = None,
        configuration: PromptConfiguration | None = None,
        resource_view: list[dict] | None = None,
    ) -> str:
        """Render saved resource definitions without importing their implementations."""
        return generate_system_prompt(
            resources,
            self.context,
            context if context is not None else PromptContext(),
            configuration if configuration is not None else self.prompt_configuration,
            resource_view=resource_view,
        )

    def _prompt_know_how_documents(self, document_ids: Sequence[str] | None = None):
        if isinstance(document_ids, (str, bytes)):
            raise TypeError("know_how_ids must be a sequence of document IDs, not a string")
        documents = dict(self.know_how_loader.documents)
        selected = list(documents) if document_ids is None else list(dict.fromkeys(document_ids))
        result = []
        for doc_id in selected:
            doc = documents.get(doc_id)
            if doc is None:
                raise ResourceNotFound("Know-how document not found")
            metadata = doc.get("metadata") or {}
            commercial_use = str(metadata.get("commercial_use") or "")
            if self.config.commercial_mode and any(
                marker in commercial_use for marker in ("❌", "Not Allowed", "Non-Commercial")
            ):
                if document_ids is not None:
                    raise ResourceNotFound("Know-how document not found")
                continue
            content = doc.get("content_without_metadata")
            if content is None:
                content = self.know_how_loader._strip_metadata(doc.get("content", ""))
            result.append(
                KnowHowDocument(
                    id=doc_id,
                    name=doc.get("name", doc_id),
                    content=content,
                    metadata=copy.deepcopy(metadata),
                )
            )
        return result

    async def build_prompt_inputs(
        self,
        task_id: str,
        messages: Sequence[Any],
        *,
        memory_context: str = "",
        rag_context: str = "",
        task_context: str = "",
        execution_context: str = "",
        interaction_mode: Literal["ordinary", "deep"] = "ordinary",
        know_how_ids: Sequence[str] | None = None,
        configuration: PromptConfiguration | None = None,
        token_counter: TokenCounter | None = None,
        expected_binding_revision: int | None = None,
        selected_records: Sequence[Any] | None = None,
        resource_view: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Fresh inputs for prompt_template | llm, using this user's prepared task.

        Memory/RAG arguments are already-produced text, not their agents' instruction
        templates. Existing bindings are never silently selected or replaced here.
        interaction_mode describes the upstream policy; it does not rerun selection.
        """
        configuration = configuration if configuration is not None else self.prompt_configuration
        counter = token_counter if token_counter is not None else self._prompt_token_counter
        template = self.prompt_template
        context = PromptContext(
            memory_context=memory_context,
            rag_context=rag_context,
            task_context=task_context,
            execution_context=execution_context,
            interaction_mode=interaction_mode,
        )
        if expected_binding_revision is not None and (
            isinstance(expected_binding_revision, bool)
            or not isinstance(expected_binding_revision, int)
            or expected_binding_revision < 1
        ):
            raise ValueError("expected_binding_revision must be a positive integer")
        binding_revision = await self.task_binding_revision(task_id)
        if binding_revision == 0:
            raise PromptTaskNotReady("Prepare and resolve this task's resources before building its Prompt")
        if expected_binding_revision is not None and binding_revision != expected_binding_revision:
            raise ConcurrentUpdate("Task resources changed before Prompt construction")
        records = await self.task_resources(task_id)
        if selected_records is not None:
            bound = {item.id: item for item in records}
            for item in selected_records:
                if item.owner_id not in {self.context.user_id, "@system"} or not item.enabled:
                    raise InvalidResource("Prompt resources must be visible to the authenticated user")
                if item.id in bound:
                    if item != bound[item.id]:
                        raise ConcurrentUpdate("Prompt resource does not match its pinned task revision")
                else:
                    current = await self.repository.get(self.context, item.id)
                    if current != item or not current.enabled or item.definition.source != "managed-environment":
                        raise InvalidResource("Supplemental Prompt resources must be verified managed dependencies")
            records = list(selected_records)
        if await self.task_binding_revision(task_id) != binding_revision:
            raise ConcurrentUpdate("Task resources changed during Prompt construction")
        inputs = compose_prompt_inputs(
            self._generate_system_prompt(records, context=context, configuration=configuration, resource_view=resource_view),
            messages,
            context,
            self._prompt_know_how_documents(know_how_ids),
        )
        # Check the complete input, including history. Exceeding a budget raises;
        # it never quietly changes the user's 'all resources' choice or clips text.
        render_prompt(inputs, configuration, counter, template=template)
        return inputs

    async def build_agent_prompt(self, task_id: str, messages: Sequence[Any], **kwargs):
        """Return a ChatPromptValue for llm.invoke/ainvoke, without calling the model."""
        template = self.prompt_template
        inputs = await self.build_prompt_inputs(task_id, messages, **kwargs)
        return template.invoke(inputs)

    def create_runtime(self, **settings):
        """Explicitly assemble orchestration; resource-only users need no graph dependency.

        Supply external execution/checkpoint/lease adapters through settings.
        Without an injected LLM, assemble the user-selected DeepSeek defaults.
        Client construction makes no inference request and never downloads models.
        """
        try:
            from agent_runtime import AgentRuntime
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith("langgraph"):
                raise InvalidResource("Install bioagent1[agent] before creating an AgentRuntime") from error
            raise
        if settings.get("llm") is None and self.llm is None:
            from model_defaults import build_default_models

            if self._default_models is None:
                self._default_models = build_default_models()
            selected = self._default_models.runtime_settings()
            selected.update({key: value for key, value in settings.items() if key != "llm" or value is not None})
            settings = selected
        return AgentRuntime(self, **settings)

    async def add_skill(self, path: str | Path, *, system: bool = False):
        """Import an Agent Skills directory/ZIP; use manage_resource for versioned CRUD."""
        from skills import SkillService

        return await SkillService(self).import_package(path, system=system)
