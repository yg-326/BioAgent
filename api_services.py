"""Application-owned services and per-user views, created once during lifespan."""

from __future__ import annotations

import asyncio
import logging
import os
import warnings
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

from api_store import HTTPStore
from bioagent1 import BioAgent1, BioAgentConfig
from conversation_deletion import ConversationDeletionRow  # registers the deletion/cleanup table
from database_admin import check_schema, initialize_schema
from know_how_loader import KnowHowLoader
from mcp_adapter import restricted_mcp_manager
from model_control import ModelCallGate
from model_defaults import DEFAULT_ROLE_MODELS, AsyncEmbeddingAdapter, DefaultRetrievalModels
from rag_factory import assemble_rag
from resources import ConcurrentUpdate, InvalidResource, ResourceNotFound, ToolDefinition, UserContext
from run_control import RunControl
from runtime_store import RuntimeStore, scope_key
from shared_checkpointer import SQLCheckpointSaver  # noqa: F401 -- registers SQL checkpoint tables
from storage import LocalStorage
from storage_admin import probe_directory
from storage_config import StoragePaths, database_url, open_qdrant, open_repository


@dataclass
class UserServices:
    agent: BioAgent1
    rag: object
    runtime: object | None
    models: object | None = None


class Services:
    def __init__(self, settings):
        self.settings = settings
        self.schema_status = {"version": None}
        self.users = {}
        self.models = self.retrieval = self.memory = self.executor = None
        self.account_models = None
        self.schema_vectors = None
        self.dependencies = None
        self.package_import_tasks = {}
        self.local_mcp_endpoint = None
        self.model_error = self.retrieval_error = None
        self.retrieval_backend = None
        self.memory_error = None
        self.memory_wakeup = asyncio.Event()
        self.memory_worker = None
        self.execution_error = None
        self.execution_backend = None
        self.background_settings = None
        self.broker_checked = False
        self.quota = None
        self.quota_error = None
        self.know_how_import_issues = []
        self.know_how_reload_lock = asyncio.Lock()
        self.model_gate = ModelCallGate(max_concurrency=settings.local_model_concurrency if settings.local_limits_enabled else None,
                                       max_queue_size=settings.local_model_queue if settings.local_limits_enabled else None)
        self.locks = {}

    @asynccontextmanager
    async def run_slot(self, context):
        if self.settings.quota_mode == "redis":
            from admission import AdmissionUnavailable

            if self.quota is None:
                raise AdmissionUnavailable("Global admission is unavailable")
            async with self.quota.slot(self.quota.run_limits(context.user_id,
                self.settings.global_active_runs, self.settings.per_user_active_runs), wait=True,
                timeout_seconds=self.settings.quota_wait_seconds):
                yield
        else:
            yield

    @asynccontextmanager
    async def lock(self, context, task_id, *, allow_deleted=False):
        # Serialize prepare/submit/resume/cancel across API processes too. A
        # process-local lock alone leaves a gap between idle checks and binding.
        async with self.locks.setdefault((context.user_id, task_id), asyncio.Lock()):
            lease_key = scope_key("@http-task", context.user_id, task_id)
            async with self.store.lease(lease_key):
                if not allow_deleted:
                    async with self.store.sessions() as sql:
                        if await sql.get(ConversationDeletionRow, scope_key(context.user_id, task_id)) is not None:
                            raise ResourceNotFound("This conversation was deleted; start a new conversation")
                yield lease_key

    def _assemble_retrieval(self, agent):
        from rag_types import RAGConfig

        rag_config = RAGConfig()
        test_limits = self.settings.local_docker_test_limits
        if test_limits is not None:
            rag_config = RAGConfig(max_source_chars=test_limits.rag_max_source_chars,
                max_context_chars=test_limits.rag_max_context_chars,
                model_timeout_seconds=test_limits.model_timeout_seconds)
        elif not self.settings.local_limits_enabled:
            rag_config = rag_config.unlimited()
        return assemble_rag(agent, retrieval=self.retrieval,
                           config=rag_config,
                           use_dense=self.settings.profile == "real" and self.retrieval is not None,
                           use_reranker=self.retrieval is not None, include_know_how=True,
                           schema_vectors=self.schema_vectors)

    def for_user(self, context):
        if context.user_id in self.users:
            cached = self.users[context.user_id]
            if self.account_models is None or cached.models.snapshot == self.account_models.user_models(context.user_id).snapshot:
                return cached
            # New submissions get the new model snapshot. Existing runtime objects
            # and their persisted run records are never rewritten here.
            self.users.pop(context.user_id)
        models = self.account_models.user_models(context.user_id) if self.account_models else self.models
        memory = self.memory
        if self.account_models and memory is not None:
            from copy import copy
            memory = copy(memory)
            memory.extractor = models.memory_extractor()
        fallback = None if self.account_models else self.lite_model
        agent = BioAgent1(self.config, context, repository=self.repository, storage=self.storage,
                          mcp_manager=self.mcp, memory_system=memory, llm=fallback,
                          know_how_loader=self.know_how)
        rag = self._assemble_retrieval(agent)
        from langchain_core.runnables import RunnableLambda

        async def unavailable(_):
            from agent_types import AgentNotConfigured

            raise AgentNotConfigured("Chat models unavailable; inspect /v1/capabilities")

        # Cancellation must still work after an operator removes a model key.
        # Admission rejects inference before this sentinel is invoked.
        settings = models.runtime_settings() if models is not None else {
            "llm": fallback if fallback is not None else RunnableLambda(unavailable)}
        if not self.settings.local_limits_enabled:
            from run_budget import unlimited_model

            settings = {name: unlimited_model(value) if name.endswith("llm") else value for name, value in settings.items()}
        runtime = agent.create_runtime(store=self.store, executor=self.executor, rag_workflow=rag,
                                       model_gate=self.model_gate, environment_manager=self.dependencies,
                                       limits_enabled=self.settings.local_limits_enabled, **settings)
        runtime.workflow.external_discovery_enabled = self.settings.profile == 'real' and self.settings.enable_external_discovery
        services = UserServices(agent, rag, runtime, models)
        self.users[context.user_id] = services
        return services

    async def owned_state(self, context, task_id, run_id):
        from runtime_store import scope_key

        state = await self.store.load(scope_key(context.user_id, task_id, run_id))
        request = state.get("request", {})
        if state.get("owner_id") != context.user_id or (request.get("task_id"), request.get("run_id")) != (task_id, run_id):
            raise ResourceNotFound("Run not found")
        return state

    async def memory_view(self, context, state, result):
        from memory_types import MemoryReadReceipt, MemoryRunReceipt, MemoryWriteReceipt

        result = result or {}
        read = result.get("memory_read") or state.get("memory_read")
        write = result.get("memory_write")
        if read is None and write is None:
            return None  # Older runs did not record memory receipts.
        receipt = MemoryWriteReceipt.model_validate(write) if write else MemoryWriteReceipt()
        if receipt.episode_id:
            from memory_repository import MemoryRepository
            if await MemoryRepository(self.repository.engine).is_forgotten(context, receipt.episode_id):
                if self.memory is not None:
                    episode = await self.memory.repository.index_episode(context, receipt.episode_id)
                    current = await self.memory.write_receipt(context, episode)
                    receipt = current.model_copy(update={"working_state": receipt.working_state})
                receipt = receipt.model_copy(update={"status": "forgotten", "stored": False,
                    "storage_status": "forgotten", "retryable": False})
                return MemoryRunReceipt(read=MemoryReadReceipt.model_validate(read) if read else MemoryReadReceipt(),
                    write=receipt).model_dump(mode="json")
        if self.memory is not None and (receipt.episode_id or receipt.status == "unknown"):
            request = state["request"]
            episode = await self.memory.repository.run_episode(context, request["task_id"], request["run_id"])
            if episode is not None:
                current = await self.memory.write_receipt(context, episode)
                receipt = current.model_copy(update={"working_state": receipt.working_state})
            elif receipt.episode_id:
                receipt = receipt.model_copy(update={"status": "failed", "stored": False,
                    "retryable": False, "error_code": "memory_unavailable"})
        return MemoryRunReceipt(read=MemoryReadReceipt.model_validate(read) if read else MemoryReadReceipt(),
            write=receipt).model_dump(mode="json")

    async def retry_memory_indexes(self):
        """One bounded index-only compensator per API; SQL leases arbitrate replicas."""
        while True:
            self.memory_wakeup.clear()
            try:
                await self.memory.sync_index(limit=10, force=False)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(None, error, source='service initialization or memory compensation')
                logging.getLogger(__name__).warning("Memory compensation deferred (%s)", type(error).__name__)
            try:
                await asyncio.wait_for(self.memory_wakeup.wait(), 2)
            except TimeoutError:
                pass

    async def close_memory_worker(self):
        if self.memory_worker is not None:
            self.memory_worker.cancel()
            await asyncio.gather(self.memory_worker, return_exceptions=True)

    def capabilities(self, context=None):
        lite = self.settings.profile == "lite"
        account = self.account_models is not None
        status = self.account_models.status.get(context.user_id, {}) if account and context else {}
        chat = bool(status.get("configured")) if account else self.lite_model is not None or self.models is not None
        desktop = self.execution_backend == "private-desktop-python-r"
        execution = self.executor is not None and (desktop or not (account and lite))
        describe_environment = getattr(self.executor, 'planning_environment', None)
        environment = describe_environment() if execution and callable(describe_environment) else None
        if environment is not None and self.settings.local_limits_enabled:
            ceiling = getattr(self.executor, 'max_execution_seconds', None) or self.settings.max_execution_seconds
            environment = {**environment, 'max_execution_seconds': min(self.settings.max_execution_seconds, ceiling)}
        memory_available = (self.memory is not None and self.memory.retrieval_available
                            and not (account and self.retrieval_backend == "development-lexical"))
        memory_configured = bool(self.settings.load_retrieval_models or self.settings.model_service_url)
        memory_status = "ready" if memory_available else "unavailable" if memory_configured else "not_configured"
        memory_reason = None if memory_available else (
            "记忆索引初始化失败，请检查服务日志和索引配置后重启服务。" if self.memory_error else
            "记忆检索模型加载或连接失败，请检查模型配置后重启服务。" if memory_configured else
            "尚未配置 Memory 检索模型；配置本地模型或推理服务并重启后可用。")
        # Lexical RAG does not depend on Memory/BGE or on the storage profile.
        rag = self.for_user(context).rag if chat and context is not None else None
        rag_available = rag is not None if context is not None else chat
        return {"profile": self.settings.profile, "single_worker": True,
                "api_worker_layout": "one-worker-per-container",
                "downloads": {"backend": "nginx-internal" if self.settings.accel_downloads else "api-file-response"},
                "admission": {"backend": self.settings.quota_mode, "startup_error": self.quota_error,
                              "global_runs": self.settings.global_active_runs if self.quota else None,
                              "per_user_runs": self.settings.per_user_active_runs if self.quota else None},
                "run_control": {"backend": "shared-sql", "cross_worker": True,
                                "scope": "run-control-only; embedded Qdrant still requires one process"},
                "database": {"available": True, "backend": self.repository.engine.dialect.name,
                             "schema_version": self.schema_status["version"]},
                "storage": {"files": "shared-filesystem", "startup_read_write_checked": True},
                "redis": {"configured": self.settings.redis_broker_url is not None or self.background_settings is not None,
                          "purpose": "broker-only", "connected": self.broker_checked,
                          "worker_verified": False},
                "chat": {"available": chat, "simulated": lite and not account, "error": None if account else self.model_error,
                         "reason": None if chat else "Configure your model API in account settings" if account else "Configure DEEPSEEK_API_KEY and install the models extra",
                         "account_configuration": account,
                         "roles": dict(DEFAULT_ROLE_MODELS) if account or not lite else {"all": "offline-protocol-fixture"},
                         "network_verified": bool(status.get("checks") and all(check["ok"] for check in status["checks"].values()))},
                "memory": {"available": memory_available, "status": memory_status, "reason": memory_reason,
                           "management_available": True,
                           "persistence_available": bool(self.memory is not None and (chat if account else self.memory.extractor is not None)),
                           "backend": ("remote-qdrant" if self.settings.qdrant_url else "embedded-qdrant") if self.memory else None,
                           "retrieval_backend": self.retrieval_backend,
                           "embedding_model": self.memory.embeddings.model_id if self.memory and self.memory.embeddings else None},
                "retrieval": {"available": rag_available, "lexical": True,
                              "reason": None if rag_available else "请先配置当前账号的模型 API。" if not chat else "Know-how 检索尚未就绪。",
                              "automatic_documents": True, "document_review": True,
                              "capability_selection": "selected-full-documents-then-tools-software",
                              "managed_dependencies": {"configured": self.dependencies is not None,
                                  "local_imports": bool(self.dependencies and getattr(self.executor, "supports_package_installation", getattr(self.executor, "supports_managed_packages", False))),
                                  "installation_enabled": bool(self.dependencies and self.dependencies.policy.allow_install and getattr(self.executor, "supports_package_installation", getattr(self.executor, "supports_managed_packages", False))),
                                  "installation_scope": "approved_plan" if self.dependencies and self.dependencies.policy.allow_unlisted_packages else "catalog",
                                  "backend_supported": bool(getattr(self.executor, "supports_managed_packages", False))},
                              "inference_backend": "remote-http" if self.settings.model_service_url else "api-local",
                              "know_how_selection": "schema", "initial_read": "whole-file",
                              "step_read": "focused-sections", "know_how_updates": "explicit-mcp-refresh",
                              "know_how_import_issues": self.know_how_import_issues,
                              "know_how_vectors": "disabled",
                              "dense": False,
                              "reranker": "development-lexical" if self.retrieval_backend == "development-lexical" else "bge" if self.retrieval else None,
                              "error": None if rag_available else self.model_error},
                "execution": {"available": execution,
                              "arbitrary_code": bool(execution and getattr(self.executor, "arbitrary_code", not lite)),
                              "languages": environment['languages'] if environment is not None else list(getattr(self.executor, "languages",
                                  ["python-fixed-script"] if lite else ["python", "r", "bash"])) if execution else [],
                              "backend": (self.execution_backend if desktop or not lite else "fixed-local-smoke") if execution else None,
                              "compute_slots": 1 if desktop and self.settings.local_limits_enabled else None,
                              "environment": environment,
                              "max_execution_seconds": min(self.settings.max_execution_seconds,
                                  getattr(self.executor, "max_execution_seconds", None) or self.settings.max_execution_seconds) if self.settings.local_limits_enabled else None,
                              "error": self.execution_error,
                              "reason": "Private local Python/R; one computation at a time; no filesystem/network sandbox" if desktop else
                                  "Account Python/R execution integration pending" if account and lite else "Only the bundled fixed demo script can run" if lite else
                                  ("Private desktop generated R; no filesystem/network sandbox" if self.execution_backend == "private-generated-r" else
                                   None if self.executor else "Configure BIOAGENT_EXECUTION_CONFIG or the private local R pilot")},
                "mcp": {"available": True, "transports": ["streamable-http"],
                        "allowed_hosts": sorted(self.settings.allowed_mcp_hosts),
                        "local_demo": self.local_mcp_endpoint is not None and not account},
                "resume": {"available": True, "checkpointer": "shared-sql", "restart": "explicit-resume"},
                "limits": {"enabled": self.settings.local_limits_enabled,
                           "active_runs": self.settings.max_active_runs if self.settings.local_limits_enabled else None,
                           "queued_runs": self.settings.max_queued_runs if self.settings.local_limits_enabled else None,
                           "file_bytes": self.settings.max_file_bytes if self.settings.local_limits_enabled else None,
                           "input_chars": self.settings.default_run_input_chars if self.settings.local_limits_enabled else None}}


@asynccontextmanager
async def open_services(settings):
    service = Services(settings)
    directory = settings.root.resolve()
    await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
    async with AsyncExitStack() as cleanup:
        url = database_url(settings)
        paths = StoragePaths.from_settings(settings)
        await asyncio.to_thread(probe_directory, paths.files)
        await asyncio.to_thread(probe_directory, paths.execution)
        service.repository = open_repository(settings)
        cleanup.push_async_callback(service.repository.close)
        if settings.create_tables:
            service.schema_status = await initialize_schema(service.repository.engine, adopt_existing=settings.profile == "lite")
        else:
            service.schema_status = await check_schema(service.repository.engine)
        service.storage = LocalStorage(paths.files, max_file_bytes=settings.max_file_bytes if settings.local_limits_enabled else None)
        cleanup.push_async_callback(service.storage.wait_for_pending_writes)
        service.store = RuntimeStore(service.repository.engine)
        service.control = RunControl(service.store, ttl=settings.control_lease_seconds,
                                     poll_seconds=settings.control_poll_seconds)
        service.http_store = HTTPStore(service.store)
        if settings.quota_mode == "redis":
            from redis.asyncio import Redis

            from admission import DistributedModelGate, RedisAdmission

            source = settings.quota_redis_url or settings.redis_broker_url
            client = Redis.from_url(source.get_secret_value(), socket_connect_timeout=3,
                                    socket_timeout=3, decode_responses=True)
            cleanup.push_async_callback(client.aclose)
            service.quota = RedisAdmission(client, namespace=settings.quota_namespace,
                                           ttl_seconds=settings.quota_lease_seconds)
            service.model_gate = DistributedModelGate(service.quota,
                global_limit=settings.global_model_concurrency, local_limit=settings.local_model_concurrency,
                queue_size=settings.local_model_queue, wait_seconds=settings.quota_wait_seconds)
            try:
                await client.ping()
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(None, error, source='Redis capacity startup check')
                service.quota_error = "Redis unavailable; new work requires verified capacity"
        service.mcp = await restricted_mcp_manager(service.storage, allowed_mcp_hosts=settings.allowed_mcp_hosts,
            allowed_mcp_networks=settings.allowed_mcp_networks, mcp_credentials_file=settings.mcp_credentials_file)
        cleanup.push_async_callback(service.mcp.close)
        service.lite_model = None
        if settings.profile == "lite":
            from local_profile import offline_check_model

            service.lite_model = offline_check_model()
        elif not settings.account_model_credentials:
            from model_defaults import build_default_models

            try:
                service.models = build_default_models()
                cleanup.push_async_callback(service.models.aclose)
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(None, error, source='service initialization or memory compensation')
                # Do not include provider errors/URLs/secrets in capability responses.
                service.model_error = type(error).__name__
                if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
                    service.model_error = "Missing DEEPSEEK_API_KEY"
        # Retrieval is configured independently of the storage/testing profile.
        # Account websites never substitute a development hash provider for it.
        if settings.model_service_url:
            from inference_http import open_remote_retrieval

            try:
                service.retrieval = await open_remote_retrieval(settings.model_service_url,
                    token=settings.model_service_token.get_secret_value(), timeout=settings.model_service_timeout,
                    startup_timeout=settings.model_service_startup_seconds,
                    retry_seconds=settings.model_service_retry_seconds)
                cleanup.push_async_callback(service.retrieval.aclose)
                service.retrieval_backend = "remote-bge"
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(None, error, source='service initialization or memory compensation')
                service.retrieval_error = type(error).__name__
        elif settings.load_retrieval_models:
            from model_defaults import load_default_retrieval_models

            try:
                service.retrieval = await load_default_retrieval_models(settings.embedding_path, settings.reranker_path,
                    embedding_model_id=settings.embedding_model_id)
                cleanup.push_async_callback(service.retrieval.aclose)
                service.retrieval_backend = "local-bge"
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(None, error, source='service initialization or memory compensation')
                service.retrieval_error = type(error).__name__
        elif settings.profile == "lite" and not settings.account_model_credentials:
            from local_memory import DevelopmentHashEmbedding, DevelopmentLexicalReranker

            embeddings, reranker = DevelopmentHashEmbedding(), DevelopmentLexicalReranker()
            service.retrieval = DefaultRetrievalModels(embeddings, reranker, AsyncEmbeddingAdapter(embeddings))
            service.retrieval_backend = "development-lexical"
        else:
            service.retrieval_error = "Retrieval weights not loaded (explicit opt-in required)"
        from memory import MemorySystem
        from memory_repository import MemoryRepository
        from memory_types import MemoryConfig

        test_limits = settings.local_docker_test_limits
        memory_config = MemoryConfig(max_context_chars=test_limits.memory_max_context_chars,
            max_working_chars=test_limits.memory_max_working_chars,
            model_timeout_seconds=test_limits.model_timeout_seconds) if test_limits is not None else MemoryConfig()
        memory_repository = MemoryRepository(service.repository.engine, config=memory_config)
        service.memory = MemorySystem(memory_repository,
            extractor=service.models.memory_extractor() if service.models else None,
            index_lease=service.store.lease)

        if service.retrieval is not None:
            from memory_providers import QdrantEpisodeIndex

            try:
                client = await open_qdrant(settings)
                cleanup.push_async_callback(client.close)
                embeddings = service.retrieval.embeddings
                memory = MemorySystem(memory_repository, embeddings=embeddings,
                    index=QdrantEpisodeIndex(client, embedding_model_id=embeddings.model_id, dimension=embeddings.dimension),
                    reranker=service.retrieval.reranker,
                    extractor=service.models.memory_extractor() if service.models else None,
                    index_lease=service.store.lease)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Payload indexes have no effect.*")
                    await memory.initialize(create_collection=settings.create_tables)
                service.memory = memory
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(None, error, source='service initialization or memory compensation')
                service.memory_error = type(error).__name__
                logging.getLogger(__name__).warning("Memory initialization failed (%s)", service.memory_error)
        await service.store.initialize()
        if settings.enable_local_mcp:
            from local_mcp import start_local_mcp

            service.local_mcp_endpoint = await cleanup.enter_async_context(start_local_mcp())
        service.know_how = await asyncio.to_thread(KnowHowLoader, str(directory / "know_how"))
        service.config = BioAgentConfig(database_url=url, storage_root=service.storage.root,
            environment_ids={"local-python"} if settings.profile == "lite" else set(),
            max_file_bytes=settings.max_file_bytes if settings.local_limits_enabled else None)
        if settings.profile == "lite":
            from local_execution import LocalProcessExecutor
            from local_profile import LOCAL_CHECK_CODE

            async def call_tool(name, arguments, execution):
                user = service.users.get(execution.owner_id)
                if user is None:
                    raise InvalidResource("Execution identity is not authenticated")
                agent = user.agent
                if await agent.task_binding_revision(execution.task_id) != execution.binding_revision:
                    raise InvalidResource("Execution resource binding changed")
                tool = next((item for item in await agent.task_resources(execution.task_id)
                             if isinstance(item.definition, ToolDefinition) and item.definition.name == name
                             and item.id in execution.allowed_resource_ids), None)
                if tool is None or tool.definition.binding.backend != "mcp":
                    raise InvalidResource("Only task-authorized MCP tools can be called by the demo script")
                result = await service.mcp.call(service.repository, agent.context, tool.id, arguments, revision=tool.revision)
                if result.artifact is not None:
                    result = await service.mcp.read_result(agent.context, result, keep_reference=True)
                if result.is_error:
                    raise InvalidResource(result.preview or "MCP tool error")
                return result.structured_content if result.structured_content is not None else result.model_dump(mode="json")

            service.executor = LocalProcessExecutor(store=service.store, root=paths.execution,
                allowed_code=(LOCAL_CHECK_CODE,), tool_callback=call_tool, max_sessions=1)
            cleanup.push_async_callback(service.executor.close)
        elif os.environ.get("BIOAGENT_EXECUTION_CONFIG"):
            from execution_config import open_docker_executor

            try:
                service.executor = await cleanup.enter_async_context(open_docker_executor(store=service.store,
                    repository=service.repository, storage=service.storage, execution_root=paths.execution,
                    credential_provider=service.mcp.credential_provider))
                service.executor.mcp_manager = service.mcp
                service.config.environment_ids = {key for environment in service.executor.environments.values()
                    for key in (environment.id, *environment.compatible_environment_ids)}
                service.execution_backend = "docker-step-sessions"
                if settings.redis_broker_url is not None or os.environ.get("BIOAGENT_BACKGROUND_BROKER_URL"):
                    from background_types import BackgroundSettings
                    from celery_worker import open_celery_executor

                    background = BackgroundSettings.from_env(broker_url=settings.redis_broker_url)
                    service.background_settings = background
                    service.executor = await cleanup.enter_async_context(open_celery_executor(runtime=service.store,
                        repository=service.repository, control=service.executor, settings=background))
                    service.execution_backend = "celery-docker-step-sessions"
                    service.broker_checked = True
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(None, error, source='service initialization or memory compensation')
                service.executor = None
                service.execution_error = type(error).__name__
        from api_jobs import JobManager
        from environment_manager import EnvironmentManager
        control = getattr(service.executor, 'control', service.executor)
        options = getattr(control, 'environment_manager_options', None)
        if options is not None:
            service.dependencies = EnvironmentManager(root=directory / 'managed-dependencies',store=service.store,
                policy=control.environment_policy,templates=options['templates'],source_policies=options['source_policies'],
                retained_templates=options.get('retained_templates', ()))

        await _bootstrap_know_how(service, directory)
        service.jobs = JobManager(service)
        if service.memory is not None and service.memory.retrieval_available:
            service.memory_worker = asyncio.create_task(service.retry_memory_indexes(), name="memory-index-compensation")
            cleanup.push_async_callback(service.close_memory_worker)
        cleanup.push_async_callback(service.jobs.close)
        async def close_package_imports():
            tasks = tuple(service.package_import_tasks.values())
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        cleanup.push_async_callback(close_package_imports)
        logging.getLogger(__name__).info("BioAgent API initialized (%s); chat inference was not requested", settings.profile)
        yield service


async def _bootstrap_know_how(service, directory):
    # All API replicas see the same system catalog. Serialize initial import and
    # admin reload too, otherwise two fresh replicas can register duplicate SOPs.
    for attempt in range(50):
        try:
            async with service.store.lease(scope_key("@bootstrap", "system-know-how")):
                return await _import_know_how(service, directory)
        except ConcurrentUpdate:
            if attempt == 49:
                raise
            await asyncio.sleep(0.1)


async def _import_know_how(service, directory):
    """Import bundled/operator Know-how and local protocols; no network or model calls."""
    from pathlib import Path

    from bioagent_knowledge.catalog import install_tools, selection_schemas
    from bioagent_knowledge.protocol_catalog import PROTOCOL_ROOT, bundled_protocols
    from know_how import KnowHowService
    from know_how_types import KnowHowSource

    root = Path(__file__).parent / "bioagent_knowledge" / "know_how"
    bundled = (await asyncio.to_thread(KnowHowLoader, str(root))).documents
    configured = service.settings.know_how_dir or directory / "know_how"
    loader = await asyncio.to_thread(KnowHowLoader, str(configured))
    documents = loader.documents
    source_kind = "directory"
    if not documents and service.settings.know_how_dir is None:
        documents = bundled
        source_kind = "bundled"
    service.know_how_import_issues = []
    # These are imported as ordinary versioned system resources. Per-task
    # bindings pin their exact revisions, and user variants use existing policy.
    agent = BioAgent1(service.config, UserContext(user_id="knowledge-bootstrap", is_system_admin=True),
        repository=service.repository, storage=service.storage, mcp_manager=service.mcp,
        know_how_loader=KnowHowLoader(str(directory / "unused-legacy-loader")))
    if service.settings.enable_bundled_bio_tools:
        await install_tools(agent)
    from skills import SkillService
    await SkillService(agent).install_operations()
    library = KnowHowService(agent, index=service._assemble_retrieval(agent).index)
    previous = {record.definition.name: record for record in await library.records() if record.owner_id == "@system"}
    for identifier, document in documents.items():
        if service.storage.max_file_bytes is not None and len(document["content"].encode("utf-8")) > service.storage.max_file_bytes:
            service.know_how_import_issues.append({"document": identifier, "reason": "file_size_limit"})
            continue
        existing = previous.get(identifier)
        if existing is not None:
            _, manifest, text = await library.get(existing.id)
            if manifest.source.kind not in {"bundled", "directory"} or manifest.locally_modified or text == document["content"]:
                continue
        await library.write(name=identifier, description=document["description"] or document["name"],
            content=document["content"], metadata=document["metadata"], system=True,
            schemas=(selection_schemas(identifier) if identifier in bundled
                     and bundled[identifier]["content"] == document["content"] else None),
            source=KnowHowSource(kind=source_kind, uri=source_kind + ":" + identifier), from_refresh=True,
            resource_id=existing.id if existing else None, expected_revision=existing.revision if existing else None)
    imported = list(documents)
    if service.settings.enable_bundled_protocols:
        if not PROTOCOL_ROOT.is_dir():
            service.know_how_import_issues.append({"document": "protocols", "reason": "pack_missing"})
        for protocol in await asyncio.to_thread(lambda: tuple(bundled_protocols())):
            name = protocol["name"]
            if service.storage.max_file_bytes is not None and len(protocol["content"].encode("utf-8")) > service.storage.max_file_bytes:
                service.know_how_import_issues.append({"document": name, "reason": "file_size_limit"})
                continue
            imported.append(name)
            existing = previous.get(name)
            if existing is not None:
                _, manifest, text = await library.get(existing.id)
                if manifest.source.kind != "bundled" or manifest.locally_modified:
                    continue
                if (text == protocol["content"] and manifest.schemas == protocol["schemas"]
                        and manifest.source == protocol["source"]):
                    continue
            await library.write(name=name, description=protocol["description"],
                content=protocol["content"], schemas=protocol["schemas"],
                metadata=protocol["metadata"], source=protocol["source"], system=True,
                from_refresh=True, resource_id=existing.id if existing else None,
                expected_revision=existing.revision if existing else None)
    # The versioned Know-how resources are the runtime document catalog.
    service.know_how.documents = {}
    return {"documents": imported, "issues": service.know_how_import_issues}
