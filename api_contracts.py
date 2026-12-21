"""Public HTTP contracts; runtime/checkpoint models remain in agent_types.

The exported contracts/openapi.json is the consumer artifact. Change these
declarations and regenerate that artifact before changing boundary behaviour.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator, model_serializer, model_validator

from agent_types import PendingDecision, RunArtifact, RunResult
from memory_types import Episode, MemoryFact, MemoryRunReceipt, MemoryWriteReceipt
from resources import StrictModel

RunStatus = Literal["queued", "running", "pausing", "paused", "cancelling", "blocked", "complete", "partial", "failed", "cancelled"]
RunAction = Literal["decision", "pause", "cancel", "ordinary_resume", "execution_recovery", "new_run_draft"]
TERMINAL_STATUSES = frozenset(("complete", "partial", "failed", "cancelled"))


class ResponseModel(StrictModel):
    model_config = ConfigDict(extra="forbid", json_schema_serialization_defaults_required=True)


class CapabilityDetail(ResponseModel):
    # Existing diagnostics remain additive; consumer-facing fields are typed.
    model_config = ConfigDict(extra="allow", json_schema_serialization_defaults_required=True)


class MemoryCapabilities(ResponseModel):
    available: bool
    status: Literal["ready", "not_configured", "unavailable"]
    reason: str | None
    persistence_available: bool
    backend: str | None
    retrieval_backend: str | None
    embedding_model: str | None
    management_available: bool = True


class MemoryFactResponse(MemoryFact):
    model_config = ConfigDict(extra="forbid", frozen=True, json_schema_serialization_defaults_required=True)


class MemoryEpisodeResponse(Episode):
    model_config = ConfigDict(extra="forbid", frozen=True, json_schema_serialization_defaults_required=True)
    index: MemoryWriteReceipt | None


class MemoryFactPage(ResponseModel):
    items: tuple[MemoryFactResponse, ...]
    next_offset: int | None


class MemoryEpisodePage(ResponseModel):
    items: tuple[MemoryEpisodeResponse, ...]
    next_offset: int | None


class MemoryRetractBody(StrictModel):
    expected_revision: int = Field(ge=1)
    reason: str = Field(default="User requested retraction", min_length=1, max_length=2000)

    @field_validator("reason")
    @classmethod
    def nonblank_reason(cls, value):
        if not value.strip():
            raise ValueError("A nonblank reason is required")
        return value.strip()


class MemoryCorrectionBody(MemoryRetractBody):
    value: str = Field(min_length=1, max_length=4000)
    reason: str = Field(min_length=1, max_length=2000)

    @field_validator("value")
    @classmethod
    def nonblank_value(cls, value):
        if not value.strip():
            raise ValueError("A nonblank fact value is required")
        return value.strip()


class MemoryAuditPage(ResponseModel):
    items: tuple[dict[str, Any], ...]
    next_offset: int | None


class MemoryForgetResponse(ResponseModel):
    episode_id: str
    status: Literal["forgotten"] = "forgotten"
    recall_disabled: bool = True
    index_cleanup: Literal["pending", "complete", "unavailable"]


class ChatCapabilities(CapabilityDetail):
    available: bool
    simulated: bool
    account_configuration: bool = False
    roles: dict[str, str] = Field(default_factory=dict)
    reason: str | None = None


class ManagedDependencies(CapabilityDetail):
    configured: bool
    installation_enabled: bool
    backend_supported: bool
    installation_scope: str = "catalog"
    local_imports: bool = Field(default=False, exclude_if=lambda value: not value)


class RetrievalCapabilities(CapabilityDetail):
    available: bool
    reason: str | None = None
    automatic_documents: bool
    document_review: bool
    managed_dependencies: ManagedDependencies


class InstalledLanguage(ResponseModel):
    version: str
    packages: dict[str, str]


class ExecutionEnvironment(CapabilityDetail):
    installed: dict[str, InstalledLanguage]
    memory_bytes: int | None
    max_execution_seconds: float | None


class ExecutionCapabilities(CapabilityDetail):
    available: bool
    arbitrary_code: bool
    languages: list[str]
    reason: str | None = None
    backend: str | None = None
    compute_slots: int | None = None
    environment: ExecutionEnvironment | None = None


class MCPCapabilities(CapabilityDetail):
    local_demo: bool


class ServiceLimits(CapabilityDetail):
    enabled: bool = True
    file_bytes: int | None


class CapabilitiesResponse(CapabilityDetail):
    profile: str
    chat: ChatCapabilities
    memory: MemoryCapabilities
    retrieval: RetrievalCapabilities
    execution: ExecutionCapabilities
    mcp: MCPCapabilities
    limits: ServiceLimits


class PendingDecisionResponse(PendingDecision):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    @model_validator(mode='after')
    def legacy_execution_recovery_entry(self):
        # Add only a read-only refresh entry for historical checkpoints. It
        # confers no retry permission and keeps the old decision identity.
        if (self.execution_recovery is None and self.execution_id and self.kind in {'recovery','result'}
                and self.payload.get('reason_code') in {'execution_retry_required','execution_preflight_rejected','step_repair_limit'}):
            object.__setattr__(self, 'options', tuple(dict.fromkeys((*self.options, 'review_recovery'))))
        return self


class ArtifactResponse(RunArtifact):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


class ArtifactContentResponse(ResponseModel):
    """Bounded, read-only preview of an owned artifact; strings preserve raw values."""

    artifact_id: str
    filename: str
    kind: Literal["table", "text", "markdown", "json", "html", "unsupported"]
    encoding: str | None = None
    text: str | None = None
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    total_columns: int | None = None
    offset: int = 0
    limit: int = 50
    next_offset: int | None = None
    truncated: bool = False
    warnings: tuple[str, ...] = ()


class RunResultResponse(RunResult):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)
    artifacts: tuple[ArtifactResponse, ...] = ()
    pending_decision: PendingDecisionResponse | None = None


class RecoveryReason(ResponseModel):
    code: str
    message: str
    retryable: bool


class DependencyPreparation(StrictModel):
    stage: str
    message: str
    verification: dict[str, dict] | None = None
    limits_enabled: bool | None = None
    attempt_id: str | None = None
    package: str | None = None
    repository: str | None = None
    elapsed_seconds: float | None = None
    timeout_seconds: float | None = None
    max_environment_bytes: int | None = None
    download_file: str | None = Field(default=None, description="Current or most recently finished R transfer filename")
    downloaded_bytes: int | None = Field(default=None, ge=0, description="Observed bytes for download_file; not cumulative or an expected total")
    active_downloads: int | None = Field(default=None, ge=0)
    total_bytes: int | None = Field(default=None, ge=0)
    bytes_per_second: float | None = Field(default=None, ge=0)
    eta_seconds: float | None = Field(default=None, ge=0)
    retry_attempt: int | None = Field(default=None, ge=1)
    cache_hit: bool | None = None
    resumed: bool | None = None
    manual_import_available: bool | None = None
    log_tail: list[str] | None = None

    @model_serializer(mode="wrap")
    def recorded_fields(self, handler):
        # Progress is a partial snapshot; don't invent unrecorded progress keys.
        return {key: value for key, value in handler(self).items() if key in self.model_fields_set}


class KnowledgeDocument(StrictModel):
    id: str
    name: str
    revision: int | None = None
    sha256: str | None = None
    excerpt: str
    truncated: bool = False
    excluded: bool = False
    context_characters: int | None = None
    kind: str | None = None


class InputBudget(StrictModel):
    max_chars: int | None
    selected_chars: int
    over_limit: bool


class KnowledgePacket(StrictModel):
    processing: dict | None = Field(default=None, exclude_if=lambda value: value is None)
    step_context: dict | None = Field(default=None, exclude_if=lambda value: value is None)
    query: str
    source: str
    candidate_count: int | None = None
    method: str | None = None
    confirmed: bool
    documents: list[KnowledgeDocument]
    excluded_ids: list[str] = Field(default_factory=list)
    input_budget: InputBudget | None = None


class RunView(ResponseModel):
    task_id: str
    run_id: str
    status: RunStatus
    terminal: bool
    last_node: str
    event_sequence: int = Field(ge=0)
    pending_decision: PendingDecisionResponse | None
    result: RunResultResponse | None
    cancel_requested: bool
    resumable: bool
    available_actions: list[RunAction]
    recovery_reason: RecoveryReason | None
    knowledge: KnowledgePacket | None
    dependency_preparation: DependencyPreparation | None
    memory: MemoryRunReceipt | None = None

    @model_validator(mode="after")
    def coherent_state(self):
        if self.terminal != (self.status in TERMINAL_STATUSES):
            raise ValueError("Public status must agree with committed terminal state")
        if self.pending_decision is not None and self.status != "blocked":
            raise ValueError("A pending decision is only public while blocked")
        return self


class RunSummary(ResponseModel):
    id: str
    query: str
    mode: Literal["answer", "agent", "skill"]
    status: RunStatus
    terminal: bool
    createdAt: str


class TaskSummary(ResponseModel):
    id: str
    title: str
    createdAt: str
    runs: list[RunSummary]


class TaskPage(ResponseModel):
    tasks: list[TaskSummary]
    next_offset: int | None


class ErrorDetail(ResponseModel):
    loc: list[str | int]
    msg: str
    type: str


class APIError(ResponseModel):
    code: str
    message: str
    details: list[ErrorDetail]
    # Transitional aliases for existing clients; never echo validation inputs.
    error: str | None = None
    detail: Any = None


class HTTPRunEvent(ResponseModel):
    id: str
    sequence: int = Field(ge=1)
    runtime_sequence: int | None
    task_id: str
    run_id: str
    type: Literal["queued", "started", "progress", "artifact", "completed", "failed", "cancelled", "paused", "warning"]
    node: str
    summary: str
    created_at: datetime | None  # Old persisted events may have no timestamp.
    data: dict[str, Any]


ERROR_RESPONSES = {code: {"model": APIError} for code in (400, 401, 403, 404, 409, 413, 422, 429, 500, 503)}


class ReadinessResponse(ResponseModel):
    ready: bool
    resources_available: bool
    profile: str


class BudgetExtensionBody(StrictModel):
    """Explicit cumulative ceilings for an operator-enabled exhausted Run."""
    protocol: Literal["budget-extension/v1"] = "budget-extension/v1"
    request_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{16,64}$")
    execution_only: bool = Field(default=False, exclude_if=lambda value: not value)
    expected_model_calls: int = Field(ge=0, le=1000)
    expected_executions: int = Field(ge=0, le=150)
    max_model_calls: int = Field(ge=1, le=1000)
    max_executions: int = Field(ge=1, le=150)
    max_generations: int | None = Field(default=None, ge=1, le=28)
    previous_request_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{16,64}$")
    reason: str = Field(min_length=1, max_length=2000)


    @model_validator(mode="after")
    def scoped_ceiling(self):
        if self.execution_only:
            if self.max_generations is not None:
                raise ValueError("Execution-only approval cannot alter generations")
        elif (self.expected_model_calls > 40 or self.expected_executions > 19
                or self.max_model_calls > 40 or self.max_executions > 19):
            raise ValueError("Original finite extension bounds remain unchanged")
        return self


class BudgetExtensionView(ResponseModel):
    execution_only: bool = Field(default=False, exclude_if=lambda value: not value)
    protocol: Literal["budget-extension/v1"] = "budget-extension/v1"
    request_id: str
    owner_id: str
    task_id: str
    run_id: str
    original_config_digest: str
    checkpoint_id: str
    node: str
    max_model_calls: int
    max_executions: int
    max_generations: int | None = None
    model_calls_before: int
    executions_before: int
    approved_at: float
    reason: str

