"""Serializable contracts for per-run orchestration, execution and public events."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal, TypedDict
from uuid import uuid4

from langchain_core.messages import BaseMessage
from pydantic import ConfigDict, Field, RootModel, field_validator, model_serializer, model_validator
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import PydanticCustomError

from capability_contracts import (
    CapabilityApprovalRef,
    FinalCapabilityScope,
    InputAdmission,
    PlanCompilation,
    ResourceRef,
    ToolCallsPolicy,
)
from memory_types import MemoryReadReceipt, MemoryRequirement, MemoryWriteReceipt
from parameter_contracts import ToolRepairPlan
from rag_types import EvidenceChoice, QueryPlan, RAGReference
from resources import ArtifactReference, StrictModel, validate_run_identifier
from environment_contracts import EnvironmentSpec, EnvironmentAdmission, Requirement
from public_fetch import PublicFetchSpec
from environment_contracts import ModelEnvironmentNeed
from external_discovery import ExternalChoice, ExternalPlanUse, ExternalQuery


def utcnow() -> datetime:
    return datetime.now(UTC)


class FrozenModel(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class AgentError(Exception):
    """A runtime configuration, protocol or orchestration error."""


class AgentNotConfigured(AgentError):
    pass


class ExecutionRepairOperation(FrozenModel):
    """Durable envelope; optional historical fields stay absent on disk."""
    model_config = ConfigDict(extra="allow", frozen=True, allow_inf_nan=False)
    id: str = Field(min_length=1)
    step_id: str = Field(min_length=1)
    plan_revision: int = Field(ge=1, strict=True)
    binding_revision: int = Field(ge=1, strict=True)
    execution_id: str | None = None
    kind: Literal["execution_retry", "code_repair_round", "b2_code_validation",
                  "recovery_plan_revision", "public_plan_revision"] | None = None
    action: Literal["resubmit", "resubmit_contract", "repair_result", "new_attempt",
                    "regenerate", "plan_revision"] | None = None
    counter: Literal["repairs", "result_repairs"] | None = None
    round: int | None = Field(default=None, ge=0, strict=True)
    target_attempt: int | None = Field(default=None, ge=1, strict=True)

    target_plan_revision: int | None = Field(default=None, ge=1, strict=True)
    target_plan_digest: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def operation_semantics(self):
        if self.kind is None and self.action not in {"resubmit", "resubmit_contract", "repair_result"}:
            raise ValueError("Historical repair requires a known action")
        if self.kind != "public_plan_revision" and not self.execution_id:
            raise ValueError("Execution-linked repair requires its original execution ID")
        if self.kind in {"public_plan_revision", "recovery_plan_revision"} and (
                self.action != "plan_revision" or self.target_plan_revision is None or self.target_plan_digest is None):
            raise ValueError("Plan revision requires its recorded target identity")
        if self.kind == "execution_retry" and self.action not in {"new_attempt", "regenerate"}:
            raise ValueError("Execution retry requires its recorded action")
        if self.kind == "code_repair_round" and self.round is None:
            raise ValueError("Code generation requires its recorded budget reservation")
        if self.action == "repair_result" and self.counter != "result_repairs":
            raise ValueError("Result repair must use its recorded counter")
        if self.counter == "result_repairs" and self.action != "repair_result":
            raise ValueError("Code/plan repair cannot consume result-repair budget")
        return self


class RecoveryRoute(FrozenModel):
    """Internal evidence-based continuation, never a model-proposed action."""

    kind: Literal["terminal", "bootstrap", "checkpoint", "model", "pause", "decision", "execution", "blocked"]
    code: str = ""
    message: str = ""
    checkpoint_id: str | None = None
    task_id: str | None = None
    node: str | None = None
    operation_id: str | None = None
    pending_decision: dict[str, Any] | None = None


EXECUTION_RECOVERY_REASONS = {
    "execution_result_processing": ("计算结果已确认，产物收集或归档尚未完成；仅处理原结果，不重新计算。", True),
    "execution_result_repair_limit": ("原结果修复额度已用尽，计算与回执保留；需要处理收集故障后受控交接。", False),
    "execution_repair_reconciliation_required": ("修复操作的持久进度尚未核实，禁止重复应用或提交。", False),
    "execution_result_pending": ("原执行结果仍待核实；可以稍后再次核查，系统不会重新提交原代码。", True),
    "execution_query_unavailable": ("执行结果核查暂时不可用；可以稍后重试，原执行记录已保留。", True),
    "execution_query_unsupported": ("当前执行器不支持结果核查；请先确认停止本运行，再另行发起分析。", False),
    "execution_environment_lost": ("原执行环境已丢失或停止，无法直接接续；请确认停止本运行后另行发起分析。", False),
    "execution_result_not_resumable": ("执行器报告了超时或停止结果，不能直接接续；请确认停止本运行后另行发起分析。", False),
}


class ExecutionRecoveryBlocked(AgentError):
    """A safe, public recovery outcome; not an execution failure or permission error."""

    def __init__(self, code: str):
        self.code = code
        self.message, self.retryable = EXECUTION_RECOVERY_REASONS[code]
        super().__init__(self.message)


class ProtocolError(AgentError):
    pass


class RunLimits(FrozenModel):
    enforce_limits: bool = True
    max_generations: int | None = Field(default=28, ge=1, le=200)
    max_executions: int | None = Field(default=19, ge=1, le=150)
    max_protocol_retries: int = Field(default=2, ge=0, le=10)
    max_reviews: int = Field(default=0, ge=0, le=10)
    model_timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    execution_timeout_seconds: float = Field(default=300, gt=0, allow_inf_nan=False)
    run_timeout_seconds: float = Field(default=1800, gt=0, allow_inf_nan=False)
    max_input_tokens: int | None = Field(default=None, ge=1)
    max_input_chars: int | None = Field(default=120000, ge=1000)
    max_observation_chars: int = Field(default=12000, ge=500)
    max_output_packet_chars: int = Field(default=40000, ge=1000)
    max_model_calls: int | None = Field(default=40, ge=1, le=1000)
    max_model_retries: int = Field(default=1, ge=0, le=3)
    max_model_retry_delay_seconds: float = Field(default=60, ge=0)
    max_total_tokens: int | None = Field(default=None, ge=1)
    reserve_output_tokens: int = Field(default=4096, ge=1)
    # Always enforced: workflow handoff, not a compute/token budget ceiling.
    max_step_repairs: int = Field(default=2, ge=0, le=10)
    # Zero disables automatic repair, including Planner.
    max_automatic_repairs: int = Field(default=2, ge=0, le=5)
    # Shared by schema and semantic corrections within one planning operation.
    max_planner_repairs: int = Field(default=3, ge=0, le=3)
    max_discovery_rounds: int = Field(default=4, ge=1, le=12)
    max_result_repairs: int = Field(default=2, ge=0, le=5)
    history_trigger_ratio: float = Field(default=0.8, gt=0, lt=1)
    history_max_chars: int | None = Field(default=60000, ge=1000)
    recent_messages: int = Field(default=6, ge=2, le=100)

    def unlimited(self):
        """Uncap local budgets; preserve workflow repair ceilings and counters."""
        return self.model_copy(update={"enforce_limits": False, "max_input_chars": None,
                                       "max_input_tokens": None, "history_max_chars": None})


class OutputRequirement(FrozenModel):
    """A deliverable contract, not a scientific significance threshold."""

    name: str = Field(min_length=1, max_length=256)
    filename: str | None = Field(default=None, min_length=1, max_length=256)
    required: bool = True


class KnowledgeSourceRef(FrozenModel):
    document_id: str = Field(min_length=1, max_length=128)
    revision: int | None = Field(default=None, ge=1)
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    section_refs: tuple[str, ...] = Field(min_length=1, max_length=16)


class PlanStep(FrozenModel):
    execution_domain: Literal['offline','public_fetch'] = Field(default='offline', exclude_if=lambda v:v=='offline')
    public_fetch: PublicFetchSpec | None = Field(default=None, exclude_if=lambda v:v is None)
    external_use: ExternalPlanUse | None = Field(default=None, exclude_if=lambda v: v is None)
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    goal: str = Field(min_length=1)
    inputs: tuple[str, ...] = Field(default=(), description="Select supplied DATA input_handle or preceding step ID; backend pins exact refs before approval.")
    depends_on: tuple[str, ...] = ()
    resource_ids: tuple[str, ...] = Field(default=(), description="Model drafts select registry resource_handle values; backend resolves real IDs before approval.")
    skill_ids: tuple[str, ...] = ()
    method: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    tool_calls: ToolCallsPolicy | None = Field(default=None, exclude_if=lambda value: value is None)
    parameter_schema: dict[str, Any] | None = None
    outputs: tuple[OutputRequirement, ...] = ()
    checks: tuple[Literal["execution_success", "nonempty_observation", "required_artifacts"], ...] = (
        "execution_success", "required_artifacts"
    )
    automatic_review: bool = True
    dependency_ids: tuple[str, ...] = ()
    environment_ref: Literal['run'] | None = Field(default=None, exclude_if=lambda value: value is None)
    input_refs: dict[str, ResourceRef] = Field(default_factory=dict, description="Backend-owned pinned registry references; the model must omit this field.")
    knowledge_refs: tuple[KnowledgeSourceRef, ...] = ()
    memory_requirements: tuple[MemoryRequirement, ...] = ()
    upstream_outputs: dict[str, tuple[str, ...]] = Field(default_factory=dict, exclude_if=lambda value: not value)

    @model_serializer(mode="wrap")
    def preserve_legacy_step(self, handler):
        value = handler(self)
        if not self.dependency_ids:
            value.pop("dependency_ids", None)
        if not self.input_refs:
            value.pop("input_refs", None)
        if not self.knowledge_refs:
            value.pop("knowledge_refs", None)
        if not self.memory_requirements:
            value.pop("memory_requirements", None)
        return value


class PlanDraft(FrozenModel):
    goal: str = Field(min_length=1)
    steps: tuple[PlanStep, ...] = Field(min_length=1)
    limitations: tuple[str, ...] = ()
    environment_spec: EnvironmentSpec | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def valid_dependencies(self):
        ids = [step.id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("Plan step IDs must be unique")
        # Order is explicit. Parallel independent execution can be added without changing this DAG contract.
        preceding = set()
        for step in self.steps:
            if not set(step.depends_on) <= preceding:
                raise ValueError("Dependencies must reference preceding plan steps")
            if len(step.depends_on) != len(set(step.depends_on)):
                raise ValueError("Duplicate dependency")
            preceding.add(step.id)
        return self


class ModelPlanStep(FrozenModel):
    """Untrusted logical requirements. No resource identity or approval fields."""
    execution_domain: Literal['offline','public_fetch'] = Field(default='offline', exclude_if=lambda v:v=='offline')
    public_fetch: PublicFetchSpec | None = Field(default=None, exclude_if=lambda v:v is None)
    external_use: ExternalPlanUse | None = Field(default=None, exclude_if=lambda v: v is None)
    id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    goal: str = Field(min_length=1)
    method: str = Field(min_length=1)
    inputs: tuple[str, ...] = Field(default=(), description='Exact supplied DATA input handles or preceding step IDs only.')
    depends_on: tuple[str, ...] = ()
    resource_handles: tuple[str, ...] = Field(default=(), description='Select Tool/Software/analysis DATA references advertised for this field. MCP Services are derived dependencies; Skills use skill_handles.')
    skill_handles: tuple[str, ...] = Field(default=(), description='Only activated step Skills advertised as selectable. Operation guidance loaded by skill_requests does not activate a step Skill.')
    upstream_outputs: dict[str, tuple[str, ...]] = Field(default_factory=dict,
        description='Preceding step ID -> filename when provided, otherwise name. Filenames and references must be unique within the source step; different steps are scoped independently. Omit for all committed outputs; null is invalid.')
    parameters: dict[str, Any] = Field(default_factory=dict)
    tool_calls: ToolCallsPolicy | None = Field(default=None, exclude_if=lambda value: value is None)
    parameter_schema: dict[str, Any] | None = None
    outputs: tuple[OutputRequirement, ...] = ()
    checks: tuple[Literal['execution_success', 'nonempty_observation', 'required_artifacts'], ...] = (
        'execution_success', 'required_artifacts')
    automatic_review: bool = True
    dependency_ids: tuple[str, ...] = ()
    environment_ref: Literal['run'] | None = Field(default=None, exclude_if=lambda value: value is None)
    knowledge_refs: tuple[KnowledgeSourceRef, ...] = ()
    memory_requirements: tuple[MemoryRequirement, ...] = ()


def planner_output_schema(collection='steps'):
    """Shared mutually exclusive Planner modes, also supplied to model consumers."""
    empty = {collection: {'maxItems': 0}}
    if collection == 'steps':
        empty.update(environment_spec={'type':'null'}, environment_needs={'type':'null'}, limitations={'maxItems':0})
    no_skill = {'skill_requests': {'maxItems':0}, 'skill_references': {'maxProperties':0}}
    branches = [
        {'properties': {collection: {'minItems':1}, 'external_queries': {'maxItems':0}, 'knowledge_question': {'type':'null'}, **no_skill}},
        {'required':['external_queries'], 'properties': {**empty, 'external_queries': {'minItems':1}, 'knowledge_question': {'type':'null'}}},
        {'required':['knowledge_question'], 'properties': {**empty, 'knowledge_question': {'type':'string','pattern':r'\S'}, 'external_queries': {'maxItems':0}, **no_skill}},
        {'properties': {**empty, 'external_queries': {'maxItems':0}, 'knowledge_question': {'type':'null'}},
         'anyOf': [{'required':['skill_requests'],'properties':{'skill_requests':{'minItems':1}}}, {'required':['skill_references'],'properties':{'skill_references':{'minProperties':1}}}]},
    ]

    if collection == 'candidates':
        branches[0]['properties'][collection]['items'] = {'properties': {'draft': {'properties': {'steps': {'minItems':1}}}}}
    return branches


def planner_mode_conflict(fields):
    raise PydanticCustomError('planner_output_mode_conflict',
        'Planner control requests and executable plans must be separate: {fields}',
        {'fields': list(fields), 'allowed': ['complete_plan', 'skill_only_with_optional_external_queries', 'external_queries_only', 'knowledge_question_only']})


class ModelPlanProposal(FrozenModel):
    goal: str = Field(min_length=1)
    steps: tuple[ModelPlanStep, ...]
    knowledge_question: str | None = Field(default=None, min_length=1, max_length=2000, exclude_if=lambda v: v is None)
    external_queries: tuple[ExternalQuery, ...] = Field(default=(), max_length=4, exclude_if=lambda value: not value)
    skill_requests: tuple[str, ...] = Field(default=(), max_length=3, exclude_if=lambda value: not value,
        description='Relevant system Skill names to load before planning. May accompany read-only external_queries; never executable steps. Choose from operation_skill_catalog.')
    skill_references: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    skill_selection_reason: str | None = Field(default=None, max_length=1000, exclude_if=lambda value: value is None,
        description='Brief relevance decision for this operation: why selected Skills help, or why none is needed. Not a requirement to load a Skill.')
    limitations: tuple[str, ...] = ()
    environment_spec: EnvironmentSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    environment_needs: ModelEnvironmentNeed | None = Field(default=None, exclude_if=lambda value: value is None)

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema, handler):
        schema = handler(core_schema)
        schema['anyOf'] = planner_output_schema()
        return schema

    @model_validator(mode='after')
    def valid_dependencies(self):
        if self.skill_requests or self.skill_references:
            if self.steps or self.knowledge_question or self.environment_spec or self.environment_needs or self.limitations:
                planner_mode_conflict([*[name for name in ('skill_requests','skill_references') if getattr(self,name)], *[name for name in ('steps','knowledge_question','environment_spec','environment_needs','limitations') if getattr(self,name)]])
            return self
        if self.external_queries:
            if self.steps or self.knowledge_question or self.environment_spec or self.environment_needs or self.limitations:
                raise ValueError('Return catalog queries separately from the plan: use only goal, steps: [], '
                                 'and external_queries; omit knowledge_question, environment_spec, and limitations')
            return self
        if self.knowledge_question:
            if not self.knowledge_question.strip() or self.steps or self.environment_spec or self.environment_needs or self.limitations:
                raise ValueError("A Know-how question must be returned without a plan")
            return self
        if not self.steps:
            raise ValueError("A plan requires at least one step")
        return PlanDraft.valid_dependencies(self)


class CompiledPlan(FrozenModel):
    draft: PlanDraft
    compilation: PlanCompilation


class TaskPlan(FrozenModel):
    revision: int = Field(ge=1)
    binding_revision: int = Field(ge=1)
    draft: PlanDraft
    approved: bool = False
    approval_actor: Literal["user", "policy"] | None = None
    compilation: PlanCompilation | None = Field(default=None, exclude_if=lambda value: value is None)


class ApprovedPlanView(FrozenModel):
    """Materialized by SQL authority lookup; constructing this DTO confers no authority."""
    plan: TaskPlan
    scope: FinalCapabilityScope
    approval_ref: CapabilityApprovalRef

    @model_validator(mode='after')
    def matches_approval(self):
        from capability_contracts import digest
        if (not self.plan.approved or self.plan.approval_actor is None
                or (self.plan.revision, self.plan.binding_revision, digest(self.plan.draft), self.plan.compilation) !=
                   (self.scope.plan_revision, self.scope.binding_revision, self.scope.plan_digest, self.scope.compilation)
                or self.approval_ref.digest != self.scope.digest):
            raise ValueError('Approved plan does not match its protected scope/reference')
        return self


class PlanCandidate(FrozenModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    comparison: str = Field(min_length=1)
    draft: PlanDraft
    compilation: PlanCompilation | None = Field(default=None, exclude_if=lambda value: value is None)


class PlanCandidates(FrozenModel):
    candidates: tuple[PlanCandidate, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self):
        if len({item.id for item in self.candidates}) != len(self.candidates):
            raise ValueError("Plan candidate IDs must be unique")
        return self


class ModelPlanCandidate(FrozenModel):
    id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    comparison: str = Field(min_length=1)
    draft: ModelPlanProposal


class ModelPlanCandidates(FrozenModel):
    candidates: tuple[ModelPlanCandidate, ...]
    skill_requests: tuple[str, ...] = Field(default=(), max_length=3, exclude_if=lambda value: not value)
    skill_references: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    skill_selection_reason: str | None = Field(default=None, max_length=1000, exclude_if=lambda value: value is None)
    knowledge_question: str | None = Field(default=None, min_length=1, max_length=2000, exclude_if=lambda v: v is None)
    external_queries: tuple[ExternalQuery, ...] = Field(default=(), max_length=4, exclude_if=lambda value: not value)

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema, handler):
        schema = handler(core_schema)
        schema['anyOf'] = planner_output_schema('candidates')
        return schema

    @model_validator(mode='after')
    def unique_ids(self):
        if self.skill_requests or self.skill_references:
            if self.candidates or self.knowledge_question:
                planner_mode_conflict([*[name for name in ('skill_requests','skill_references') if getattr(self,name)], *[name for name in ('candidates','knowledge_question') if getattr(self,name)]])
            return self
        if self.external_queries:
            if self.candidates or self.knowledge_question:
                raise ValueError('Return catalog queries separately from plan candidates')
            return self
        if self.knowledge_question:
            if not self.knowledge_question.strip() or self.candidates:
                raise ValueError("A Know-how question must be returned without candidates")
            return self
        for index, candidate in enumerate(self.candidates):
            if not candidate.draft.steps:
                planner_mode_conflict([['candidates', index, 'draft']])
        if not self.candidates or any(c.draft.knowledge_question for c in self.candidates):
            raise ValueError("Return complete candidates or one top-level Know-how question")
        return PlanCandidates.unique_ids(self)


class ReviewSelection(FrozenModel):
    mode: Literal["selected", "all", "final"] = "final"
    step_ids: tuple[str, ...] = ()

    def includes(self, step_id: str) -> bool:
        return self.mode == "all" or (self.mode == "selected" and step_id in self.step_ids)


class RoleModelSettings(FrozenModel):
    model: str = Field(min_length=1, max_length=256)
    max_output_tokens: int | None = Field(default=None, ge=1,
        description="Null omits the application output-token cap; provider limits still apply.")
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def allowed_parameters(self):
        if self.parameters.keys() - {"temperature", "top_p", "max_tokens", "max_output_tokens", "stop", "seed"}:
            raise ValueError("Only model invocation parameters belong in a model snapshot; credentials stay external")
        for key in ("max_tokens", "max_output_tokens"):
            if key in self.parameters and (type(self.parameters[key]) is not int
                    or self.parameters[key] < 1
                    or (self.max_output_tokens is not None and self.parameters[key] > self.max_output_tokens)):
                raise ValueError("Model output limit must be a positive integer within the declared reservation")
        return self


class ModelSnapshot(FrozenModel):
    id: str = Field(default="default", min_length=1, max_length=128)
    roles: dict[str, RoleModelSettings] = Field(default_factory=dict)

    @model_validator(mode="after")
    def known_roles(self):
        if self.roles.keys() - {"main", "answer", "planner", "critic", "output", "history_summary",
                              "memory_extract", "rag_query", "rag_compress", "rag_category"}:
            raise ValueError("Unknown model role")
        return self


class ApprovalPolicy(FrozenModel):
    plan: Literal["confirm", "automatic"] = "confirm"
    code: Literal["scoped", "every_execution"] = "scoped"
    result_review: ReviewSelection = Field(default_factory=ReviewSelection)


class ExecutionRecoveryReview(FrozenModel):
    """Server-derived display/check result; never independent execution authority."""
    protocol: Literal['recovery-review/v1'] = 'recovery-review/v1'
    execution_id: str
    original_code: CodeDecision
    approved_plan: TaskPlan | None = Field(default=None, exclude_if=lambda value: value is None)
    draft: CodeDecision | None = None
    status: Literal['not_checked', 'ready', 'blocked', 'plan_revision_required'] = 'not_checked'
    submission_state: str | None = None
    execution_phase: str | None = None
    original_error: str = ''
    receipt_digest: str
    review_digest: str | None = None
    stopped: bool = False
    risk_known: bool = False
    safe_to_repeat: bool = False
    needs_plan_revision: bool = False
    failure_kind: Literal['infrastructure', 'authorization', 'candidate', 'scope_change', 'generation'] | None = Field(default=None, exclude_if=lambda value: value is None)
    failure_codes: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    blockers: tuple[str, ...] = ()
    message: str = ''


class UserDecision(FrozenModel):
    decision_id: str
    fingerprint: str
    action: Literal["accept", "revise", "other", "stop", "continue", "format", "diagnose", "repair_code",
        'diagnose_code', 'diagnose_retrieval', 'review_recovery', 'check_repair', 'save_repair', 'check_tool_repair']
    tool_repair_plan: ToolRepairPlan | None = Field(default=None, exclude_if=lambda value: value is None)
    code_correction: CodeDecision | None = Field(default=None, exclude_if=lambda value: value is None)
    recovery_artifact_ids: tuple[str, ...] = Field(default=(), max_length=3, exclude_if=lambda value: not value)
    review_digest: str | None = Field(default=None, exclude_if=lambda value: value is None)
    review_selection: ReviewSelection | None = None
    replacement_plan: PlanDraft | None = None
    parameters: dict[str, Any] | None = None
    comment: str = ""
    revision_mode: Literal['local', 'global'] | None = Field(default=None, exclude_if=lambda value:value is None,
        description='Explicit user revision intent. Recovery corrections default to evidenced local scope; global requests do not override executed-work obligations.')
    revision_step_ids: tuple[str, ...] = Field(default=(), exclude_if=lambda value:not value,
        description='Existing step IDs for an explicitly requested local change.')
    candidate_id: str | None = None
    rag_plan: SkipJsonSchema[QueryPlan | None] = None
    rag_subqueries: SkipJsonSchema[tuple[str, ...] | None] = None
    rag_choices: SkipJsonSchema[tuple[EvidenceChoice, ...] | None] = None
    rag_allow_incomplete: SkipJsonSchema[bool] = False
    rag_documents: tuple[RAGReference, ...] | None = Field(default=None, max_length=50)
    rag_constraints_confirmed: SkipJsonSchema[bool] = False
    rag_constraint_conflict: SkipJsonSchema[bool] = False
    document_exclusions: tuple[str, ...] | None = None
    documents_without_knowledge: bool = False
    capability_choices: dict[str, str] = Field(default_factory=dict)
    external_choices: tuple[ExternalChoice, ...] = Field(default=(), max_length=16, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def explicit_changes(self):
        if (self.revision_mode is not None or self.revision_step_ids) and self.action not in {'other','revise'}:
            raise ValueError('Revision scope belongs to an explicit plan revision')
        if self.revision_step_ids and self.revision_mode != 'local':
            raise ValueError('Step-scoped changes require revision_mode=local')
        if self.recovery_artifact_ids and self.action != 'repair_code':
            raise ValueError('Recovery output carry-forward requires explicit code-repair approval')
        if self.action == 'check_tool_repair':
            if self.tool_repair_plan is None or any((self.code_correction, self.replacement_plan, self.parameters,
                    self.candidate_id, self.review_selection, self.capability_choices, self.rag_documents)):
                raise ValueError('Tool repair check requires only its explicit repair plan')
        elif self.tool_repair_plan is not None:
            raise ValueError('Tool repair proposal requires action=check_tool_repair')
        if self.action in {'repair_code', 'check_repair', 'save_repair'}:
            if (self.code_correction is None or self.code_correction.kind != 'execute'
                    or self.replacement_plan is not None or self.parameters is not None or self.candidate_id
                    or self.capability_choices or self.review_selection is not None or self.rag_documents is not None):
                raise ValueError('Code repair requires executable code without plan, resource or approval changes')
        elif self.code_correction is not None:
            raise ValueError('Code correction requires action=repair_code or check_repair')
        if self.review_digest is not None and self.action not in {'repair_code', 'revise'}:
            raise ValueError('Review digest belongs to checked code or plan-revision submission')
        if self.action in {"accept", "continue"} and (self.replacement_plan is not None or self.parameters is not None):
            raise ValueError("Plan/parameter changes require action=revise")
        if self.candidate_id and (self.replacement_plan is not None or self.parameters is not None):
            raise ValueError("Choose a displayed candidate or submit a revision, not both")
        return self


class PendingDecision(FrozenModel):
    id: str
    kind: Literal["plan", "result", "code", "budget", "recovery", "rag_query", "rag_evidence", "rag_documents"]
    fingerprint: str
    plan_revision: int = 0
    step_id: str | None = None
    execution_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    options: tuple[str, ...] = ("accept", "revise", "other", "format", "stop")
    execution_recovery: ExecutionRecoveryReview | None = Field(default=None, exclude_if=lambda value: value is None)


class StepProgress(FrozenModel):
    step_id: str
    revision: int = Field(default=1, ge=1)
    attempt: int = Field(default=1, ge=1)
    status: Literal["pending", "running", "awaiting_review", "complete", "blocked"] = "pending"
    execution_ids: tuple[str, ...] = ()
    repairs: int = Field(default=0, ge=0, strict=True)
    result_repairs: int = Field(default=0, ge=0, strict=True)
    reviews: int = Field(default=0, ge=0, strict=True)
    process_issues: tuple[str, ...] = ()
    user_accepted: bool = False
    notes: tuple[str, ...] = ()


class RunRequest(FrozenModel):
    """Construct in authenticated server code; identity comes from the bound BioAgent."""

    task_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1)
    run_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=128)
    session_id: str = Field(default="", max_length=128)
    project_id: str | None = Field(default=None, min_length=1, max_length=128)
    mode: Literal["answer", "agent", "skill"] = "agent"
    interaction_mode: Literal["ordinary", "deep"] = "ordinary"
    use_memory: bool = Field(default=True, description="Read existing memory as context; independent of memory writes.")
    persist_memory: bool = Field(default=False, description="Save this run's memory, including when use_memory is false.")
    update_working_memory: bool = Field(default=False, description="Save task working state independently of reading memory as context.")
    include_memory_episodes: bool = False
    # Read old run requests without publishing the retired input options.
    rag_run_id: SkipJsonSchema[str | None] = None
    rag_revision: SkipJsonSchema[int | None] = Field(default=None, ge=1)
    rag_mode: SkipJsonSchema[Literal["off", "auto", "required"]] = "off"
    binding_revision: int | None = Field(default=None, ge=1)
    know_how_ids: tuple[str, ...] | None = None
    input_resource_ids: tuple[str, ...] = Field(default=(), max_length=1000)
    review_documents: bool = False
    format_output: bool = False
    plan: PlanDraft | None = None
    environment_spec: EnvironmentSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    compare_plans: bool = False
    skill_ids: tuple[str, ...] = ()
    approval: ApprovalPolicy = Field(default_factory=ApprovalPolicy)
    model_config_id: str = Field(default="default", min_length=1, max_length=128)
    limits: RunLimits = Field(default_factory=RunLimits)

    @field_validator("task_id", "run_id")
    @classmethod
    def addressable_identifier(cls, value):
        return validate_run_identifier(value)

    @model_validator(mode="after")
    def valid_request(self):
        if not self.query.strip():
            raise ValueError("query cannot be blank")
        if (self.rag_run_id is None) != (self.rag_revision is None):
            raise ValueError("RAG integration requires both run ID and exact revision")
        return self


class ContextQuery(FrozenModel):
    kind: Literal["state", "input_facts", "artifact_facts", "receipt", "knowledge", "explain", "skill"]
    skill_name: str | None = None
    skill_reference: str | None = None
    question: str = Field(min_length=1)
    resource_ids: tuple[str, ...] = Field(default=(), max_length=16)
    input_handles: tuple[str, ...] = Field(default=(), max_length=16)
    document_id: str | None = None
    section_refs: tuple[str, ...] = Field(default=(), max_length=8)
    expand_full: bool = False
    search_catalog: bool = Field(default=False, exclude_if=lambda v: not v)
    artifact_id: str | None = None
    execution_id: str | None = None
    stream: Literal["stdout", "stderr", "summary", "code"] = "stdout"
    offset: int = Field(default=0, ge=0)
    max_chars: int = Field(default=4000, ge=1, le=8000)

    @model_validator(mode="after")
    def safe_read(self):
        if (self.skill_name or self.skill_reference) and self.kind != 'skill':
            raise ValueError('Skill selection belongs to a skill context query')
        if self.search_catalog and (self.kind != "knowledge" or self.document_id or self.section_refs or self.expand_full):
            raise ValueError("Search the Know-how catalog separately from a pinned document read")
        if (self.document_id or self.section_refs or self.expand_full) and self.kind != "knowledge":
            raise ValueError("Document selection belongs to knowledge context queries")
        if self.expand_full and not self.document_id:
            raise ValueError("Full expansion requires an explicitly selected approved document")
        if (self.resource_ids or self.input_handles) and self.kind != "input_facts":
            raise ValueError("Resource selection belongs to read-only input fact queries")
        if self.resource_ids and self.input_handles:
            raise ValueError("Use input_handles or historical resource_ids, not both")
        if (self.artifact_id is not None) != (self.kind == "artifact_facts"):
            raise ValueError("artifact_facts requires an artifact ID, not a host path")
        if (self.execution_id is not None) != (self.kind == "receipt"):
            raise ValueError("receipt requires an execution ID")
        return self


class EvidencePlanRevision(FrozenModel):
    """A proposal to refine future work using verified current-step artifacts."""
    revision_reason: str = Field(min_length=1, max_length=2000)
    artifact_ids: tuple[str, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode='after')
    def unique_artifacts(self):
        if len(set(self.artifact_ids)) != len(self.artifact_ids):
            raise ValueError('Evidence artifact IDs must be unique')
        return self


class CodeDecision(FrozenModel):
    kind: Literal["execute", "solution", "context_query", "plan_revision"]
    text: str = Field(min_length=1)
    language: Literal["python", "r", "bash"] = "python"


class RunArtifact(FrozenModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    owner_id: str
    task_id: str
    run_id: str
    execution_id: str | None = None
    original: ArtifactReference
    media_type: str = "application/octet-stream"
    role: Literal["input", "result", "log", "report", "raw"] = "result"
    source: Literal["execution", "mcp", "upload", "output"] = "execution"
    title: str = ""
    caption: str = ""
    preview: ArtifactReference | None = None
    preview_media_type: str | None = None
    preview_status: Literal["unavailable", "ready", "failed"] = "unavailable"
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    pages: int | None = Field(default=None, gt=0)
    frames: int | None = Field(default=None, gt=0)
    related_ids: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


class StepExecutionContext(FrozenModel):
    """A step's input contract; live namespaces never cross this boundary."""

    step_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    signature: str = Field(pattern=r"^[a-f0-9]{64}$")
    attempt: int = Field(default=1, ge=1)
    inputs: dict[str, tuple[RunArtifact, ...]] = Field(default_factory=dict)
    recovery_inputs: dict[str, RunArtifact] = Field(default_factory=dict, exclude_if=lambda value: not value)


class ExecutionDiagnosis(FrozenModel):
    """Read-only proposal. Code generation never supplies execution authority."""
    diagnosis: str = Field(min_length=1)
    corrected_code: str = ""
    corrected_language: Literal["python", "r", "bash"] | None = Field(default=None, exclude_if=lambda value: value is None)
    requires_plan_revision: bool = False
    missing_dependencies: tuple[Requirement, ...] = Field(default=(), exclude_if=lambda value: not value)
    knowledge_question: str | None = Field(default=None, min_length=1, max_length=2000, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def missing_dependencies_require_revision(self):
        if self.knowledge_question and (not self.knowledge_question.strip() or self.corrected_code
                or self.corrected_language or self.requires_plan_revision or self.missing_dependencies):
            raise ValueError("Ask for Know-how separately from a code or plan correction")
        if self.missing_dependencies and (not self.requires_plan_revision
                or any(r.origin.kind != "model" for r in self.missing_dependencies)):
            raise ValueError("Missing dependency proposals must be model suggestions for a plan revision")
        return self


class ExecutionInputBindings(RootModel[dict[str, str | dict[str, str]]]):
    """Verified DATA handle -> path; upstream step -> filename/path mapping."""
    model_config = ConfigDict(strict=True, frozen=True)


class ExecutionRequest(FrozenModel):
    """Same execution_id must return the same receipt; executors must deduplicate side effects."""
    execution_domain: Literal['offline','public_fetch'] = Field(default='offline', exclude_if=lambda v:v=='offline')

    owner_id: str
    task_id: str
    run_id: str
    execution_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")
    language: Literal["python", "r", "bash"]
    code: str = Field(min_length=1)
    binding_revision: int = Field(ge=1)
    timeout_seconds: float | None = Field(gt=0)
    step_id: str | None = None
    plan_revision: int = Field(default=0, ge=0)
    parameters: dict[str, Any] = Field(default_factory=dict)
    allowed_resource_ids: tuple[str, ...] = ()
    step_context: StepExecutionContext | None = None
    capability_scope: dict[str, Any] | None = None
    capability_grant: str | None = None
    capability_authority: dict[str, Any] | None = None
    input_admission: InputAdmission | None = Field(default=None, exclude_if=lambda value: value is None)
    environment_binding_digest: str | None = Field(default=None, pattern=r'^[a-f0-9]{64}$', exclude_if=lambda value: value is None)
    environment_admission: EnvironmentAdmission | None = Field(default=None, exclude_if=lambda value: value is None)
    code_repair_operation_id: str | None = Field(default=None, pattern=r'^[a-f0-9]{64}$', exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def matching_step(self):
        if self.step_context is not None and self.step_context.step_id != self.step_id:
            raise ValueError("Execution step and step context differ")
        return self

    @model_serializer(mode="wrap")
    def compatible_receipt(self, handler):
        data = handler(self)
        for key in ("step_context", "capability_scope", "capability_grant", "capability_authority"):
            if data.get(key) is None:
                data.pop(key, None)  # Preserve exact fingerprints of historical receipts.
        return data


class ExecutionResult(FrozenModel):
    execution_id: str
    status: Literal["success", "error", "timeout", "cancelled", "unknown"]
    stdout: str = ""
    stderr: str = ""
    summary: str = ""
    artifacts: tuple[RunArtifact, ...] = ()
    duration_seconds: float = Field(default=0, ge=0)
    execution_phase: Literal['preflight', 'staging', 'dispatch', 'submission', 'running', 'collection', 'completed'] | None = None
    submission_state: Literal['not_submitted', 'submitted', 'unknown'] | None = None
    error_code: str | None = Field(default=None, min_length=1, max_length=128, pattern=r'^[a-z][a-z0-9_]*$')

    @model_validator(mode='after')
    def consistent_execution_facts(self):
        # Absence is the legacy contract, never proof of non-submission.
        if self.execution_phase is None and self.submission_state is None and self.error_code is None:
            return self
        if self.execution_phase is None or self.submission_state is None:
            raise ValueError('Execution phase and submission facts must be supplied together')
        if self.status == 'success' and self.submission_state != 'submitted':
            raise ValueError('Success requires a submitted execution')
        if self.status == 'unknown' and self.submission_state == 'not_submitted':
            raise ValueError('Confirmed non-submission is not an unknown outcome')
        if self.status != 'unknown' and self.submission_state == 'unknown':
            raise ValueError('Unconfirmed submission requires status=unknown')
        if self.submission_state == 'not_submitted' and self.execution_phase not in {'preflight', 'staging', 'dispatch'}:
            raise ValueError('Non-submission belongs to a pre-submission boundary')
        if self.submission_state == 'submitted' and self.execution_phase in {'preflight', 'staging'}:
            raise ValueError('Submitted execution cannot be in preflight/staging')
        if self.status == 'success' and self.execution_phase not in {'completed', 'collection'}:
            raise ValueError('Success requires confirmed completion')
        if self.status != 'success' and not self.error_code:
            raise ValueError('Non-success execution facts require a stable error code')
        return self

    @model_serializer(mode='wrap')
    def compatible_execution_facts(self, handler):
        data = handler(self)
        for key in ('execution_phase', 'submission_state', 'error_code'):
            if data.get(key) is None:
                data.pop(key, None)
        return data
    contract_report: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    transport_errors: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)


class ExecutionRecord(FrozenModel):
    """Workflow view of an execution, retaining its result and supplemental logs.

    Durable backend authority comes from verified_execution_facts(), which
    validates this projection and returns the original SQL ExecutionResult.
    """
    request: ExecutionRequest
    result: ExecutionResult
    observation: str


class ReviewVerdict(FrozenModel):
    passed: bool
    feedback: str = Field(default="", max_length=6000)


class OutputDraft(FrozenModel):
    """Narrative only. Backend identity, status, paths and usage never come from an LLM."""

    markdown: str = Field(min_length=1)
    evidence_ids: tuple[str, ...] = ()
    artifact_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class RunResult(FrozenModel):
    owner_id: str
    task_id: str
    run_id: str
    mode: Literal["answer", "agent", "skill"]
    result_protocol: Literal["unclassified", "answer-v1", "planned-v1", "legacy-v0"] = "unclassified"
    # Carries original execution semantics into a read-only result projection.
    execution_protocol: Literal["unclassified", "step-sessions-v1", "legacy-v0"] = "unclassified"
    status: Literal["complete", "partial", "failed", "cancelled", "blocked"]
    markdown: str = ""
    candidate: str = ""
    formatting_status: Literal["skipped", "complete", "failed"] = "skipped"
    evidence: dict[str, dict[str, Any]] = Field(default_factory=dict)
    artifacts: tuple[RunArtifact, ...] = ()
    executions: tuple[ExecutionRecord, ...] = ()
    user_messages: tuple[str, ...] = ()
    resource_manifest: tuple[dict[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()
    memory_read: MemoryReadReceipt | None = None
    memory_write: MemoryWriteReceipt | None = None
    error_code: str | None = None
    recovery_diagnostics: tuple[dict[str, Any], ...] = Field(default=(), exclude_if=lambda value: not value)
    binding_revision: int | None = None
    rag_reference: RAGReference | None = None
    generations: int = 0
    reviews: int = 0
    usage: dict[str, int] = Field(default_factory=dict)
    plan: TaskPlan | None = None
    steps: tuple[StepProgress, ...] = ()
    pending_decision: PendingDecision | None = None
    budget: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime
    finished_at: datetime = Field(default_factory=utcnow)


class RunEvent(FrozenModel):
    id: str
    sequence: int = Field(ge=1)
    task_id: str
    run_id: str
    type: Literal["started", "progress", "artifact", "completed", "failed", "cancelled", "paused", "warning"]
    node: str = ""
    summary: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


class AgentState(TypedDict, total=False):
    """Serialized graph fields; no reducers or additional result-view state.

    total=False preserves stage-specific Missing fields and old checkpoints.
    state_contracts enforces core/consumer requirements without filling defaults.
    None is accepted only by nullable declarations (or explicit old protocols).
    See docs/state-result-contracts.md for ownership and phase requirements.
    """
    resource_contract_protocol: str
    recovery_diagnostic_id: str | None
    recovery_diagnostics: list[dict[str, Any]]
    resource_mapping_diagnostics: list[dict[str, Any]]
    final_capability_scope: dict[str, Any]
    capability_scope_ref: dict[str, Any] | None
    external_candidates: dict[str, dict[str, Any]]
    external_discovery_history: list[dict[str, Any]]
    operation_skills: dict[str, dict[str, Any]]
    operation_skill_references: dict[str, Any]
    external_step_grants: dict[str, dict[str, Any]]
    external_step_resources: dict[str, list[dict[str, Any]]]
    external_exclusions: list[str]
    external_revision_origin: dict[str, Any]
    external_tool_evidence: dict[str, Any]
    external_retry_execution: str | None
    external_mcp_refresh_step: str | None
    external_schema_reviews: dict[str, dict[str, Any]]
    prepared_capability_receipt: dict[str, Any]
    environment_intent: dict[str, Any] | None
    environment_candidate: dict[str, Any] | None
    execution_reconciliations: list[dict[str, Any]]
    execution_repair: dict[str, Any]
    execution_diagnoses: dict[str, dict[str, Any]]
    contract_repair: dict[str, Any]
    # Semantic shape only; independent of RuntimeStore._runtime_recovery.version.
    state_schema_version: int
    context_protocol: str
    context_query: dict[str, Any]
    context_responses: list[dict[str, Any]]
    context_query_count: int
    context_repair_key: str
    context_next: str
    context_diagnostics: dict[str, Any]
    step_knowledge: dict[str, Any]
    planner_retry: dict[str, Any]
    capability_protocol: str
    capability_selection: dict[str, Any]
    capability_ids: list[str]
    capability_conflicts: list[dict[str, Any]]
    capability_choices: dict[str, str]
    capability_next: str
    document_context: str
    document_review: dict[str, Any]
    document_review_confirmed: bool
    dependency_receipt: dict[str, Any]
    execution_protocol: str
    terminal: bool
    """Checkpoint data only: no models, sessions, file handles or live Python namespaces."""

    owner_id: str
    request: dict[str, Any]
    messages: list[BaseMessage]
    trace: list[dict[str, Any]]
    event_sequence: int
    last_node: str
    binding_revision: int | None
    memory_context: str
    memory_read: dict[str, Any]
    memory_diagnostics: list[dict[str, Any]]
    task_context: str
    working_revision: int
    evidence: dict[str, dict[str, Any]]
    resource_manifest: list[dict[str, Any]]
    data_precheck: dict[str, Any]
    rag_context: str
    rag_reference: dict[str, Any] | None
    generations: int
    execution_count: int
    reviews: int
    protocol_errors: int
    decision: dict[str, Any] | None
    candidate: str
    executions: list[dict[str, Any]]
    artifacts: list[dict[str, Any]]
    warnings: list[str]
    usage: dict[str, int]
    status: str
    error_code: str | None
    started_at: str
    result: dict[str, Any]
    plan: dict[str, Any]
    plan_history: list[dict[str, Any]]
    steps: dict[str, dict[str, Any]]
    step_id: str | None
    review_selection: dict[str, Any]
    pending_decision: dict[str, Any] | None
    decisions: list[dict[str, Any]]
    approved_code: str | None
    skill_context: str
    skill_manifest: list[dict[str, Any]]
    history_summary: str
    history_summary_scope: dict[str, Any] | None
    history_archives: list[dict[str, Any]]
    budget: dict[str, Any]
    budget_warning_saved: bool
    budget_warning_emitted: bool
    decision_next: str
    format_feedback: str
    preflight: bool
    plan_candidates: list[dict[str, Any]]
