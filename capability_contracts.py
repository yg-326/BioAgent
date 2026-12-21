"""Versioned resource identities. These values describe scope; they confer no approval."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version
from pydantic import ConfigDict, Field, ValidationError, field_validator, model_validator

from resources import InvalidResource, StrictModel
from environment_contracts import EnvironmentBinding, EnvironmentIntent
from public_fetch import PublicFetchGrant
from external_discovery import ExternalGrantRef

PROTOCOL = "capability/v1"
AUTHORITY_KEY = "_capability_authority"
TOOL_CALLS_V2 = 'codeact-tool-calls/v2'


def digest(value) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class Contract(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    @property
    def digest(self):
        return digest(self)


class PackageRequirement(Contract):
    ecosystem: Literal["r", "python", "tool"]
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
    version: str | None = Field(default=None, max_length=64)
    reason: str = Field(default="", max_length=2000)

    @field_validator("version", mode="before")
    @classmethod
    def unspecified_version(cls, value):
        # Older model responses/checkpoints sometimes encoded JSON null as text.
        # Other placeholders (latest/unknown/auto) must not silently remove a pin.
        if isinstance(value, str):
            value = value.strip()
            if value.casefold() in {"", "null", "none"}:
                return None
        return value

    @model_validator(mode="after")
    def exact_version(self):
        if self.ecosystem == "python":
            try:
                if self.version is not None:
                    Version(self.version)
                Requirement(self.python_requirement())
            except (InvalidVersion, InvalidRequirement) as error:
                raise ValueError("Python dependencies require a valid package name and an exact PEP 440 version or JSON null") from error
        elif self.version is not None:
            pattern = r"[0-9]+(?:[.-][0-9]+)*" if self.ecosystem == "r" else r"[A-Za-z0-9][A-Za-z0-9.+_-]{0,63}"
            if not re.fullmatch(pattern, self.version):
                raise ValueError("Use an exact R package version (for example 1.2-3), a Tool version, or JSON null")
        return self

    def python_requirement(self):
        return self.name + ("==" + self.version if self.version is not None else "")

    def matches_version(self, actual):
        if not actual:
            return False
        try:
            actual = PackageRequirement(ecosystem=self.ecosystem, name=self.name, version=actual).version
        except ValidationError:
            return False
        if actual is None:
            return False
        if self.version is None:
            return True
        if self.ecosystem == "python":
            try:
                return Version(actual) == Version(self.version)
            except (InvalidVersion, TypeError):
                return False
        return actual == self.version


class ResourceRef(Contract):
    id: str = Field(min_length=1, max_length=128)
    owner_id: str = Field(min_length=1, max_length=128)
    revision: int = Field(ge=1)
    kind: str = Field(min_length=1, max_length=32)
    version: str | None = None
    definition_digest: str = Field(pattern=r"^[a-f0-9]{64}$")

    @classmethod
    def from_record(cls, record):
        return cls(id=record.id, owner_id=record.owner_id, revision=record.revision,
            kind=record.kind.value, version=record.definition.version,
            definition_digest=digest(record.definition))


class CapabilityApprovalRef(StrictModel):
    """Reference to a protected SQL fact; constructing it never grants approval."""
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    protocol: Literal["capability/v1"] = PROTOCOL
    epoch: int = Field(ge=1)
    record_revision: int = Field(ge=1)
    digest: str = Field(pattern=r"^[a-f0-9]{64}$")


class RequirementSource(Contract):
    ecosystem: Literal["r", "python", "tool"]
    name: str = Field(min_length=1, max_length=128)
    version: str | None = Field(default=None, max_length=64)
    source_kind: Literal["user_pin", "document_requirement", "model_suggestion"]
    source_id: str = Field(min_length=1, max_length=128)
    source_revision: int = Field(ge=1)
    source_digest: str = Field(pattern=r"^[a-f0-9]{64}$")


class DocumentDependency(PackageRequirement):
    pass


class PreparedReceipt(Contract):
    protocol: Literal["capability/v1"] = PROTOCOL
    owner_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    plan_revision: int = Field(ge=1)
    intent_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    resources: tuple[ResourceRef, ...] = ()
    step_bindings: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    backend: str = Field(min_length=1)
    preparation_digest: str | None = None
    environment_binding: EnvironmentBinding | None = Field(default=None, exclude_if=lambda value: value is None)


class CommittedArtifactRef(Contract):
    id: str = Field(min_length=1)
    owner_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    execution_id: str = Field(min_length=1)
    step_id: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def _bounded_tool_schema(schema, depth=0):
    if not isinstance(schema, dict) or depth > 24 or '$ref' in schema:
        raise ValueError('Tool parameter ranges require inline finite JSON Schema')
    if 'patternProperties' in schema:
        raise ValueError('Parameter ranges must enumerate object property names')
    if 'const' in schema or schema.get('enum'):
        digest(schema.get('const', schema.get('enum')))
        return
    for keyword in ('oneOf', 'anyOf'):
        if keyword in schema:
            for item in schema[keyword]:
                _bounded_tool_schema(item, depth+1)
            if not schema[keyword]:
                raise ValueError('Empty parameter range')
            return
    kind = schema.get('type')
    if not isinstance(kind, str):
        raise ValueError('Use bounded oneOf branches for union parameter types')
    if kind == 'object' and schema.get('additionalProperties') is False:
        for item in schema.get('properties', {}).values():
            _bounded_tool_schema(item, depth+1)
    elif kind == 'array' and isinstance(schema.get('maxItems'), int) and schema['maxItems'] >= 0:
        _bounded_tool_schema(schema.get('items'), depth+1)
        for item in schema.get('prefixItems', ()):
            _bounded_tool_schema(item, depth+1)
    elif kind == 'string' and isinstance(schema.get('maxLength'), int) and schema['maxLength'] >= 0:
        pass
    elif kind in {'integer', 'number'} and 'minimum' in schema and 'maximum' in schema:
        import math
        if not all(isinstance(schema[key], (int, float)) and math.isfinite(schema[key]) for key in ('minimum', 'maximum')):
            raise ValueError('Numeric argument bounds must be finite')
        if schema['minimum'] > schema['maximum']:
            raise ValueError('Reversed argument bounds')
    elif kind not in {'boolean', 'null'}:
        raise ValueError('Tool parameter Schema must bound every value and prohibit extra object fields')


class ToolArgumentPolicy(Contract):
    mode: Literal['exact', 'bounded_schema']
    value: dict[str, Any] | None = None
    value_schema: dict[str, Any] | None = Field(default=None, alias='schema')
    model_config = ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False,
        populate_by_name=True, serialize_by_alias=True)

    @model_validator(mode='after')
    def valid_policy(self):
        if self.mode == 'exact':
            if self.value is None or self.value_schema is not None:
                raise ValueError('Exact policy requires only an approved value object')
            digest(self.value)
        else:
            if self.value is not None or self.value_schema is None or self.value_schema.get('type') != 'object':
                raise ValueError('Bounded policy requires an object Schema, not exact values')
            from tool_adapter import check_schema
            check_schema(self.value_schema)
            _bounded_tool_schema(self.value_schema)
        return self


class ToolCallRule(Contract):
    tool: str = Field(min_length=1, max_length=256, description='Existing tool handle; compiled to a resource ID before approval.')
    max_calls: int | None = Field(default=None, ge=1, le=64)
    arguments: ToolArgumentPolicy
    resource_bindings: dict[str, str] = Field(default_factory=dict,
        description='Argument JSON pointer -> DATA input handle, selected producer-step/filename, or tool_outputs/tool-name/declared-filename. Compiled internal plans may pin committed Artifact IDs; model drafts must use producer references.')


class ToolCallsPolicy(Contract):
    protocol: Literal['codeact-tool-calls/v1', 'codeact-tool-calls/v2'] = 'codeact-tool-calls/v1'
    max_calls_per_step_attempt: int | None = Field(default=None, ge=1, le=64)
    calls: tuple[ToolCallRule, ...] = Field(min_length=1, max_length=32)

    @model_validator(mode='after')
    def unique_tools(self):
        require_legacy_tool_budgets(self)
        if len({rule.tool for rule in self.calls}) != len(self.calls):
            raise ValueError('Duplicate Tool call policy')
        return self


class ToolCallGrant(Contract):
    tool_ref: ResourceRef
    max_calls: int | None = Field(default=None, ge=1, le=64)
    arguments: ToolArgumentPolicy
    resource_bindings: dict[str, str] = Field(default_factory=dict)


class ToolCallsGrant(Contract):
    protocol: Literal['codeact-tool-calls/v1', 'codeact-tool-calls/v2'] = 'codeact-tool-calls/v1'
    max_calls_per_step_attempt: int | None = Field(default=None, ge=1, le=64)
    calls: tuple[ToolCallGrant, ...]

    @model_validator(mode='after')
    def valid_budgets(self):
        require_legacy_tool_budgets(self)
        return self


def require_legacy_tool_budgets(policy):
    if policy.protocol != TOOL_CALLS_V2 and (policy.max_calls_per_step_attempt is None
            or any(rule.max_calls is None for rule in policy.calls)):
        raise ValueError('v1 Tool policies require integer Step and per-Tool call budgets')


def isolated_python_tool(record):
    """Eligible binding; the executor must still prove its offline worker isolation."""
    binding = record.definition.binding
    return binding.backend == 'python' and (binding.artifact is not None or record.owner_id == '@system')


class StepCapabilityGrant(Contract):
    execution_domain: Literal['offline','public_fetch'] = Field(default='offline', exclude_if=lambda v:v=='offline')
    public_fetch: PublicFetchGrant | None = Field(default=None, exclude_if=lambda v:v is None)
    external_grant: ExternalGrantRef | None = Field(default=None, exclude_if=lambda v: v is None)
    external_refs: tuple[ResourceRef, ...] = Field(default=(), exclude_if=lambda v: not v)
    step_id: str = Field(min_length=1)
    data_refs: tuple[ResourceRef, ...] = ()
    tool_refs: tuple[ResourceRef, ...] = ()
    software_refs: tuple[ResourceRef, ...] = ()
    skill_refs: tuple[ResourceRef, ...] = ()
    service_refs: tuple[ResourceRef, ...] = ()
    upstream_steps: tuple[str, ...] = ()
    # Actual artifacts are resolved from verified commit receipts immediately before execution.
    artifact_ids: tuple[str, ...] = ()
    artifact_refs: tuple[CommittedArtifactRef, ...] = ()
    input_bindings: dict[str, str] = Field(default_factory=dict)
    tool_calls: ToolCallsGrant | None = Field(default=None, exclude_if=lambda value: value is None)

    @property
    def references(self):
        return self.data_refs + self.tool_refs + self.software_refs + self.skill_refs + self.service_refs

    @property
    def allowed_resource_ids(self):
        return tuple(sorted({ref.id for ref in self.references}))


class InputPolicy(Contract):
    protocol: Literal['input-policy/v1'] = 'input-policy/v1'
    ruleset: Literal['logical-paths/v1', 'docker-logical-paths/v1', 'docker-logical-paths/v2', 'docker-runtime/v3'] = 'logical-paths/v1'
    ruleset_sha256: str = Field(pattern=r'^[a-f0-9]{64}$')
    languages: tuple[Literal['python', 'r', 'bash'], ...] = ('python',)
    r_parser_sha256: str | None = Field(default=None, pattern=r'^[a-f0-9]{64}$')
    scratch_root: Literal['scratch'] = 'scratch'

    @model_validator(mode='after')
    def shell_requires_versioned_docker_admission(self):
        if 'bash' in self.languages and self.ruleset not in {'docker-logical-paths/v2', 'docker-runtime/v3'}:
            raise ValueError('Bash requires the versioned isolated Docker input rules')
        return self


class InputAdmission(Contract):
    protocol: Literal['input-policy/v1'] = 'input-policy/v1'
    policy_digest: str = Field(pattern=r'^[a-f0-9]{64}$')
    code_digest: str = Field(pattern=r'^[a-f0-9]{64}$')
    input_digest: str = Field(pattern=r'^[a-f0-9]{64}$')


class PlanCompilation(Contract):
    """Backend-generated seal; describes compiled bindings, never grants approval."""
    protocol: Literal['plan-bindings/v1'] = 'plan-bindings/v1'
    binding_revision: int = Field(ge=1)
    binding_digest: str = Field(pattern=r'^[a-f0-9]{64}$')


class RecoveryObligation(Contract):
    protocol: Literal['execution-recovery/v1'] = 'execution-recovery/v1'
    operation_id: str
    source_execution_id: str
    source_receipt_digest: str


class FinalCapabilityScope(Contract):
    protocol: Literal["capability/v1"] = PROTOCOL
    # Present only after an execution-linked plan revision. Old strict Scope
    # consumers reject this field instead of ignoring the recovery obligation.
    recovery_obligation: RecoveryObligation | None = Field(default=None, exclude_if=lambda value: value is None)
    owner_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    plan_revision: int = Field(ge=1)
    binding_revision: int = Field(ge=1)
    plan_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    resources: tuple[ResourceRef, ...]
    grants: tuple[StepCapabilityGrant, ...]
    sources: tuple[RequirementSource, ...] = ()
    user_pins: tuple[ResourceRef, ...] = ()
    prepared: PreparedReceipt | None = None
    compilation: PlanCompilation | None = Field(default=None, exclude_if=lambda value: value is None)
    input_policy: InputPolicy | None = Field(default=None, exclude_if=lambda value: value is None)
    environment_intent: EnvironmentIntent | None = Field(default=None, exclude_if=lambda value: value is None)

    def grant(self, step_id):
        matches = [grant for grant in self.grants if grant.step_id == step_id]
        if len(matches) != 1:
            raise InvalidResource("No unique approved step grant")
        return matches[0]


class CapabilityConflict(InvalidResource):
    def __init__(self, conflicts):
        self.conflicts = tuple(conflicts)
        super().__init__("Resource contract conflict: " + "; ".join(c["code"] for c in conflicts))


class MigrationProof(Contract):
    original_approval: dict[str, Any]
    original_scope_digest: str
    resource_refs: tuple[ResourceRef, ...]
    step_ids: tuple[str, ...]
    representation_digest: str
    equivalence: Literal["exact-resource-and-step-equivalence"]
