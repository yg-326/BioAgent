"""Typed resource definitions and task-local selection; no process-global user state."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from enum import StrEnum
from keyword import iskeyword
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import parse_qsl

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, TypeAdapter, field_validator, model_validator


class ResourceError(Exception):
    """Base error for the public resource-management interface."""


class ResourceNotFound(ResourceError):
    """Missing or inaccessible resource; deliberately does not disclose its owner."""


class ConcurrentUpdate(ResourceError):
    """A stale revision must be reread before updating."""


class InvalidResource(ResourceError):
    """The definition cannot be used with the advertised implementation."""


def validate_run_identifier(value: str) -> str:
    """Identifiers must survive a single HTTP path segment; display names stay separate."""
    if (not isinstance(value, str) or not 1 <= len(value) <= 128 or value != value.strip()
            or value in {".", ".."} or any(c in "/\\?#" or ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ValueError("Task/run identifiers must be 1..128 characters without path separators, controls or ambiguous URL delimiters")
    return value


class ResourceKind(StrEnum):
    TOOL = "tool"
    DATA = "data"
    SOFTWARE = "software"
    MCP_SERVICE = "mcp_service"
    SKILL = "skill"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UserContext(StrictModel):
    """Supply from authenticated server code, never from an untrusted request body."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    user_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.@-]+$")
    is_system_admin: bool = False

    @model_validator(mode="after")
    def reserve_system_owner(self):
        if self.user_id.casefold() == "@system":
            raise ValueError("@system is a reserved resource owner")
        return self


class ArtifactReference(StrictModel):
    key: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)
    filename: str


class PythonBinding(StrictModel):
    backend: Literal["python"] = "python"
    entrypoint: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    module: str | None = None
    artifact: ArtifactReference | None = None
    # Persist only JSON data; model classes and live validators do not cross workers.
    args_schema: dict[str, Any] | None = None
    args_schema_mode: Literal["json", "pydantic"] | None = None

    @field_validator("entrypoint")
    @classmethod
    def usable_entrypoint(cls, value):
        if iskeyword(value):
            raise ValueError("Python entrypoint must not be a reserved keyword")
        return value

    @model_validator(mode="after")
    def one_source(self):
        if (self.module is None) == (self.artifact is None):
            raise ValueError("Supply exactly one of module and artifact")
        return self


class MCPBinding(StrictModel):
    backend: Literal["mcp"] = "mcp"
    service_id: str
    service_revision: int = Field(default=1, ge=1)
    remote_name: str


ToolBinding = Annotated[PythonBinding | MCPBinding, Field(discriminator="backend")]


class ResourceDefinition(StrictModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1, max_length=20000)
    version: str = Field(default="1", min_length=1, max_length=128)
    source: str = Field(default="user", min_length=1, max_length=256)
    conflict_key: str | None = Field(default=None, min_length=1, max_length=256)


class ToolDefinition(ResourceDefinition):
    kind: Literal[ResourceKind.TOOL] = ResourceKind.TOOL
    name: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    binding: ToolBinding
    input_schema: dict[str, Any]
    output_schema: dict[str, Any] | None = None

    @field_validator("name")
    @classmethod
    def usable_name(cls, value):
        if iskeyword(value):
            raise ValueError("Tool name must not be a reserved Python keyword")
        return value


class DataDefinition(ResourceDefinition):
    kind: Literal[ResourceKind.DATA] = ResourceKind.DATA
    artifact: ArtifactReference
    purpose: Literal["analysis", "knowledge", "both"] = "analysis"
    format: str
    encoding: str = "utf-8"
    public_data: ArtifactReference | None = Field(default=None, exclude_if=lambda value:value is None)
    # Optional immutable Know-how selection Schemas; the Markdown remains in artifact.
    know_how_schema: ArtifactReference | None = None


class DataRegistration(ResourceDefinition):
    path: Path | None = None
    content: str | bytes | None = None
    filename: str | None = None
    purpose: Literal["analysis", "knowledge", "both"] = "analysis"
    format: str | None = None
    encoding: str = "utf-8"

    @model_validator(mode="after")
    def one_source(self):
        if (self.path is None) == (self.content is None):
            raise ValueError("Supply exactly one of path and content")
        if self.content is not None and not self.filename:
            raise ValueError("In-memory content requires a filename")
        return self


class SoftwareDefinition(ResourceDefinition):
    kind: Literal[ResourceKind.SOFTWARE] = ResourceKind.SOFTWARE
    environment_id: str = Field(min_length=1, max_length=128)
    executable: str | None = None
    package_name: str | None = None

    @model_validator(mode="after")
    def has_entry(self):
        if not self.executable and not self.package_name:
            raise ValueError("Supply executable or package_name; registration does not install software")
        return self


class HTTPConnection(StrictModel):
    transport: Literal["http"] = "http"
    url: HttpUrl
    credential_ref: str | None = Field(default=None, min_length=1, max_length=256)
    timeout_seconds: float = Field(default=30, gt=0, le=3600)
    max_concurrency: int = Field(default=8, ge=1, le=128)

    @model_validator(mode="after")
    def credentials_are_references(self):
        secret_keys = {"api_key", "apikey", "token", "access_token", "password", "secret"}
        if (
            self.url.username
            or self.url.password
            or any(key.lower() in secret_keys for key, _ in parse_qsl(self.url.query or ""))
        ):
            raise ValueError("Use credential_ref instead of putting credentials in the MCP URL")
        return self


class StdioConnection(StrictModel):
    """Only a platform administrator can register a process-launching service."""

    transport: Literal["stdio"] = "stdio"
    command: str = Field(min_length=1)
    args: list[str] = Field(default_factory=list)
    cwd: str | None = None
    credential_ref: str | None = Field(default=None, min_length=1, max_length=256)
    timeout_seconds: float = Field(default=30, gt=0, le=3600)
    max_concurrency: int = Field(default=8, ge=1, le=128)


ConnectionDefinition = Annotated[HTTPConnection | StdioConnection, Field(discriminator="transport")]


class MCPServiceDefinition(ResourceDefinition):
    kind: Literal[ResourceKind.MCP_SERVICE] = ResourceKind.MCP_SERVICE
    connection: ConnectionDefinition


class SkillDefinition(ResourceDefinition):
    """Package metadata; scripts are only opened in an isolated execution environment."""

    kind: Literal[ResourceKind.SKILL] = ResourceKind.SKILL
    artifact: ArtifactReference
    compatibility: str = ""
    tool_refs: tuple[str, ...] = ()
    environment_ids: tuple[str, ...] = ()


Definition = Annotated[
    ToolDefinition | DataDefinition | SoftwareDefinition | MCPServiceDefinition | SkillDefinition,
    Field(discriminator="kind"),
]
definition_adapter = TypeAdapter(Definition)


class ResourceRecord(StrictModel):
    id: str
    owner_id: str
    revision: int = Field(ge=1)
    enabled: bool
    definition: Definition
    created_at: datetime
    updated_at: datetime

    @property
    def kind(self) -> ResourceKind:
        return self.definition.kind


class ResourcePatch(StrictModel):
    description: str | None = Field(default=None, min_length=1, max_length=20000)
    version: str | None = Field(default=None, min_length=1, max_length=128)
    enabled: bool | None = None
    definition: Definition | None = None

    @model_validator(mode="after")
    def nonempty_and_nonnull(self):
        if not self.model_fields_set:
            raise ValueError("Empty updates are not allowed")
        if any(getattr(self, name) is None for name in self.model_fields_set):
            raise ValueError("Explicit null updates are not allowed")
        return self


class ResourceSummary(StrictModel):
    """Prompt-ready metadata only; never includes source code or MCP credentials."""

    id: str
    kind: ResourceKind
    name: str
    description: str
    version: str
    source: str
    revision: int
    input_schema: dict[str, Any] | None = None

    @classmethod
    def from_record(cls, record: ResourceRecord):
        definition = record.definition
        return cls(
            id=record.id,
            kind=record.kind,
            name=definition.name,
            description=definition.description,
            version=definition.version,
            source=definition.source,
            revision=record.revision,
            input_schema=definition.input_schema if isinstance(definition, ToolDefinition) else None,
        )


class Conflict(StrictModel):
    key: str
    candidates: list[ResourceRecord]
    differences: dict[str, list[Any]]


class Selection(StrictModel):
    resources: list[ResourceRecord]
    conflicts: list[Conflict]
    binding_revision: int | None = Field(default=None, ge=0)


class SelectionPolicy(StrictModel):
    """Ordinary/deep is independent from the later agent execution modes."""

    mode: Literal["ordinary", "deep"] = "ordinary"
    prefer_user_all: bool = False
    choices: dict[str, str] = Field(default_factory=dict)
    defer_capabilities: bool = True


def selection_key(record: ResourceRecord) -> str:
    definition = record.definition
    # Two experiments called results.csv are different data, not interchangeable versions.
    if record.kind == ResourceKind.DATA:
        identity = definition.conflict_key or record.id
    elif record.kind == ResourceKind.MCP_SERVICE:
        identity = record.id
    else:
        # A custom grouping hint cannot hide collisions of actual callable/software names.
        identity = definition.name
    return f"{record.kind.value}:{identity}"


def select_resources(
    records: list[ResourceRecord], context: UserContext, policy: SelectionPolicy
) -> Selection:
    groups: dict[str, list[ResourceRecord]] = defaultdict(list)
    for record in records:
        if record.enabled and record.owner_id in (context.user_id, "@system"):
            groups[selection_key(record)].append(record)
    unknown = policy.choices.keys() - groups.keys()
    if unknown:
        raise InvalidResource(f"Unknown conflict choices: {sorted(unknown)}")
    selected, conflicts = [], []
    for key, candidates in sorted(groups.items()):
        explicit = policy.choices.get(key)
        if policy.defer_capabilities and not explicit and candidates[0].kind in {ResourceKind.TOOL, ResourceKind.SOFTWARE}:
            # Bind a candidate directory. Only task-relevant conflicts are
            # resolved later, together with the proposed execution plan.
            if explicit and not any(item.id == explicit for item in candidates):
                raise InvalidResource(f"Selected resource is not a usable candidate for {key}")
            selected.extend(candidates)
        elif explicit:
            chosen = next((item for item in candidates if item.id == explicit), None)
            if chosen is None:
                raise InvalidResource(f"Selected resource is not a usable candidate for {key}")
            selected.append(chosen)
        elif len(candidates) == 1:
            selected.append(candidates[0])
        elif policy.mode == "ordinary" or policy.prefer_user_all:
            # Latest registration/update breaks ties; do not infer superiority from version strings.
            selected.append(
                max(
                    candidates,
                    key=lambda item: (
                        item.owner_id == context.user_id,
                        item.updated_at,
                        item.id,
                    ),
                )
            )
        else:
            differences = {}
            for field in ("source", "version", "description", "input_schema"):
                values = [getattr(item.definition, field, None) for item in candidates]
                if any(value != values[0] for value in values[1:]):
                    differences[field] = values
            conflicts.append(Conflict(key=key, candidates=candidates, differences=differences))
    return Selection(resources=selected, conflicts=conflicts)
