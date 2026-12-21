"""Know-how selection Schemas and immutable source manifests, not tool-call Schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from urllib.parse import parse_qsl, urlsplit

from pydantic import Field, model_validator

from capability_contracts import DocumentDependency
from resources import StrictModel


class KnowHowSchema(StrictModel):
    dependencies: tuple[DocumentDependency, ...] = Field(default=(), max_length=100, exclude_if=lambda value: not value)
    id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=256)
    summary: str = Field(min_length=1, max_length=4000)
    keywords: tuple[str, ...] = Field(default=(), max_length=64)
    inputs: tuple[str, ...] = Field(default=(), max_length=32)
    outputs: tuple[str, ...] = Field(default=(), max_length=32)
    tool_refs: tuple[str, ...] = Field(default=(), max_length=64)
    section_refs: tuple[str, ...] = Field(default=(), max_length=100)
    prerequisite_refs: tuple[str, ...] = Field(default=(), max_length=100)
    category_paths: tuple[str, ...] = Field(default=("unclassified",), min_length=1, max_length=16)

    def search_text(self):
        # Keep real separators: JSON escaping would turn "\nGENE_A" into an
        # unintended lexical token "nGENE_A" for the keyword index.
        return "\n".join(f"{key}: " + ("; ".join(value) if isinstance(value, tuple) else value)
                         for key, value in self.__dict__.items())


class KnowHowSource(StrictModel):
    kind: Literal["manual", "bundled", "directory", "mcp"] = "manual"
    uri: str = Field(default="", max_length=2048)
    tool_id: str | None = None
    tool_revision: int | None = Field(default=None, ge=1)
    arguments: dict = Field(default_factory=dict)
    # Explicit path through structuredContent, e.g. ("document", "markdown").
    content_path: tuple[str, ...] = ()

    @model_validator(mode="after")
    def valid_source(self):
        pending = [self.arguments]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                if any(str(key).lower() in {"api_key", "apikey", "authorization", "access_token", "password", "secret"}
                       for key in value):
                    raise ValueError("Configure source credentials on the MCP service using credential_ref")
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
        if self.kind == "mcp" and (not self.tool_id or self.tool_revision is None):
            raise ValueError("MCP sources require an exact tool ID and revision")
        if self.kind != "mcp" and (self.tool_id or self.tool_revision is not None or self.arguments or self.content_path):
            raise ValueError("Only MCP sources may contain invocation settings")
        if self.uri:
            url = urlsplit(self.uri)
            if url.username or url.password or any(key.lower() in {
                    "token", "api_key", "apikey", "password", "secret", "access_token"}
                    for key, _ in parse_qsl(url.query)):
                raise ValueError("Source URIs must not contain credentials")
        return self


class KnowHowManifest(StrictModel):
    document_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    schemas: tuple[KnowHowSchema, ...] = Field(min_length=1, max_length=100)
    schema_mode: Literal["provided", "structural", "llm"] = "structural"
    source: KnowHowSource = Field(default_factory=KnowHowSource)
    locally_modified: bool = False
    metadata: dict[str, str] = Field(default_factory=dict)
    annotations: str = Field(default="", max_length=12000)
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def unique_schemas(self):
        if len({schema.id for schema in self.schemas}) != len(self.schemas):
            raise ValueError("Know-how Schema IDs must be unique within a document")
        return self
