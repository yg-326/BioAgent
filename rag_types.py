"""Validated, serializable RAG plans, evidence and durable workflow state."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from know_how_types import KnowHowSchema
from memory_types import MemoryReadReceipt
from resources import ArtifactReference, ResourceError, StrictModel

TextTokenCounter = Callable[[str], int]
CategoryPath = str
ShortText = Annotated[str, Field(min_length=1, max_length=2000)]


class RAGError(ResourceError):
    """RAG input, state or backend error."""


class RAGReviewRequired(RAGError):
    """The requested operation requires a human-confirmed plan/evidence packet."""


class RAGBudgetExceeded(RAGError):
    """An explicit indexing, search or context limit was exceeded."""


class FrozenModel(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RAGConfig(FrozenModel):
    # These lengths are CHARACTERS, not estimated tokens.
    parent_chars: int = Field(default=1600, ge=100)
    child_chars: int = Field(default=400, ge=20)
    child_overlap: int = Field(default=60, ge=0)
    candidates_per_query: int = Field(default=30, ge=1, le=200)
    max_rerank_candidates: int = Field(default=30, ge=1, le=200)
    max_parents: int = Field(default=8, ge=1, le=50)
    max_dense_candidates: int | None = Field(default=5000, ge=1)
    max_source_chars: int | None = Field(default=2_000_000, ge=1)
    # Match the default document-selection input ceiling. Complete model prompts
    # still enforce their own character/token budgets; never truncate evidence.
    max_context_chars: int | None = Field(default=120000, ge=1)
    max_context_tokens: int | None = Field(default=None, ge=1)
    model_timeout_seconds: float | None = Field(default=120, gt=0, le=3600)
    taxonomy: tuple[str, ...] = (
        "object/protein", "object/dna", "object/rna",
        "function/regulation", "function/metabolism", "function/signaling",
        "method/sequencing", "method/structure", "method/statistics", "unclassified",
    )

    def unlimited(self):
        """Operator-only local budget policy; ranking and provenance stay unchanged."""
        return self.model_copy(update={name: None for name in (
            "max_dense_candidates", "max_source_chars", "max_context_chars",
            "max_context_tokens", "model_timeout_seconds")})

    @model_validator(mode="after")
    def valid_limits(self):
        if not self.child_overlap < self.child_chars < self.parent_chars:
            raise ValueError("Require overlap < child_chars < parent_chars")
        if len(set(self.taxonomy)) != len(self.taxonomy) or "unclassified" not in self.taxonomy:
            raise ValueError("taxonomy must be unique and contain unclassified")
        for path in self.taxonomy:
            if not path or len(path) > 192 or any(not part for part in path.split("/")):
                raise ValueError("Invalid category path")
        return self


class SubQuery(FrozenModel):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
    query: str = Field(min_length=1)
    depends_on: tuple[str, ...] = ()


class QueryPlan(FrozenModel):
    rewritten_query: str = Field(min_length=1)
    subqueries: tuple[SubQuery, ...] = Field(default=(), max_length=8)
    entities: tuple[ShortText, ...] = Field(default=(), max_length=32)
    constraints: tuple[ShortText, ...] = Field(default=(), max_length=32)
    category_paths: tuple[str, ...] = Field(default=(), max_length=16)
    ambiguities: tuple[ShortText, ...] = Field(default=(), max_length=16)
    changes: tuple[ShortText, ...] = Field(default=(), max_length=16)

    @field_validator("rewritten_query")
    @classmethod
    def nonblank_query(cls, value):
        if not value.strip():
            raise ValueError("Query cannot be blank")
        return value

    @model_validator(mode="after")
    def valid_dependencies(self):
        # Topological ordering is explicit; no hallucinated intermediate answers.
        seen = set()
        for query in self.subqueries:
            if query.id in seen or query.id in {"original", "rewritten"}:
                raise ValueError("Subquery IDs must be unique and not reserved")
            if not query.query.strip() or len(set(query.depends_on)) != len(query.depends_on):
                raise ValueError("Invalid subquery")
            if not set(query.depends_on) <= seen:
                raise ValueError("Dependencies must refer to earlier subqueries")
            seen.add(query.id)
        return self


class RAGReference(FrozenModel):
    id: str = Field(min_length=1, max_length=128)
    revision: int = Field(ge=1)


class SourceReference(FrozenModel):
    scope_key: str
    owner_id: str
    resource_id: str
    revision: str
    document_id: str
    name: str
    description: str = ""
    source: str
    category_paths: tuple[str, ...] = ("unclassified",)
    kind: Literal["data", "know_how"] = "data"
    document_artifact: ArtifactReference | None = None
    schema_artifact: ArtifactReference | None = None


class SourceDocument(SourceReference):
    text: str
    selection_schemas: tuple[KnowHowSchema, ...] = ()


class TextSpan(FrozenModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self):
        if self.start >= self.end:
            raise ValueError("Span must be nonempty")
        return self


class EvidenceItem(FrozenModel):
    parent_id: str
    source: SourceReference
    parent_start: int = Field(ge=0)
    parent_text: str
    child_ids: tuple[str, ...]
    matched_queries: tuple[str, ...]
    score: float = Field(ge=0, allow_inf_nan=False)
    spans: tuple[TextSpan, ...]

    @model_validator(mode="after")
    def original_spans(self):
        previous_end = 0
        for span in self.spans:
            if span.start < previous_end or span.end > len(self.parent_text):
                raise ValueError("Evidence spans must be ordered, disjoint and within the parent")
            previous_end = span.end
        return self


class EvidenceChoice(FrozenModel):
    """Human-selected exact parent offsets; an omitted parent is removed."""
    parent_id: str
    spans: tuple[TextSpan, ...] = Field(min_length=1)


class RetrievalReceipt(FrozenModel):
    """Facts for one CAS-owned operation; RAGRun.status remains authoritative."""
    operation_id: str = Field(min_length=1, max_length=128)
    base_revision: int = Field(ge=1)
    request_digest: str
    attempts: int = Field(default=0, ge=0, le=3)
    claim_revision: int | None = None
    rollback_revision: int | None = None
    result_revision: int | None = None
    error_kind: Literal['system', 'invalid_input', 'state_conflict', 'cancelled', 'no_results', 'insufficient_evidence'] | None = None
    message: str | None = None


class RAGRun(FrozenModel):
    id: str
    owner_id: str
    task_id: str
    revision: int = Field(default=1, ge=1)
    binding_revision: int = Field(ge=1)
    index_profile: str
    scope_keys: tuple[str, ...]
    source_keys: tuple[str, ...]
    original_query: str
    search_request: str
    # Missing on historical packets: retain their original exact-span semantics.
    read_mode: Literal["legacy", "full", "focused"] = "legacy"
    known_context: str = ""
    memory_fact_ids: tuple[str, ...] = ()
    memory_read: MemoryReadReceipt | None = Field(default=None, exclude_if=lambda value: value is None)
    parent_run_id: str | None = None
    parent_revision: int | None = None
    plan: QueryPlan
    selected_subqueries: tuple[str, ...] = ()
    status: Literal[
        "awaiting_query_review", "query_confirmed", "retrieving",
        "awaiting_evidence_review", "ready",
    ] = "awaiting_query_review"
    evidence: tuple[EvidenceItem, ...] = ()
    missing_queries: tuple[str, ...] = ()
    blocked_queries: tuple[str, ...] = ()
    used_route_fallback: bool = False
    supplements: int = Field(default=0, ge=0)
    query_confirmed_by: str | None = None
    evidence_confirmed_by: str | None = None
    approved_context: str = ""
    approved_digest: str | None = None
    last_confirmation: dict[str, str | int] | None = None
    last_error: str | None = None
    retrieval: RetrievalReceipt | None = Field(default=None, exclude_if=lambda value: value is None)
    supplemental_sources: tuple[SourceReference, ...] = Field(default=(), exclude_if=lambda value: not value)
    step_identity: dict[str, str | int] | None = Field(default=None, exclude_if=lambda value: value is None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def digest(value) -> str:
    """Stable IDs and review fingerprints from JSON-serializable values."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def render_evidence(items: tuple[EvidenceItem, ...], missing: tuple[str, ...] = (),
                    blocked: tuple[str, ...] = ()) -> str:
    """Format verified source slices, never generated claims, for rag_context."""
    sections = []
    if missing or blocked:
        sections.append("Evidence gaps (retrieval matches do not prove scientific sufficiency): " +
                        json.dumps({"no_selected_evidence": missing, "unresolved_dependencies": blocked},
                                   ensure_ascii=False))
    for item in items:
        provenance = {
            "parent_id": item.parent_id, "resource_id": item.source.resource_id,
            "revision": item.source.revision, "document_id": item.source.document_id,
            "source": item.source.source, "matched_queries": item.matched_queries,
        }
        excerpts = []
        for span in item.spans:
            excerpts.append(f"[source_chars:{item.parent_start + span.start}:{item.parent_start + span.end}]\n" +
                            item.parent_text[span.start:span.end])
        sections.append(json.dumps(provenance, ensure_ascii=False) + "\n" + "\n[…]\n".join(excerpts))
    return "\n\n".join(sections)
