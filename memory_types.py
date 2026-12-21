"""Contracts for tenant-scoped working, episodic and semantic memory."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from resources import StrictModel


class MemoryError(Exception):
    pass


class MemoryBudgetExceeded(MemoryError):
    pass


class MemoryRetrievalUnavailable(MemoryError):
    """SQL memory can remain writable while retrieval is not initialized."""


class MemoryDataIntegrityError(MemoryError):
    """A provider returned malformed vectors/scores, not a transient outage."""


class HistorySummarySourceError(ValueError):
    """A generated summary cited messages outside its supplied evidence."""


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class FrozenModel(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MemoryScope(FrozenModel):
    kind: Literal["user", "project", "task"] = "user"
    id: str = Field(default="", max_length=128)

    @model_validator(mode="after")
    def valid_scope(self):
        if (self.kind == "user") != (self.id == ""):
            raise ValueError("User scope has no ID; project/task scope requires an ID")
        return self

    @property
    def key(self) -> str:
        return digest([self.kind, self.id])


class MemoryRequirement(FrozenModel):
    """Approved exact fact selector, never a model's claim of sufficiency."""
    entity: str = Field(min_length=1, max_length=255)
    relation: str = Field(min_length=1, max_length=128)
    value: str | None = Field(default=None, min_length=1, max_length=4000)
    fact_id: str | None = Field(default=None, min_length=1, max_length=128)
    scope: MemoryScope | None = None

    @field_validator("entity", "relation", "value", "fact_id")
    @classmethod
    def nonblank(cls, value):
        if value is not None and not value.strip():
            raise ValueError("Memory requirement fields cannot be blank")
        return value.strip() if value is not None else None

    def matches(self, fact) -> bool:
        return (fact.entity == self.entity and fact.relation == self.relation
                and (self.value is None or fact.value == self.value)
                and (self.fact_id is None or fact.id == self.fact_id)
                and (self.scope is None or fact.scope == self.scope))


class TraceMessage(FrozenModel):
    id: str = Field(min_length=1, max_length=128)
    type: Literal["human", "ai", "tool", "observation"]
    content: str = Field(min_length=1)


class HistorySummary(FrozenModel):
    summary: str = Field(min_length=1, max_length=6000)
    source_ids: tuple[str, ...]
    user_corrections: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class FactCandidate(FrozenModel):
    entity: str = Field(min_length=1, max_length=255)
    relation: str = Field(min_length=1, max_length=128)
    value: str = Field(min_length=1, max_length=4000)
    confidence: float = Field(ge=0, le=1)
    source: Literal["user", "tool_result", "llm"]
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=16)
    kind: Literal["fact", "failure_cause", "remediation"] = "fact"

    @field_validator("entity", "relation", "value")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Fact fields cannot be blank")
        return value.strip()


class MemoryExtraction(FrozenModel):
    summary: str = Field(min_length=1, max_length=8000)
    facts: tuple[FactCandidate, ...] = Field(default=(), max_length=100)
    task_status: Literal["complete", "partial", "failed"]

    @field_validator("summary")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Summary cannot be blank")
        return value.strip()


class WorkingMemoryState(FrozenModel):
    task_id: str = Field(min_length=1, max_length=128)
    current_step: str = Field(default="", max_length=4000)
    variables: dict[str, Any] = Field(default_factory=dict)
    next_action: str = Field(default="", max_length=4000)
    status: Literal["running", "blocked", "complete", "failed"] = "running"
    revision: int = Field(default=0, ge=0)
    updated_at: datetime | None = None

    @field_validator("variables")
    @classmethod
    def json_variables(cls, value):
        # Copy into JSON data: callables, nonfinite floats and live objects never persist.
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))

    def to_task_context(self) -> str:
        return json.dumps({"task_id": self.task_id, "status": self.status,
                           "current_step": self.current_step, "next_action": self.next_action,
                           "variables": self.variables}, ensure_ascii=False, separators=(",", ":"))


class Episode(FrozenModel):
    id: str
    user_id: str
    task_id: str
    run_id: str
    scope: MemoryScope
    summary: str
    task_status: str
    created_at: datetime
    index_state: str
    verified_summary: str | None = None
    validation: dict[str, Any] = Field(default_factory=dict)
    forgotten: bool = False

    @property
    def index_text(self):
        return self.verified_summary or f"Historical run {self.task_id}/{self.run_id}; summary is unverified."


class MemoryFact(FrozenModel):
    id: str
    memory_id: str
    scope: MemoryScope
    entity: str
    relation: str
    value: str
    confidence: float
    source: str
    evidence: tuple[dict[str, str], ...]
    status: Literal["active", "superseded", "retracted", "expired"]
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    revision: int
    access_count: int
    positive_feedback_count: int
    negative_feedback_count: int
    validation_status: Literal["legacy", "unverified", "user_asserted", "evidence_verified"] = "legacy"
    provenance: dict[str, Any] = Field(default_factory=dict)
    supporting_sources: tuple[dict[str, Any], ...] = ()

    def rerank_text(self) -> str:
        # Query relevance sees content and applicability, not popularity counters.
        return f"Scope: {self.scope.kind}:{self.scope.id}\n{self.entity} {self.relation}: {self.value}"

    def prompt_reference(self, index):
        applicability = ""
        if self.provenance.get("occurrence"):
            applicability = f"; task={self.provenance.get('task_id')}; run={self.provenance.get('run_id')}"
        if self.provenance.get("origin"):
            applicability += f"; origin={self.provenance['origin']}"
        return (f"[F{index}] {self.entity} {self.relation}: {self.value} "
                f"(source={self.source}; validation={self.validation_status}; date={self.created_at.date()}; "
                f"scope={self.scope.kind}:{self.scope.id}{applicability})")


class RankedFact(FrozenModel):
    fact: MemoryFact
    relevance_score: float = Field(ge=0, le=1)
    importance_score: float = Field(ge=0, le=1)
    final_score: float = Field(ge=0, le=1)


class MemoryContext(FrozenModel):
    facts: tuple[RankedFact, ...] = ()
    episodes: tuple[Episode, ...] = ()
    text: str = ""
    token_count: int | None = None
    omitted_facts: int = 0
    budget_limited: bool = False
    pending_indexes: int = 0

    def to_prompt(self) -> str:
        return self.text


class MemoryFactReference(FrozenModel):
    id: str
    entity: str
    relation: str
    value: str
    source: str
    scope: MemoryScope
    evidence: tuple[dict[str, str], ...] = ()
    revision: int | None = Field(default=None, ge=1)
    validation_status: str = "legacy"
    provenance: dict[str, Any] = Field(default_factory=dict)
    supporting_sources: tuple[dict[str, Any], ...] = ()


class MemoryEpisodeReference(FrozenModel):
    id: str
    summary: str
    scope: MemoryScope


class MemoryReadReceipt(FrozenModel):
    status: Literal["skipped", "ready", "no_matches", "pending_index", "error"] = "skipped"
    facts: tuple[MemoryFactReference, ...] = ()
    episodes: tuple[MemoryEpisodeReference, ...] = ()
    pending_indexes: int = Field(default=0, ge=0)
    outcome: Literal["success", "empty", "disabled", "error"] | None = None
    disposition: Literal["normal", "unavailable", "paused", "retry_requested"] = "normal"
    attempts: int = Field(default=0, ge=0, le=3)
    operation_id: str | None = None
    error_code: str | None = None
    error_category: str | None = None
    error_message: str | None = None
    diagnostics: tuple[dict[str, str | int], ...] = ()
    required: bool = False
    missing_requirements: tuple[MemoryRequirement, ...] = ()


class MemoryWriteReceipt(FrozenModel):
    status: Literal["skipped", "pending_index", "ready", "failed", "unknown", "forgotten"] = "skipped"
    episode_id: str | None = None
    stored: bool | None = False
    scope: MemoryScope | None = None
    profile: str | None = None
    attempts: int = Field(default=0, ge=0)
    retryable: bool = False
    error_code: str | None = None
    working_state: Literal["skipped", "saved", "failed"] = "skipped"
    storage_status: Literal["saved", "failed", "unknown", "forgotten"] | None = None
    index_status: Literal["pending", "indexed", "failed", "delete_pending", "deleted", "unavailable"] | None = None
    validation_status: Literal["verified", "unverified", "mixed"] | None = None


class MemoryRunReceipt(FrozenModel):
    read: MemoryReadReceipt = Field(default_factory=MemoryReadReceipt)
    write: MemoryWriteReceipt = Field(default_factory=MemoryWriteReceipt)


class MemoryConfig(FrozenModel):
    episode_top_k: int = Field(default=10, ge=1, le=100)
    max_facts: int = Field(default=12, ge=1, le=100)
    max_candidate_facts: int = Field(default=1000, ge=1, le=10000)
    min_relevance: float = Field(default=0.1, ge=0, le=1)
    relevance_weight: float = Field(default=0.7, ge=0, le=1)
    confidence_weight: float = Field(default=0.4, ge=0, le=1)
    usage_weight: float = Field(default=0.2, ge=0, le=1)
    recency_weight: float = Field(default=0.2, ge=0, le=1)
    feedback_weight: float = Field(default=0.2, ge=0, le=1)
    usage_saturation: float = Field(default=100, gt=0)
    recency_lambda: float = Field(default=0.01, ge=0)
    feedback_retract_threshold: int = Field(default=3, ge=1)
    fact_ttl_days: int = Field(default=365, ge=1)
    min_confidence: float = Field(default=0.6, ge=0, le=1)
    max_context_chars: int = Field(default=8000, ge=1)
    max_context_tokens: int | None = Field(default=None, ge=1)
    max_trace_chars: int = Field(default=40000, ge=1)
    max_working_chars: int = Field(default=16000, ge=1)
    model_timeout_seconds: float = Field(default=60, gt=0)
    index_max_attempts: int = Field(default=5, ge=1, le=20)
    index_retry_seconds: float = Field(default=5, gt=0)
    index_retry_max_seconds: float = Field(default=300, gt=0)
    single_value_relations: frozenset[str] = frozenset({
        "current_status", "current_model", "current_threshold", "current_version",
        "preferred_language", "embedding_model",
    })

    @model_validator(mode="after")
    def weights(self):
        if not math.isclose(self.confidence_weight + self.usage_weight + self.recency_weight
                            + self.feedback_weight, 1.0, abs_tol=1e-9):
            raise ValueError("Importance weights must sum to one")
        return self


def importance_score(fact: MemoryFact, config: MemoryConfig, now: datetime) -> float:
    usage = min(1.0, math.log1p(fact.access_count) / math.log1p(config.usage_saturation))
    age = max(0.0, (utc(now) - utc(fact.created_at)).total_seconds() / 86400)
    recency = math.exp(-config.recency_lambda * age)
    feedback = (fact.positive_feedback_count + 1) / (
        fact.positive_feedback_count + fact.negative_feedback_count + 2)
    return (config.confidence_weight * fact.confidence + config.usage_weight * usage
            + config.recency_weight * recency + config.feedback_weight * feedback)
