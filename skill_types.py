"""Skill package contents and task-pinned activation, separate from callable Tools."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from agent_types import FrozenModel, PlanDraft
from resources import ArtifactReference


class SkillPackage(FrozenModel):
    name: str
    description: str
    instructions: str
    metadata: dict[str, str] = Field(default_factory=dict)
    compatibility: str = ""
    declared_tools: tuple[str, ...] = ()
    tool_refs: tuple[str, ...] = ()
    environment_ids: tuple[str, ...] = ()
    parameter_schema: dict[str, Any] | None = None
    plan_template: PlanDraft | None = None
    files: tuple[str, ...] = ()


class SkillActivation(FrozenModel):
    resource_id: str
    revision: int
    owner_id: str
    artifact: ArtifactReference
    package: SkillPackage
    tool_revisions: dict[str, int] = Field(default_factory=dict)

    def to_prompt(self) -> str:
        return (f"[skill:{self.resource_id}@{self.revision}] {self.package.name}\n"
                f"Compatibility: {self.package.compatibility}\n"
                f"Pinned tool IDs: {self.tool_revisions}\n"
                f"{self.package.instructions}")


class SkillReferenceSource(FrozenModel):
    skill_id: str
    revision: int = Field(ge=1)
    relative_path: str


class OperationSkillReference(FrozenModel):
    text: str
    source: SkillReferenceSource
