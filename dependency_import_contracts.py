"""Additive HTTP contracts for private, resumable dependency imports."""
from typing import Literal

from pydantic import Field

from api_contracts import DependencyPreparation
from resources import StrictModel


class DependencyImportRequest(StrictModel):
    filename: str = Field(min_length=1, max_length=256)
    total_bytes: int = Field(ge=1, description="Declared size, not an operator size ceiling")
    ecosystem: Literal["python", "r", "tool"]
    entrypoint: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    input_schema: dict | None = None


class DependencyImportConfirm(StrictModel):
    confirmed: Literal[True]
    import_ids: tuple[str, ...] = Field(default=(), description="Other uploaded packages to prepare in the same environment")


class ImportedPackage(StrictModel):
    ecosystem: Literal["python", "r", "tool"]
    name: str
    version: str
    filename: str
    sha256: str
    bytes: int


class DependencyImportView(StrictModel):
    id: str
    filename: str
    total_bytes: int
    received_bytes: int
    status: Literal["uploading", "uploaded", "preparing", "ready", "blocked"]
    packages: list[ImportedPackage] = Field(default_factory=list)
    progress: DependencyPreparation | None = None
    error: str | None = None
    resources: list[dict] = Field(default_factory=list)
