"""Storage wiring shared by API and operator tools; no inference or services on import."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qsl, urlsplit

from pydantic import Field, SecretStr, model_validator

from repository import ResourceRepository
from resources import StrictModel


class StorageSettings(StrictModel):
    profile: Literal["lite", "real"] = "lite"
    root: Path = Path(__file__).parent / "runtime" / "api-lite"
    database_url: SecretStr | None = None
    database_pool_size: int = Field(default=2, ge=1, le=100)
    database_max_overflow: int = Field(default=2, ge=0, le=100)
    database_pool_timeout: float = Field(default=30, gt=0)
    database_pool_recycle: int = Field(default=1800, ge=1)
    storage_root: Path | None = None
    execution_root: Path | None = None
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_timeout_seconds: int = Field(default=10, ge=1, le=300)
    qdrant_path: Path | None = None
    redis_broker_url: SecretStr | None = None

    @model_validator(mode="after")
    def valid_storage(self):
        validate_storage_settings(self)
        return self

    @classmethod
    def from_env(cls):
        values = {}
        for name in cls.model_fields:
            env = "BIOAGENT_API_ROOT" if name == "root" else "BIOAGENT_" + name.upper()
            if value := os.environ.get(env):
                values[name] = value
        return cls(**values)


def validate_storage_settings(settings):
    if settings.qdrant_url:
        url = urlsplit(settings.qdrant_url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password
                or url.query or url.fragment):
            raise ValueError("Qdrant URL must be HTTP(S); supply credentials separately")
        if settings.qdrant_path is not None:
            raise ValueError("Choose remote Qdrant URL or embedded path")
    elif settings.qdrant_api_key is not None:
        raise ValueError("Qdrant API key requires a remote URL")
    if settings.redis_broker_url:
        url = urlsplit(settings.redis_broker_url.get_secret_value())
        if url.scheme not in {"redis", "rediss"} or not url.hostname or url.fragment:
            raise ValueError("Broker URL must use redis:// or rediss://")
        if url.path.strip("/") and not url.path.strip("/").isdigit():
            raise ValueError("Redis broker database must be an integer")
        if parse_qsl(url.query):
            raise ValueError("Configure Redis broker options separately from its URL")
    paths = StoragePaths.from_settings(settings)
    roots = [paths.files, paths.execution, paths.qdrant] if not settings.qdrant_url else [paths.files, paths.execution]
    for i, path in enumerate(roots):
        for other in roots[i + 1:]:
            if path.is_relative_to(other) or other.is_relative_to(path):
                raise ValueError("File, execution and embedded Qdrant roots must be separate directories")


@dataclass(frozen=True)
class StoragePaths:
    files: Path
    execution: Path
    qdrant: Path

    @classmethod
    def from_settings(cls, settings):
        root = settings.root.resolve()
        return cls((settings.storage_root or root / "files").resolve(),
                   (settings.execution_root or root / "execution").resolve(),
                   (settings.qdrant_path or root / "qdrant").resolve())


def database_url(settings):
    if settings.database_url:
        return settings.database_url.get_secret_value()
    return f"sqlite+aiosqlite:///{(settings.root.resolve() / 'api.db').as_posix()}"


def open_repository(settings):
    return ResourceRepository(database_url(settings), pool_size=settings.database_pool_size,
                              max_overflow=settings.database_max_overflow,
                              pool_timeout=settings.database_pool_timeout,
                              pool_recycle=settings.database_pool_recycle,
                              sqlite_wal=settings.profile == "lite")


async def open_qdrant(settings):
    if settings.qdrant_url:
        from qdrant_client import AsyncQdrantClient

        return AsyncQdrantClient(url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
            timeout=settings.qdrant_timeout_seconds, check_compatibility=False)
    from memory_providers import LocalQdrantClient

    return await LocalQdrantClient.open(path=str(StoragePaths.from_settings(settings).qdrant))
