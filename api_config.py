"""Explicit, lightweight HTTP service configuration; importing starts nothing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator

from resources import StrictModel, UserContext
from storage_config import StorageSettings


class MemoryModelsConfig(StrictModel):
    """Operator-selected local weights; loading never downloads model files."""

    load_retrieval_models: bool = False
    embedding_path: Path | None = None
    reranker_path: Path | None = None
    embedding_model_id: str = Field(default="BAAI/bge-m3", min_length=1, max_length=200)


class LocalDockerTestLimits(StrictModel):
    max_generations: int | None = Field(default=None, ge=1, le=200)
    max_executions: int | None = Field(default=None, ge=1, le=150)
    max_model_calls: int | None = Field(default=None, ge=1, le=1000)
    run_timeout_seconds: float = Field(default=10800, gt=0, allow_inf_nan=False)
    model_timeout_seconds: float = Field(default=300, gt=0, le=3600)
    rag_max_source_chars: int | None = Field(default=None, ge=1)
    rag_max_context_chars: int | None = Field(default=None, ge=1)
    memory_max_context_chars: int = Field(default=32000, ge=1)
    memory_max_working_chars: int = Field(default=16000, ge=1)

    def run_defaults(self):
        return self.model_dump(include={"max_generations", "max_executions", "max_model_calls",
                                        "run_timeout_seconds", "model_timeout_seconds"})


class APISettings(StorageSettings):
    budget_extension_run_keys: frozenset[str] = Field(default_factory=frozenset, exclude=True, repr=False)
    local_limits_enabled: bool = True
    local_docker_test_limits: LocalDockerTestLimits | None = None
    account_model_credentials: bool = Field(default=False, repr=False, exclude=True)
    api_keys: dict[str, UserContext] = Field(default_factory=dict, repr=False, exclude=True)
    create_tables: bool | None = None
    max_file_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    max_body_bytes: int = Field(default=3 * 1024 * 1024, ge=1024)
    max_active_runs: int = Field(default=1, ge=1, le=16)
    max_queued_runs: int = Field(default=4, ge=0, le=100)
    max_model_calls: int = Field(default=80, ge=1, le=1000)
    max_run_seconds: float = Field(default=1800, gt=0)
    max_execution_seconds: float = Field(default=300, gt=0)
    default_run_input_chars: int | None = Field(default=120000, ge=1000)
    enable_local_mcp: bool = True
    enable_external_discovery: bool = False
    enable_bundled_bio_tools: bool = True
    enable_bundled_protocols: bool = True
    # Remote hosts must be explicitly configured by the operator, never by a request.
    allowed_mcp_hosts: set[str] = Field(default_factory=lambda: {"127.0.0.1", "localhost", "::1"})
    allowed_mcp_networks: tuple[str, ...] = ('127.0.0.0/8', '::1/128')
    mcp_credentials_file: Path | None = Field(default=None, repr=False, exclude=True)
    embedding_path: Path | None = None
    reranker_path: Path | None = None
    load_retrieval_models: bool = False
    embedding_model_id: str = Field(default="BAAI/bge-m3", min_length=1, max_length=200)
    memory_config: Path | None = Field(default=None, repr=False, exclude=True)
    know_how_dir: Path | None = None
    control_poll_seconds: float = Field(default=0.2, gt=0, le=10)
    control_lease_seconds: float = Field(default=30, ge=1, le=300)
    cancel_wait_seconds: float = Field(default=2, ge=0, le=30)
    docs_enabled: bool | None = None
    allowed_hosts: list[str] = Field(default_factory=lambda: ["*"])
    accel_downloads: bool = False
    sse_heartbeat_seconds: float = Field(default=10, ge=0.05, le=60)
    local_model_concurrency: int = Field(default=2, ge=1, le=64)
    local_model_queue: int = Field(default=8, ge=0, le=1000)
    quota_mode: Literal["local", "redis"] = "local"
    quota_redis_url: SecretStr | None = None
    quota_namespace: str = Field(default="bioagent", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    quota_lease_seconds: float = Field(default=30, ge=3, le=300)
    quota_wait_seconds: float = Field(default=30, gt=0, le=300)
    global_active_runs: int = Field(default=4, ge=1, le=10000)
    per_user_active_runs: int = Field(default=2, ge=1, le=1000)
    global_model_concurrency: int = Field(default=4, ge=1, le=10000)
    model_service_url: str | None = None
    model_service_token: SecretStr | None = None
    model_service_timeout: float = Field(default=60, gt=0, le=600)
    model_service_startup_seconds: float = Field(default=60, ge=0, le=600)
    model_service_retry_seconds: float = Field(default=1, gt=0, le=30)


    @model_validator(mode="before")
    @classmethod
    def local_memory_models(cls, values):
        if isinstance(values, dict) and values.get("memory_config") is not None:
            configured = MemoryModelsConfig.model_validate_json(Path(values["memory_config"]).read_text(encoding="utf-8"))
            # Explicit constructor/environment settings override the file.
            return {**configured.model_dump(exclude_none=True), **values}
        return values

    @model_validator(mode="after")
    def valid_service(self):
        if self.local_docker_test_limits is not None and (
            self.profile != "real" or not self.local_limits_enabled or self.quota_mode != "local"
            or self.redis_broker_url is not None or not set(self.allowed_hosts) <= {"127.0.0.1", "localhost", "::1", "testserver"}
        ):
            raise ValueError("Local Docker test limits require the private loopback Docker profile")
        if not self.local_limits_enabled:
            raise ValueError('Formal analysis requires resource limits')
        if self.docs_enabled is None:
            self.docs_enabled = self.profile == "lite"
        if not self.allowed_hosts or any(not host.strip() for host in self.allowed_hosts):
            raise ValueError("Configure at least one allowed host")
        if self.quota_mode == "redis":
            source = self.quota_redis_url or self.redis_broker_url
            if source is None:
                raise ValueError("Redis admission requires BIOAGENT_QUOTA_REDIS_URL or a broker URL")
            parsed = urlsplit(source.get_secret_value())
            if parsed.scheme not in {"redis", "rediss"} or not parsed.hostname or parsed.query or parsed.fragment:
                raise ValueError("Invalid admission Redis URL")
        if self.model_service_url:
            parsed = urlsplit(self.model_service_url)
            if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password
                    or parsed.query or parsed.fragment or parsed.path not in {"", "/"}):
                raise ValueError("Model service URL must be an HTTP(S) origin without credentials")
            if self.model_service_token is None or len(self.model_service_token.get_secret_value()) < 24:
                raise ValueError("Shared inference requires a service token of at least 24 characters")
            if self.load_retrieval_models:
                raise ValueError("Choose remote inference or API-local weight loading")
        if self.create_tables is None:
            self.create_tables = self.profile == "lite"
        if not self.api_keys:
            raise ValueError("Configure API keys, or run: python -m api_server init-local")
        identities = {}
        for token, context in self.api_keys.items():
            if len(token) < 24 or any(char.isspace() for char in token):
                raise ValueError("API tokens must contain at least 24 non-whitespace characters")
            prior = identities.setdefault(context.user_id, context.is_system_admin)
            if prior != context.is_system_admin:
                raise ValueError("One user cannot have inconsistent administrator roles")
        if self.max_body_bytes < self.max_file_bytes:
            raise ValueError("Request body limit must cover the file size limit")
        if self.control_poll_seconds > self.control_lease_seconds / 3:
            raise ValueError("Control polling must fit within one third of the dispatch lease TTL")
        if self.profile == "real" and self.enable_local_mcp:
            self.enable_local_mcp = False
        return self

    @classmethod
    def mcp_settings_from_env(cls):
        hosts = os.environ.get("BIOAGENT_MCP_HOSTS")
        networks = os.environ.get("BIOAGENT_MCP_NETWORKS")
        credentials = os.environ.get("BIOAGENT_MCP_CREDENTIALS_FILE")
        return dict(
            allowed_mcp_hosts={host.strip().lower() for host in hosts.split(",") if host.strip()}
                if hosts else cls.model_fields['allowed_mcp_hosts'].get_default(call_default_factory=True),
            allowed_mcp_networks=tuple(value.strip() for value in networks.split(',') if value.strip())
                if networks else cls.model_fields['allowed_mcp_networks'].default,
            mcp_credentials_file=Path(credentials) if credentials else None,
        )

    @classmethod
    def from_env(cls, *, local_docker_test_limits: LocalDockerTestLimits | None = None):
        profile = os.environ.get("BIOAGENT_PROFILE", "lite")
        root = Path(os.environ.get("BIOAGENT_API_ROOT", str(cls.model_fields["root"].default))).resolve()
        raw = os.environ.get("BIOAGENT_API_KEYS")
        key_file = Path(os.environ.get("BIOAGENT_API_KEYS_FILE", str(root / "api-keys.json")))
        keys = json.loads(raw) if raw else json.loads(key_file.read_text(encoding="utf-8")) if key_file.is_file() else {}
        values = dict(profile=profile, root=root, api_keys=keys,
                      local_docker_test_limits=local_docker_test_limits,
                      create_tables=os.environ.get("BIOAGENT_INIT_DB", "1" if profile == "lite" else "0") == "1")
        if url := os.environ.get("BIOAGENT_DATABASE_URL"):
            values["database_url"] = url
        for name in ("qdrant_url", "qdrant_api_key", "redis_broker_url"):
            if value := os.environ.get("BIOAGENT_" + name.upper()):
                values[name] = value
        for name in ("database_pool_size", "database_max_overflow", "database_pool_timeout",
                     "database_pool_recycle", "qdrant_timeout_seconds"):
            if value := os.environ.get("BIOAGENT_" + name.upper()):
                values[name] = value
        values.update(cls.mcp_settings_from_env())
        for name in ("embedding_path", "reranker_path", "know_how_dir", "storage_root", "execution_root", "qdrant_path",
                     "memory_config"):
            if value := os.environ.get("BIOAGENT_" + name.upper()):
                values[name] = Path(value)
        if "embedding_path" not in values and (value := os.environ.get("BIOAGENT_BGE_MODEL_DIR")):
            values["embedding_path"] = Path(value)
        if value := os.environ.get("BIOAGENT_EMBEDDING_MODEL_ID"):
            values["embedding_model_id"] = value
        if "reranker_path" not in values and (value := os.environ.get("BIOAGENT_RERANKER_MODEL_DIR")):
            values["reranker_path"] = Path(value)
        if (value := os.environ.get("BIOAGENT_LOAD_RETRIEVAL")) is not None:
            values["load_retrieval_models"] = value == "1"
        for name in ("control_poll_seconds", "control_lease_seconds", "cancel_wait_seconds"):
            if value := os.environ.get("BIOAGENT_" + name.upper()):
                values[name] = float(value)
        for name in ("local_model_concurrency", "local_model_queue", "quota_mode", "quota_redis_url",
                     "quota_namespace", "quota_lease_seconds", "quota_wait_seconds", "global_active_runs",
                     "per_user_active_runs", "global_model_concurrency", "model_service_url", "model_service_token",
                     "model_service_timeout", "model_service_startup_seconds", "model_service_retry_seconds",
                     "max_active_runs", "max_queued_runs", "max_file_bytes", "max_body_bytes",
                     "max_model_calls", "max_run_seconds", "max_execution_seconds",
                     "sse_heartbeat_seconds"):
            if value := os.environ.get("BIOAGENT_" + name.upper()):
                values[name] = value
        for name in ("docs_enabled", "accel_downloads", "enable_bundled_bio_tools", "enable_bundled_protocols", "enable_external_discovery"):
            if (value := os.environ.get("BIOAGENT_" + name.upper())) is not None:
                if value.lower() not in {"0", "1", "true", "false"}:
                    raise ValueError(name + " must be 0/1 or true/false")
                values[name] = value.lower() in {"1", "true"}
        if value := os.environ.get("BIOAGENT_ALLOWED_HOSTS"):
            values["allowed_hosts"] = [host.strip() for host in value.split(",")]
        return cls(**values)
