"""Explicit background execution settings; importing does not connect to Redis."""

from __future__ import annotations

import os
from urllib.parse import urlsplit

from pydantic import ConfigDict, Field, SecretStr, model_validator

from resources import StrictModel

TASK_NAME = "bioagent.execute"


class BackgroundSettings(StrictModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    broker_url: SecretStr
    queue: str = Field(default="compute", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    concurrency: int = Field(default=1, ge=1, le=16)
    poll_seconds: float = Field(default=0.2, gt=0, le=5)
    lease_seconds: float = Field(default=30, ge=1)
    queue_timeout_seconds: float = Field(default=600, gt=0)
    max_execution_seconds: float = Field(default=300, gt=0)
    cleanup_seconds: float = Field(default=5, gt=0, le=8)
    publish_timeout_seconds: float = Field(default=5, gt=0, le=30)
    visibility_timeout_seconds: int = Field(default=3600, ge=1)

    @model_validator(mode="after")
    def valid_limits(self):
        url = urlsplit(self.broker_url.get_secret_value())
        if url.scheme not in {"redis", "rediss"} or not url.hostname or url.query or url.fragment:
            raise ValueError("Background broker must be a redis:// or rediss:// URL")
        if url.path.strip("/") and not url.path.strip("/").isdigit():
            raise ValueError("Redis database must be an integer")
        if self.poll_seconds > self.lease_seconds / 3:
            raise ValueError("Polling must fit within one third of the worker lease")
        if self.cleanup_seconds >= self.lease_seconds / 2:
            raise ValueError("Cleanup must fit within half of the worker lease")
        if self.visibility_timeout_seconds <= self.max_execution_seconds + self.cleanup_seconds + 60:
            raise ValueError("Redis visibility timeout must exceed execution and cleanup limits")
        return self

    @classmethod
    def from_env(cls, *, broker_url=None):
        values = {name: os.environ["BIOAGENT_BACKGROUND_" + name.upper()]
                  for name in cls.model_fields if "BIOAGENT_BACKGROUND_" + name.upper() in os.environ}
        if "broker_url" not in values:
            if broker_url is not None:
                values["broker_url"] = broker_url
            elif url := os.environ.get("BIOAGENT_REDIS_BROKER_URL"):
                values["broker_url"] = url
        return cls(**values)
