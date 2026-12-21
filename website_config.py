"""Website decisions are explicit. Unresolved product settings stay null."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from resources import StrictModel


class WebsiteSettings(StrictModel):
    local_testing: bool = True
    product_mode: bool = False
    trusted_hosts: tuple[str, ...] = ()
    session_days: int = Field(default=7, frozen=True)
    test_per_user_concurrency: int = Field(default=2, frozen=True)
    eventual_per_user_concurrency: int = Field(default=1, frozen=True)
    per_user_concurrency: Literal[1, 2] = 2
    retention_intent: str = Field(default="one_month", frozen=True)
    cleanup_enabled: bool = Field(default=False, frozen=True)
    password_min_length: int | None = Field(default=None, ge=1, le=1024)
    password_max_length: int | None = Field(default=None, ge=1, le=1024)
    code_digits: int | None = Field(default=None, ge=6, le=12)
    code_ttl_seconds: int | None = Field(default=None, gt=0)
    code_resend_seconds: int | None = Field(default=None, gt=0)
    code_max_attempts: int | None = Field(default=None, gt=0)
    reset_ttl_seconds: int | None = Field(default=None, gt=0)
    reset_revoke_all_sessions: bool | None = None
    password_change_revoke_all_sessions: bool | None = None
    # Read older local configuration without silently changing its meaning.
    password_change_revoke_other_sessions: bool | None = None
    auth_rate_limit_attempts: int | None = Field(default=None, gt=0)
    auth_rate_limit_seconds: int | None = Field(default=None, gt=0)
    local_test_policies: bool | None = None
    upload_file_bytes: int | None = Field(default=None, gt=0)
    # Explicit null disables the application character limit for local testing.
    run_input_chars: int | None = Field(default=120000, ge=1000)
    user_storage_bytes: int | None = Field(default=None, gt=0)
    website_global_concurrency: int | None = Field(default=None, gt=0)
    retention_scope: list[str] | None = None
    retention_clock: str | None = None
    smtp_host: str | None = None
    smtp_sender: str | None = None
    cloud_region: str | None = None
    cloud_disk_gb: int | None = Field(default=None, gt=0)
    object_storage: str | None = None
    public_domain: str | None = None

    @model_validator(mode="after")
    def validate_decisions(self):
        if self.product_mode and (not self.trusted_hosts or any(
                not host or any(c in host for c in "*/\\@, \r\n") for host in self.trusted_hosts)):
            raise ValueError("Product hosts must be exact explicitly configured names")
        if not self.local_testing and not self.product_mode:
            raise ValueError("Public deployment is pending configuration; this server is local-test only")
        if self.password_min_length and self.password_max_length and self.password_min_length > self.password_max_length:
            raise ValueError("Password minimum exceeds maximum")
        if self.session_days != 7 or self.test_per_user_concurrency != 2 or self.eventual_per_user_concurrency != 1:
            raise ValueError("Confirmed session/concurrency decisions must not be silently changed")
        if self.cleanup_enabled or self.retention_intent != "one_month":
            raise ValueError("Retention details are pending; automatic cleanup is disabled")
        if self.smtp_host is not None or self.smtp_sender is not None:
            raise ValueError("SMTP adapter is pending; this delivery captures local test mail only")
        return self

    @property
    def password_ready(self):
        return self.password_min_length is not None and self.password_max_length is not None

    @property
    def rate_ready(self):
        return self.auth_rate_limit_attempts is not None and self.auth_rate_limit_seconds is not None

    @property
    def code_ready(self):
        return all(getattr(self, name) is not None for name in (
            "code_digits", "code_ttl_seconds", "code_resend_seconds", "code_max_attempts"))

    def capabilities(self):
        return {"available": True, "localTesting": self.local_testing, "registration_mode": "first_account" if self.product_mode else "email_code",
            "features": {"login": self.rate_ready,
                "registration": self.password_ready and self.rate_ready and (self.product_mode or (self.code_ready and self.local_test_policies is True)),
                "password_reset": not self.product_mode and self.password_ready and self.rate_ready and self.reset_ttl_seconds is not None and self.reset_revoke_all_sessions is True,
                "profile": True, "sessions": True, "logout": True,
                "password_change": self.password_ready and self.rate_ready and self.password_change_revoke_all_sessions is True},
            "password": {"min_length": self.password_min_length, "max_length": self.password_max_length},
            "legal": {"terms_version": "local-test-v1" if self.local_test_policies else None,
                "privacy_version": "local-test-v1" if self.local_test_policies else None},
            "pending_configuration": [name for name in (
                "password_min_length", "password_max_length", "code_digits", "code_ttl_seconds", "code_resend_seconds",
                "code_max_attempts", "auth_rate_limit_attempts", "auth_rate_limit_seconds", "local_test_policies",
                "reset_ttl_seconds", "reset_revoke_all_sessions", "password_change_revoke_all_sessions")
                if getattr(self, name) is None and (not self.product_mode or name in {
                    "password_min_length", "password_max_length", "auth_rate_limit_attempts",
                    "auth_rate_limit_seconds", "password_change_revoke_all_sessions"})],
            "decisions": {"session_days": self.session_days, "per_user_concurrency": self.per_user_concurrency,
                "retention_intent": self.retention_intent, "cleanup_enabled": False,
                "upload_file_bytes": self.upload_file_bytes, "run_input_chars": self.run_input_chars, "user_storage_bytes": self.user_storage_bytes,
                "global_concurrency": self.website_global_concurrency, "retention_scope": self.retention_scope,
                "retention_clock": self.retention_clock}}


def load_website_settings(root: Path):
    return WebsiteSettings.model_validate_json((root / "website-settings.json").read_text(encoding="utf-8"))


def init_website_settings(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "website-settings.json"
    if not path.exists():
        with path.open("x", encoding="utf-8") as output:
            json.dump(WebsiteSettings().model_dump(), output, ensure_ascii=False, indent=2)
    return path


def local_origin(value: str):
    parsed = urlsplit(value)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.username or parsed.password or parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError("Local website origin must be a loopback HTTP origin")
    return value.rstrip("/")


def product_website_settings(*, hosts=("localhost", "127.0.0.1", "[::1]")):
    """Explicit fresh-install policy; never rewrites an existing installation."""
    return WebsiteSettings(local_testing=False, product_mode=True, trusted_hosts=tuple(hosts),
        password_min_length=12, password_max_length=128, auth_rate_limit_attempts=10,
        auth_rate_limit_seconds=60, password_change_revoke_all_sessions=True, per_user_concurrency=1)


def website_origin(value, settings):
    if not settings.product_mode:
        return local_origin(value)
    parsed = urlsplit(value)
    host = parsed.hostname
    try:
        parsed.port
    except ValueError:
        raise ValueError("Invalid website origin port") from None
    if (parsed.scheme not in {"http", "https"} or not host or parsed.username or parsed.password
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment
            or host not in {h.strip("[]") for h in settings.trusted_hosts}):
        raise ValueError("Configure an exact trusted website origin and host")
    if parsed.scheme != "https" and host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Remote website access requires HTTPS")
    return value.rstrip("/")
