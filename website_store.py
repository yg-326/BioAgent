"""Independent website SQL tables; never changes the scientific schema baseline."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from pwdlib import PasswordHash
from sqlalchemy import JSON, Boolean, Float, Integer, String, delete, inspect, select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from website_config import WebsiteSettings


class WebsiteError(Exception):
    def __init__(self, status, code, retry_after=0):
        self.status, self.code, self.retry_after = status, code, retry_after
        super().__init__(code)


class WebsiteBase(DeclarativeBase):
    pass


class AccountRow(WebsiteBase):
    __tablename__ = "website_accounts"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True)
    nickname: Mapped[str] = mapped_column(String(40))
    password_hash: Mapped[str] = mapped_column(String(512))
    research_direction: Mapped[str] = mapped_column(String(160), default="")
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    email_verified: Mapped[bool] = mapped_column(Boolean, default=True)
    revision: Mapped[int] = mapped_column(Integer, default=1)
    terms_version: Mapped[str] = mapped_column(String(64))
    privacy_version: Mapped[str] = mapped_column(String(64))
    consented_at: Mapped[float] = mapped_column(Float)


class SessionRow(WebsiteBase):
    __tablename__ = "website_sessions"
    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    id: Mapped[str] = mapped_column(String(32), unique=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    created: Mapped[float] = mapped_column(Float)
    expires: Mapped[float] = mapped_column(Float)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)


class ChallengeRow(WebsiteBase):
    __tablename__ = "website_challenges"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    email: Mapped[str] = mapped_column(String(254))
    purpose: Mapped[str] = mapped_column(String(32))
    digest: Mapped[str] = mapped_column(String(64))
    created: Mapped[float] = mapped_column(Float)
    expires: Mapped[float] = mapped_column(Float)
    consumed: Mapped[bool] = mapped_column(Boolean, default=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0)


class RateRow(WebsiteBase):
    __tablename__ = "website_auth_rates"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    started: Mapped[float] = mapped_column(Float)
    attempts: Mapped[int] = mapped_column(Integer)


class TaskTitleRow(WebsiteBase):
    __tablename__ = "website_task_titles"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), index=True)
    task_id: Mapped[str] = mapped_column(String(128))
    title: Mapped[str] = mapped_column(String(80))


class ModelCredentialRow(WebsiteBase):
    __tablename__ = "website_model_credentials"
    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    encrypted_key: Mapped[str | None] = mapped_column(String(8192), nullable=True)
    revision: Mapped[int] = mapped_column(Integer)
    updated: Mapped[float] = mapped_column(Float)
    checked_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    checks: Mapped[dict | None] = mapped_column(JSON, nullable=True)


def digest(value: str):
    return hashlib.sha256(value.encode()).hexdigest()


def challenge_key(email, purpose):
    return digest(json.dumps([email, purpose]))


class WebsiteStore:
    def __init__(self, root: Path, settings: WebsiteSettings):
        self.root, self.settings = root.resolve(), settings
        self.engine = create_async_engine(f"sqlite+aiosqlite:///{(self.root / 'website.db').as_posix()}")
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)
        self.passwords = PasswordHash.recommended()
        self.hash_slots = asyncio.Semaphore(1)
        self.dummy_hash = None
        self.challenge_secret = None
        self.model_cipher = None

    async def initialize(self, *, create=False):
        secret = self.root / "website-secret.key"
        if create and not secret.exists():
            import os
            fd = os.open(secret, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as output:
                output.write(secrets.token_bytes(32))
        self.challenge_secret = secret.read_bytes()
        if len(self.challenge_secret) != 32:
            raise RuntimeError("Invalid website challenge secret")
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        model_secret = self.root / "website-model-secret.key"
        if create and not model_secret.exists():
            async with self.engine.connect() as connection:
                existing_tables = await connection.run_sync(lambda conn: set(inspect(conn).get_table_names()))
            if ModelCredentialRow.__tablename__ in existing_tables:
                async with self.sessions() as session:
                    if (await session.execute(select(ModelCredentialRow.user_id).where(ModelCredentialRow.encrypted_key.is_not(None)).limit(1))).first():
                        raise RuntimeError("Model encryption secret missing; restore the matching website-model-secret.key")
            import os
            fd = os.open(model_secret, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as output:
                output.write(AESGCM.generate_key(bit_length=256))
        model_key = model_secret.read_bytes()
        if len(model_key) != 32:
            raise RuntimeError("Invalid website model encryption secret")
        self.model_cipher = AESGCM(model_key)
        if create:
            async with self.engine.begin() as connection:
                await connection.run_sync(WebsiteBase.metadata.create_all)
        async with self.engine.connect() as connection:
            names = await connection.run_sync(lambda conn: set(inspect(conn).get_table_names()))
        if not set(WebsiteBase.metadata.tables) <= names:
            raise RuntimeError("Website schema missing; run website_server init-local")
        self.dummy_hash = await self.hash_password(secrets.token_urlsafe(32))

    async def close(self):
        await self.engine.dispose()

    @staticmethod
    def model_status(row):
        from datetime import UTC, datetime

        from model_defaults import DEFAULT_API_BASE, DEFAULT_AUXILIARY_MODEL, DEFAULT_MAIN_MODEL
        configuration = (row.checks or {}).get("_configuration", {}) if row else {}
        models = {"main": configuration.get("model", DEFAULT_MAIN_MODEL),
                  "auxiliary": configuration.get("model", DEFAULT_AUXILIARY_MODEL)}
        checked = bool(row and isinstance(row.checks, dict) and row.checks.get("_models") == models
                       and all(role in row.checks for role in models))
        return {"configured": bool(row and row.encrypted_key), "revision": row.revision if row else 0,
            "provider": "OpenAI-compatible" if configuration else "DeepSeek",
            "base_url": configuration.get("base_url", DEFAULT_API_BASE),
            "models": models,
            "checked_at": datetime.fromtimestamp(row.checked_at, UTC).isoformat() if checked and row.checked_at else None,
            "checks": {role: row.checks[role] for role in models} if checked else None}

    async def model_configuration(self, user_id):
        async with self.sessions() as session:
            return self.model_status(await session.get(ModelCredentialRow, user_id))

    async def save_model_key(self, user_id, key, expected_revision, *, base_url=None, model=None):
        configuration = {}
        if base_url is not None or model is not None:
            from model_endpoint import validate_endpoint
            base_url, model = validate_endpoint(base_url, model)
            configuration = {"base_url": base_url, "model": model}
        nonce = secrets.token_bytes(12)
        aad = ("bioagent-model-key-v1\0" + user_id).encode()
        encrypted = base64.urlsafe_b64encode(nonce + self.model_cipher.encrypt(nonce, key.encode(), aad)).decode()
        async with self.transaction() as session:
            row = await session.get(ModelCredentialRow, user_id)
            if (row.revision if row else 0) != expected_revision:
                raise WebsiteError(409, "model_configuration_changed")
            if row is None:
                row = ModelCredentialRow(user_id=user_id, revision=0)
                session.add(row)
            row.encrypted_key, row.revision, row.updated = encrypted, row.revision + 1, time.time()
            row.checked_at, row.checks = None, {"_configuration": configuration} if configuration else None
            return self.model_status(row)

    async def delete_model_key(self, user_id, expected_revision):
        async with self.transaction() as session:
            row = await session.get(ModelCredentialRow, user_id)
            if (row.revision if row else 0) != expected_revision:
                raise WebsiteError(409, "model_configuration_changed")
            if row:
                row.encrypted_key, row.revision, row.updated = None, row.revision + 1, time.time()
                row.checked_at, row.checks = None, None
            return self.model_status(row)

    async def read_model_key(self, user_id):
        async with self.sessions() as session:
            row = await session.get(ModelCredentialRow, user_id)
            if row is None or row.encrypted_key is None:
                raise WebsiteError(409, "model_api_not_configured")
            try:
                data = base64.urlsafe_b64decode(row.encrypted_key)
                key = self.model_cipher.decrypt(data[:12], data[12:], ("bioagent-model-key-v1\0" + user_id).encode()).decode()
            except Exception:
                raise WebsiteError(503, "model_credentials_unavailable") from None
            return row.revision, key

    async def read_model_configuration(self, user_id):
        # Read key and endpoint metadata from one SQLite snapshot; revision pins client reuse.
        async with self.sessions() as session:
            row = await session.get(ModelCredentialRow, user_id)
            if row is None or row.encrypted_key is None:
                raise WebsiteError(409, "model_api_not_configured")
            try:
                data = base64.urlsafe_b64decode(row.encrypted_key)
                key = self.model_cipher.decrypt(data[:12], data[12:], ("bioagent-model-key-v1\0" + user_id).encode()).decode()
            except Exception:
                raise WebsiteError(503, "model_credentials_unavailable") from None
            return row.revision, key, dict((row.checks or {}).get("_configuration", {}))

    async def record_model_check(self, user_id, expected_revision, checks):
        async with self.transaction() as session:
            row = await session.get(ModelCredentialRow, user_id)
            if row is None or row.revision != expected_revision or row.encrypted_key is None:
                raise WebsiteError(409, "model_configuration_changed")
            row.checked_at, row.checks = time.time(), {**checks, "_models": self.model_status(row)["models"],
                "_configuration": (row.checks or {}).get("_configuration", {})}
            return self.model_status(row)

    def code_digest(self, key, code):
        return hmac.new(self.challenge_secret, (key + code).encode(), hashlib.sha256).hexdigest()

    @asynccontextmanager
    async def transaction(self):
        async with self.sessions() as session:
            from sqlalchemy import text
            await session.execute(text("BEGIN IMMEDIATE"))
            try:
                yield session
                await session.commit()
            except BaseException:
                await session.rollback()
                raise

    async def hash_password(self, password):
        async with self.hash_slots:
            return await asyncio.to_thread(self.passwords.hash, password)

    async def verify_password(self, password, encoded):
        async with self.hash_slots:
            return await asyncio.to_thread(self.passwords.verify, password, encoded)

    def check_password(self, password):
        cfg = self.settings
        if not cfg.password_ready:
            raise WebsiteError(503, "account_configuration_pending")
        if not cfg.password_min_length <= len(password) <= cfg.password_max_length:
            raise WebsiteError(422, "weak_password")

    async def rate(self, operation, identity, now=None):
        cfg = self.settings
        if not cfg.rate_ready:
            raise WebsiteError(503, "account_configuration_pending")
        now = time.time() if now is None else now
        key = digest(json.dumps([operation, identity]))
        async with self.transaction() as session:
            row = await session.get(RateRow, key)
            if row is None:
                session.add(RateRow(key=key, started=now, attempts=1))
            elif now - row.started >= cfg.auth_rate_limit_seconds:
                row.started, row.attempts = now, 1
            elif row.attempts >= cfg.auth_rate_limit_attempts:
                raise WebsiteError(429, "rate_limited", max(1, int(row.started + cfg.auth_rate_limit_seconds - now + 1)))
            else:
                row.attempts += 1

    async def identity(self, token, *, now=None):
        if not token or len(token) > 128:
            return None
        async with self.sessions() as session:
            row = await session.get(SessionRow, digest(token))
            now = time.time() if now is None else now
            if row is None or row.revoked or row.expires <= now:
                return None
            user = await session.get(AccountRow, row.user_id)
            if user is None or not user.active:
                return None
            return user, row

    @staticmethod
    def new_session(session, user_id, now):
        token = secrets.token_urlsafe(32)
        session.add(SessionRow(digest=digest(token), id=uuid4().hex, user_id=user_id,
            created=now, expires=now + 7 * 86400, revoked=False))
        return token

    async def first_account_available(self):
        async with self.sessions() as session:
            return not bool((await session.execute(select(AccountRow.id).limit(1))).first())

    async def create_first_account(self, email, nickname, password):
        """One-time bootstrap under the same SQLite writer lock as normal auth."""
        if not self.settings.product_mode:
            raise WebsiteError(403, "registration_unavailable")
        self.check_password(password)
        encoded = await self.hash_password(password)
        async with self.transaction() as session:
            if (await session.execute(select(AccountRow.id).limit(1))).first():
                raise WebsiteError(409, "registration_unavailable")
            now, user_id = time.time(), "web-" + uuid4().hex
            session.add(AccountRow(id=user_id, email=email, nickname=nickname, password_hash=encoded,
                research_direction="", active=True, email_verified=False, revision=1,
                terms_version="self-hosted-bootstrap-v1", privacy_version="self-hosted-bootstrap-v1", consented_at=now))
            return self.new_session(session, user_id, now)

    async def send_code(self, email):
        cfg = self.settings
        if not cfg.capabilities()["features"]["registration"]:
            raise WebsiteError(503, "account_configuration_pending")
        code = "".join(secrets.choice("0123456789") for _ in range(cfg.code_digits))
        now, key = time.time(), challenge_key(email, "registration")
        async with self.transaction() as session:
            row = await session.get(ChallengeRow, key)
            if row and now - row.created < cfg.code_resend_seconds:
                raise WebsiteError(429, "rate_limited", max(1, int(row.created + cfg.code_resend_seconds - now + 1)))
            values = dict(email=email, purpose="registration", digest=self.code_digest(key, code), created=now,
                expires=now + cfg.code_ttl_seconds, consumed=False, attempts=0)
            if row:
                for name, value in values.items():
                    setattr(row, name, value)
            else:
                session.add(ChallengeRow(key=key, **values))
        try:
            await self.deliver(email, "registration", code=code)
        except Exception:
            async with self.transaction() as session:
                await session.execute(delete(ChallengeRow).where(ChallengeRow.key == key, ChallengeRow.digest == self.code_digest(key, code)))
            raise WebsiteError(503, "mail_unavailable") from None
        return {"accepted": True, "retry_after_seconds": cfg.code_resend_seconds}

    async def deliver(self, email, purpose, **content):
        # Local capture only: SMTP provider and credentials are still undecided.
        directory = self.root / "test-mail"
        await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
        def write():
            path = directory / f"{time.time_ns()}-{uuid4().hex}.json"
            import os
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as output:
                json.dump({"local_test_only": True, "to": email, "purpose": purpose, **content}, output, ensure_ascii=False)
        await asyncio.to_thread(write)

    async def register(self, email, nickname, code, password):
        self.check_password(password)
        encoded = await self.hash_password(password)
        now, key, error = time.time(), challenge_key(email, "registration"), None
        async with self.transaction() as session:
            row = await session.get(ChallengeRow, key)
            if row is None or row.consumed or row.attempts >= self.settings.code_max_attempts:
                error = WebsiteError(422, "invalid_code")
            elif row.expires <= now:
                error = WebsiteError(422, "expired_code")
            elif not hmac.compare_digest(row.digest, self.code_digest(key, code)):
                row.attempts += 1
                error = WebsiteError(422, "invalid_code")
            elif (await session.execute(select(AccountRow.id).where(AccountRow.email == email))).first():
                error = WebsiteError(409, "registration_unavailable")
            else:
                row.consumed = True
                user_id = "web-" + uuid4().hex
                session.add(AccountRow(id=user_id, email=email, nickname=nickname, password_hash=encoded,
                    research_direction="", active=True, email_verified=True, revision=1,
                    terms_version="local-test-v1", privacy_version="local-test-v1", consented_at=now))
                token = self.new_session(session, user_id, now)
        if error:
            raise error
        return token

    async def login(self, email, password):
        async with self.sessions() as session:
            row = (await session.execute(select(AccountRow).where(AccountRow.email == email))).scalar_one_or_none()
        valid = await self.verify_password(password, row.password_hash if row else self.dummy_hash)
        if not row or not valid or not row.active:
            raise WebsiteError(401, "invalid_credentials")
        async with self.transaction() as session:
            current = await session.get(AccountRow, row.id)
            if not current or not current.active or current.password_hash != row.password_hash:
                raise WebsiteError(401, "invalid_credentials")
            return self.new_session(session, row.id, time.time())

    async def forgot(self, email, origin):
        cfg = self.settings
        if not cfg.capabilities()["features"]["password_reset"]:
            raise WebsiteError(503, "account_configuration_pending")
        token, now = secrets.token_urlsafe(32), time.time()
        async with self.transaction() as session:
            user = (await session.execute(select(AccountRow).where(AccountRow.email == email, AccountRow.active.is_(True)))).scalar_one_or_none()
            if user:
                await session.execute(update(ChallengeRow).where(ChallengeRow.email == email, ChallengeRow.purpose == "reset").values(consumed=True))
                session.add(ChallengeRow(key=digest(token), email=email, purpose="reset", digest=digest(token),
                    created=now, expires=now + cfg.reset_ttl_seconds, consumed=False, attempts=0))
        await self.deliver(email, "password_reset", reset_url=origin + "/reset-password#token=" + token)
        return {"accepted": True}

    async def reset(self, token, password):
        self.check_password(password)
        encoded, now = await self.hash_password(password), time.time()
        async with self.transaction() as session:
            row = await session.get(ChallengeRow, digest(token))
            if not row or row.purpose != "reset" or row.consumed or row.expires <= now:
                raise WebsiteError(422, "invalid_reset_token")
            user = (await session.execute(select(AccountRow).where(AccountRow.email == row.email, AccountRow.active.is_(True)))).scalar_one_or_none()
            if not user:
                raise WebsiteError(422, "invalid_reset_token")
            row.consumed = True
            user.password_hash = encoded
            await session.execute(update(ChallengeRow).where(ChallengeRow.email == user.email,
                ChallengeRow.purpose == "reset").values(consumed=True))
            if self.settings.reset_revoke_all_sessions:
                await session.execute(update(SessionRow).where(SessionRow.user_id == user.id).values(revoked=True))
        return {"changed": True}
