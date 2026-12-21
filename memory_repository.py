"""Async SQL authority for memory. New tables, explicit DDL, per-operation sessions."""

from __future__ import annotations

from datetime import datetime, timedelta
from uuid import uuid4

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    case,
    or_,
    select,
    update,
)
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from memory_types import (
    Episode,
    MemoryBudgetExceeded,
    MemoryConfig,
    MemoryDataIntegrityError,
    MemoryError,
    MemoryExtraction,
    MemoryFact,
    MemoryScope,
    WorkingMemoryState,
    digest,
    utc,
)
from repository import identifier_type, utcnow
from resources import ConcurrentUpdate, ResourceNotFound, UserContext


class MemoryBase(DeclarativeBase):
    pass


class WorkingRow(MemoryBase):
    __tablename__ = "bioagent_working_memory"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(identifier_type(128), index=True)
    task_id: Mapped[str] = mapped_column(identifier_type(128))
    revision: Mapped[int] = mapped_column(Integer)
    payload: Mapped[dict] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(DateTime)
    deleted: Mapped[int] = mapped_column(Integer, default=0)


class EpisodeRow(MemoryBase):
    __tablename__ = "bioagent_memory"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    write_key: Mapped[str] = mapped_column(String(64), unique=True)
    payload_digest: Mapped[str] = mapped_column(String(64))
    input_digest: Mapped[str] = mapped_column(String(64))
    user_id: Mapped[str] = mapped_column(identifier_type(128), index=True)
    task_id: Mapped[str] = mapped_column(identifier_type(128))
    run_id: Mapped[str] = mapped_column(identifier_type(128))
    scope_key: Mapped[str] = mapped_column(String(64), index=True)
    scope: Mapped[dict] = mapped_column(JSON)
    summary: Mapped[str] = mapped_column(Text)
    task_status: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime)
    index_state: Mapped[str] = mapped_column(String(16), index=True)
    index_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    validation: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    __table_args__ = (Index("ix_memory_owner_scope_date", "user_id", "scope_key", "created_at"),)


class FactHeadRow(MemoryBase):
    """One transaction lock per owner/scope/entity/relation across episodes."""
    __tablename__ = "bioagent_memory_fact_heads"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, default=0)


class FactRow(MemoryBase):
    __tablename__ = "bioagent_memory_facts"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    memory_id: Mapped[str] = mapped_column(ForeignKey(EpisodeRow.id), index=True)
    user_id: Mapped[str] = mapped_column(identifier_type(128), index=True)
    scope_key: Mapped[str] = mapped_column(String(64), index=True)
    scope: Mapped[dict] = mapped_column(JSON)
    head_key: Mapped[str] = mapped_column(ForeignKey(FactHeadRow.key), index=True)
    entity: Mapped[str] = mapped_column(String(255))
    relation: Mapped[str] = mapped_column(String(128))
    value: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16))
    evidence: Mapped[list] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    updated_at: Mapped[datetime] = mapped_column(DateTime)
    expires_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    revision: Mapped[int] = mapped_column(Integer, default=1)
    access_count: Mapped[int] = mapped_column(Integer, default=0)
    positive_feedback_count: Mapped[int] = mapped_column(Integer, default=0)
    negative_feedback_count: Mapped[int] = mapped_column(Integer, default=0)
    validation: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class FactLinkRow(MemoryBase):
    """Repeated evidence links to a canonical fact instead of duplicating that fact."""
    __tablename__ = "bioagent_memory_fact_links"
    memory_id: Mapped[str] = mapped_column(ForeignKey(EpisodeRow.id), primary_key=True)
    fact_id: Mapped[str] = mapped_column(ForeignKey(FactRow.id), primary_key=True)
    evidence: Mapped[list] = mapped_column(JSON)


class EventRow(MemoryBase):
    """Idempotency ledger for usage and feedback; retries cannot inflate counters."""
    __tablename__ = "bioagent_memory_events"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    payload_digest: Mapped[str] = mapped_column(String(64))
    audit: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class MemoryIndexRow(MemoryBase):
    """Durable compensation ledger, scoped to an owner, episode and vector profile."""
    __tablename__ = "bioagent_memory_indexes"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    memory_id: Mapped[str] = mapped_column(ForeignKey(EpisodeRow.id), index=True)
    user_id: Mapped[str] = mapped_column(identifier_type(128), index=True)
    profile: Mapped[str] = mapped_column(String(64), index=True)
    state: Mapped[str] = mapped_column(String(16))
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    retry_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(128), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime)


def episode_record(row: EpisodeRow) -> Episode:
    if MemoryScope.model_validate(row.scope).key != row.scope_key:
        raise MemoryDataIntegrityError("Episode SQL scope metadata is inconsistent")
    return Episode(id=row.id, user_id=row.user_id, task_id=row.task_id, run_id=row.run_id,
                   scope=MemoryScope.model_validate(row.scope), summary=row.summary,
                   task_status=row.task_status, created_at=utc(row.created_at), index_state=row.index_state,
                   verified_summary=(row.validation or {}).get("summary"), validation=row.validation or {},
                   forgotten=row.deleted_at is not None)


def fact_record(row: FactRow) -> MemoryFact:
    if MemoryScope.model_validate(row.scope).key != row.scope_key:
        raise MemoryDataIntegrityError("Fact SQL scope metadata is inconsistent")
    return MemoryFact(**{name: getattr(row, name) for name in MemoryFact.model_fields
                         if name not in {"scope", "created_at", "updated_at", "expires_at"}
                         and hasattr(row, name)},
                      scope=MemoryScope.model_validate(row.scope), created_at=utc(row.created_at),
                      updated_at=utc(row.updated_at), expires_at=utc(row.expires_at),
                      validation_status=(row.validation or {}).get("status", "legacy"),
                      provenance=(row.validation or {}).get("provenance", {}))


class MemoryRepository:
    def __init__(self, engine: AsyncEngine, *, config: MemoryConfig | None = None):
        self.engine = engine
        self.sessions = async_sessionmaker(engine, expire_on_commit=False)
        self.config = config or MemoryConfig()

    async def initialize(self, *, create_tables: bool = False):
        if create_tables:
            async with self.engine.begin() as connection:
                await connection.run_sync(MemoryBase.metadata.create_all)

    async def queue_profile(self, profile: str, *, limit: int = 100, context=None, memory_id=None):
        """Discover missing work after commits/restarts/profile changes, without inference."""
        async with self.sessions() as session, session.begin():
            exists = select(MemoryIndexRow.key).where(MemoryIndexRow.memory_id == EpisodeRow.id,
                MemoryIndexRow.profile == profile).exists()
            # Include pre-ledger deletion outbox entries when upgrading an older DB.
            conditions = [or_(EpisodeRow.deleted_at.is_(None), EpisodeRow.index_state == "delete_pending"), ~exists]
            if context is not None:
                conditions.append(EpisodeRow.user_id == context.user_id)
            if memory_id is not None:
                conditions.append(EpisodeRow.id == memory_id)
            rows = (await session.scalars(select(EpisodeRow).where(*conditions)
                .order_by(EpisodeRow.created_at, EpisodeRow.id).limit(limit))).all()
            for row in rows:
                values = dict(key=digest([row.user_id, row.id, profile]), memory_id=row.id,
                    user_id=row.user_id, profile=profile, state="pending", attempts=0,
                    retry_at=None, error_code=None, updated_at=utcnow())
                dialect = self.engine.dialect.name
                if dialect == "sqlite":
                    statement = sqlite_insert(MemoryIndexRow).values(**values).on_conflict_do_nothing()
                elif dialect in {"mysql", "mariadb"}:
                    statement = mysql_insert(MemoryIndexRow).values(**values)
                    statement = statement.on_duplicate_key_update(key=MemoryIndexRow.key)
                elif dialect == "postgresql":
                    statement = postgres_insert(MemoryIndexRow).values(**values).on_conflict_do_nothing()
                else:
                    raise MemoryError("Unsupported memory index ledger dialect")
                await session.execute(statement)
            return len(rows)

    async def index_jobs(self, profile, *, context=None, limit=50, force=False, memory_id=None, deleted_only=None):
        conditions = [MemoryIndexRow.profile == profile,
            or_(MemoryIndexRow.state.in_(["pending", "failed"]),
                (EpisodeRow.deleted_at.is_not(None) & (MemoryIndexRow.state != "deleted")))]
        if context is not None:
            conditions.append(MemoryIndexRow.user_id == context.user_id)
        if memory_id is not None:
            conditions.append(EpisodeRow.id == memory_id)
        if deleted_only is not None:
            conditions.append(EpisodeRow.deleted_at.is_not(None) if deleted_only else EpisodeRow.deleted_at.is_(None))
        conditions.append(MemoryIndexRow.attempts < self.config.index_max_attempts)
        if not force:
            conditions.append(or_(MemoryIndexRow.retry_at.is_(None), MemoryIndexRow.retry_at <= utcnow()))
        async with self.sessions() as session:
            rows = (await session.execute(select(EpisodeRow, MemoryIndexRow).join(MemoryIndexRow,
                MemoryIndexRow.memory_id == EpisodeRow.id).where(*conditions)
                .order_by(MemoryIndexRow.updated_at, MemoryIndexRow.key).limit(limit))).all()
            return tuple((episode_record(episode), episode.deleted_at is not None) for episode, job in rows)

    async def deletion_profiles(self, context=None, *, memory_id=None, force=False):
        conditions = [EpisodeRow.deleted_at.is_not(None), MemoryIndexRow.state != "deleted",
                      MemoryIndexRow.attempts < self.config.index_max_attempts]
        if not force:
            conditions.append(or_(MemoryIndexRow.retry_at.is_(None), MemoryIndexRow.retry_at <= utcnow()))
        if context is not None:
            conditions.append(MemoryIndexRow.user_id == context.user_id)
        if memory_id is not None:
            conditions.append(EpisodeRow.id == memory_id)
        async with self.sessions() as session:
            return tuple(await session.scalars(select(MemoryIndexRow.profile).join(EpisodeRow,
                EpisodeRow.id == MemoryIndexRow.memory_id).where(*conditions).distinct().limit(100)))

    async def index_receipt(self, context, memory_id, profile):
        async with self.sessions() as session:
            row = await session.get(MemoryIndexRow, digest([context.user_id, memory_id, profile]))
            return None if row is None else {"state": row.state, "attempts": row.attempts,
                "error_code": row.error_code, "retry_at": row.retry_at}

    async def mark_profile_index(self, context, memory_id, profile, *, deleting, error=None, material_digest=None):
        async with self.sessions() as session, session.begin():
            episode = await session.scalar(select(EpisodeRow).where(EpisodeRow.id == memory_id,
                EpisodeRow.user_id == context.user_id).with_for_update())
            if episode is None or (not deleting and episode.deleted_at is not None):
                return False
            if not deleting and material_digest is not None and digest(episode_record(episode).index_text) != material_digest:
                return False  # A newer SQL material revision owns the pending task.
            job = await session.get(MemoryIndexRow, digest([context.user_id, memory_id, profile]))
            if job is None:
                return False
            job.updated_at = utcnow()
            job.error_code = error[:128] if error else None
            job.state = ("failed" if error else "deleted" if deleting else "indexed")
            delay = min(self.config.index_retry_max_seconds,
                self.config.index_retry_seconds * 2 ** min(job.attempts - 1, 16))
            job.retry_at = utcnow() + timedelta(seconds=delay) if error else None
            episode.index_state = ("delete_pending" if deleting else "failed") if error else job.state
            episode.index_error = error[:128] if error else None
            return True

    async def begin_index_attempt(self, context, memory_id, profile, *, force=False):
        """Charge before external IO, so restart cannot reset physical attempts."""
        async with self.sessions() as session, session.begin():
            job = await session.scalar(select(MemoryIndexRow).where(
                MemoryIndexRow.key == digest([context.user_id, memory_id, profile]),
                MemoryIndexRow.user_id == context.user_id).with_for_update())
            if job is None or job.state == "deleted" or job.attempts >= self.config.index_max_attempts:
                return False
            if not force and job.retry_at is not None and job.retry_at > utcnow():
                return False
            job.attempts += 1
            job.updated_at = utcnow()
            job.retry_at = utcnow() + timedelta(seconds=min(self.config.index_retry_max_seconds,
                self.config.index_retry_seconds * 2 ** min(job.attempts - 1, 16)))
            return True

    async def retry_index(self, context, memory_id, profile):
        episode = await self.index_episode(context, memory_id)
        async with self.sessions() as session, session.begin():
            job = await session.get(MemoryIndexRow, digest([context.user_id, memory_id, profile]))
            if job is not None and (job.state != "indexed" or episode.forgotten):
                job.state, job.attempts, job.retry_at, job.error_code = "pending", 0, None, None
                job.updated_at = utcnow()

    async def index_episode(self, context, memory_id):
        async with self.sessions() as session:
            row = await session.scalar(select(EpisodeRow).where(EpisodeRow.id == memory_id,
                EpisodeRow.user_id == context.user_id))
            if row is None:
                raise ResourceNotFound("Episode is unavailable")
            return episode_record(row)

    async def pending_count(self, context, profile, *, scopes=None):
        from sqlalchemy import func
        conditions = [EpisodeRow.user_id == context.user_id, EpisodeRow.deleted_at.is_(None)]
        if scopes is not None:
            conditions.append(EpisodeRow.scope_key.in_([scope.key for scope in scopes]))
        async with self.sessions() as session:
            return int(await session.scalar(select(func.count()).select_from(EpisodeRow).where(
                *conditions,
                ~select(MemoryIndexRow.key).where(MemoryIndexRow.memory_id == EpisodeRow.id,
                    MemoryIndexRow.profile == profile, MemoryIndexRow.state == "indexed").exists())) or 0)

    async def run_episode(self, context, task_id, run_id):
        async with self.sessions() as session:
            row = await session.scalar(select(EpisodeRow).where(EpisodeRow.user_id == context.user_id,
                EpisodeRow.task_id == task_id, EpisodeRow.run_id == run_id,
                EpisodeRow.deleted_at.is_(None)).order_by(EpisodeRow.created_at.desc()).limit(1))
            return episode_record(row) if row is not None else None

    async def is_forgotten(self, context, memory_id):
        async with self.sessions() as session:
            return await session.scalar(select(EpisodeRow.id).where(EpisodeRow.id == memory_id,
                EpisodeRow.user_id == context.user_id, EpisodeRow.deleted_at.is_not(None))) is not None

    async def _lock_head(self, session, key: str):
        dialect = self.engine.dialect.name
        if dialect == "sqlite":
            statement = sqlite_insert(FactHeadRow).values(key=key, revision=0).on_conflict_do_nothing()
        elif dialect in {"mysql", "mariadb"}:
            statement = mysql_insert(FactHeadRow).values(key=key, revision=0)
            statement = statement.on_duplicate_key_update(revision=FactHeadRow.revision)
        elif dialect == "postgresql":
            statement = postgres_insert(FactHeadRow).values(key=key, revision=0).on_conflict_do_nothing()
        else:
            raise MemoryError("Memory transaction locks require SQLite, MySQL or PostgreSQL")
        await session.execute(statement)
        return await session.scalar(select(FactHeadRow).where(FactHeadRow.key == key).with_for_update())

    async def load_working(self, context: UserContext, task_id: str) -> WorkingMemoryState | None:
        async with self.sessions() as session:
            row = await session.get(WorkingRow, digest([context.user_id, task_id]))
            if row is None or row.deleted or row.user_id != context.user_id or row.task_id != task_id:
                return None
            return WorkingMemoryState(**row.payload, revision=row.revision, updated_at=utc(row.updated_at))

    def validate_working(self, state: WorkingMemoryState):
        """The same capacity check for writes and read-only commit revalidation."""
        characters = len(state.to_task_context())
        if characters > self.config.max_working_chars:
            raise MemoryBudgetExceeded("Working state exceeds max_working_chars; store artifact references")
        return characters

    async def save_working(self, context: UserContext, state: WorkingMemoryState, *, expected_revision: int):
        if expected_revision < 0:
            raise ValueError("expected_revision must be nonnegative")
        payload = state.model_dump(mode="json", exclude={"revision", "updated_at"})
        self.validate_working(state)
        key, now = digest([context.user_id, state.task_id]), utcnow()
        try:
            async with self.sessions() as session, session.begin():
                if expected_revision == 0:
                    session.add(WorkingRow(key=key, user_id=context.user_id, task_id=state.task_id,
                                           revision=1, payload=payload, updated_at=now, deleted=0))
                    await session.flush()
                else:
                    result = await session.execute(update(WorkingRow).where(
                        WorkingRow.key == key, WorkingRow.user_id == context.user_id,
                        WorkingRow.revision == expected_revision, WorkingRow.deleted == 0).values(
                            revision=expected_revision + 1, payload=payload, updated_at=now))
                    if result.rowcount != 1:
                        raise ConcurrentUpdate("Working state revision changed or state is absent")
        except IntegrityError as exc:
            raise ConcurrentUpdate("Working state already exists; load its revision") from exc
        return WorkingMemoryState(**payload, revision=expected_revision + 1, updated_at=utc(now))

    async def delete_working(self, context: UserContext, task_id: str, *, expected_revision: int):
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(WorkingRow).where(
                WorkingRow.key == digest([context.user_id, task_id]), WorkingRow.user_id == context.user_id,
                WorkingRow.revision == expected_revision, WorkingRow.deleted == 0).values(
                    deleted=1, revision=expected_revision + 1, updated_at=utcnow(), payload={}))
            if result.rowcount != 1:
                raise ConcurrentUpdate("Working state revision changed or state is absent")

    async def store_episode(self, context: UserContext, *, task_id: str, run_id: str, scope: MemoryScope,
                            extraction: MemoryExtraction, accepted: list,
                            payload_digest: str, input_digest: str, validation=None) -> Episode:
        write_key = digest([context.user_id, scope.key, task_id, run_id])
        legacy_key = digest([context.user_id, scope.key, run_id])
        now = utcnow()
        async with self.sessions() as session, session.begin():
            await self._lock_head(session, digest(["memory-write", context.user_id]))
            # Serializes retry ingestion before creating a new random UUID.
            for key in sorted({write_key, legacy_key}):
                await self._lock_head(session, digest(["write", key]))
            previous = await self._run_record(session, context, task_id, run_id, scope)
            if previous is not None:
                if previous.user_id != context.user_id or previous.deleted_at is not None:
                    raise ResourceNotFound("Episode is unavailable")
                if previous.payload_digest != payload_digest:
                    raise ConcurrentUpdate("run_id already contains different memory data")
                return episode_record(previous)
            episode = EpisodeRow(id=str(uuid4()), write_key=write_key, payload_digest=payload_digest,
                                 input_digest=input_digest,
                                 user_id=context.user_id, task_id=task_id, run_id=run_id,
                                 scope_key=scope.key, scope=scope.model_dump(), summary=extraction.summary,
                                 task_status=((validation or {}).get("run_context") or {}).get("status", extraction.task_status),
                                 created_at=now, validation=validation,
                                 index_state="pending", index_error=None, deleted_at=None)
            session.add(episode)
            await session.flush()
            heads = {digest([context.user_id, scope.key, fact.entity, fact.relation]) for fact, _, _ in accepted}
            for key in sorted(heads):
                await self._lock_head(session, key)
            linked = set()
            changed = set()
            for candidate, evidence, fact_validation in accepted:
                key = digest([context.user_id, scope.key, candidate.entity, candidate.relation])
                await session.flush()
                rows = list(await session.scalars(select(FactRow).where(
                    FactRow.head_key == key, FactRow.user_id == context.user_id, FactRow.status == "active")
                    .with_for_update()))
                for old in rows:
                    if old.expires_at <= now:
                        before = self._fact_snapshot(old)
                        old.status, old.revision, old.updated_at = "expired", old.revision + 1, now
                        changed.add(old.id)
                        self._audit(session, context, old, "expire", before, "TTL elapsed")
                active = [row for row in rows if row.status == "active"]
                same = next((row for row in active if row.value == candidate.value and row.source == candidate.source
                             and row.validation is not None and candidate.source == "user"
                             and candidate.relation in self.config.single_value_relations
                             and (row.validation or {}).get("status") == "user_asserted"), None)
                if same is not None:
                    row = same
                    # Repeated evidence never resets TTL or inflates usage/confidence.
                else:
                    if candidate.source == "user" and candidate.relation in self.config.single_value_relations:
                        for old in (item for item in active if item.source == "user"):
                            before = self._fact_snapshot(old)
                            old.status, old.revision, old.updated_at = "superseded", old.revision + 1, now
                            changed.add(old.id)
                            self._audit(session, context, old, "supersede", before, "New user assertion in the same scope")
                    row = FactRow(id=str(uuid4()), memory_id=episode.id, user_id=context.user_id,
                                  scope_key=scope.key, scope=scope.model_dump(), head_key=key,
                                  entity=candidate.entity, relation=candidate.relation, value=candidate.value,
                                  confidence=candidate.confidence, source=candidate.source, evidence=evidence, validation=fact_validation,
                                  status="active", created_at=now, updated_at=now,
                                  expires_at=now + timedelta(days=self.config.fact_ttl_days), revision=1,
                                  access_count=0, positive_feedback_count=0, negative_feedback_count=0)
                    session.add(row)
                    await session.flush()
                    self._audit(session, context, row, "create", None, "Validated memory input")
                if row.id not in linked:
                    session.add(FactLinkRow(memory_id=episode.id, fact_id=row.id, evidence=evidence))
                    linked.add(row.id)
            if changed:
                await self._refresh_episode_indexes(session, context, changed)
        return episode_record(episode)

    async def _run_record(self, session, context, task_id, run_id, scope):
        key = digest([context.user_id, scope.key, task_id, run_id])
        legacy = digest([context.user_id, scope.key, run_id])
        # Read legacy keys without rewriting them or borrowing another task's episode.
        return await session.scalar(select(EpisodeRow).where(
            EpisodeRow.write_key.in_((key, legacy)), EpisodeRow.user_id == context.user_id,
            EpisodeRow.task_id == task_id, EpisodeRow.run_id == run_id, EpisodeRow.scope_key == scope.key)
            .order_by((EpisodeRow.write_key == key).desc()))

    async def existing_run(self, context: UserContext, *, task_id: str, run_id: str, scope: MemoryScope, input_digest: str):
        async with self.sessions() as session:
            row = await self._run_record(session, context, task_id, run_id, scope)
            if row is None:
                return None
            if row.deleted_at is not None:
                raise ResourceNotFound("Episode is unavailable")
            if row.input_digest != input_digest:
                raise ConcurrentUpdate("run_id already contains a different task trace")
            return episode_record(row)

    async def get_episode(self, context: UserContext, memory_id: str) -> Episode:
        async with self.sessions() as session:
            row = await session.scalar(select(EpisodeRow).where(
                EpisodeRow.id == memory_id, EpisodeRow.user_id == context.user_id,
                EpisodeRow.deleted_at.is_(None)))
            if row is None:
                raise ResourceNotFound("Episode is unavailable")
            return episode_record(row)

    async def list_episodes(self, context: UserContext, *, scope: MemoryScope | None = None, limit: int = 50, offset: int = 0,
                            include_forgotten=False):
        if not 1 <= limit <= 101 or offset < 0:
            raise ValueError("limit must be 1..101 and offset nonnegative")
        conditions = [EpisodeRow.user_id == context.user_id]
        if not include_forgotten:
            conditions.append(EpisodeRow.deleted_at.is_(None))
        if scope is not None:
            conditions.append(EpisodeRow.scope_key == scope.key)
        async with self.sessions() as session:
            rows = await session.scalars(select(EpisodeRow).where(*conditions)
                                         .order_by(EpisodeRow.created_at.desc(), EpisodeRow.id).offset(offset).limit(limit))
            return tuple(episode_record(row) for row in rows)

    async def candidates(self, context: UserContext, memory_ids: list[str], scopes: tuple[MemoryScope, ...],
                         *, now: datetime):
        conditions = [EpisodeRow.id.in_(memory_ids), EpisodeRow.user_id == context.user_id,
                      EpisodeRow.deleted_at.is_(None), EpisodeRow.scope_key.in_([scope.key for scope in scopes]),
                      FactRow.user_id == context.user_id, FactRow.status == "active",
                      FactRow.source.in_(("user", "tool_result")),
                      FactRow.validation["status"].as_string().in_(("user_asserted", "evidence_verified")),
                      FactRow.scope_key.in_([scope.key for scope in scopes]),
                      FactRow.expires_at > utc(now).replace(tzinfo=None)]
        async with self.sessions() as session:
            episodes = list(await session.scalars(select(EpisodeRow).where(
                EpisodeRow.id.in_(memory_ids), EpisodeRow.user_id == context.user_id,
                EpisodeRow.deleted_at.is_(None), EpisodeRow.scope_key.in_([scope.key for scope in scopes]))))
            rows = list(await session.scalars(select(FactRow).join(FactLinkRow, FactLinkRow.fact_id == FactRow.id)
                .join(EpisodeRow, EpisodeRow.id == FactLinkRow.memory_id).where(*conditions).distinct()
                .order_by(FactRow.id).limit(self.config.max_candidate_facts + 1)))
            if len(rows) > self.config.max_candidate_facts:
                raise MemoryBudgetExceeded("Too many candidate facts; narrow scope or episode_top_k")
            # Historical prose cannot bypass retraction/expiry/supersession, even in a partial episode.
            unsafe = set(await session.scalars(select(FactLinkRow.memory_id).join(FactRow,
                FactRow.id == FactLinkRow.fact_id).where(FactLinkRow.memory_id.in_([row.id for row in episodes]),
                (FactRow.status != "active") | (FactRow.expires_at <= utc(now).replace(tzinfo=None)))))
            safe_episodes = {row.id: episode_record(row) for row in episodes if row.id not in unsafe
                             and (row.validation or {}).get("summary")}
            return await self._fact_records(session, context, rows), safe_episodes

    async def valid_references(self, context, receipt, *, scopes):
        """Never restore historical prompt strings as proof of current validity."""
        now = utcnow()
        by_id = {fact.id: fact for fact in receipt.facts}
        async with self.sessions() as session:
            rows = await session.scalars(select(FactRow).join(FactLinkRow, FactLinkRow.fact_id == FactRow.id)
                .join(EpisodeRow, EpisodeRow.id == FactLinkRow.memory_id).where(
                    FactRow.id.in_(by_id), FactRow.user_id == context.user_id,
                    EpisodeRow.user_id == context.user_id, EpisodeRow.deleted_at.is_(None),
                    EpisodeRow.scope_key.in_([scope.key for scope in scopes]),
                    FactRow.scope_key.in_([scope.key for scope in scopes]),
                    FactRow.status == "active", FactRow.expires_at > now,
                    FactRow.source.in_(("user", "tool_result")),
                    FactRow.validation["status"].as_string().in_(("user_asserted", "evidence_verified"))).distinct())
            current = {fact.id: fact for fact in await self._fact_records(session, context, list(rows))}
        facts = tuple(current[item.id] for item in receipt.facts if item.id in current
            and (item.revision is None or item.revision == current[item.id].revision)
            and all(getattr(item, name) == getattr(current[item.id], name)
                    for name in ("entity", "relation", "value", "source", "scope", "evidence")))
        _, safe = await self.candidates(context, [item.id for item in receipt.episodes], tuple(scopes), now=utc(now))
        episodes = tuple(safe[item.id] for item in receipt.episodes if item.id in safe
                         and item.summary == safe[item.id].verified_summary and item.scope == safe[item.id].scope)
        return facts, episodes

    async def list_facts(self, context: UserContext, *, memory_id: str | None = None,
                         scope: MemoryScope | None = None, limit: int = 100, offset: int = 0, status: str | None = None):
        if not 1 <= limit <= 101 or offset < 0:
            raise ValueError("limit must be 1..101 and offset nonnegative")
        conditions = [FactRow.user_id == context.user_id]
        statement = select(FactRow)
        if memory_id is not None:
            await self.get_episode(context, memory_id)
            statement = statement.join(FactLinkRow, FactLinkRow.fact_id == FactRow.id)
            conditions.append(FactLinkRow.memory_id == memory_id)
        if scope is not None:
            conditions.append(FactRow.scope_key == scope.key)
        if status is not None:
            if status == "active":
                conditions.extend([FactRow.status == "active", FactRow.expires_at > utcnow()])
            elif status == "expired":
                conditions.append(or_(FactRow.status == "expired", (FactRow.status == "active") & (FactRow.expires_at <= utcnow())))
            else:
                conditions.append(FactRow.status == status)
        async with self.sessions() as session:
            rows = await session.scalars(statement.where(*conditions).order_by(FactRow.created_at, FactRow.id)
                                         .offset(offset).limit(limit))
            return await self._fact_records(session, context, list(rows))

    async def _fact_records(self, session, context, rows):
        links = (await session.execute(select(FactLinkRow, EpisodeRow).join(EpisodeRow,
            EpisodeRow.id == FactLinkRow.memory_id).where(FactLinkRow.fact_id.in_([row.id for row in rows]),
                EpisodeRow.user_id == context.user_id).order_by(EpisodeRow.created_at, EpisodeRow.id))).all()
        result = []
        for row in rows:
            sources, evidence = [], {}
            for link, episode in links:
                if link.fact_id != row.id:
                    continue
                sources.append({"memory_id": episode.id, "task_id": episode.task_id, "run_id": episode.run_id,
                    "active": episode.deleted_at is None, "evidence": link.evidence})
                if episode.deleted_at is None:
                    for item in link.evidence:
                        evidence[digest(item)] = item
            result.append(fact_record(row).model_copy(update={"evidence": tuple(evidence.values()),
                "supporting_sources": tuple(sources)}))
        return tuple(result)

    @staticmethod
    def _fact_snapshot(row):
        return {"id": row.id, "value": row.value, "status": row.status, "revision": row.revision,
                "source": row.source, "validation": row.validation}

    def _audit(self, session, context, row, action, before, reason):
        payload = {"user_id": context.user_id, "actor": context.user_id, "fact_id": row.id, "action": action,
            "before": before, "after": self._fact_snapshot(row), "reason": reason,
            "created_at": utc(utcnow()).isoformat()}
        session.add(EventRow(key=digest([context.user_id, "lifecycle", row.id, action, row.revision]),
            payload_digest=digest(payload), audit=payload))

    async def _refresh_episode_indexes(self, session, context, fact_ids):
        """Use the existing episode/profile jobs for changed verified material."""
        await session.flush()
        episodes = (await session.scalars(select(EpisodeRow).join(FactLinkRow, FactLinkRow.memory_id == EpisodeRow.id)
            .where(FactLinkRow.fact_id.in_(fact_ids), EpisodeRow.user_id == context.user_id,
                   EpisodeRow.deleted_at.is_(None)).distinct().with_for_update())).all()
        for episode in episodes:
            facts = (await session.scalars(select(FactRow).join(FactLinkRow, FactLinkRow.fact_id == FactRow.id).where(
                FactLinkRow.memory_id == episode.id, FactRow.user_id == context.user_id, FactRow.status == "active",
                FactRow.expires_at > utcnow(), FactRow.scope_key == episode.scope_key,
                FactRow.validation["status"].as_string().in_(("user_asserted", "evidence_verified")))
                .order_by(FactRow.created_at, FactRow.id))).all()
            validation = dict(episode.validation or {})
            summary = "Recorded run status: " + episode.task_status + "." if validation.get("run_context") else ""
            if (validation.get("run_context") or {}).get("error_code"):
                summary += " Observed error code: " + str(validation["run_context"]["error_code"]) + "."
            for fact in facts:
                line = f"{fact.entity} {fact.relation}: {fact.value} (source={fact.source})"
                if len(summary) + len(line) + 1 <= 6000:
                    summary += ("\n" if summary else "") + line
            if summary == (validation.get("summary") or ""):
                continue
            validation.update(summary=summary or None, summary_status="verified" if summary else "unverified",
                              index_material_revision=validation.get("index_material_revision", 0) + 1)
            episode.validation, episode.index_state, episode.index_error = validation, "pending", None
            await session.execute(update(MemoryIndexRow).where(MemoryIndexRow.memory_id == episode.id,
                MemoryIndexRow.user_id == context.user_id).values(state="pending", attempts=0, retry_at=None,
                    error_code=None, updated_at=utcnow()))

    async def retract_fact(self, context: UserContext, fact_id: str, *, expected_revision: int, reason="User requested retraction"):
        async with self.sessions() as session, session.begin():
            await self._lock_head(session, digest(["memory-write", context.user_id]))
            row = await session.scalar(select(FactRow).where(FactRow.id == fact_id,
                FactRow.user_id == context.user_id).with_for_update())
            if row is None:
                raise ResourceNotFound("Fact is unavailable")
            before = self._fact_snapshot(row)
            result = await session.execute(update(FactRow).where(FactRow.id == fact_id,
                FactRow.user_id == context.user_id, FactRow.revision == expected_revision).values(
                    status="retracted", revision=FactRow.revision + 1, updated_at=utcnow()))
            if result.rowcount != 1:
                row = await session.scalar(select(FactRow).where(FactRow.id == fact_id,
                                                                FactRow.user_id == context.user_id))
                if row is None:
                    raise ResourceNotFound("Fact is unavailable")
                raise ConcurrentUpdate("Fact revision changed")
            row = await session.get(FactRow, fact_id)
            await session.refresh(row)
            self._audit(session, context, row, "retract", before, reason)
            await self._refresh_episode_indexes(session, context, (row.id,))
            return fact_record(row)

    async def fact_audit(self, context, fact_id, *, offset=0, limit=50):
        async with self.sessions() as session:
            if await session.scalar(select(FactRow.id).where(FactRow.id == fact_id,
                    FactRow.user_id == context.user_id)) is None:
                raise ResourceNotFound("Fact is unavailable")
            rows = (await session.scalars(select(EventRow).where(
                EventRow.audit["user_id"].as_string() == context.user_id,
                EventRow.audit["fact_id"].as_string() == fact_id)
                .order_by(EventRow.audit["created_at"].as_string(), EventRow.key).offset(offset).limit(limit))).all()
            return tuple({"id": row.key, **row.audit} for row in rows)

    async def correct_fact(self, context, fact_id, *, expected_revision, value, reason):
        if not isinstance(value, str) or not value.strip() or len(value) > 4000 or not reason.strip():
            raise ValueError("A nonblank value (at most 4000 characters) and reason are required")
        value = value.strip()
        async with self.sessions() as session, session.begin():
            await self._lock_head(session, digest(["memory-write", context.user_id]))
            original = await session.scalar(select(FactRow).where(FactRow.id == fact_id, FactRow.user_id == context.user_id))
            if original is None:
                raise ResourceNotFound("Fact is unavailable")
            await self._lock_head(session, original.head_key)
            await session.refresh(original, with_for_update=True)
            if original.revision != expected_revision:
                raise ConcurrentUpdate("Fact revision changed")
            if original.status != "active" and original.relation in self.config.single_value_relations:
                newer = await session.scalar(select(FactRow.id).where(FactRow.head_key == original.head_key,
                    FactRow.user_id == context.user_id, FactRow.status == "active", FactRow.id != original.id).limit(1))
                if newer is not None:
                    raise ConcurrentUpdate("A newer active fact exists; correct its current revision")
            source = await session.scalar(select(EpisodeRow).join(FactLinkRow, FactLinkRow.memory_id == EpisodeRow.id)
                .where(FactLinkRow.fact_id == fact_id, EpisodeRow.user_id == context.user_id, EpisodeRow.deleted_at.is_(None))
                .order_by(EpisodeRow.created_at.desc()).limit(1))
            if source is None:
                raise ConcurrentUpdate("No live source episode; record a new user statement in a current run")
            # A correction is an explicit user assertion, not retroactive proof
            # that an old execution produced the replacement value.
            now, new_id = utcnow(), str(uuid4())
            evidence = [{"message_id": "correction:" + new_id, "type": "human", "content_sha256": digest(value), "excerpt": value}]
            replacement = FactRow(id=new_id, memory_id=source.id, user_id=context.user_id,
                scope_key=original.scope_key, scope=original.scope, head_key=original.head_key,
                entity=original.entity, relation=original.relation, value=value, confidence=1, source="user", evidence=evidence,
                validation={"status": "unverified" if (original.validation or {}).get("kind") in {"failure_cause", "remediation"} else "user_asserted",
                    "kind": (original.validation or {}).get("kind", "fact"), "provenance": {"origin": "user_correction",
                    "replaces": original.id, "actor": context.user_id, "task_id": source.task_id, "run_id": source.run_id}},
                status="active", created_at=now, updated_at=now, expires_at=now + timedelta(days=self.config.fact_ttl_days),
                revision=1, access_count=0, positive_feedback_count=0, negative_feedback_count=0)
            before = self._fact_snapshot(original)
            original.status = "superseded" if original.status == "active" else original.status
            original.revision += 1
            original.updated_at = now
            session.add(replacement)
            await session.flush()
            session.add(FactLinkRow(memory_id=source.id, fact_id=new_id, evidence=evidence))
            self._audit(session, context, original, "correct", before, reason)
            self._audit(session, context, replacement, "create_correction", None, reason)
            await self._refresh_episode_indexes(session, context, (original.id, replacement.id))
            return fact_record(replacement)

    async def _event(self, session, context, event_id, kind, payload):
        if not event_id or len(event_id) > 128:
            raise ValueError("event_id must be 1..128 characters")
        key = digest([context.user_id, kind, event_id])
        await self._lock_head(session, digest(["event", key]))
        existing = await session.get(EventRow, key)
        value = digest(payload)
        if existing is not None:
            if existing.payload_digest != value:
                raise ConcurrentUpdate("event_id already contains a different operation")
            return False
        session.add(EventRow(key=key, payload_digest=value))
        return True

    async def record_usage(self, context: UserContext, fact_ids: tuple[str, ...], *, event_id: str):
        ids = sorted(set(fact_ids))
        async with self.sessions() as session, session.begin():
            found = set(await session.scalars(select(FactRow.id).where(
                FactRow.id.in_(ids), FactRow.user_id == context.user_id)))
            if found != set(ids):
                raise ResourceNotFound("Fact is unavailable")
            if await self._event(session, context, event_id, "usage", ids):
                await session.execute(update(FactRow).where(FactRow.id.in_(ids),
                    FactRow.user_id == context.user_id).values(access_count=FactRow.access_count + 1))

    async def feedback(self, context: UserContext, fact_id: str, vote: int, *, event_id: str):
        if type(vote) is not int or vote not in {-1, 1}:
            raise ValueError("Feedback must be +1 or -1")
        async with self.sessions() as session, session.begin():
            await self._lock_head(session, digest(["memory-write", context.user_id]))
            if await self._event(session, context, event_id, "feedback", [fact_id, vote]):
                original = await session.scalar(select(FactRow).where(FactRow.id == fact_id,
                    FactRow.user_id == context.user_id).with_for_update())
                if original is None:
                    raise ResourceNotFound("Fact is unavailable")
                before = self._fact_snapshot(original)
                conditions = [FactRow.id == fact_id, FactRow.user_id == context.user_id]
                if vote == 1:
                    values = {"positive_feedback_count": FactRow.positive_feedback_count + 1}
                else:
                    retract = ((FactRow.negative_feedback_count + 1 >= self.config.feedback_retract_threshold)
                               & (FactRow.status == "active"))
                    values = {"negative_feedback_count": FactRow.negative_feedback_count + 1,
                              "status": case((retract, "retracted"), else_=FactRow.status),
                              "updated_at": case((retract, utcnow()), else_=FactRow.updated_at)}
                values["revision"] = FactRow.revision + 1
                result = await session.execute(update(FactRow).where(*conditions).values(**values))
                if result.rowcount != 1:
                    raise ResourceNotFound("Fact is unavailable")
                await session.refresh(original)
                if original.status != before["status"]:
                    self._audit(session, context, original, "feedback_retract", before, "Negative feedback threshold reached")
                    await self._refresh_episode_indexes(session, context, (original.id,))
            row = await session.scalar(select(FactRow).where(FactRow.id == fact_id,
                                                            FactRow.user_id == context.user_id))
            if row is None:
                raise ResourceNotFound("Fact is unavailable")
            return fact_record(row)

    async def expire_facts(self, context: UserContext, *, now: datetime):
        async with self.sessions() as session, session.begin():
            await self._lock_head(session, digest(["memory-write", context.user_id]))
            rows = (await session.scalars(select(FactRow).where(FactRow.user_id == context.user_id,
                FactRow.status == "active", FactRow.expires_at <= utc(now).replace(tzinfo=None)).with_for_update())).all()
            for row in rows:
                before = self._fact_snapshot(row)
                row.status, row.revision, row.updated_at = "expired", row.revision + 1, utc(now).replace(tzinfo=None)
                self._audit(session, context, row, "expire", before, "TTL elapsed")
            if rows:
                await self._refresh_episode_indexes(session, context, tuple(row.id for row in rows))
            return len(rows)

    async def forget_episode(self, context: UserContext, memory_id: str):
        async with self.sessions() as session, session.begin():
            await self._lock_head(session, digest(["memory-write", context.user_id]))
            row = await session.scalar(select(EpisodeRow).where(EpisodeRow.id == memory_id,
                EpisodeRow.user_id == context.user_id).with_for_update())
            if row is None:
                raise ResourceNotFound("Episode is unavailable")
            if row.deleted_at is not None:
                return  # A duplicate forget must not reset an exhausted cleanup budget.
            row.deleted_at, row.index_state, row.index_error = utcnow(), "delete_pending", None
            audit = {"user_id": context.user_id, "actor": context.user_id, "episode_id": row.id,
                "action": "forget", "reason": "User requested logical forgetting", "created_at": utc(utcnow()).isoformat()}
            session.add(EventRow(key=digest([context.user_id, "episode-forget", row.id]), payload_digest=digest(audit), audit=audit))
            await session.flush()
            # Deletion is fresh work; exhausted upsert attempts cannot suppress it.
            await session.execute(update(MemoryIndexRow).where(MemoryIndexRow.memory_id == memory_id,
                MemoryIndexRow.user_id == context.user_id, MemoryIndexRow.state != "deleted").values(
                    state="pending", attempts=0, retry_at=None, error_code=None, updated_at=utcnow()))
            ids = list(await session.scalars(select(FactLinkRow.fact_id).where(FactLinkRow.memory_id == memory_id)))
            linked_to_live = select(FactLinkRow.fact_id).join(EpisodeRow,
                EpisodeRow.id == FactLinkRow.memory_id).where(EpisodeRow.deleted_at.is_(None), EpisodeRow.user_id == context.user_id)
            affected = (await session.scalars(select(FactRow).where(FactRow.id.in_(ids), FactRow.user_id == context.user_id,
                FactRow.id.not_in(linked_to_live), FactRow.status == "active").with_for_update())).all()
            for fact in affected:
                before = self._fact_snapshot(fact)
                fact.status, fact.revision, fact.updated_at = "retracted", fact.revision + 1, utcnow()
                self._audit(session, context, fact, "forget_source", before, "Last live source episode was forgotten")

    async def pending_index(self, context: UserContext, *, limit: int = 50):
        if not 1 <= limit <= 100:
            raise ValueError("limit must be 1..100")
        async with self.sessions() as session:
            rows = await session.scalars(select(EpisodeRow).where(EpisodeRow.user_id == context.user_id,
                EpisodeRow.index_state.in_(["pending", "failed", "delete_pending"]))
                .order_by(EpisodeRow.created_at, EpisodeRow.id).limit(limit))
            return tuple((episode_record(row), row.deleted_at is not None) for row in rows)

    async def mark_index(self, context: UserContext, memory_id: str, *, deleting: bool, error: str | None = None):
        async with self.sessions() as session, session.begin():
            state = "delete_pending" if deleting else "failed"
            if error is None:
                state = "deleted" if deleting else "indexed"
            result = await session.execute(update(EpisodeRow).where(EpisodeRow.id == memory_id,
                EpisodeRow.user_id == context.user_id,
                EpisodeRow.deleted_at.is_not(None) if deleting else EpisodeRow.deleted_at.is_(None)).values(
                    index_state=state, index_error=error[:2000] if error else None))
            return result.rowcount == 1

    async def queue_delete(self, context: UserContext, memory_id: str):
        async with self.sessions() as session, session.begin():
            await session.execute(update(EpisodeRow).where(EpisodeRow.id == memory_id,
                EpisodeRow.user_id == context.user_id, EpisodeRow.deleted_at.is_not(None)).values(
                    index_state="delete_pending"))
