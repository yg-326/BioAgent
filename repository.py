"""Shared async SQL persistence, tenant filtering and optimistic revisions.

Construct one repository per API/Celery process. Sessions are created per operation;
neither AsyncSession nor Python callables cross process boundaries.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from fastcrud import FastCRUD
from pydantic import BaseModel
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    and_,
    bindparam,
    cast,
    delete,
    event,
    literal,
    or_,
    select,
    update,
)
from sqlalchemy.dialects.mysql import VARCHAR
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from resources import (
    ConcurrentUpdate,
    Definition,
    InvalidResource,
    ResourceKind,
    ResourceNotFound,
    ResourcePatch,
    ResourceRecord,
    ToolDefinition,
    UserContext,
    definition_adapter,
    validate_run_identifier,
)


def utcnow():
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


def identifier_type(length: int):
    """New MySQL tables use case-sensitive identifiers; create_all never migrates old tables."""
    return String(length).with_variant(
        VARCHAR(length, charset="utf8mb4", collation="utf8mb4_bin"), "mysql", "mariadb"
    )


class ResourceRow(Base):
    __tablename__ = "bioagent_resources"
    # Opaque identity: existing UUIDs and complete deterministic SHA-256 IDs.
    id: Mapped[str] = mapped_column(identifier_type(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(identifier_type(128))
    kind: Mapped[str] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(128))
    revision: Mapped[int] = mapped_column(Integer)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    definition: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    updated_at: Mapped[datetime] = mapped_column(DateTime)
    __table_args__ = (Index("ix_bioagent_owner_kind_name", "owner_id", "kind", "name"),)


class RevisionRow(Base):
    __tablename__ = "bioagent_resource_revisions"
    resource_id: Mapped[str] = mapped_column(ForeignKey(ResourceRow.id), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, primary_key=True)
    record: Mapped[dict] = mapped_column(JSON)


class TaskBindingRow(Base):
    __tablename__ = "bioagent_task_resources"
    owner_id: Mapped[str] = mapped_column(identifier_type(128), primary_key=True)
    task_id: Mapped[str] = mapped_column(identifier_type(128), primary_key=True)
    resource_id: Mapped[str] = mapped_column(ForeignKey(ResourceRow.id), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer)


class TaskBindingHead(Base):
    """One database lock/version for an entire task selection, including an empty selection."""

    __tablename__ = "bioagent_task_binding_heads"
    owner_id: Mapped[str] = mapped_column(identifier_type(128), primary_key=True)
    task_id: Mapped[str] = mapped_column(identifier_type(128), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, default=0)
    selection_metadata: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class CreateRow(BaseModel):
    id: str
    owner_id: str
    kind: str
    name: str
    revision: int
    enabled: bool
    definition: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class ResourceRepository:
    def __init__(self, database_url: str, *, pool_size: int = 5, max_overflow: int | None = None,
                 pool_timeout: float = 30, pool_recycle: int = 1800, sqlite_wal: bool = False):
        options = {"pool_pre_ping": True}
        if not database_url.startswith("sqlite"):
            options.update(pool_size=pool_size, max_overflow=pool_size if max_overflow is None else max_overflow,
                           pool_timeout=pool_timeout, pool_recycle=pool_recycle)
        self.engine = create_async_engine(database_url, **options)
        if sqlite_wal and database_url.startswith("sqlite"):
            @event.listens_for(self.engine.sync_engine, "connect")
            def configure_sqlite(connection, _):
                cursor = connection.cursor()
                try:
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.fetchone()
                finally:
                    cursor.close()
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)
        self.crud = FastCRUD(ResourceRow)

    async def initialize(self, *, create_tables: bool = False):
        # Explicit opt-in: never run DDL in __init__ or independently in each production request.
        if create_tables:
            async with self.engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)

    async def close(self):
        await self.engine.dispose()

    @staticmethod
    def _owner(context: UserContext, system: bool):
        if system and not context.is_system_admin:
            raise InvalidResource("Only a platform administrator can create system resources")
        return "@system" if system else context.user_id

    @staticmethod
    def _record(row):
        if isinstance(row, dict):
            values = row
        else:
            values = {field: getattr(row, field) for field in CreateRow.model_fields}
        return ResourceRecord.model_validate(
            {key: value for key, value in values.items() if key != "name" and key != "kind"}
        )

    def _exact_equal(self, column, value: str):
        """Protect legacy MySQL *_ci columns without assuming a completed collation migration."""
        if self.engine.dialect.name in {"mysql", "mariadb"}:
            # Keep an indexable comparison and independently require an exact byte comparison.
            # Convert both operands to the connection character set before the byte comparison;
            # legacy columns may be latin1 rather than utf8mb4. Do not hardcode a COLLATE.
            return and_(
                column == value,
                cast(cast(column, String), LargeBinary) == cast(cast(literal(value), String), LargeBinary),
            )
        if self.engine.dialect.name == "sqlite":
            return column.collate("BINARY") == value
        return column == value

    def _visible(self, context: UserContext):
        return or_(
            self._exact_equal(ResourceRow.owner_id, context.user_id),
            self._exact_equal(ResourceRow.owner_id, "@system"),
        )

    @staticmethod
    def _assert_visible(record: ResourceRecord, context: UserContext):
        # Defense in depth for existing schemas and JSON history, before returning any tenant data.
        if record.owner_id not in {context.user_id, "@system"}:
            raise ResourceNotFound("Resource not found")

    @staticmethod
    def _validate_task_id(task_id: str):
        validate_run_identifier(task_id)

    @staticmethod
    def _assert_writable(record: ResourceRecord, context: UserContext):
        if record.owner_id == context.user_id:
            return
        if record.owner_id == "@system" and context.is_system_admin:
            return
        raise ResourceNotFound("Resource not found")

    async def _create(self, session, definition: Definition, owner_id: str, resource_id: str | None = None):
        now = utcnow()
        data = CreateRow(
            id=resource_id or str(uuid4()),
            owner_id=owner_id,
            kind=definition.kind.value,
            name=definition.name,
            revision=1,
            enabled=True,
            definition=definition.model_dump(mode="json"),
            created_at=now,
            updated_at=now,
        )
        # FastCRUD handles the insert; the surrounding transaction includes its revision.
        await self.crud.create(session, data, commit=False)
        record = self._record(data.model_dump())
        session.add(RevisionRow(resource_id=record.id, revision=1, record=record.model_dump(mode="json")))
        return record

    async def create(
        self,
        context: UserContext,
        definition: Definition,
        *,
        system: bool = False,
        resource_id: str | None = None,
    ):
        owner = self._owner(context, system)
        async with self.sessions() as session, session.begin():
            return await self._create(session, definition, owner, resource_id)

    async def create_mcp_catalog(self, context: UserContext, service, definitions_factory, *, system=False,
                                 catalog_id=None):
        """Server config and its discovered tools are registered atomically."""
        owner = self._owner(context, system)
        async with self.sessions() as session, session.begin():
            record = await self._create(session, service, owner, resource_id=catalog_id)
            tools = [
                await self._create(session, definition, owner)
                for definition in definitions_factory(record.id)
            ]
            return record, tools

    async def append_mcp_tools(self, context, service, definitions):
        """Register more authorized children of the exact enabled service revision."""
        async with self.sessions() as session, session.begin():
            parent = await session.get(ResourceRow, service.id, with_for_update=True)
            if (parent is None or parent.owner_id != context.user_id or not parent.enabled
                    or parent.kind != ResourceKind.MCP_SERVICE or parent.revision != service.revision
                    or self._record(parent).definition != service.definition
                    or any(definition.binding.service_id != service.id or definition.binding.service_revision != service.revision
                           for definition in definitions)):
                raise ConcurrentUpdate('MCP service changed before registering its tools')
            return [await self._create(session, definition, context.user_id) for definition in definitions]

    async def get(self, context: UserContext, resource_id: str, *, revision: int | None = None):
        async with self.sessions() as session:
            row = await session.scalar(
                select(ResourceRow).where(
                    self._exact_equal(ResourceRow.id, resource_id), self._visible(context)
                )
            )
            if row is None:
                raise ResourceNotFound("Resource not found")
            current = self._record(row)
            self._assert_visible(current, context)
            if current.id != resource_id:
                raise ResourceNotFound("Resource not found")
            if revision is None or revision == row.revision:
                return current
            history = await session.scalar(
                select(RevisionRow).where(
                    self._exact_equal(RevisionRow.resource_id, resource_id),
                    RevisionRow.revision == revision,
                )
            )
            if history is None:
                raise ResourceNotFound("Resource revision not found")
            record = ResourceRecord.model_validate(history.record)
            self._assert_visible(record, context)
            if record.id != current.id or record.owner_id != current.owner_id:
                raise ResourceNotFound("Resource revision not found")
            return record

    async def _catalog_statement(self, context: UserContext, *, kind=None, name=None, enabled=True):
        filters = {"owner_id__in": [context.user_id, "@system"]}
        if kind is not None:
            filters["kind"] = kind.value
        if enabled is not None:
            filters["enabled"] = enabled
        statement = (await self.crud.select(sort_columns="id", **filters)).where(self._visible(context))
        if name is not None:
            statement = statement.where(self._exact_equal(ResourceRow.name, name))
        return statement

    def _catalog_records(self, rows, context):
        records = [self._record(dict(row)) for row in rows]
        for record in records:
            self._assert_visible(record, context)
        return records

    async def list(
        self,
        context: UserContext,
        *,
        kind: ResourceKind | None = None,
        name: str | None = None,
        enabled: bool | None = True,
        offset: int = 0,
        limit: int = 100,
    ):
        if offset < 0 or not 1 <= limit <= 1000:
            raise ValueError("offset must be nonnegative and limit must be between 1 and 1000")
        async with self.sessions() as session:
            statement = await self._catalog_statement(context, kind=kind, name=name, enabled=enabled)
            rows = (await session.execute(statement.offset(offset).limit(limit))).mappings().all()
            return self._catalog_records(rows, context)

    async def catalog(
        self, context: UserContext, *, kind: ResourceKind | None = None, name: str | None = None,
        enabled: bool | None = True,
    ):
        # The caller requested the complete directory. One SQL read provides one snapshot,
        # avoiding OFFSET shifts while another Worker registers or disables resources.
        async with self.sessions() as session:
            statement = await self._catalog_statement(context, kind=kind, name=name, enabled=enabled)
            rows = (await session.execute(statement)).mappings().all()
            return self._catalog_records(rows, context)

    async def _update(
        self, session, context, current: ResourceRecord, patch: ResourcePatch, expected_revision: int
    ):
        self._assert_writable(current, context)
        if current.revision != expected_revision:
            raise ConcurrentUpdate("Resource revision changed")
        definition = patch.definition or current.definition
        if definition.kind != current.kind:
            raise InvalidResource("A resource cannot change its kind")
        data = definition.model_dump(mode="json")
        for field in ("description", "version"):
            if field in patch.model_fields_set:
                data[field] = getattr(patch, field)
        definition = definition_adapter.validate_python(data)
        record = current.model_copy(
            update={
                "revision": current.revision + 1,
                "enabled": current.enabled if patch.enabled is None else patch.enabled,
                "definition": definition,
                "updated_at": utcnow(),
            }
        )
        result = await session.execute(
            update(ResourceRow)
            .where(
                self._exact_equal(ResourceRow.id, current.id),
                self._exact_equal(ResourceRow.owner_id, current.owner_id),
                ResourceRow.revision == expected_revision,
            )
            .values(
                revision=record.revision,
                enabled=record.enabled,
                definition=data,
                name=definition.name,
                updated_at=record.updated_at,
            )
        )
        if result.rowcount != 1:
            raise ConcurrentUpdate("Resource revision changed")
        session.add(
            RevisionRow(
                resource_id=current.id, revision=record.revision, record=record.model_dump(mode="json")
            )
        )
        return record

    async def update(
        self, context: UserContext, resource_id: str, patch: ResourcePatch, *, expected_revision: int
    ):
        async with self.sessions() as session, session.begin():
            row = await session.scalar(
                select(ResourceRow).where(
                    self._exact_equal(ResourceRow.id, resource_id), self._visible(context)
                )
            )
            if row is None:
                raise ResourceNotFound("Resource not found")
            observed = self._record(row)
            self._assert_visible(observed, context)
            self._assert_writable(observed, context)

            # Parent services are locked before children, matching service revocation and
            # task binding. The parent check and the child's enable operation share a transaction.
            definitions = [observed.definition, patch.definition]
            parent_ids = {
                definition.binding.service_id
                for definition in definitions
                if isinstance(definition, ToolDefinition) and definition.binding.backend == "mcp"
            }
            parents = {}
            for parent_id in sorted(parent_ids):
                parent = await session.scalar(
                    select(ResourceRow)
                    .where(self._exact_equal(ResourceRow.id, parent_id), self._visible(context))
                    .with_for_update(read=True)
                    .execution_options(populate_existing=True)
                )
                if parent is None:
                    raise InvalidResource("MCP service is no longer available")
                item = self._record(parent)
                self._assert_visible(item, context)
                if item.kind != ResourceKind.MCP_SERVICE or item.owner_id != observed.owner_id:
                    raise InvalidResource("MCP tool does not belong to this service")
                parents[parent_id] = item

            # Refresh after acquiring parent locks: a prior nonlocking read is not authoritative
            # under MySQL REPEATABLE READ, and the ORM may otherwise retain its first values.
            row = await session.scalar(
                select(ResourceRow)
                .where(self._exact_equal(ResourceRow.id, resource_id), self._visible(context))
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            if row is None:
                raise ResourceNotFound("Resource not found")
            current = self._record(row)
            self._assert_visible(current, context)
            if current.revision != observed.revision or current.revision != expected_revision:
                raise ConcurrentUpdate("Resource revision changed")
            effective = patch.definition or current.definition
            effective_enabled = current.enabled if patch.enabled is None else patch.enabled
            if (
                isinstance(effective, ToolDefinition)
                and effective.binding.backend == "mcp"
                and effective_enabled
                and not parents[effective.binding.service_id].enabled
            ):
                raise InvalidResource("MCP service has been disabled")
            record = await self._update(session, context, current, patch, expected_revision)
            if current.kind == ResourceKind.MCP_SERVICE and not record.enabled:
                # Disabling a server revokes its tools in the same transaction.
                rows = (
                    await session.scalars(
                        select(ResourceRow)
                        .where(
                            self._exact_equal(ResourceRow.owner_id, current.owner_id),
                            ResourceRow.kind == ResourceKind.TOOL.value,
                            ResourceRow.enabled.is_(True),
                            ResourceRow.definition["binding"]["backend"].as_string() == "mcp",
                            self._exact_equal(
                                ResourceRow.definition["binding"]["service_id"].as_string(), current.id
                            ),
                        )
                        .order_by(ResourceRow.id)
                        .with_for_update()
                        .execution_options(populate_existing=True)
                    )
                ).all()
                for child in rows:
                    item = self._record(child)
                    self._assert_visible(item, context)
                    binding = item.definition.binding
                    if binding.backend == "mcp" and binding.service_id == current.id:
                        await self._update(
                            session, context, item, ResourcePatch(enabled=False), item.revision
                        )
            return record

    async def _lock_binding_head(self, session, context: UserContext, task_id: str):
        values = {"owner_id": context.user_id, "task_id": task_id, "revision": 0}
        dialect = self.engine.dialect.name
        if dialect in {"mysql", "mariadb"}:
            statement = mysql_insert(TaskBindingHead).values(**values)
            statement = statement.on_duplicate_key_update(revision=TaskBindingHead.revision)
        elif dialect == "sqlite":
            statement = sqlite_insert(TaskBindingHead).values(**values)
            statement = statement.on_conflict_do_nothing(index_elements=["owner_id", "task_id"])
        else:
            raise InvalidResource("Atomic task binding currently supports MySQL/MariaDB and SQLite")
        # An atomic upsert handles two Workers creating the first binding simultaneously.
        # On SQLite this write also acquires its transaction-level writer lock.
        await session.execute(statement)
        head = await session.scalar(
            select(TaskBindingHead)
            .where(
                self._exact_equal(TaskBindingHead.owner_id, context.user_id),
                self._exact_equal(TaskBindingHead.task_id, task_id),
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if head is None or head.owner_id != context.user_id or head.task_id != task_id:
            raise InvalidResource("Task binding schema requires exact identifier comparison")
        return head

    async def task_binding_revision(self, context: UserContext, task_id: str) -> int:
        self._validate_task_id(task_id)
        async with self.sessions() as session:
            head = await session.scalar(
                select(TaskBindingHead).where(
                    self._exact_equal(TaskBindingHead.owner_id, context.user_id),
                    self._exact_equal(TaskBindingHead.task_id, task_id),
                )
            )
            if head is None:
                return 0
            if head.owner_id != context.user_id or head.task_id != task_id:
                raise ResourceNotFound("Task binding not found")
            return head.revision

    async def bind_task(
        self,
        context: UserContext,
        task_id: str,
        records: list[ResourceRecord],
        *,
        expected_binding_revision: int | None = None,
        user_pin_ids: tuple[str, ...] = (),
    ) -> int:
        self._validate_task_id(task_id)
        if expected_binding_revision is not None and (
            isinstance(expected_binding_revision, bool)
            or not isinstance(expected_binding_revision, int)
            or expected_binding_revision < 0
        ):
            raise ValueError("expected_binding_revision must be a nonnegative integer")
        selected = {record.id: record for record in records}
        if not set(user_pin_ids) <= selected.keys():
            raise InvalidResource("User pins must belong to the explicit binding")
        if len(selected) != len(records):
            raise InvalidResource("Selected resource IDs must be unique")
        async with self.sessions() as session, session.begin():
            head = await self._lock_binding_head(session, context, task_id)
            if expected_binding_revision is not None and head.revision != expected_binding_revision:
                raise ConcurrentUpdate("Task selection changed; read its binding revision again")

            if selected:
                # Inspect references before locking, then lock services before child resources.
                # Shared resource locks let independent users bind the same system catalog.
                rows = (
                    await session.scalars(
                        select(ResourceRow).where(ResourceRow.id.in_(selected), self._visible(context))
                    )
                ).all()
                observed = {row.id: self._record(row) for row in rows}
                if observed.keys() != selected.keys():
                    raise ResourceNotFound("Selected resource is no longer available")
                parent_ids = {
                    record.definition.binding.service_id
                    for record in observed.values()
                    if isinstance(record.definition, ToolDefinition)
                    and record.definition.binding.backend == "mcp"
                }
                parent_ids.update(
                    record.id for record in observed.values() if record.kind == ResourceKind.MCP_SERVICE
                )
                parents = {}
                for parent_id in sorted(parent_ids):
                    parent = await session.scalar(
                        select(ResourceRow)
                        .where(self._exact_equal(ResourceRow.id, parent_id), self._visible(context))
                        .with_for_update(read=True)
                        .execution_options(populate_existing=True)
                    )
                    if parent is None:
                        raise ResourceNotFound("Selected MCP service is no longer available")
                    record = self._record(parent)
                    self._assert_visible(record, context)
                    if record.kind != ResourceKind.MCP_SERVICE or not record.enabled:
                        raise ResourceNotFound("Selected MCP service is no longer available")
                    parents[parent_id] = record
                remaining_ids = sorted(selected.keys() - parents.keys())
                remaining = []
                if remaining_ids:
                    remaining = (
                        await session.scalars(
                            select(ResourceRow)
                            .where(ResourceRow.id.in_(remaining_ids), self._visible(context))
                            .order_by(ResourceRow.id)
                            .with_for_update(read=True)
                            .execution_options(populate_existing=True)
                        )
                    ).all()
                current_records = {
                    **{resource_id: parents[resource_id] for resource_id in selected.keys() & parents.keys()},
                    **{row.id: self._record(row) for row in remaining},
                }
                if current_records.keys() != selected.keys():
                    raise ResourceNotFound("Selected resource is no longer available")
                for resource_id, record in current_records.items():
                    self._assert_visible(record, context)
                    if not record.enabled:
                        raise ResourceNotFound("Selected resource is no longer available")
                    if record.revision != selected[resource_id].revision:
                        raise ConcurrentUpdate("Selected resource changed; select it again")
                    if (
                        isinstance(record.definition, ToolDefinition)
                        and record.definition.binding.backend == "mcp"
                    ):
                        parent = parents.get(record.definition.binding.service_id)
                        if parent is None:
                            raise ConcurrentUpdate("Selected resource changed; select it again")
                        if parent.owner_id != record.owner_id:
                            raise InvalidResource("MCP tool does not belong to its service")

            # Delete known full primary keys, not an empty owner/task range. Under InnoDB
            # REPEATABLE READ an empty range DELETE creates gap locks that can deadlock
            # first bindings of otherwise unrelated tasks when they subsequently INSERT.
            previous = (
                await session.execute(
                    select(
                        TaskBindingRow.resource_id,
                        TaskBindingRow.owner_id,
                        TaskBindingRow.task_id,
                    ).where(
                        self._exact_equal(TaskBindingRow.owner_id, context.user_id),
                        self._exact_equal(TaskBindingRow.task_id, task_id),
                    )
                )
            ).all()
            for _, owner_id, stored_task_id in previous:
                if owner_id != context.user_id or stored_task_id != task_id:
                    raise ResourceNotFound("Task binding not found")
            if previous:
                await session.execute(
                    delete(TaskBindingRow.__table__).where(
                        self._exact_equal(TaskBindingRow.owner_id, context.user_id),
                        self._exact_equal(TaskBindingRow.task_id, task_id),
                        TaskBindingRow.resource_id == bindparam("bound_resource_id"),
                    ),
                    [{"bound_resource_id": resource_id} for resource_id, _, _ in previous],
                )
            session.add_all(
                [
                    TaskBindingRow(
                        owner_id=context.user_id,
                        task_id=task_id,
                        resource_id=record.id,
                        revision=record.revision,
                    )
                    for record in records
                ]
            )
            head.revision += 1
            from capability_contracts import ResourceRef
            head.selection_metadata = {"protocol": "capability/v1", "binding_revision": head.revision,
                "user_pins": [ResourceRef.from_record(selected[i]).model_dump(mode="json") for i in sorted(user_pin_ids)]}
            return head.revision

    async def task_binding_metadata(self, context, task_id):
        self._validate_task_id(task_id)
        async with self.sessions() as session:
            head = await session.get(TaskBindingHead, (context.user_id, task_id))
            return head.selection_metadata if head else None

    async def task_resources(self, context: UserContext, task_id: str):
        self._validate_task_id(task_id)
        async with self.sessions() as session:
            statement = (
                select(
                    RevisionRow.record,
                    TaskBindingRow.owner_id,
                    TaskBindingRow.task_id,
                    ResourceRow.owner_id,
                )
                .select_from(RevisionRow)
                .join(
                    TaskBindingRow,
                    (
                        (TaskBindingRow.resource_id == RevisionRow.resource_id)
                        & (TaskBindingRow.revision == RevisionRow.revision)
                    ),
                )
                .join(ResourceRow, ResourceRow.id == TaskBindingRow.resource_id)
                .where(
                    self._exact_equal(TaskBindingRow.owner_id, context.user_id),
                    self._exact_equal(TaskBindingRow.task_id, task_id),
                    self._visible(context),
                    ResourceRow.enabled.is_(True),
                )
                .order_by(TaskBindingRow.resource_id)
            )
            records = []
            rows = (await session.execute(statement)).all()
            for value, owner_id, stored_task_id, resource_owner in rows:
                if owner_id != context.user_id or stored_task_id != task_id:
                    raise ResourceNotFound("Task binding not found")
                record = ResourceRecord.model_validate(value)
                self._assert_visible(record, context)
                if record.owner_id != resource_owner:
                    raise ResourceNotFound("Resource revision not found")
                records.append(record)
            return records
