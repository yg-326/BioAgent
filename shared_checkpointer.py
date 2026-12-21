"""Async LangGraph saver on the existing SQLAlchemy engine (MySQL or local SQLite).

Public BaseCheckpointSaver interface for LangGraph 1.0.10; full checkpoints and
pending writes are stored separately. This is trusted server storage, never a
user-supplied serialized checkpoint. No pickle fallback and no in-process saver.
"""

from __future__ import annotations

import hashlib

from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    CheckpointTuple,
    get_checkpoint_metadata,
)
from sqlalchemy import Integer, LargeBinary, String, Text, delete, select
from sqlalchemy.dialects.mysql import LONGBLOB
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Mapped, mapped_column

from runtime_store import RuntimeBase, RuntimeStore, sql_operation

_blob = LargeBinary().with_variant(LONGBLOB(), "mysql", "mariadb")


def group(thread: str, namespace: str) -> str:
    return hashlib.sha256((thread + "\x00" + namespace).encode()).hexdigest()


class CheckpointRow(RuntimeBase):
    __tablename__ = "bioagent_checkpoints"
    group_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    thread_id: Mapped[str] = mapped_column(String(64), index=True)
    namespace: Mapped[str] = mapped_column(Text)
    parent_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    data_type: Mapped[str] = mapped_column(String(32))
    data: Mapped[bytes] = mapped_column(_blob)
    metadata_type: Mapped[str] = mapped_column(String(32))
    metadata_data: Mapped[bytes] = mapped_column(_blob)


class WriteRow(RuntimeBase):
    __tablename__ = "bioagent_checkpoint_writes"
    group_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    checkpoint_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    index: Mapped[int] = mapped_column(Integer, primary_key=True)
    channel: Mapped[str] = mapped_column(String(128))
    task_path: Mapped[str] = mapped_column(Text)
    data_type: Mapped[str] = mapped_column(String(32))
    data: Mapped[bytes] = mapped_column(_blob)


class SQLCheckpointSaver(BaseCheckpointSaver):
    def __init__(self, store: RuntimeStore, *, serde=None):
        super().__init__(serde=serde)
        self.store = store

    @staticmethod
    def config(thread, namespace, checkpoint_id):
        return {"configurable": {"thread_id": thread, "checkpoint_ns": namespace, "checkpoint_id": checkpoint_id}}

    async def _tuple(self, row) -> CheckpointTuple:
        async with self.store.sessions() as session:
            writes = (await session.scalars(select(WriteRow).where(
                WriteRow.group_key == row.group_key, WriteRow.checkpoint_id == row.id
            ).order_by(WriteRow.task_path, WriteRow.task_id, WriteRow.index))).all()
        return CheckpointTuple(
            config=self.config(row.thread_id, row.namespace, row.id),
            checkpoint=self.serde.loads_typed((row.data_type, row.data)),
            metadata=self.serde.loads_typed((row.metadata_type, row.metadata_data)),
            parent_config=self.config(row.thread_id, row.namespace, row.parent_id) if row.parent_id else None,
            pending_writes=[(w.task_id, w.channel, self.serde.loads_typed((w.data_type, w.data))) for w in writes],
        )

    @sql_operation
    async def aget_tuple(self, config):
        values = config["configurable"]
        statement = select(CheckpointRow).where(
            CheckpointRow.group_key == group(values["thread_id"], values.get("checkpoint_ns", ""))
        )
        if values.get("checkpoint_id"):
            statement = statement.where(CheckpointRow.id == values["checkpoint_id"])
        async with self.store.sessions() as session:
            row = await session.scalar(statement.order_by(CheckpointRow.id.desc()).limit(1))
        return await self._tuple(row) if row is not None else None

    async def alist(self, config, *, filter=None, before=None, limit=None):
        statement = select(CheckpointRow)
        if config:
            values = config["configurable"]
            statement = statement.where(CheckpointRow.thread_id == values["thread_id"])
            if "checkpoint_ns" in values:
                statement = statement.where(CheckpointRow.group_key == group(values["thread_id"], values["checkpoint_ns"]))
            if values.get("checkpoint_id"):
                statement = statement.where(CheckpointRow.id == values["checkpoint_id"])
        if before:
            statement = statement.where(CheckpointRow.id < before["configurable"]["checkpoint_id"])
        async with self.store.sessions() as session:
            rows = (await session.scalars(statement.order_by(CheckpointRow.id.desc()))).all()
        yielded = 0
        for row in rows:
            item = await self._tuple(row)
            if filter and any(item.metadata.get(k) != v for k, v in filter.items()):
                continue
            if limit is not None and yielded >= limit:
                return
            yielded += 1
            yield item

    async def _upsert(self, session, table, data, *, overwrite=False):
        dialect = self.store.engine.dialect.name
        if dialect in {"mysql", "mariadb"}:
            statement = mysql_insert(table).values(**data)
            changes = {key: value for key, value in data.items() if key not in {c.name for c in table.__table__.primary_key}}
            statement = statement.on_duplicate_key_update(**(changes if overwrite else {next(iter(data)): data[next(iter(data))]}))
        elif dialect == "sqlite":
            statement = sqlite_insert(table).values(**data)
            keys = [c.name for c in table.__table__.primary_key]
            statement = statement.on_conflict_do_update(index_elements=keys, set_={k: v for k, v in data.items() if k not in keys}) if overwrite else statement.on_conflict_do_nothing()
        else:
            raise ValueError("SQLCheckpointSaver supports MySQL/MariaDB and SQLite")
        await session.execute(statement)

    @sql_operation
    async def aput(self, config, checkpoint, metadata, new_versions):
        values = config["configurable"]
        thread, namespace = values["thread_id"], values.get("checkpoint_ns", "")
        data_type, data = self.serde.dumps_typed(checkpoint)
        meta_type, meta_data = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))
        async with self.store.transaction() as session:
            await self.store.assert_fence(session, thread)
            await self._upsert(session, CheckpointRow, dict(group_key=group(thread, namespace),
                id=checkpoint["id"], thread_id=thread, namespace=namespace, parent_id=values.get("checkpoint_id"),
                data_type=data_type, data=data, metadata_type=meta_type, metadata_data=meta_data))
        return self.config(thread, namespace, checkpoint["id"])

    @sql_operation
    async def aput_writes(self, config, writes, task_id, task_path=""):
        values = config["configurable"]
        key = group(values["thread_id"], values.get("checkpoint_ns", ""))
        async with self.store.transaction() as session:
            await self.store.assert_fence(session, values["thread_id"])
            for index, (channel, value) in enumerate(writes):
                index = WRITES_IDX_MAP.get(channel, index)
                data_type, data = self.serde.dumps_typed(value)
                await self._upsert(session, WriteRow, dict(group_key=key, checkpoint_id=values["checkpoint_id"],
                    task_id=task_id, index=index, channel=channel, task_path=task_path, data_type=data_type, data=data),
                    overwrite=index < 0)

    @sql_operation
    async def adelete_thread(self, thread_id):
        async with self.store.transaction() as session:
            groups = select(CheckpointRow.group_key).where(CheckpointRow.thread_id == thread_id)
            await session.execute(delete(WriteRow).where(WriteRow.group_key.in_(groups)))
            await session.execute(delete(CheckpointRow).where(CheckpointRow.thread_id == thread_id))
