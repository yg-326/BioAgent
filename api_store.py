"""Durable HTTP event feed and atomic run submission, on the existing SQL engine."""

from __future__ import annotations

import asyncio
import time
from uuid import uuid4

from sqlalchemy import JSON, Integer, String, UniqueConstraint, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from agent_types import utcnow
from resources import ConcurrentUpdate
from run_control import RunControl, RunControlRow
from runtime_store import (
    RunRow,
    RunSaveRow,
    RuntimeBase,
    TaskOwnerRow,
    scope_key,
    sql_operation,
)


class HTTPEventRow(RuntimeBase):
    __tablename__ = "bioagent_http_events"
    __table_args__ = (UniqueConstraint("run_key", "sequence"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_key: Mapped[str] = mapped_column(String(64), index=True)
    sequence: Mapped[int] = mapped_column(Integer)
    payload: Mapped[dict] = mapped_column(JSON)


class HTTPStore:
    def __init__(self, store):
        self.store = store
        self.control = RunControl(store)

    async def history(self, context, request, *, turns=6, max_chars=20000):
        """Reuse completed, authenticated turns; never accept client-supplied AI history.

        Query only the public turn fields, not entire code/evidence checkpoints.
        No schema migration is needed for this bounded first-version view.
        """
        if not request.session_id:
            return ()
        from langchain_core.messages import AIMessage, HumanMessage

        async with self.store.sessions() as session:
            rows = (await session.execute(select(
                RunRow.config["request"]["query"].as_string(),
                RunRow.state["result"]["markdown"].as_string(),
                RunRow.state["result"]["candidate"].as_string(),
            ).where(
                RunRow.state["owner_id"].as_string() == context.user_id,
                RunRow.config["request"]["task_id"].as_string() == request.task_id,
                RunRow.config["request"]["session_id"].as_string() == request.session_id,
                RunRow.state["terminal"].as_boolean().is_(True),
                RunRow.state["status"].as_string().in_(("complete", "partial")),
            ).order_by(RunRow.state["started_at"].as_string().desc(), RunRow.key).limit(turns))).all()
        selected, size = [], 0
        for query, markdown, candidate in rows:
            answer = markdown or candidate
            if not query or not answer:
                continue
            if size + len(query) + len(answer) > max_chars:
                break  # Keep complete recent turns, without silently slicing text.
            selected.append((HumanMessage(content=query), AIMessage(content=answer)))
            size += len(query) + len(answer)
        return tuple(message for pair in reversed(selected) for message in pair)

    @sql_operation
    async def reserve(self, key, state, config, *, control=None):
        encoded = self.store.registered_state(dict(state, preflight=True), 1)
        token = uuid4().hex if control else ""
        try:
            async with self.store.transaction() as session:
                session.add(RunRow(key=key, config=config, state=encoded, revision=1))
                session.add(RunSaveRow(key=key, revision=1, state=encoded, reason="http_queued"))
                session.add(RunControlRow(key=key, token=token,
                    worker_id=control.worker_id if control else "", phase="queued" if control else "idle",
                    expires=time.time() + control.ttl if control else 0))
                if state["request"]["mode"] != "answer":
                    session.add(TaskOwnerRow(key=scope_key(state["owner_id"], state["request"]["task_id"]), run_key=key))
        except IntegrityError as error:
            raise ConcurrentUpdate("Run ID exists or another analysis owns this task; query or resume it") from error
        return token

    async def append(self, key, payload):
        # Timestamp when the new event is received, not when history is replayed.
        payload = {"created_at": utcnow().isoformat(), **payload}
        await self.control.ensure(key, require_run=False)
        for attempt in range(32):
            try:
                return await self._append(key, payload)
            except (ConcurrentUpdate, IntegrityError):
                if attempt == 31:
                    raise ConcurrentUpdate("Event cursor is busy; retry reading the durable run state") from None
                await asyncio.sleep(min(0.005 * (attempt + 1), 0.05))

    @sql_operation
    async def _append(self, key, payload):
        # Runtime event sequences can repeat after an interrupted node is replayed.
        # The feed has its own monotonically increasing sequence; retain the runtime one.
        async with self.store.transaction() as session:
            from sqlalchemy import update

            row = await session.get(RunControlRow, key, with_for_update=True)
            sequence = row.event_sequence + 1
            changed = await session.execute(update(RunControlRow).where(
                RunControlRow.key == key, RunControlRow.event_sequence == row.event_sequence,
            ).values(event_sequence=sequence))
            if changed.rowcount != 1:
                raise ConcurrentUpdate("Event cursor changed concurrently")
            event = dict(payload, runtime_sequence=payload.get("sequence"), sequence=sequence)
            event["id"] = f"{key[:32]}{sequence:032x}"
            session.add(HTTPEventRow(id=event["id"], run_key=key, sequence=sequence, payload=event))
        return event

    @sql_operation
    async def events(self, key, *, after=0, limit=100):
        async with self.store.sessions() as session:
            rows = await session.scalars(select(HTTPEventRow).where(
                HTTPEventRow.run_key == key, HTTPEventRow.sequence > after
            ).order_by(HTTPEventRow.sequence).limit(limit))
            return [row.payload for row in rows]

    @sql_operation
    async def dependency_progress(self, key):
        async with self.store.sessions() as session:
            row = await session.scalar(select(HTTPEventRow).where(
                HTTPEventRow.run_key == key,
                HTTPEventRow.payload["data"]["dependency"]["stage"].as_string().is_not(None),
            ).order_by(HTTPEventRow.sequence.desc()).limit(1))
            return row.payload["data"]["dependency"] if row is not None else None

    @sql_operation
    async def rag_progress(self, key):
        async with self.store.sessions() as session:
            row = await session.scalar(select(HTTPEventRow).where(HTTPEventRow.run_key == key,
                HTTPEventRow.payload['data']['rag']['stage'].as_string().is_not(None)).order_by(HTTPEventRow.sequence.desc()).limit(1))
            return row.payload['data']['rag'] if row is not None else None

    @sql_operation
    async def latest(self, key):
        async with self.store.sessions() as session:
            row = await session.scalar(select(HTTPEventRow).where(HTTPEventRow.run_key == key)
                                       .order_by(HTTPEventRow.sequence.desc()).limit(1))
            return row.payload if row else None

    @sql_operation
    async def cursor(self, key, event_id):
        async with self.store.sessions() as session:
            row = await session.get(HTTPEventRow, event_id)
            if row is None or row.run_key != key:
                raise ConcurrentUpdate("Event cursor does not belong to this run")
            return row.sequence
