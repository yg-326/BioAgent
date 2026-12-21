"""Durable compute outbox, separate from graph dispatch and execution receipts.

The optional extension uses its own metadata: enabling it must not silently
change the storage baseline currently maintained by the platform migration.
Business results still live in RuntimeStore's existing receipt table.
"""

from __future__ import annotations

import hashlib
import json
import time
from uuid import uuid4

from sqlalchemy import JSON, Float, Integer, String, inspect, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from agent_types import ExecutionRequest, ExecutionResult
from planning import fingerprint
from repository import identifier_type
from resources import ConcurrentUpdate, ResourceNotFound
from runtime_store import ReceiptRow, RuntimeStore, scope_key, sql_operation


class BackgroundBase(DeclarativeBase):
    pass


class ExecutionDispatchRow(BackgroundBase):
    __tablename__ = "bioagent_compute_dispatches"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(identifier_type(128), index=True)
    run_key: Mapped[str] = mapped_column(String(64), index=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    request: Mapped[dict] = mapped_column(JSON)
    phase: Mapped[str] = mapped_column(String(16), default="pending")
    token: Mapped[str] = mapped_column(String(32), default="")
    expires: Mapped[float] = mapped_column(Float(precision=53), default=0)
    created: Mapped[float] = mapped_column(Float(precision=53))
    started: Mapped[float] = mapped_column(Float(precision=53), default=0)
    cancel_requested: Mapped[int] = mapped_column(Integer, default=0)
    stop_confirmed: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str] = mapped_column(String(128), default="")


class BackgroundStore:
    def __init__(self, runtime: RuntimeStore):
        self.runtime = runtime
        self.sessions = runtime.sessions

    async def initialize(self, *, create_tables=False):
        if create_tables:
            async with self.runtime.engine.begin() as connection:
                await connection.run_sync(BackgroundBase.metadata.create_all)
        async with self.runtime.engine.connect() as connection:
            def check(conn):
                inspector = inspect(conn)
                name = ExecutionDispatchRow.__tablename__
                if name not in inspector.get_table_names():
                    raise RuntimeError("Compute extension missing; run python -m celery_worker init-db")
                actual = {item["name"] for item in inspector.get_columns(name)}
                if actual != set(ExecutionDispatchRow.__table__.columns.keys()):
                    raise RuntimeError("Compute extension schema mismatch; explicit migration required")
                if inspector.get_pk_constraint(name)["constrained_columns"] != ["key"]:
                    raise RuntimeError("Compute extension primary key mismatch")
            await connection.run_sync(check)

    @staticmethod
    def key(request):
        return RuntimeStore.receipt_key(request)

    @staticmethod
    def _view(row):
        return {column.name: getattr(row, column.name) for column in ExecutionDispatchRow.__table__.columns}

    @sql_operation
    async def get(self, key):
        async with self.sessions() as session:
            row = await session.get(ExecutionDispatchRow, key)
            if row is None:
                raise ResourceNotFound("Background execution not found")
            return self._view(row)

    @sql_operation
    async def reserve(self, request: ExecutionRequest):
        data, key = request.model_dump(mode="json"), self.key(request)
        try:
            async with self.runtime.transaction() as session:
                row = await session.get(ExecutionDispatchRow, key)
                if row is None:
                    session.add(ExecutionDispatchRow(key=key, owner_id=request.owner_id,
                        run_key=scope_key(request.owner_id, request.task_id, request.run_id),
                        fingerprint=fingerprint(data), request=data, created=time.time()))
        except IntegrityError:
            pass  # Concurrent insert: verify the winning immutable request below.
        row = await self.get(key)
        if row["fingerprint"] != fingerprint(data):
            raise ConcurrentUpdate("Execution ID was reused with a different background request")
        return row

    @sql_operation
    async def published(self, key):
        async with self.runtime.transaction() as session:
            await session.execute(update(ExecutionDispatchRow).where(
                ExecutionDispatchRow.key == key, ExecutionDispatchRow.phase == "pending",
                ExecutionDispatchRow.cancel_requested == 0).values(phase="queued", error=""))

    @sql_operation
    async def publish_failed(self, key, error):
        async with self.runtime.transaction() as session:
            await session.execute(update(ExecutionDispatchRow).where(
                ExecutionDispatchRow.key == key, ExecutionDispatchRow.phase == "pending"
            ).values(error=type(error).__name__[:128]))

    @sql_operation
    async def pending(self, *, limit=20, owner_id=None):
        async with self.sessions() as session:
            statement = select(ExecutionDispatchRow).where(
                ExecutionDispatchRow.phase == "pending", ExecutionDispatchRow.cancel_requested == 0
            )
            if owner_id is not None:
                statement = statement.where(ExecutionDispatchRow.owner_id == owner_id)
            rows = (await session.scalars(statement.order_by(ExecutionDispatchRow.created)
                                         .limit(min(max(limit, 1), 100)))).all()
            return [self._view(row) for row in rows if owner_id is None or row.owner_id == owner_id]

    @sql_operation
    async def requeue_unstarted(self, *, owner_id=None):
        """Explicit recovery after broker loss; a live claim or submitted code is excluded."""
        async with self.runtime.transaction() as session:
            statement = update(ExecutionDispatchRow).where(
                ExecutionDispatchRow.phase.in_(("queued", "claimed")),
                ExecutionDispatchRow.started == 0, ExecutionDispatchRow.expires <= time.time(),
                ExecutionDispatchRow.cancel_requested == 0)
            if owner_id is not None:
                statement = statement.where(ExecutionDispatchRow.owner_id == owner_id)
            await session.execute(statement.values(phase="pending", token="", expires=0))

    @sql_operation
    async def for_run(self, owner_id, task_id, run_id):
        async with self.sessions() as session:
            rows = (await session.scalars(select(ExecutionDispatchRow).where(
                ExecutionDispatchRow.run_key == scope_key(owner_id, task_id, run_id)))).all()
            return [self._view(row) for row in rows]

    @sql_operation
    async def claim(self, key, ttl):
        token, now = uuid4().hex, time.time()
        async with self.runtime.transaction() as session:
            changed = await session.execute(update(ExecutionDispatchRow).where(
                ExecutionDispatchRow.key == key, ExecutionDispatchRow.phase.in_(("pending", "queued")),
                ExecutionDispatchRow.cancel_requested == 0,
            ).values(phase="claimed", token=token, expires=now + ttl))
            return token if changed.rowcount == 1 else None

    @sql_operation
    async def renew(self, key, token, ttl):
        async with self.runtime.transaction() as session:
            changed = await session.execute(update(ExecutionDispatchRow).where(
                ExecutionDispatchRow.key == key, ExecutionDispatchRow.token == token,
                ExecutionDispatchRow.expires > time.time(),
                ExecutionDispatchRow.phase.in_(("claimed", "running")),
            ).values(expires=time.time() + ttl))
            if changed.rowcount != 1:
                raise ConcurrentUpdate("Background execution lease lost")

    @sql_operation
    async def start(self, key, token):
        async with self.runtime.transaction() as session:
            changed = await session.execute(update(ExecutionDispatchRow).where(
                ExecutionDispatchRow.key == key, ExecutionDispatchRow.token == token,
                ExecutionDispatchRow.phase == "claimed", ExecutionDispatchRow.expires > time.time(),
                ExecutionDispatchRow.cancel_requested == 0,
            ).values(phase="running", started=time.time()))
            return changed.rowcount == 1

    @sql_operation
    async def request_cancel(self, key):
        async with self.runtime.transaction() as session:
            await session.execute(update(ExecutionDispatchRow).where(
                ExecutionDispatchRow.key == key).values(cancel_requested=1))

    @staticmethod
    async def _receipt(session, request, result, *, recovered=False):
        key = RuntimeStore.receipt_key(request)
        receipt = await session.get(ReceiptRow, key, with_for_update=True)
        if receipt is None:
            digest = hashlib.sha256(json.dumps(request.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()
            session.add(ReceiptRow(key=key, fingerprint=digest,
                status=result.status, request=request.model_dump(mode="json"),
                result=result.model_dump(mode="json"), environment={"background_key": key}))
        elif receipt.result is not None:
            prior = ExecutionResult.model_validate(receipt.result)
            if recovered and (prior.status == "unknown" or prior.error_code == "collection_failed"):
                if prior.error_code == "collection_failed" and prior.status == "error" and result.status == "success":
                    raise ConcurrentUpdate("Result collection cannot turn a failed computation into success")
                receipt.status, receipt.result = result.status, result.model_dump(mode="json")
            else:
                return prior
        else:
            receipt.status, receipt.result = result.status, result.model_dump(mode="json")
        return result

    @sql_operation
    async def stop_before_start(self, key, *, status="cancelled", result=None):
        """CAS forbids a later consumer from starting; receipt and dispatch commit together."""
        async with self.runtime.transaction() as session:
            row = await session.get(ExecutionDispatchRow, key, with_for_update=True)
            if row is None:
                raise ResourceNotFound("Background execution not found")
            changed = await session.execute(update(ExecutionDispatchRow).where(
                ExecutionDispatchRow.key == key, ExecutionDispatchRow.phase.in_(("pending", "queued", "claimed"))
            ).values(phase="finished", cancel_requested=1, token="", expires=0, stop_confirmed=1))
            if changed.rowcount != 1:
                return False
            request = ExecutionRequest.model_validate(row.request)
            if result is not None and (result.execution_id != request.execution_id or result.submission_state != "not_submitted"):
                raise ConcurrentUpdate("Pre-start rejection needs exact non-submission evidence")
            from execution import execution_outcome
            await self._receipt(session, request, result or execution_outcome(request,
                status=status, phase="dispatch", submission="not_submitted", code="dispatch_"+status,
                summary="Cancelled before code submission" if status == "cancelled" else "Queue wait limit reached; no code submitted"))
        return True

    @sql_operation
    async def finish(self, key, token, result, *, stopped=False):
        async with self.runtime.transaction() as session:
            row = await session.get(ExecutionDispatchRow, key, with_for_update=True)
            if row is None or row.token != token or row.expires <= time.time():
                raise ConcurrentUpdate("Stale background execution completion")
            if result.execution_id != row.request["execution_id"]:
                raise ConcurrentUpdate("Execution returned another request's receipt")
            changed = await session.execute(update(ExecutionDispatchRow).where(
                ExecutionDispatchRow.key == key, ExecutionDispatchRow.token == token,
                ExecutionDispatchRow.expires > time.time(),
                ExecutionDispatchRow.phase.in_(("claimed", "running")),
            ).values(phase="unknown" if result.status == "unknown" or result.error_code == "collection_failed" else "finished", token="", expires=0,
                     stop_confirmed=int(stopped), error="ResultProcessingPending" if result.error_code == "collection_failed" else "OutcomeUnknown" if result.status == "unknown" else ""))
            if changed.rowcount != 1:
                raise ConcurrentUpdate("Background execution changed before completion")
            # Unknown is recoverable, never a fabricated immutable terminal receipt.
            if result.status != "unknown":
                result = await self._receipt(session, ExecutionRequest.model_validate(row.request), result)
        return result

    @sql_operation
    async def result(self, row):
        if row['phase'] in {'claimed', 'running'}:
            if row['expires'] > time.time():
                return None  # The backend can publish before the worker retires its dispatch token.
            return ExecutionResult(execution_id=row['request']['execution_id'], status='unknown',
                summary='Background consumer expired; reconcile the original execution without resubmission')
        request = ExecutionRequest.model_validate(row["request"])
        receipt = await self.runtime.get_execution(request)
        if receipt and receipt["result"] is not None:
            return ExecutionResult.model_validate(receipt["result"])
        if row["phase"] == "unknown":
            return ExecutionResult(execution_id=request.execution_id, status="unknown",
                summary="Background outcome requires receipt inspection; code was not resubmitted")
        return None

    @sql_operation
    async def reconcile(self, key, result):
        """Record a readonly recovered receipt only after the prior consumer retired."""
        if result.status not in {"success", "error", "timeout", "cancelled"} or result.error_code == "collection_failed":
            return
        async with self.runtime.transaction() as session:
            row = await session.get(ExecutionDispatchRow, key, with_for_update=True)
            if row is None or result.execution_id != row.request["execution_id"]:
                raise ConcurrentUpdate("Recovered background identity mismatch")
            changed = await session.execute(update(ExecutionDispatchRow).where(
                ExecutionDispatchRow.key == key, ExecutionDispatchRow.phase.in_(("unknown", "running", "claimed")),
                ExecutionDispatchRow.expires <= time.time(),
            ).values(phase="finished", token="", expires=0, error=""))
            if changed.rowcount == 1:
                await self._receipt(session, ExecutionRequest.model_validate(row.request), result, recovered=True)
