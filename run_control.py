"""SQL-backed dispatch ownership and cancellation; business state stays in RuntimeStore.

The dispatch lease covers API-local queues as well as active work. Runtime's
existing lease separately fences graph advancement. No broker or scheduler is
started by importing this module.
"""

from __future__ import annotations

import time
from uuid import uuid4

from sqlalchemy import Float, Integer, String, case, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from resources import ConcurrentUpdate, ResourceNotFound
from runtime_store import RunRow, RuntimeBase, retry_lease_busy, sql_operation


class RunControlRow(RuntimeBase):
    __tablename__ = "bioagent_run_controls"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    worker_id: Mapped[str] = mapped_column(String(64), default="")
    token: Mapped[str] = mapped_column(String(32), default="")
    phase: Mapped[str] = mapped_column(String(16), default="idle")
    expires: Mapped[float] = mapped_column(Float(precision=53), default=0)
    cancel_requested: Mapped[int] = mapped_column(Integer, default=0)
    event_sequence: Mapped[int] = mapped_column(Integer, default=0)


def control_snapshot(row, *, now=None):
    """The same lease interpretation for single-run and batched directory reads."""
    if row is None:
        return {"active": False, "phase": "idle", "cancel_requested": False}
    return {"active": bool(row.token and row.expires > (time.time() if now is None else now)),
            "phase": row.phase, "cancel_requested": bool(row.cancel_requested)}


class RunControl:
    def __init__(self, store, *, worker_id=None, ttl=30, poll_seconds=0.2):
        if ttl < 1 or not 0 < poll_seconds <= ttl / 3:
            raise ValueError("Control polling must fit within one third of the lease TTL")
        self.store = store
        self.worker_id = worker_id or uuid4().hex
        self.ttl, self.poll_seconds = ttl, poll_seconds

    @sql_operation
    async def ensure(self, key, *, require_run=True):
        """Lazily attach old runs, retaining the pre-migration event cursor."""
        from api_store import HTTPEventRow

        async with self.store.sessions() as session:
            if await session.get(RunControlRow, key) is not None:
                return
        try:
            async with self.store.transaction() as session:
                if require_run and await session.get(RunRow, key) is None:
                    raise ResourceNotFound("Run not found")
                if await session.get(RunControlRow, key) is None:
                    sequence = await session.scalar(select(HTTPEventRow.sequence).where(
                        HTTPEventRow.run_key == key).order_by(HTTPEventRow.sequence.desc()).limit(1))
                    session.add(RunControlRow(key=key, event_sequence=sequence or 0))
        except IntegrityError:
            # Another controller attached the same immutable run first.
            async with self.store.sessions() as session:
                if await session.get(RunControlRow, key) is None:
                    raise

    @sql_operation
    async def get(self, key):
        async with self.store.sessions() as session:
            row = await session.get(RunControlRow, key)
            return control_snapshot(row)

    @sql_operation
    async def claim(self, key, *, stopping=False, resume_pause=False):
        await self.ensure(key)
        token, now = uuid4().hex, time.time()
        async with self.store.transaction() as session:
            run = await session.get(RunRow, key, with_for_update=True)
            if run is None:
                raise ResourceNotFound("Run not found")
            if run.state.get("terminal"):
                raise ConcurrentUpdate("Run already finished")
            row = await session.get(RunControlRow, key, with_for_update=True)
            if row.token and row.expires > now:
                raise ConcurrentUpdate("Run is already queued or active in another worker")
            if row.cancel_requested and not stopping:
                raise ConcurrentUpdate("Cancellation is pending; inspect or retry cancellation before resuming")
            changed = await session.execute(update(RunControlRow).where(
                RunControlRow.key == key, RunControlRow.token == row.token,
                RunControlRow.expires == row.expires,
            ).values(worker_id=self.worker_id, token=token,
                     phase="stopping" if stopping else "resuming" if resume_pause else "queued",
                     expires=now + self.ttl))
            if changed.rowcount != 1:
                raise ConcurrentUpdate("Dispatch ownership changed concurrently")
        return token

    @sql_operation
    @retry_lease_busy
    async def renew(self, key, token):
        async with self.store.transaction() as session:
            # Recheck expiry after SQLite has granted the writer lock.
            now = time.time()
            changed = await session.execute(update(RunControlRow).where(
                RunControlRow.key == key, RunControlRow.token == token, RunControlRow.expires > now,
            ).values(expires=now + self.ttl))
            if changed.rowcount != 1:
                raise ConcurrentUpdate("Dispatch lease was lost; stop this worker's continuation")

    @sql_operation
    async def running(self, key, token):
        async with self.store.transaction() as session:
            changed = await session.execute(update(RunControlRow).where(
                RunControlRow.key == key, RunControlRow.token == token, RunControlRow.expires > time.time(),
                RunControlRow.cancel_requested == 0,
            ).values(phase=case((RunControlRow.phase.in_(("pausing", "resuming")), RunControlRow.phase), else_="running")))
            if changed.rowcount != 1:
                raise ConcurrentUpdate("Dispatch was cancelled or its lease was lost")

    @sql_operation
    async def release(self, key, token):
        async with self.store.transaction() as session:
            await session.execute(update(RunControlRow).where(
                RunControlRow.key == key, RunControlRow.token == token,
            ).values(worker_id="", token="", expires=0,
                     phase=case((RunControlRow.phase == "pausing", "paused"), else_="idle")))

    @sql_operation
    async def request_pause(self, key):
        """Persist a cooperative request under the existing dispatch fence."""
        async with self.store.transaction() as session:
            changed = await session.execute(update(RunControlRow).where(
                RunControlRow.key == key, RunControlRow.token != "",
                RunControlRow.expires > time.time(), RunControlRow.cancel_requested == 0,
                RunControlRow.phase.in_(("queued", "running", "pausing")),
            ).values(phase="pausing"))
            if changed.rowcount != 1:
                raise ConcurrentUpdate("Only queued or running work can be paused; refresh run state")

    @sql_operation
    async def consume_pause(self, key):
        # Only the resumed, runtime-fenced graph calls this after consuming the
        # checkpointed interrupt. A newer pause/cancel request is not cleared.
        async with self.store.transaction() as session:
            await session.execute(update(RunControlRow).where(
                RunControlRow.key == key, RunControlRow.phase == "resuming",
                RunControlRow.expires > time.time(), RunControlRow.cancel_requested == 0,
            ).values(phase="running"))

    @sql_operation
    async def request_cancel(self, key):
        await self.ensure(key)
        async with self.store.transaction() as session:
            run = await session.get(RunRow, key, with_for_update=True)
            if run is None:
                raise ResourceNotFound("Run not found")
            if not run.state.get("terminal"):
                await session.execute(update(RunControlRow).where(
                    RunControlRow.key == key).values(cancel_requested=1))
