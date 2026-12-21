"""Shared SQL run snapshots, execution receipts, call reservations and worker leases.

Uses the existing async SQLAlchemy engine. Schema creation is explicit; no sessions
or in-memory locks stand in for cross-worker ownership. Snapshots are audit/save
records; LangGraph still uses its injected persistent Checkpointer for scheduling.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import sys
import time
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from uuid import uuid4

from langchain_core.messages import messages_from_dict, messages_to_dict
from sqlalchemy import JSON, Float, Integer, String, delete, select, text, update
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from agent_types import AgentError
from interaction_approval import matches_recorded_request
from resources import ConcurrentUpdate, ResourceNotFound

_in_sql_operation = ContextVar("bioagent_sql_operation", default=False)
_held_leases = ContextVar("bioagent_held_run_leases", default=None)
RECOVERY_KEY = "_runtime_recovery"


@dataclass(frozen=True, slots=True)
class _HeldLease:
    token: str
    ttl: float
    renewal_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def sql_operation(method):
    """Finish a short SQL operation and its session cleanup before cancellation.

    Cancelling an aiosqlite await does not stop its underlying connection thread.
    Letting it outlive session cleanup can strand a writer during graph shutdown.
    The protected child is always awaited, including repeated caller cancellation.
    """
    @wraps(method)
    async def protected(*args, **kwargs):
        if _in_sql_operation.get():
            return await method(*args, **kwargs)

        async def complete():
            token = _in_sql_operation.set(True)
            try:
                return await method(*args, **kwargs)
            finally:
                _in_sql_operation.reset(token)

        operation = asyncio.create_task(complete())
        try:
            return await asyncio.shield(operation)
        except asyncio.CancelledError as primary:
            while not operation.done():
                try:
                    await asyncio.shield(operation)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            try:
                operation.result()  # Observe SQL failure without replacing cancellation.
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary, error, source='SQL completion during cancellation')
            raise

    return protected


class RuntimeBase(DeclarativeBase):
    pass


def scope_key(owner_id: str, task_id: str, run_id: str = "") -> str:
    return hashlib.sha256(json.dumps([owner_id, task_id, run_id], ensure_ascii=False).encode()).hexdigest()


def encode_state(state: dict) -> dict:
    result = dict(state)
    if "messages" in state:
        if not isinstance(state["messages"], list):
            _message_contract_error(state["messages"], "wrong_type")
        try:
            result["messages"] = messages_to_dict(state["messages"])
        except (TypeError, ValueError, KeyError, AttributeError):
            _message_contract_error(state["messages"], "invalid_message_objects")
    return json.loads(json.dumps(result, ensure_ascii=False))


def decode_state(state: dict) -> dict:
    result = dict(state)
    if "messages" in state:
        if not isinstance(state["messages"], list):
            _message_contract_error(state["messages"], "wrong_type")
        try:
            result["messages"] = messages_from_dict(state["messages"])
        except (TypeError, ValueError, KeyError, AttributeError):
            _message_contract_error(state["messages"], "invalid_message_encoding")
    return result


def _message_contract_error(value, code):
    # Local import: normal storage remains independent of graph validation.
    from state_contracts import StateContractError, StateIssue

    raise StateContractError((StateIssue('messages', code, 'original message list; Null is not Empty',
        'Null' if value is None else type(value).__name__),)) from None


class RunRow(RuntimeBase):
    __tablename__ = "bioagent_runs"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, default=0)
    state: Mapped[dict] = mapped_column(JSON, default=dict)
    config: Mapped[dict] = mapped_column(JSON)
    warning_saved: Mapped[int] = mapped_column(Integer, default=0)
    warning_emitted: Mapped[int] = mapped_column(Integer, default=0)
    active_seconds: Mapped[float] = mapped_column(Float, default=0)


class RunSaveRow(RuntimeBase):
    __tablename__ = "bioagent_run_saves"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, primary_key=True)
    state: Mapped[dict] = mapped_column(JSON)
    reason: Mapped[str] = mapped_column(String(128))


class LeaseRow(RuntimeBase):
    __tablename__ = "bioagent_worker_leases"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    token: Mapped[str] = mapped_column(String(32))
    expires: Mapped[float] = mapped_column(Float(precision=53))


class TaskOwnerRow(RuntimeBase):
    __tablename__ = "bioagent_task_owners"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_key: Mapped[str] = mapped_column(String(64))


class CallRow(RuntimeBase):
    __tablename__ = "bioagent_model_calls"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    run_key: Mapped[str] = mapped_column(String(64), index=True)
    role: Mapped[str] = mapped_column(String(64))
    reserved_tokens: Mapped[int] = mapped_column(Integer)
    charged_tokens: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32))
    record: Mapped[dict] = mapped_column(JSON)


class ReceiptRow(RuntimeBase):
    __tablename__ = "bioagent_execution_receipts"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))
    request: Mapped[dict] = mapped_column(JSON)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    environment: Mapped[dict] = mapped_column(JSON, default=dict)


class EnvironmentRow(RuntimeBase):
    __tablename__ = "bioagent_execution_environments"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    config_hash: Mapped[str] = mapped_column(String(64))
    metadata_: Mapped[dict] = mapped_column("metadata", JSON)

    # Files and parameters survive environment release; process memory does not.


class BudgetExhausted(AgentError):
    """The next operation cannot fit; pause without launching it."""


def retry_lease_busy(method):
    """Retry only SQLite write contention, in a fresh transaction each time."""
    @wraps(method)
    async def renew(*args, **kwargs):
        for attempt in range(3):
            try:
                return await method(*args, **kwargs)
            except OperationalError as exc:
                code = getattr(exc.orig, "sqlite_errorcode", 0) or 0
                if (not isinstance(exc.orig, sqlite3.OperationalError)
                        or (code & 255) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                        or attempt == 2):
                    raise
                import logging
                logging.getLogger(__name__).warning(
                    "SQLite lease contention %s retry %s/2", method.__qualname__, attempt + 1)
                await asyncio.sleep(0.1 * (2 ** attempt))
    return renew


class RuntimeStore:
    def __init__(self, engine: AsyncEngine):
        self.engine = engine
        self.sessions = async_sessionmaker(engine, expire_on_commit=False)
        from capability_persistence import register_writer
        register_writer(engine)

    @sql_operation
    async def approve_capability_scope(self, key, scope, *, actor, expected, migration=None, snapshot=None):
        from capability_persistence import approve
        return await approve(self, key, scope, actor=actor, expected=expected, migration=migration, snapshot=snapshot)

    async def capability_authority(self, key):
        from capability_persistence import authority
        return await authority(self, key)

    async def migrate_capability_scope(self, key, scope):
        from capability_migration import migrate_legacy_scope
        return await migrate_legacy_scope(self, key, scope)

    async def assert_fence(self, session, key):
        """Fence inherited/background writes, including after a suspended owner wakes.

        API admission and independent receipt writers do not hold a graph lease.
        A writer inheriting a Runtime lease must still own that exact token.
        """
        lease = (_held_leases.get() or {}).get(key)
        if lease is not None:
            row = await session.get(LeaseRow, key, with_for_update=True)
            if row is None or row.token != lease.token or row.expires <= time.time():
                raise ConcurrentUpdate("Runtime lease no longer permits this write")
            return row

    @staticmethod
    def registered_state(state, revision):
        encoded = encode_state(state)
        encoded.pop(RECOVERY_KEY, None)
        seed = dict(encoded, preflight=False)
        encoded[RECOVERY_KEY] = {"version": 1, "stage": "registered", "seed_revision": revision,
            "seed_digest": hashlib.sha256(json.dumps(seed, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            "checkpoint_id": None, "failure": None}
        return encoded

    @sql_operation
    async def register_start(self, key, state):
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            row = await session.get(RunRow, key, with_for_update=True)
            if row is None:
                raise ResourceNotFound("Run not found")
            if row.state:
                if row.state.get(RECOVERY_KEY, {}).get("version") != 1:
                    raise ConcurrentUpdate("Unversioned startup requires checkpoint reconciliation")
            else:
                revision = row.revision + 1
                encoded = self.registered_state(dict(state, preflight=False), revision)
                row.state, row.revision = encoded, revision
                session.add(RunSaveRow(key=key, revision=revision, state=encoded, reason="registered"))
        return await self.recovery_seed(key)

    @sql_operation
    async def recovery_seed(self, key):
        async with self.sessions() as session:
            row = await session.get(RunRow, key)
            control = row.state.get(RECOVERY_KEY, {}) if row else {}
            if control.get("version") != 1:
                raise ConcurrentUpdate("No verified startup seed")
            saved = await session.get(RunSaveRow, (key, control.get("seed_revision")))
            if saved is None or saved.reason not in {"registered", "http_queued"}:
                raise ConcurrentUpdate("Startup seed is unavailable")
            seed = dict(saved.state, preflight=False)
            seed.pop(RECOVERY_KEY, None)
            actual = hashlib.sha256(json.dumps(seed, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if (actual != control.get("seed_digest") or not matches_recorded_request(row.config.get("request"), seed["request"])
                    or seed.get("owner_id") != row.state.get("owner_id")
                    or scope_key(seed["owner_id"], seed["request"]["task_id"], seed["request"]["run_id"]) != key):
                raise ConcurrentUpdate("Startup seed differs from immutable run input")
            return decode_state(seed)

    @sql_operation
    async def reserve_automatic_repair(self, key, operation, signature, maximum):
        """Reserve a read-only correction before IO, fenced across restarts."""
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            row = await session.get(RunRow, key, with_for_update=True)
            if row is None or row.state.get('terminal'):
                return False
            control = dict(row.state.get(RECOVERY_KEY, {}))
            if control.get('version') != 1:
                return False
            repairs = dict(control.get('automatic_repairs', {}))
            entry = repairs.get(operation, {'attempts': 0, 'failures': []})
            if entry['attempts'] >= maximum or signature in entry['failures']:
                return False
            repairs[operation] = {'attempts': entry['attempts'] + 1, 'failures': [*entry['failures'], signature]}
            control['automatic_repairs'] = repairs
            row.state = {**row.state, RECOVERY_KEY: control}
            row.revision += 1
            session.add(RunSaveRow(key=key, revision=row.revision, state=row.state, reason='automatic_repair'))
            return True

    @sql_operation
    async def write_recovery(self, key, control):
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            row = await session.get(RunRow, key, with_for_update=True)
            old = row.state.get(RECOVERY_KEY, {})
            if (old.get("version") != 1 or row.state.get("terminal")
                    or any(control.get(k) != old.get(k) for k in ("version", "seed_revision", "seed_digest"))):
                raise ConcurrentUpdate("Recovery identity changed or run finished")
            row.state = {**row.state, RECOVERY_KEY: control}
            row.revision += 1
            session.add(RunSaveRow(key=key, revision=row.revision, state=row.state, reason="recovery"))

    @sql_operation
    async def execution_repair_operation(self, key, operation, *, completed=None, atomic_projection=False):
        """Persist an existing repair round before IO, deduplicated across checkpoints."""
        from execution_steps import repair_operation, repair_projection
        repair_operation(operation)
        if completed is not None:
            repair_projection({"operation": operation, "phase": "completed", "update": encode_state(completed)})
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            row = await session.get(RunRow, key, with_for_update=True)
            if row is None or row.state.get("terminal"):
                raise ConcurrentUpdate("Repair run is absent or finished")
            control = dict(row.state.get(RECOVERY_KEY, {}))
            if control.get("version") != 1:
                raise ConcurrentUpdate("Legacy run needs recovery reconciliation before automatic repair")
            operations = dict(control.get("execution_repairs", {}))
            old = operations.get(operation["id"])
            if old and old["operation"] != operation:
                raise ConcurrentUpdate("Repair operation identity changed")
            if atomic_projection:
                if completed is None or operation.get('kind') != 'public_plan_revision' or operation.get('action') != 'plan_revision':
                    raise ConcurrentUpdate('Atomic projection is limited to a completed public-resource plan revision')
                if old and old['phase'] == 'completed':
                    return {**old, 'update': decode_state(old['update'])}
            if completed is None and old:
                return {**old, **({"update": decode_state(old["update"])} if "update" in old else {})}
            if completed is not None and not old and not atomic_projection:
                raise ConcurrentUpdate("Repair must reserve its round before IO")
            value = {"operation": operation, "phase": "completed" if completed is not None else "reserved"}
            if completed is not None:
                value["update"] = encode_state(completed)
            operations[operation["id"]] = value
            control["execution_repairs"] = operations
            row.state = {**row.state, RECOVERY_KEY: control}
            row.revision += 1
            session.add(RunSaveRow(key=key, revision=row.revision, state=row.state, reason="execution_repair"))
            return None if completed is None else {**value, "update": decode_state(value["update"])}

    @sql_operation
    async def operation_calls(self, key, namespace):
        async with self.sessions() as session:
            rows = (await session.scalars(select(CallRow).where(CallRow.run_key == key))).all()
            return [{"id": r.id, "status": r.status, "role": r.role, "record": r.record} for r in rows
                    if r.record.get("operation_namespace") == namespace]

    @sql_operation
    async def run_config(self, key):
        async with self.sessions() as session:
            row = await session.get(RunRow, key)
            if row is None:
                raise ResourceNotFound("Run not found")
            return row.config

    @sql_operation
    async def execution_activity(self, owner_id, task_id, run_id, *, revision=False):
        async with self.sessions() as session:
            rows = (await session.scalars(select(ReceiptRow).where(
                ReceiptRow.request["owner_id"].as_string() == owner_id,
                ReceiptRow.request["task_id"].as_string() == task_id,
                ReceiptRow.request["run_id"].as_string() == run_id))).all()
            key = scope_key(owner_id, task_id, run_id)
            calls = (await session.scalars(select(CallRow).where(CallRow.run_key == key))).all()
            from execution_steps import stopped_unknown_dispositions
            run = await session.get(RunRow, key)
            closed = stopped_unknown_dispositions(run.state if run else {},
                receipts=[{'request':r.request, 'result':r.result} for r in rows])
            unresolved = [r.request['execution_id'] for r in rows if r.result is None
                          or (r.result.get('status') == 'unknown' and r.request['execution_id'] not in closed)]
            extra = {}
            if revision:
                tools = set()
                for receipt in rows:
                    recorded = receipt.environment.get('tool_calls')
                    if recorded is None:
                        recorded = ((receipt.result or {}).get('contract_report') or {}).get('calls', ())
                    if recorded:
                        tools.add(receipt.request.get('step_id'))
                    if any(c['state'] not in {'returned_valid', 'repaired', 'returned_error'} for c in recorded):
                        if receipt.request['execution_id'] not in unresolved:
                            unresolved.append(receipt.request['execution_id'])
                environments = await session.scalars(select(EnvironmentRow.metadata_).where(environment_run_condition(key)))
                extra = dict(tool_effects=tools, executed_steps={r.request.get('step_id') for r in rows},
                    execution_ids={r.request['execution_id'] for r in rows},
                    committed_steps={v['step_id'] for env in environments for v in env.get('steps', {}).values()
                                     if v.get('committed')})
            return {**extra, "receipts": bool(rows), "unresolved": bool(unresolved), "unresolved_execution_ids": unresolved,
                "environment": await session.scalar(select(EnvironmentRow.key).where(environment_run_condition(key)).limit(1)) is not None,
                "graph_calls": any(r.record.get("operation_namespace") for r in calls)}

    @sql_operation
    async def execution_requests(self, owner_id, task_id, run_id):
        """Original scoped requests, used to locate an interrupted Observation."""
        async with self.sessions() as session:
            rows = (await session.scalars(select(ReceiptRow).where(
                ReceiptRow.request['owner_id'].as_string() == owner_id,
                ReceiptRow.request['task_id'].as_string() == task_id,
                ReceiptRow.request['run_id'].as_string() == run_id))).all()
            return [dict(row.request) for row in rows]

    @asynccontextmanager
    async def transaction(self):
        """Serialize SQLite writers before reading; MySQL keeps row-level locks.

        Deferred SQLite read-to-write upgrades can deadlock when another API
        instance is updating control/heartbeats in the same database.
        """
        async with self.sessions() as session, session.begin():
            if self.engine.dialect.name == "sqlite":
                await session.execute(text("BEGIN IMMEDIATE"))
            yield session

    @asynccontextmanager
    async def fenced_transaction(self, lease_key):
        """Keep the lease row locked and renew it in the transaction that owns it."""
        lease = (_held_leases.get() or {}).get(lease_key)
        if lease is None:
            raise RuntimeError("A fenced transaction requires an acquired lease")
        # An independent SQLite heartbeat would wait on our own write lock.
        async with lease.renewal_lock, self.transaction() as session:
            row = await self.assert_fence(session, lease_key)
            yield session
            row.expires = time.time() + lease.ttl

    async def initialize(self, *, create_tables: bool = False):
        if create_tables:
            # Execution-end authorization reads cancellation facts even when no
            # API/RunControl object was constructed. Register before create_all.
            from run_control import RunControlRow  # noqa: F401
            async with self.engine.begin() as connection:
                await connection.run_sync(RuntimeBase.metadata.create_all)
                if self.engine.dialect.name == "sqlite":
                    from capability_persistence import install_sqlite_guards
                    await install_sqlite_guards(connection)

    @sql_operation
    async def open_run(self, key: str, config: dict):
        async with self.transaction() as session:
            row = await session.get(RunRow, key)
            if row is None:
                session.add(RunRow(key=key, config=config, state={}, revision=0))
            elif row.config != config:
                request = config.get('request')
                if (not isinstance(request, dict) or not matches_recorded_request(row.config.get('request'), request)
                        or {**row.config, 'request': request} != config):
                    raise ConcurrentUpdate("Immutable run configuration changed")

    @sql_operation
    async def load(self, key: str) -> dict:
        async with self.sessions() as session:
            row = await session.get(RunRow, key)
            if row is None:
                raise ResourceNotFound("Run not found")
            return decode_state(row.state) if row.state else {}

    @sql_operation
    async def save(self, key: str, state: dict, *, reason: str = "node", warning: bool = False,
                   expected_diagnostic: str | None = None):
        from capability_persistence import protect_state
        encoded = encode_state(state)
        if warning:
            encoded["budget_warning_saved"] = True
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            row = await session.get(RunRow, key, with_for_update=True)
            if row is None:
                raise ResourceNotFound("Run not found")
            if expected_diagnostic is not None and self.diagnostic_identity(row.state) != expected_diagnostic:
                from state_contracts import StateContractError, StateIssue
                raise StateContractError((StateIssue('recovery_diagnostic', 'stale_operation',
                    'unchanged authoritative execution/plan/approval', 'changed'),))
            protect_state(row.state, encoded)
            encoded.pop(RECOVERY_KEY, None)
            if RECOVERY_KEY in row.state:
                encoded[RECOVERY_KEY] = row.state[RECOVERY_KEY]
            revision = row.revision + 1
            changed = await session.execute(update(RunRow).where(
                RunRow.key == key, RunRow.revision == row.revision
            ).values(revision=revision, state=encoded, warning_saved=1 if warning else row.warning_saved))
            if changed.rowcount != 1:
                raise ConcurrentUpdate("Run save conflicted; current state must be reread")
            if reason not in {"generate", "review", "answer", "select_step", "step_review"}:
                session.add(RunSaveRow(key=key, revision=revision, state=encoded, reason=reason))

    @staticmethod
    def diagnostic_identity(state):
        """Version witness only; never an independently executable state copy."""
        from capability_contracts import AUTHORITY_KEY
        values = {key: state.get(key) for key in (
            'owner_id', 'plan', 'steps', 'step_id', 'binding_revision', 'executions',
            'execution_count', 'capability_scope_ref', 'final_capability_scope', 'approved_code', 'terminal')}
        values['_authority_reference'] = state.get(AUTHORITY_KEY, state.get('capability_scope_ref'))
        return hashlib.sha256(json.dumps(values,
            sort_keys=True, ensure_ascii=False).encode()).hexdigest()


    @sql_operation
    async def reopen_environment_preparation(self, key, expected, *, boundary_revision, checkpoint_id):
        """Operator-authorized recovery of a failed environment-only preparation."""
        from run_control import RunControlRow
        from capability_contracts import AUTHORITY_KEY
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            row = await session.get(RunRow, key, with_for_update=True)
            boundary = await session.get(RunSaveRow, (key, boundary_revision))
            if row is None or row.state != encode_state(expected) or boundary is None:
                raise ConcurrentUpdate("Environment recovery witness changed")
            current = decode_state(row.state)
            before = decode_state(boundary.state)
            if (not current.get("terminal") or current.get("status") != "failed"
                    or current.get("error_code") != "EnvironmentError" or boundary.reason != "await_decision"
                    or before.get("terminal") or not before.get("plan", {}).get("approved")
                    or before.get("decision_next") != "dependency_prepare"
                    or before.get("dependency_receipt")):
                raise ConcurrentUpdate("Only a failed, unprepared environment boundary can reopen")
            preserved = ("owner_id", "request", "plan", "steps", "executions", "execution_count",
                         "binding_revision", "capability_scope_ref", "final_capability_scope",
                         "environment_intent", "environment_candidate", AUTHORITY_KEY)
            if any(current.get(k) != before.get(k) for k in preserved):
                raise ConcurrentUpdate("Execution or approval facts changed after preparation")
            control = await session.get(RunControlRow, key)
            if control and (control.cancel_requested or control.expires > time.time()):
                raise ConcurrentUpdate("Active or cancelled dispatch prevents environment recovery")
            request = current["request"]
            receipts = (await session.scalars(select(ReceiptRow).where(
                ReceiptRow.request["owner_id"].as_string() == current["owner_id"],
                ReceiptRow.request["task_id"].as_string() == request["task_id"],
                ReceiptRow.request["run_id"].as_string() == request["run_id"]))).all()
            recorded = {e["request"]["execution_id"] for e in current.get("executions", ())}
            if (recorded != {r.request["execution_id"] for r in receipts}
                    or any(r.result is None or r.result.get("status") == "unknown"
                           or r.status in {"reserved", "running", "unknown"} for r in receipts)):
                raise ConcurrentUpdate("Original SQL execution receipts need reconciliation")
            task_key = scope_key(current["owner_id"], request["task_id"])
            owner = await session.get(TaskOwnerRow, task_key)
            if owner and owner.run_key != key:
                raise ConcurrentUpdate("Another run owns the task")
            if owner is None:
                session.add(TaskOwnerRow(key=task_key, run_key=key))
            recovery = dict(current.get(RECOVERY_KEY, {}))
            if recovery.get("environment_recovery"):
                raise ConcurrentUpdate("Environment recovery is already journaled")
            recovery["environment_recovery"] = {
                "phase": "checkpoint_pending", "actor": "operator",
                "source_revision": row.revision, "boundary_revision": boundary_revision,
                "source_checkpoint": checkpoint_id,
                "template_digest": current["environment_candidate"]["lock"]["template_digest"],
            }
            current.update(terminal=False, status="blocked", error_code="environment_checkpoint_pending",
                           result={}, pending_decision=None)
            current[RECOVERY_KEY] = recovery
            row.revision += 1
            row.state = encode_state(current)
            session.add(RunSaveRow(key=key, revision=row.revision, state=row.state,
                                   reason="environment_preparation_reopen"))
            return current

    @sql_operation
    async def complete_environment_recovery(self, key, source_checkpoint, new_checkpoint):
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            row = await session.get(RunRow, key, with_for_update=True)
            state = decode_state(row.state)
            recovery = dict(state[RECOVERY_KEY])
            marker = dict(recovery["environment_recovery"])
            if (marker["phase"] != "checkpoint_pending" or marker["source_checkpoint"] != source_checkpoint
                    or state.get("terminal") or state.get("error_code") != "environment_checkpoint_pending"):
                raise ConcurrentUpdate("Environment recovery checkpoint witness changed")
            marker.update(phase="ready", checkpoint_id=new_checkpoint)
            recovery["environment_recovery"] = marker
            state.update(status="running", error_code=None)
            state[RECOVERY_KEY] = recovery
            row.revision += 1
            row.state = encode_state(state)
            session.add(RunSaveRow(key=key, revision=row.revision, state=row.state,
                                   reason="environment_recovery_ready"))
            return state

    @sql_operation
    async def reopen_knowledge_plan(self, key, expected, checkpoint_id):
        """Explicit operator recovery only; keep terminal/approval journals immutable."""
        from agent_types import TaskPlan
        from capability_contracts import AUTHORITY_KEY, digest
        from knowledge_view import resolve_model_knowledge_refs
        from run_control import RunControlRow
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            row = await session.get(RunRow, key, with_for_update=True)
            if row is None or row.state != encode_state(expected):
                raise ConcurrentUpdate('Knowledge recovery state changed')
            state = decode_state(row.state)
            request = state['request']
            if (not state.get('terminal') or state.get('status') != 'failed'
                    or state.get('error_code') != 'InvalidResource' or state.get('executions')
                    or state.get('execution_count') or state.get(AUTHORITY_KEY)
                    or state.get('capability_scope_ref') or state.get('final_capability_scope')
                    or state.get('plan', {}).get('approved') or state.get('pending_decision')):
                raise ConcurrentUpdate('Only an unapproved, never executed knowledge plan may be reopened')
            receipt = await session.scalar(select(ReceiptRow.key).where(
                ReceiptRow.request['owner_id'].as_string() == state['owner_id'],
                ReceiptRow.request['task_id'].as_string() == request['task_id'],
                ReceiptRow.request['run_id'].as_string() == request['run_id']).limit(1))
            prior = await session.scalar(select(RunSaveRow.revision).where(RunSaveRow.key == key,
                RunSaveRow.reason.in_(['capability_approval', 'capability_migration', 'knowledge_plan_reopen'])).limit(1))
            control = await session.get(RunControlRow, key, with_for_update=True)
            if receipt is not None or prior is not None or (control is not None and (
                    control.cancel_requested or (control.token and control.expires > time.time()))):
                raise ConcurrentUpdate('Execution, approval, prior recovery or cancellation prevents reopening')
            old = TaskPlan.model_validate(state['plan'])
            draft = resolve_model_knowledge_refs(state, old.draft)
            if draft == old.draft:
                raise ConcurrentUpdate('No missing knowledge identity to repair')
            owner = await session.get(TaskOwnerRow, scope_key(state['owner_id'], request['task_id']), with_for_update=True)
            if owner is not None and owner.run_key != key:
                raise ConcurrentUpdate('Another run owns this task')
            if owner is None:
                session.add(TaskOwnerRow(key=scope_key(state['owner_id'], request['task_id']), run_key=key))
            repaired = TaskPlan(revision=old.revision + 1, binding_revision=old.binding_revision, draft=draft)
            state.update(plan=repaired.model_dump(mode='json'), terminal=False, status='blocked', result={},
                error_code='knowledge_plan_checkpoint_pending',
                plan_history=state.get('plan_history', []) + [state['plan']])
            recovery = dict(state.get(RECOVERY_KEY, {}))
            recovery['knowledge_plan'] = {'phase': 'checkpoint_pending', 'source_revision': row.revision,
                'source_checkpoint': checkpoint_id, 'plan_digest': digest(repaired), 'actor': 'operator'}
            state[RECOVERY_KEY] = recovery
            encoded = encode_state(state)
            revision = row.revision + 1
            changed = await session.execute(update(RunRow).where(RunRow.key == key,
                RunRow.revision == row.revision).values(state=encoded, revision=revision))
            if changed.rowcount != 1:
                raise ConcurrentUpdate('Knowledge recovery CAS failed')
            session.add(RunSaveRow(key=key, revision=revision, state=encoded, reason='knowledge_plan_reopen'))
        return state

    @sql_operation
    async def diagnostic_operation(self, key, operation_id, *, begin=False, update=None):
        """Journal read-only diagnostics in existing recovery metadata, under the run fence."""
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            row = await session.get(RunRow, key, with_for_update=True)
            if row is None or row.state.get('terminal'):
                raise ConcurrentUpdate('Diagnostic run is absent or finished')
            control = dict(row.state.get(RECOVERY_KEY, {}))
            if control.get('version') != 1:
                raise ConcurrentUpdate('Diagnostic requires authoritative recovery metadata')
            operations = dict(control.get('diagnostics', {}))
            entry = operations.get(operation_id)
            if entry is None:
                if not begin:
                    raise ConcurrentUpdate('Diagnostic operation was not registered')
                pending = row.state.get('pending_decision') or {}
                if pending.get('kind') != 'recovery' or not pending.get('execution_id'):
                    raise ConcurrentUpdate('Diagnostic requires an original execution recovery decision')
                entry = {'id': operation_id, 'record_revision': row.revision,
                         'execution_id': pending['execution_id'], 'decision_id': pending['id'],
                         'identity': self.diagnostic_identity(row.state), 'phase': 'registered'}
            entry = dict(entry)
            if update:
                if set(update) - {'phase', 'rag_id', 'rag_revision', 'error_code', 'error_type'}:
                    raise ValueError('Diagnostic cannot update execution identity or state')
                entry.update(update)
            if begin or update:
                operations[operation_id] = entry
                control['diagnostics'] = operations
                row.state = {**row.state, RECOVERY_KEY: control}
                row.revision += 1
            source = await session.get(RunSaveRow, (key, entry['record_revision']))
            if source is None:
                raise ConcurrentUpdate('Original diagnostic recovery record is unavailable')
            original = source.state.get('pending_decision')
            if not original or original.get('id') != entry['decision_id']:
                raise ConcurrentUpdate('Diagnostic origin does not match its immutable recovery record')
            return {**entry, 'original_decision': original,
                    'current_identity': self.diagnostic_identity(row.state)}

    @sql_operation
    async def claim_task(self, task_key: str, run_key: str):
        # A paused run retains task advancement ownership. Read-only answers do not call this.
        try:
            async with self.transaction() as session:
                row = await session.get(TaskOwnerRow, task_key)
                if row is None:
                    session.add(TaskOwnerRow(key=task_key, run_key=run_key))
                elif row.run_key != run_key:
                    raise ConcurrentUpdate("Another run owns this task; resume or explicitly stop it")
        except IntegrityError as error:
            raise ConcurrentUpdate("Task advancement was claimed concurrently") from error

    @sql_operation
    async def finish_run(self, key: str, state: dict) -> dict:
        """First terminal result wins; journal and task release commit atomically.

        The journal is authoritative if the separate graph checkpoint update
        fails. Resume must consult this record before scheduling graph nodes.
        """
        request = state["request"]
        if state.get("status") not in {"complete", "partial", "failed", "cancelled"}:
            raise ValueError("Only a terminal run can release task advancement ownership")
        if key != scope_key(state["owner_id"], request["task_id"], request["run_id"]):
            raise ValueError("Terminal state does not match the run identity")
        encoded = encode_state({**state, "terminal": True})
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            row = await session.get(RunRow, key, with_for_update=True)
            if row is None:
                raise ResourceNotFound("Run not found")
            if row.state.get("terminal"):
                return decode_state(row.state)
            from capability_persistence import protect_state
            protect_state(row.state, encoded)
            encoded.pop(RECOVERY_KEY, None)
            if RECOVERY_KEY in row.state:
                encoded[RECOVERY_KEY] = row.state[RECOVERY_KEY]
            revision = row.revision + 1
            changed = await session.execute(update(RunRow).where(
                RunRow.key == key, RunRow.revision == row.revision
            ).values(revision=revision, state=encoded))
            if changed.rowcount != 1:
                raise ConcurrentUpdate("Terminal save conflicted")
            session.add(RunSaveRow(key=key, revision=revision, state=encoded, reason="terminal"))
            await session.execute(delete(TaskOwnerRow).where(
                TaskOwnerRow.key == scope_key(state["owner_id"], request["task_id"]),
                TaskOwnerRow.run_key == key,
            ))
        return decode_state(encoded)

    @sql_operation
    async def release_task(self, task_key: str, run_key: str):
        async with self.transaction() as session:
            await session.execute(delete(TaskOwnerRow).where(
                TaskOwnerRow.key == task_key, TaskOwnerRow.run_key == run_key
            ))

    @sql_operation
    async def _acquire_lease(self, key, token, ttl):
        now = time.time()
        try:
            async with self.transaction() as session:
                changed = await session.execute(update(LeaseRow).where(
                    LeaseRow.key == key, LeaseRow.expires < now
                ).values(token=token, expires=now + ttl))
                if not changed.rowcount:
                    session.add(LeaseRow(key=key, token=token, expires=now + ttl))
        except IntegrityError as error:
            raise ConcurrentUpdate("Run is active in another worker") from error

    @sql_operation
    @retry_lease_busy
    async def _renew_lease(self, key, token, ttl):
        async with self.transaction() as session:
            changed = await session.execute(update(LeaseRow).where(
                LeaseRow.key == key, LeaseRow.token == token, LeaseRow.expires > time.time(),
            ).values(expires=time.time() + ttl))
            if changed.rowcount != 1:
                raise ConcurrentUpdate("Worker lease expired")

    @sql_operation
    async def _release_lease(self, key, token):
        async with self.transaction() as session:
            await session.execute(delete(LeaseRow).where(LeaseRow.key == key, LeaseRow.token == token))

    @asynccontextmanager
    async def lease(self, key: str, *, ttl: float = 30):
        token = uuid4().hex
        lease = _HeldLease(token, ttl)
        try:
            await self._acquire_lease(key, token, ttl)
        except asyncio.CancelledError:
            await self._release_lease(key, token)
            raise
        owner = asyncio.current_task()
        lost = False

        async def renew():
            nonlocal lost
            try:
                while True:
                    await asyncio.sleep(ttl / 3)
                    async with lease.renewal_lock:
                        await self._renew_lease(key, token, ttl)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                lost = True
                import logging
                from execution_evidence import exception_text
                logging.getLogger(__name__).warning('Runtime lease renewal failed key=%s:\n%s', key, exception_text(error))
                owner.cancel()

        heartbeat = asyncio.create_task(renew())
        context_token = _held_leases.set({**(_held_leases.get() or {}), key: lease})
        try:
            yield token
        finally:
            primary = sys.exception()
            _held_leases.reset(context_token)
            heartbeat.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat
            try:
                await self._release_lease(key, token)
            except Exception as error:
                if primary is None:
                    raise
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary, error, source='SQL lease release')
            if lost:
                raise ConcurrentUpdate("Worker lost its lease; continuation stopped")

    @sql_operation
    async def budget(self, key: str) -> dict:
        async with self.sessions() as session:
            row = await session.get(RunRow, key)
            if row is None:
                raise ResourceNotFound("Run not found")
            calls = (await session.scalars(select(CallRow).where(CallRow.run_key == key))).all()
            usage = {}
            for call in calls:
                for name, value in call.record.get("usage", {}).items():
                    usage[name] = usage.get(name, 0) + value
            return {"model_calls": len(calls), "charged_tokens": sum(c.charged_tokens for c in calls),
                    "unreported_calls": sum(not c.record.get("usage") for c in calls),
                    "active_seconds": row.active_seconds, "usage": usage,
                    "warning_saved": bool(row.warning_saved), "warning_emitted": bool(row.warning_emitted)}

    @sql_operation
    async def claim_warning(self, key):
        async with self.transaction() as session:
            changed = await session.execute(update(RunRow).where(
                RunRow.key == key, RunRow.warning_saved == 1, RunRow.warning_emitted == 0
            ).values(warning_emitted=1))
            return changed.rowcount == 1

    @sql_operation
    async def reserve_call(self, key: str, role: str, tokens: int, limits, metadata: dict) -> str:
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            row = await session.get(RunRow, key, with_for_update=True)
            if row is None:
                raise ResourceNotFound("Run not found")
            calls = (await session.scalars(select(CallRow).where(CallRow.run_key == key))).all()
            charged = sum(call.charged_tokens for call in calls)
            if limits.enforce_limits and (
                (limits.max_model_calls is not None and len(calls) >= limits.max_model_calls)
                or (limits.max_total_tokens is not None and charged + tokens > limits.max_total_tokens)
                or row.active_seconds >= limits.run_timeout_seconds
            ):
                raise BudgetExhausted("The next model call exceeds the remaining run budget")
            # Also serializes reservations on SQLite, where SELECT FOR UPDATE is absent.
            changed = await session.execute(update(RunRow).where(
                RunRow.key == key, RunRow.revision == row.revision
            ).values(revision=row.revision + 1))
            if changed.rowcount != 1:
                raise ConcurrentUpdate("Concurrent budget reservation conflicted")
            call_id = uuid4().hex
            session.add(CallRow(id=call_id, run_key=key, role=role, reserved_tokens=tokens,
                                charged_tokens=tokens, status="pending", record=metadata))
            return call_id

    @sql_operation
    async def finish_call(self, call_id: str, *, status: str, usage: dict, seconds: float):
        async with self.transaction() as session:
            row = await session.get(CallRow, call_id, with_for_update=True)
            if row is None:
                raise ResourceNotFound("Call reservation not found")
            if row.status != "pending":
                return
            total = usage.get("total_tokens")
            if total is None and "input_tokens" in usage and "output_tokens" in usage:
                total = usage["input_tokens"] + usage["output_tokens"]
            # Missing usage retains the estimate. A timeout/error is never charged as zero by default.
            row.charged_tokens = total if total is not None else row.reserved_tokens
            row.status = status
            row.record = {**row.record, "usage": usage, "elapsed_seconds": seconds,
                          "usage_reported": total is not None}

    @sql_operation
    async def add_active_time(self, key: str, seconds: float):
        async with self.transaction() as session:
            await session.execute(update(RunRow).where(RunRow.key == key).values(
                active_seconds=RunRow.active_seconds + max(0, seconds)
            ))

    @staticmethod
    def receipt_key(request) -> str:
        return scope_key(request.owner_id, request.task_id, request.run_id + ":" + request.execution_id)

    @sql_operation
    async def claim_execution(self, request, environment: dict) -> dict | None:
        from capability_contracts import FinalCapabilityScope
        if request.capability_scope and FinalCapabilityScope.model_validate(request.capability_scope).grant(request.step_id).tool_calls is not None:
            environment = {**environment, 'tool_calls': []}
        data = request.model_dump(mode="json")
        fingerprint = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        key = self.receipt_key(request)
        try:
            async with self.transaction() as session:
                await self.assert_fence(session, scope_key(request.owner_id, request.task_id, request.run_id))
                row = await session.get(ReceiptRow, key)
                if row is not None:
                    if row.fingerprint != fingerprint or row.environment != environment:
                        raise ConcurrentUpdate("Execution ID was reused with different code or environment")
                    return {"status": row.status, "result": row.result, "environment": row.environment}
                session.add(ReceiptRow(key=key, fingerprint=fingerprint, status="reserved",
                                       request=data, environment=environment))
        except IntegrityError as error:
            raise ConcurrentUpdate("Execution was submitted concurrently; read its receipt") from error
        return None

    @sql_operation
    async def record_execution_rejection(self, request, result, *, b2_rejection=False):
        """Insert a proven pre-submission refusal without claiming submission.

        An existing claim is immutable here, including an unresolved claim. The
        normal receipt writer/fence guards still apply to this terminal fact.
        """
        if (result.execution_id != request.execution_id or result.status != "error"
                or result.submission_state != "not_submitted"):
            raise ConcurrentUpdate("Only a matching pre-submission rejection can be recorded")
        data = request.model_dump(mode="json")
        fingerprint = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        key = self.receipt_key(request)
        environment = {"preflight": True}
        try:
            async with self.transaction() as session:
                await self.assert_fence(session, scope_key(request.owner_id, request.task_id, request.run_id))
                row = await session.get(ReceiptRow, key, with_for_update=True)
                if row is not None:
                    if row.fingerprint != fingerprint:
                        raise ConcurrentUpdate("Execution request does not match the saved receipt")
                    return {"status": row.status, "result": row.result, "environment": row.environment}
                if b2_rejection:
                    run_key = scope_key(request.owner_id, request.task_id, request.run_id)
                    from capability_persistence import authority
                    packet = await authority(self, run_key, session)
                    pinned = await self._environment_row(session, run_key, packet=packet)
                    approved = ((packet or {}).get('scope', {}).get('prepared') or {}).get('environment_binding')
                    if approved is not None:
                        from capability_contracts import digest
                        if (request.capability_authority != packet['reference']
                                or request.environment_binding_digest != digest(approved)
                                or pinned is None
                                or pinned.metadata_.get('environment_binding_digest') != digest(approved)):
                            raise ConcurrentUpdate('B2 rejection has no matching SQL-approved environment')
                    if pinned is not None:
                        environment.update(source="b2_code_gate", run_key=run_key, config_hash=pinned.config_hash,
                                           execution_image=pinned.metadata_.get("execution_image"))
                session.add(ReceiptRow(key=key, fingerprint=fingerprint, status="error",
                    request=data, environment=environment, result=result.model_dump(mode="json")))
        except IntegrityError:
            # A concurrent submitter owns the ID; its facts take precedence.
            saved = await self.get_execution(request)
            if saved is None:
                raise
            return saved
        return {"status": "error", "result": result.model_dump(mode="json"), "environment": environment}

    @sql_operation
    async def reserve_tool_call(self, request, call_id, tool_id, arguments_digest):
        """Record a live invocation, enforcing any approved hard budgets."""
        from capability_contracts import FinalCapabilityScope
        from capability_persistence import authority

        key = scope_key(request.owner_id, request.task_id, request.run_id)
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            # Serialize reservations for this run before reading approval and receipts.
            run = await session.get(RunRow, key, with_for_update=True)
            packet = await authority(self, key, session) if run is not None else None
            if packet is None or request.capability_scope != packet['scope'] or request.capability_authority != packet['reference']:
                raise ConcurrentUpdate('Tool call has no current SQL authority')
            policy = FinalCapabilityScope.model_validate(packet['scope']).grant(request.step_id).tool_calls
            if policy is None or request.step_context is None:
                raise ConcurrentUpdate('An explicit Tool call policy and Step attempt are required')
            rule = next((rule for rule in policy.calls if rule.tool_ref.id == tool_id), None)
            if rule is None:
                raise ConcurrentUpdate('Tool is outside the approved call policy')
            row = await session.get(ReceiptRow, self.receipt_key(request), with_for_update=True)
            expected = hashlib.sha256(json.dumps(request.model_dump(mode='json'), sort_keys=True).encode()).hexdigest()
            if row is None or row.fingerprint != expected or row.status != 'running' or row.result is not None:
                raise ConcurrentUpdate('Tool call requires its original live execution claim')
            own = list(row.environment.get('tool_calls', ()))
            prior = next((call for call in own if call['call_id'] == call_id), None)
            if prior is not None:
                raise ConcurrentUpdate('Original Tool reservation must be reconciled, never invoked again')
            rows = (await session.scalars(select(ReceiptRow).where(
                ReceiptRow.request['owner_id'].as_string() == request.owner_id,
                ReceiptRow.request['task_id'].as_string() == request.task_id,
                ReceiptRow.request['run_id'].as_string() == request.run_id,
                ReceiptRow.request['step_id'].as_string() == request.step_id,
            ).with_for_update())).all()
            calls = []
            business_failures = []
            for receipt in rows:
                recorded = receipt.environment.get('tool_calls')
                if recorded is None:
                    recorded = ((receipt.result or {}).get('contract_report') or {}).get('calls', ())
                if any(call['state'] not in {'returned_valid', 'repaired', 'returned_error'} for call in recorded):
                    raise ConcurrentUpdate('An earlier Tool outcome requires reconciliation; no new call is authorized')
                business_failures.extend(call for call in recorded if call['state'] == 'returned_error')
                step = receipt.request.get('step_context') or {}
                if (step.get('signature') == request.step_context.signature
                        and step.get('attempt') == request.step_context.attempt):
                    calls.extend(recorded)
            if business_failures:
                from parameter_contracts import check_tool_continuation
                from resources import InvalidResource, ResourceRecord

                environment = await self._environment_row(session, key, config_hash=row.environment.get('config_hash'))
                metadata = environment.metadata_ if environment is not None else {}
                records = [ResourceRecord.model_validate(value) for value in metadata.get('manifest', {}).get('resources', ())]
                current_tool = next((record for record in records if record.id == tool_id), None)
                if current_tool is None:
                    raise ConcurrentUpdate('Original Tool failure requires reconciliation with the pinned environment')
                try:
                    check_tool_continuation(business_failures, current_tool, records,
                        metadata.get('config', {}).get('tool_reexecution_policies', ()))
                except InvalidResource as error:
                    raise ConcurrentUpdate(str(error)) from error
            if ((policy.max_calls_per_step_attempt is not None and len(calls) >= policy.max_calls_per_step_attempt)
                    or (rule.max_calls is not None and sum(call['tool_id'] == tool_id for call in calls) >= rule.max_calls)):
                raise ConcurrentUpdate('Approved Step/Attempt Tool call budget exhausted')
            own.append({'call_id': call_id, 'tool_id': tool_id, 'tool_revision': rule.tool_ref.revision,
                'arguments_digest': arguments_digest, 'policy_digest': policy.digest, 'state': 'started'})
            row.environment = {**row.environment, 'tool_calls': own}

    @sql_operation
    async def finish_tool_call(self, request, call_id, state, result_digest):
        if state not in {'returned_valid', 'returned_invalid', 'returned_error'}:
            raise ConcurrentUpdate('Only a known Tool response can complete its reservation')
        async with self.transaction() as session:
            await self.assert_fence(session, scope_key(request.owner_id, request.task_id, request.run_id))
            row = await session.get(ReceiptRow, self.receipt_key(request), with_for_update=True)
            if row is None or row.result is not None:
                raise ConcurrentUpdate('Original Tool execution is no longer live')
            calls = [dict(call) for call in row.environment.get('tool_calls', ())]
            call = next((call for call in calls if call['call_id'] == call_id), None)
            if call is not None and call['state'] == state and call.get('result_digest') == result_digest:
                return  # Repeated persistence of the same fact never invokes the Tool.
            if call is None or call['state'] != 'started':
                raise ConcurrentUpdate('Tool reservation is missing or already completed')
            call.update(state=state, result_digest=result_digest)
            row.environment = {**row.environment, 'tool_calls': calls}

    @sql_operation
    async def mark_execution(self, request, status: str, result=None, *, completion_digest=None):
        async with self.transaction() as session:
            row = await session.get(ReceiptRow, self.receipt_key(request), with_for_update=True)
            if row is None:
                raise ResourceNotFound("Execution receipt not found")
            if row.result is not None:
                if result is not None and row.result != result.model_dump(mode="json"):
                    raise ConcurrentUpdate("Completed execution receipt cannot be replaced")
                return
            if completion_digest is not None:
                if (len(completion_digest) != 64 or result is None or result.status not in {'success', 'error'}
                        or result.error_code != 'collection_failed' or row.status != 'running'):
                    raise ConcurrentUpdate('Completion evidence requires an original running computation')
                row.environment = {**row.environment, 'completion_digest': completion_digest}
            row.status = status
            row.result = result.model_dump(mode="json") if result is not None else None

    @sql_operation
    async def reconcile_execution(self, request, result, *, environment):
        """Accept a verified late receipt; normal completed receipts remain immutable."""
        if result.execution_id != request.execution_id or result.status == "unknown":
            raise ConcurrentUpdate("Recovery requires this execution's confirmed terminal receipt")
        expected = hashlib.sha256(json.dumps(request.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()
        async with self.transaction() as session:
            row = await session.get(ReceiptRow, self.receipt_key(request), with_for_update=True)
            if row is None or row.fingerprint != expected or row.environment != environment:
                raise ConcurrentUpdate("Recovered receipt does not match the saved execution/environment")
            processing = row.result is not None and row.result.get("error_code") == "collection_failed"
            if processing and row.result["status"] == "error" and result.status == "success":
                raise ConcurrentUpdate("Collection cannot convert a failed computation to success")
            if row.result is not None and row.result.get("status") != "unknown" and not processing:
                from agent_types import ExecutionResult

                return ExecutionResult.model_validate(row.result)
            if row.status not in {"running", "unknown"} and not processing:
                raise ConcurrentUpdate("Only a submitted unresolved execution can be reconciled")
            row.status, row.result = result.status, result.model_dump(mode="json")
        return result

    @sql_operation
    async def get_execution(self, request):
        async with self.sessions() as session:
            row = await session.get(ReceiptRow, self.receipt_key(request))
            if row is None:
                return None
            if row.fingerprint != hashlib.sha256(json.dumps(request.model_dump(mode="json"), sort_keys=True).encode()).hexdigest():
                raise ConcurrentUpdate("Execution request does not match the saved receipt")
            return {"status": row.status, "result": row.result, "environment": row.environment}

    async def _environment_row(self, session, key, *, config_hash=None, binding_digest=None,
                               packet=None, current=False, for_update=False):
        """Select current approved or receipt-pinned identity in the caller's transaction."""
        from capability_persistence import authority
        if binding_digest is None and (config_hash is None or current):
            packet = packet if packet is not None else await authority(self, key, session)
            approved = ((packet or {}).get('scope', {}).get('prepared') or {}).get('environment_binding')
            if approved is not None:
                from capability_contracts import digest
                binding_digest = digest(approved)
        row_key = scope_key('@environment', key, binding_digest) if binding_digest else key
        row = await session.get(EnvironmentRow, row_key, with_for_update=for_update)
        if row is None and binding_digest:
            legacy = await session.get(EnvironmentRow, key, with_for_update=for_update)
            if legacy is not None and legacy.metadata_.get('environment_binding_digest') == binding_digest:
                row = legacy
        if config_hash is not None:
            if not current and binding_digest is None and (row is None or row.config_hash != config_hash):
                statement = select(EnvironmentRow).where(environment_run_condition(key), EnvironmentRow.config_hash == config_hash)
                if for_update:
                    statement = statement.with_for_update()
                pinned = await session.scalar(statement)
                if pinned is not None:
                    row = pinned
            if row is not None and row.config_hash != config_hash:
                raise ConcurrentUpdate('Pinned execution environment configuration changed')
        return row

    @sql_operation
    async def environment(self, key: str, *, config_hash=None, metadata=None, binding_digest=None) -> dict | None:
        # A protected Run may have sequential approved environments. Each slot
        # keeps the original hash immutable; legacy Run keys retain their rules.
        from capability_persistence import authority
        async with self.transaction() as session:
            packet = await authority(self, key, session)
            approved = ((packet or {}).get('scope', {}).get('prepared') or {}).get('environment_binding')
            if binding_digest is None and metadata is not None and approved is not None:
                from capability_contracts import digest
                binding_digest = digest(approved)
            row_key = scope_key('@environment', key, binding_digest) if binding_digest is not None else key
            if metadata is not None:
                await self.assert_fence(session, key)
            row = await self._environment_row(session, key, config_hash=config_hash,
                binding_digest=binding_digest, packet=packet, current=metadata is not None or config_hash is None)
            if row is None:
                if metadata is not None:
                    if binding_digest is not None:
                        from capability_contracts import digest
                        if (approved is None or digest(approved) != binding_digest
                                or metadata.get('environment_binding_digest') != binding_digest
                                or metadata.get('execution_image') != approved['image']):
                            raise ConcurrentUpdate('Environment slot requires the current SQL-approved Binding')
                        pending = await session.scalars(select(ReceiptRow).where(
                            ReceiptRow.request['owner_id'].as_string() == packet['scope']['owner_id'],
                            ReceiptRow.request['task_id'].as_string() == packet['scope']['task_id'],
                            ReceiptRow.request['run_id'].as_string() == packet['scope']['run_id']))
                        if any(r.status in {'reserved','running','unknown'} or r.result is None
                               or r.result.get('status') == 'unknown' for r in pending):
                            raise ConcurrentUpdate('Reconcile existing executions before preparing another environment')
                        metadata = {**metadata, 'run_key':key, 'preparation_authority':packet['reference']}
                    session.add(EnvironmentRow(key=row_key, config_hash=config_hash, metadata_=metadata))
                    return metadata
                return None
            if config_hash is not None and row.config_hash != config_hash:
                raise ConcurrentUpdate("Pinned execution environment configuration changed")
            return dict(row.metadata_)

    @sql_operation
    async def update_environment(self, key: str, metadata: dict):
        async with self.transaction() as session:
            await self.assert_fence(session, key)
            binding = metadata.get('environment_binding_digest')
            row = await self._environment_row(session, key, binding_digest=binding, for_update=True)
            if row is None:
                raise ResourceNotFound("Execution environment not found")
            if row.config_hash != metadata.get('config_hash') or any(
                    row.metadata_.get(k) != metadata.get(k) for k in ('config','execution_image','environment_binding_digest')):
                raise ConcurrentUpdate('Pinned execution environment configuration changed')
            row.metadata_ = metadata

    @sql_operation
    async def environment_history(self, key):
        async with self.transaction() as session:
            rows = (await session.scalars(select(EnvironmentRow).where(
                environment_run_condition(key)))).all()
            return [dict(row.metadata_) for row in rows]


def environment_run_condition(key):
    """All slots belonging to one Run, including its original historical row."""
    return (EnvironmentRow.key == key) | (EnvironmentRow.metadata_['run_key'].as_string() == key)


# Register transparent history storage after the ORM models and store are defined.
import state_content as _state_content  # noqa: E402,F401
