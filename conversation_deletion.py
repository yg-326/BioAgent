"""Owner-scoped deletion of settled conversations with durable file cleanup."""
from __future__ import annotations

import asyncio
import hashlib
import re
import shutil
import time
from pathlib import Path

from sqlalchemy import JSON, String, delete, select
from sqlalchemy.orm import Mapped, mapped_column

from api_store import HTTPEventRow
from repository import ResourceRow, RevisionRow, TaskBindingHead, TaskBindingRow
from resources import ArtifactReference, ConcurrentUpdate, ResourceNotFound, UserContext
from run_control import RunControlRow
from runtime_store import CallRow, EnvironmentRow, RunRow, RunSaveRow, RuntimeBase, TaskOwnerRow, scope_key
from shared_checkpointer import CheckpointRow, WriteRow
from planning import fingerprint


class ConversationDeletionRow(RuntimeBase):
    __tablename__ = "bioagent_conversation_deletions"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(128))
    task_id: Mapped[str] = mapped_column(String(128))
    cleanup: Mapped[dict] = mapped_column(JSON)


def file_references(value):
    found = {}
    if isinstance(value, dict):
        if {"key", "filename", "sha256", "size_bytes"} <= value.keys():
            try:
                ref = ArtifactReference.model_validate(value)
                found[ref.key] = ref.model_dump(mode="json")
            except ValueError:
                pass
        for item in value.values():
            found.update(file_references(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.update(file_references(item))
    return found


def used_data_ids(states):
    ids = set()
    for state in states:
        request = state.get("request", {})
        ids.update(request.get("input_resource_ids", []))
        # Older website turns used this exact footer instead of typed input IDs.
        query = request.get("query", "")
        marker = '\n\n重点关注以下已登记资源：\n'
        if marker in query:
            ids.update(re.findall(r'（资源 ([A-Za-z0-9_-]{1,128})，修订 r\d+）', query.split(marker, 1)[1]))
        plans = [request.get("plan"), state.get("plan"), *state.get("plan_history", [])]
        for plan in plans:
            for step in (plan or {}).get("draft", {}).get("steps", []):
                ids.update(step.get("resource_ids", []))
                ids.update(step.get("inputs", []))
        for execution in state.get("executions", []):
            ids.update(execution.get("request", {}).get("allowed_resource_ids", []))
    return ids


def cached_reports(storage, owner_id, task_id, run_ids):
    """The cache digest proves task ownership, even when different tasks reuse a run ID."""
    namespace = storage.namespace(owner_id)
    owner_dir = storage.root / namespace
    names = {f"{run_id}.{ext}": (run_id, format) for run_id in run_ids
        for ext, format in (("md", "markdown"), ("html", "html"), ("json", "json"))}
    result = {}
    for directory in owner_dir.glob('report-*'):
        if directory.is_symlink() or not directory.is_dir() or not re.fullmatch(r'report-[0-9a-f]{64}', directory.name):
            continue
        for candidate in directory.iterdir():
            if candidate.name not in names or candidate.is_symlink() or not candidate.is_file():
                continue
            run_id, format = names[candidate.name]
            ref = ArtifactReference(key=f"{namespace}/{directory.name}/{candidate.name}", filename=candidate.name,
                size_bytes=candidate.stat().st_size, sha256='0' * 64)
            path = storage.path(ref, owner_id=owner_id)
            with path.open('rb') as file:
                sha = hashlib.file_digest(file, 'sha256').hexdigest()
            if any(fingerprint([owner_id, task_id, run_id, format, include, sha]) == directory.name[7:]
                    for include in (False, True)):
                result[ref.key] = ref.model_copy(update={"sha256": sha}).model_dump(mode='json')
    return result


async def delete_conversation(services, owner_id, task_id, *, expected_run_ids, delete_files, preserve_resource_ids=()):
    context = UserContext(user_id=owner_id)
    key = scope_key(owner_id, task_id)
    expected = set(expected_run_ids)
    async with services.lock(context, task_id, allow_deleted=True) as lease_key:
        async with services.store.sessions() as sql:
            old = await sql.get(ConversationDeletionRow, key)
            if old is not None and (old.owner_id != owner_id or old.task_id != task_id):
                raise ResourceNotFound("Conversation not found")
            previous = old.cleanup if old is not None else None
            if previous is None and delete_files:
                await settled_runs(sql, owner_id, task_id, expected)
        if previous is not None:
            return await cleanup_files(services, previous, owner_id, key, lease_key)
        # The task lock also guards report exports. Scan the cache without
        # holding the SQLite write lock, then recheck the runs before deleting.
        report_references = await asyncio.to_thread(cached_reports, services.storage, owner_id, task_id, expected) if delete_files else {}
        async with services.store.fenced_transaction(lease_key) as sql:
            rows = await settled_runs(sql, owner_id, task_id, expected, for_update=True)
            run_keys = [row.key for row in rows]
            states = [row.state for row in rows]
            references = {**file_references(states), **report_references} if delete_files else {}
            removed_resources, shared_resources = [], []
            if delete_files:
                others = list((await sql.scalars(select(RunRow.state).where(
                    RunRow.state["owner_id"].as_string() == owner_id,
                    RunRow.config["request"]["task_id"].as_string() != task_id))).all())
                used = used_data_ids(states)
                protected_ids = used_data_ids(others)
                protected_ids.update(preserve_resource_ids)
                protected_ids.update((await sql.scalars(select(TaskBindingRow.resource_id).where(
                    TaskBindingRow.owner_id == owner_id, TaskBindingRow.task_id != task_id))).all())
                candidates = (await sql.scalars(select(ResourceRow).where(ResourceRow.owner_id == owner_id,
                    ResourceRow.kind == "data", ResourceRow.id.in_(used)))).all()
                for resource in candidates:
                    if resource.definition.get("purpose") == "knowledge" or resource.definition.get("know_how_schema"):
                        continue
                    if resource.id in protected_ids:
                        shared_resources.append(resource.id)
                        continue
                    revisions = (await sql.scalars(select(RevisionRow.record).where(RevisionRow.resource_id == resource.id))).all()
                    references.update(file_references(revisions))
                    removed_resources.append(resource.id)
                await sql.execute(delete(TaskBindingRow).where(TaskBindingRow.owner_id == owner_id, TaskBindingRow.task_id == task_id))
                if removed_resources:
                    await sql.execute(delete(RevisionRow).where(RevisionRow.resource_id.in_(removed_resources)))
                    await sql.execute(delete(ResourceRow).where(ResourceRow.owner_id == owner_id, ResourceRow.id.in_(removed_resources)))
                # Keep any bytes still registered or referenced by another conversation.
                remaining = (await sql.scalars(select(RevisionRow.record).join(ResourceRow,
                    RevisionRow.resource_id == ResourceRow.id).where(ResourceRow.owner_id == owner_id))).all()
                protected = file_references(remaining)
                protected.update(file_references(others))
                prefix = services.storage.namespace(owner_id) + "/"
                references = {name: ref for name, ref in references.items() if name not in protected and name.startswith(prefix)}
                for ref in references.values():
                    services.storage.path(ArtifactReference.model_validate(ref), owner_id=owner_id)
            groups = (await sql.scalars(select(CheckpointRow.group_key).where(CheckpointRow.thread_id.in_(run_keys)))).all()
            await sql.execute(delete(WriteRow).where(WriteRow.group_key.in_(groups)))
            await sql.execute(delete(CheckpointRow).where(CheckpointRow.thread_id.in_(run_keys)))
            for table, field in ((HTTPEventRow, HTTPEventRow.run_key), (CallRow, CallRow.run_key),
                    (RunSaveRow, RunSaveRow.key), (RunControlRow, RunControlRow.key)):
                await sql.execute(delete(table).where(field.in_(run_keys)))
            from state_content import HistoryTextRow
            from sqlalchemy import inspect
            connection = await sql.connection()
            if await connection.run_sync(lambda c: inspect(c).has_table(HistoryTextRow.__tablename__)):
                await sql.execute(delete(HistoryTextRow).where(HistoryTextRow.run_key.in_(run_keys)))
            from runtime_store import environment_run_condition
            from sqlalchemy import or_
            if run_keys:
                await sql.execute(delete(EnvironmentRow).where(or_(*(environment_run_condition(key) for key in run_keys))))
            await sql.execute(delete(TaskOwnerRow).where(TaskOwnerRow.run_key.in_(run_keys)))
            await sql.execute(delete(TaskBindingRow).where(TaskBindingRow.owner_id == owner_id, TaskBindingRow.task_id == task_id))
            await sql.execute(delete(TaskBindingHead).where(TaskBindingHead.owner_id == owner_id, TaskBindingHead.task_id == task_id))
            await sql.execute(delete(RunRow).where(RunRow.key.in_(run_keys)))
            from rag_index import RunRevisionRow as RAGRevisionRow, RunRow as RAGRunRow
            rag_ids = (await sql.scalars(select(RAGRunRow.id).where(
                RAGRunRow.payload["owner_id"].as_string() == owner_id,
                RAGRunRow.payload["task_id"].as_string() == task_id))).all()
            await sql.execute(delete(RAGRevisionRow).where(RAGRevisionRow.run_id.in_(rag_ids)))
            await sql.execute(delete(RAGRunRow).where(RAGRunRow.id.in_(rag_ids)))
            directories = []
            execution_root = getattr(services.executor, "root", None)
            if delete_files and execution_root:
                root = Path(execution_root).resolve()
                for run_key in run_keys:
                    path = (root / run_key).resolve()
                    if path != root and path.is_relative_to(root):
                        directories.append({"root": str(root), "path": str(path)})
            cleanup = {"files": list(references.values()), "directories": directories,
                "run_count": len(rows), "resource_count": len(removed_resources), "shared_count": len(shared_resources)}
            sql.add(ConversationDeletionRow(key=key, owner_id=owner_id, task_id=task_id, cleanup=cleanup))
        return await cleanup_files(services, cleanup, owner_id, key, lease_key)


async def settled_runs(sql, owner_id, task_id, expected, *, for_update=False):
    query = select(RunRow).where(RunRow.state["owner_id"].as_string() == owner_id,
        RunRow.config["request"]["task_id"].as_string() == task_id)
    rows = (await sql.scalars(query.with_for_update() if for_update else query)).all()
    if not rows:
        raise ResourceNotFound("对话不存在或当前账号无权访问")
    if {row.config["request"]["run_id"] for row in rows} != expected:
        raise ConcurrentUpdate("对话已新增或变更，请刷新后重新确认删除")
    if any(not row.state.get("terminal") for row in rows):
        raise ConcurrentUpdate("请先停止尚未结束的运行，确认停止后再删除对话")
    controls = (await sql.scalars(select(RunControlRow).where(RunControlRow.key.in_([row.key for row in rows])))).all()
    if any(row.expires > time.time() and row.phase != "idle" for row in controls):
        raise ConcurrentUpdate("运行仍在结束处理中，请稍后重新删除")
    return rows


async def cleanup_files(services, cleanup, owner_id, key, lease_key):
    pending_files, pending_dirs = [], []
    for item in cleanup["files"]:
        try:
            path = services.storage.path(ArtifactReference.model_validate(item), owner_id=owner_id)
            await asyncio.to_thread(path.unlink, missing_ok=True)
        except OSError:
            pending_files.append(item)
    for item in cleanup["directories"]:
        root, path = Path(item["root"]).resolve(), Path(item["path"]).resolve()
        if path == root or not path.is_relative_to(root):
            raise ValueError("Invalid execution cleanup target")
        try:
            if path.exists():
                await asyncio.to_thread(shutil.rmtree, path)
        except OSError:
            pending_dirs.append(item)
    async with services.store.fenced_transaction(lease_key) as sql:
        row = await sql.get(ConversationDeletionRow, key)
        row.cleanup = {**cleanup, "files": pending_files, "directories": pending_dirs}
    return {"deleted": True, "runs": cleanup["run_count"], "deleted_resources": cleanup["resource_count"],
        "shared_resources_kept": cleanup["shared_count"], "cleanup_pending": bool(pending_files or pending_dirs)}
