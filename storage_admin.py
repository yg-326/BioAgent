"""Operator-only storage commands. No API authentication, LLMs, MCP or downloads."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4

from database_admin import check_schema, initialize_schema, upgrade_schema
from storage_config import StoragePaths, StorageSettings, open_qdrant, open_repository


def probe_directory(path):
    path.mkdir(parents=True, exist_ok=True)
    source = path / (".bioagent-probe-" + uuid4().hex)
    target = source.with_suffix(".verified")
    try:
        with source.open("xb") as output:
            output.write(b"bioagent-storage-probe")
            output.flush()
            os.fsync(output.fileno())
        source.replace(target)
        if target.read_bytes() != b"bioagent-storage-probe":
            raise OSError("File read-back mismatch")
    finally:
        source.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
    return {"available": True, "read_write_rename": True}


async def check_storage(settings, *, check_qdrant=False, initialize_memory=False):
    report = {"database": {}, "files": {}, "execution": {},
              "know_how_vectors": "disabled", "redis": {"configured": settings.redis_broker_url is not None,
              "purpose": "broker-only", "connected": False}}
    repository = open_repository(settings)
    try:
        report["database"] = {"available": True, "backend": repository.engine.dialect.name,
                              **await check_schema(repository.engine)}
    except Exception as error:
        report["database"] = {"available": False, "error": type(error).__name__}
    finally:
        await repository.close()
    paths = StoragePaths.from_settings(settings)
    for name, path in (("files", paths.files), ("execution", paths.execution)):
        try:
            report[name] = await asyncio.to_thread(probe_directory, path)
        except Exception as error:
            report[name] = {"available": False, "error": type(error).__name__}
    report["qdrant"] = {"checked": False, "backend": "remote" if settings.qdrant_url else "embedded"}
    if (check_qdrant or initialize_memory) and (not initialize_memory or report["database"].get("available")):
        client = None
        try:
            from memory_providers import QdrantEpisodeIndex
            from model_defaults import DEFAULT_EMBEDDING_DIMENSION, DEFAULT_EMBEDDING_MODEL

            model, dimension = DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_DIMENSION
            if settings.profile == "lite":
                from local_memory import DevelopmentHashEmbedding

                provider = DevelopmentHashEmbedding()
                model, dimension = provider.model_id, provider.dimension
            client = await open_qdrant(settings)
            index = QdrantEpisodeIndex(client, embedding_model_id=model, dimension=dimension)
            await index.initialize(create_collection=initialize_memory)
            report["qdrant"].update(checked=True, available=True, dimension=dimension,
                                    collection=index.collection_name)
        except Exception as error:
            report["qdrant"].update(checked=True, available=False, error=type(error).__name__)
        finally:
            if client is not None:
                await client.close()
    report["ok"] = all(report[name].get("available") for name in ("database", "files", "execution"))
    if check_qdrant or initialize_memory:
        report["ok"] = report["ok"] and report["qdrant"].get("available", False)
    return report


async def run_command(command, settings, *, qdrant=False):
    if command == "check":
        return await check_storage(settings, check_qdrant=qdrant)
    if command == "init-memory":
        return await check_storage(settings, initialize_memory=True)
    await asyncio.to_thread(settings.root.resolve().mkdir, parents=True, exist_ok=True)
    repository = open_repository(settings)
    try:
        result = (await upgrade_schema(repository.engine) if command == "upgrade-db"
                  else await initialize_schema(repository.engine, adopt_existing=command == "adopt-db"))
        return {"ok": True, "database": result}
    finally:
        await repository.close()


def main():
    parser = argparse.ArgumentParser(description="Initialize/check storage without starting the Agent")
    parser.add_argument("command", choices=("init-db", "adopt-db", "upgrade-db", "check", "init-memory"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--qdrant", action="store_true", help="Also check the configured Memory collection")
    args = parser.parse_args()
    try:
        settings = StorageSettings.from_env()
        if args.root is not None:
            settings = StorageSettings.model_validate({**settings.model_dump(), "root": args.root})
        report = asyncio.run(run_command(args.command, settings, qdrant=args.qdrant))
    except Exception as error:
        # SQL/provider exceptions may contain connection credentials or SQL data.
        report = {"ok": False, "error": type(error).__name__,
                  "hint": "Check storage configuration/schema; back up before adopt-db. See STORAGE_GUIDE.md"}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
