"""Explicit maintenance/probe commands inside the trusted cloud controller image."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4


def prepare_volumes():
    """Assign only empty named-volume roots; never recursively change existing data."""
    uid, gid = int(os.environ.get("BIOAGENT_UID", "10001")), int(os.environ.get("BIOAGENT_GID", "10001"))
    if uid < 1 or gid < 1 or os.geteuid() != 0:
        raise ValueError("Use root maintenance and non-root service identities")
    for root in (Path("/volumes/qdrant"), Path("/volumes/snapshots")):
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Mount explicit Qdrant volumes")
        owner = root.stat()
        if (owner.st_uid, owner.st_gid) == (uid, gid):
            continue
        if any(root.iterdir()):
            raise ValueError("Refusing ownership changes on a nonempty existing volume")
        root.chmod(0o700)
        os.chown(root, uid, gid)
    return {"ok": True, "existing_data_rewritten": False}


async def initialize():
    from celery_worker import admin
    from storage_admin import run_command
    from storage_config import StorageSettings

    settings = StorageSettings.from_env()
    database = await run_command("init-db", settings)
    if settings.database_url and settings.database_url.get_secret_value().startswith(('mysql', 'mariadb')):
        from storage_config import open_repository
        from sqlalchemy import text
        from capability_persistence import MYSQL_GUARD_COUNT_SQL
        metadata_repository = open_repository(settings)
        try:
            async with metadata_repository.engine.begin() as connection:
                await connection.execute(text('DROP FUNCTION IF EXISTS bioagent_capability_guard_count'))
                await connection.execute(text('CREATE FUNCTION bioagent_capability_guard_count() RETURNS INTEGER '
                    'READS SQL DATA SQL SECURITY DEFINER RETURN (' + MYSQL_GUARD_COUNT_SQL + ')'))
                database_name = await connection.scalar(text('SELECT DATABASE()'))
                namespace = connection.dialect.identifier_preparer.quote(database_name)
                for role in ('bioagent_api', 'bioagent_worker'):
                    await connection.execute(text('GRANT EXECUTE ON FUNCTION ' + namespace
                        + ".bioagent_capability_guard_count TO '" + role + "'@'%'") )
        finally:
            await metadata_repository.close()
    compute = await admin("init-db", settings)
    memory = await run_command("init-memory", settings)
    if not memory["ok"]:
        raise RuntimeError("Memory collection initialization failed")
    from website_config import product_website_settings, load_website_settings
    from website_store import WebsiteStore
    path = settings.root / "website-settings.json"
    if not path.exists():
        hosts = tuple(os.environ.get("BIOAGENT_WEBSITE_HOSTS", "localhost,127.0.0.1,[::1]").split(","))
        with path.open("x", encoding="utf-8") as output:
            output.write(product_website_settings(hosts=hosts).model_dump_json(indent=2))
        path.chmod(0o600)
    site = WebsiteStore(settings.root, load_website_settings(settings.root))
    try:
        await site.initialize(create=True)
    finally:
        await site.close()
    return {"ok": True, "database": database, "compute": compute, "memory": memory, "website": "initialized"}


async def upgrade_database():
    from storage_admin import run_command
    from storage_config import StorageSettings

    return {'ok': True, 'database': await run_command('upgrade-db', StorageSettings.from_env())}


async def refresh_platform():
    from types import SimpleNamespace
    from execution_config import admin

    return await admin(SimpleNamespace(command='refresh-platform'))


async def check(*, worker=False):
    from background_types import BackgroundSettings
    from celery_worker import admin, check_broker
    from execution_config import DockerExecutionSettings
    from storage import LocalStorage
    from storage_admin import check_storage
    from storage_config import StoragePaths, StorageSettings

    settings = StorageSettings.from_env()
    storage = await check_storage(settings, check_qdrant=not worker)
    if not storage["ok"]:
        raise RuntimeError("Storage prerequisites are unavailable")
    compute = await admin("check", settings)
    await check_broker(BackgroundSettings.from_env())
    paths = StoragePaths.from_settings(settings)
    executor = DockerExecutionSettings.from_env().build(
        store=None, storage=LocalStorage(paths.files), root=paths.execution)
    await executor.check_ready()
    return {"ok": True, "storage": storage, "compute": compute, "broker": "ready",
            "docker": "ready", "worker_consumption_verified": False,
            "research_runtime_verified": False}


async def probe_mount():
    """Run a small trusted Python probe, never user code or model inference."""
    from execution_config import DockerExecutionSettings
    from storage import LocalStorage
    from storage_config import StoragePaths, StorageSettings

    settings = StorageSettings.from_env()
    paths = StoragePaths.from_settings(settings)
    config = DockerExecutionSettings.from_env()
    executor = config.build(store=None, storage=LocalStorage(paths.files), root=paths.execution)
    await executor.check_ready()
    environment = executor.environments[config.default_environment]
    suffix = uuid4().hex
    directory = paths.execution / (".deployment-probe-" + suffix)
    directory.mkdir(mode=0o700)
    name = "bioagent-mount-probe-" + suffix
    source = (config.host_root or paths.execution) / directory.name
    code = ("from pathlib import Path; p=Path('/probe'); "
            "v=(p/'input').read_text(); (p/'output').write_text(v)")
    verified = False
    cleanup_ok = True
    try:
        (directory / "input").write_text(suffix, encoding="ascii")
        await executor._cli("run", "--rm", "--name", name, "--network", "none", "--read-only",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true", "--pids-limit", "32",
            "--memory", "64m", "--cpus", "0.25", "--user", environment.user,
            "--mount", f"type=bind,source={source},target=/probe",
            "--entrypoint", "python", environment.image, "-I", "-c", code, timeout=30)
        verified = (directory / "output").read_text(encoding="ascii") == suffix
        if not verified:
            raise RuntimeError("Docker host path did not map back to the controller directory")
    finally:
        # Timeout may kill the client while leaving a container. Remove by the
        # unique probe name only; never touch a run container or recursive tree.
        try:
            await executor._cli("rm", "-f", name, timeout=10, check=False)
            status, found, _ = await executor._cli("ps", "-aq", "--filter", f"name=^/{name}$",
                                                   timeout=10, check=False)
            cleanup_ok = status == 0 and not found.strip()
        except Exception:
            cleanup_ok = False
        for filename in ("input", "output"):
            (directory / filename).unlink(missing_ok=True)
        directory.rmdir()
    if not cleanup_ok:
        raise RuntimeError("Deployment probe cleanup could not be confirmed")
    return {"ok": verified, "host_mount_round_trip": verified, "image": environment.image,
            "execution_user": environment.user, "probe_container_removed": True,
            "research_runtime_verified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare-volumes", "init", "upgrade-db", "refresh-platform", "check", "probe", "worker", "worker-health", "website", "guard", "guard-health"))
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare-volumes":
            print(json.dumps(prepare_volumes()))
            return
        if args.command == "website":
            import uvicorn
            uvicorn.run("website_server:build_app", factory=True, host="0.0.0.0", port=8000,
                workers=1, access_log=False, proxy_headers=False)
            return
        if args.command == "guard":
            from docker_attempt import reap
            # This independent Compose process runs the original watcher.
            asyncio.run(reap(Path(os.environ["BIOAGENT_EXECUTION_ROOT"]), watch=True, docker_command="docker"))
            return
        if args.command == "guard-health":
            import time
            heartbeat = json.loads((Path(os.environ["BIOAGENT_EXECUTION_ROOT"]) / "attempt-guard.json").read_text())
            if time.time() - heartbeat["observed_at"] > 15:
                raise RuntimeError("Stale attempt guard")
            print(json.dumps({"ok": True}))
            return
        if args.command == "worker":
            ready = Path("/tmp/bioagent-worker-ready")
            ready.unlink(missing_ok=True)
            # Close all preflight clients before Celery forks its compute child.
            asyncio.run(check(worker=True))
            from celery import signals

            from celery_worker import main as worker_main

            def mark_ready(**kwargs):
                ready.write_text(str(os.getpid()), encoding="ascii")

            signals.worker_ready.connect(mark_ready, weak=False)
            try:
                worker_main(["worker"])
            finally:
                signals.worker_ready.disconnect(mark_ready)
                ready.unlink(missing_ok=True)
            return
        if args.command == "worker-health":
            from background_types import BackgroundSettings
            from celery_worker import check_broker

            pid = int(Path("/tmp/bioagent-worker-ready").read_text(encoding="ascii"))
            os.kill(pid, 0)
            asyncio.run(check_broker(BackgroundSettings.from_env()))
            print(json.dumps({"ok": True, "consumer_started": True}))
            return
        function = {"init": initialize, "upgrade-db": upgrade_database, 'refresh-platform': refresh_platform,
                    "check": check, "probe": probe_mount}[args.command]
        print(json.dumps(asyncio.run(function()), ensure_ascii=False))
    except Exception as error:
        # Docker/DB exceptions can contain credentials or host configuration.
        print(json.dumps({"ok": False, "error": type(error).__name__,
                          "command": args.command,
                          "hint": "See CLOUD_DEPLOYMENT.md; no automatic replay or schema adoption performed"}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
