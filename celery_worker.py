"""Optional Celery worker/producer construction and explicit operator commands.

The executor factory is operator configuration (module:function), never request
input. It returns an async context manager yielding the stage-3 execution backend.
Connections, executor and a persistent asyncio.Runner are created AFTER fork.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import re
from contextlib import AsyncExitStack, asynccontextmanager

from background_store import BackgroundStore
from background_types import TASK_NAME, BackgroundSettings
from celery_execution import CeleryExecutor, CeleryPublisher, ExecutionAuthorization, ExecutionConsumer
from resources import ConcurrentUpdate
from runtime_store import RuntimeStore


class BackgroundBrokerUnavailable(RuntimeError):
    """Safe startup category: broker URLs and authentication errors stay private."""


async def check_broker(settings):
    from redis.asyncio import Redis
    from redis.asyncio.retry import Retry
    from redis.backoff import NoBackoff

    client = Redis.from_url(settings.broker_url.get_secret_value(),
        socket_connect_timeout=settings.publish_timeout_seconds, socket_timeout=settings.publish_timeout_seconds,
        retry=Retry(NoBackoff(), 0), max_connections=1)
    try:
        async with asyncio.timeout(settings.publish_timeout_seconds):
            if not await client.ping():
                raise BackgroundBrokerUnavailable("Redis Broker did not acknowledge the startup probe")
    except Exception:
        raise BackgroundBrokerUnavailable("Redis Broker startup check failed") from None
    finally:
        await client.aclose()


class WorkerBridge:
    def __init__(self, factory):
        self.factory, self.pid = factory, None
        self.runner = self.stack = self.consumer = None

    async def _open(self):
        self.stack = AsyncExitStack()
        try:
            self.consumer = await self.stack.enter_async_context(self.factory())
        except BaseException as primary:
            try:
                await self.stack.aclose()
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary, error, source='Celery Worker startup cleanup')
            raise

    def handle(self, key):
        if not re.fullmatch(r"[a-f0-9]{64}", key):
            raise ValueError("Background messages accept only a persisted execution key")
        if self.runner is None or self.pid != os.getpid():
            self.pid, self.runner = os.getpid(), asyncio.Runner()
            try:
                self.runner.run(self._open())
            except BaseException as primary:
                try:
                    self.runner.close()
                except Exception as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(primary, error, source='Celery runner startup cleanup')
                finally:
                    self.runner = self.consumer = self.stack = None
                raise
        return self.runner.run(self.consumer.handle(key))

    def close(self, **kwargs):
        if self.runner is not None and self.pid == os.getpid():
            try:
                self.runner.run(self.stack.aclose())
            finally:
                self.runner.close()
                self.runner = self.consumer = self.stack = None


def build_celery_app(settings: BackgroundSettings, *, consumer_factory=None, test_broker=None):
    from celery import Celery, signals

    if test_broker is not None and test_broker != "memory://":
        raise ValueError("Only the explicit in-process test broker is supported")
    app = Celery("bioagent.background", broker=test_broker or settings.broker_url.get_secret_value())
    app.conf.update(task_default_queue=settings.queue, task_serializer="json", accept_content=["json"],
        task_ignore_result=True, task_store_errors_even_if_ignored=False, result_backend=None,
        task_acks_late=True, task_reject_on_worker_lost=False, task_acks_on_failure_or_timeout=True,
        worker_concurrency=settings.concurrency, worker_prefetch_multiplier=1,
        worker_enable_remote_control=False, broker_connection_timeout=settings.publish_timeout_seconds,
        broker_connection_max_retries=3, task_publish_retry=False,
        broker_transport_options={"visibility_timeout": settings.visibility_timeout_seconds,
                                  "socket_timeout": settings.publish_timeout_seconds,
                                  "socket_connect_timeout": settings.publish_timeout_seconds},
        visibility_timeout=settings.visibility_timeout_seconds,
        task_soft_time_limit=settings.max_execution_seconds + settings.cleanup_seconds + 30,
        task_time_limit=settings.max_execution_seconds + settings.cleanup_seconds + 60)
    if consumer_factory is not None:
        bridge = WorkerBridge(consumer_factory)

        @app.task(name=TASK_NAME, bind=True, max_retries=3, ignore_result=True, shared=False)
        def execute(task, key):
            try:
                return bridge.handle(key)
            except ConcurrentUpdate as error:
                # Only claim/lease contention is retried; the SQL gate prevents
                # any running or unknown action from being submitted again.
                raise task.retry(exc=error, countdown=1) from error

        signals.worker_process_shutdown.connect(bridge.close, weak=False)
        signals.worker_shutdown.connect(bridge.close, weak=False)
        app._bioagent_bridge = bridge
    return app


@asynccontextmanager
async def open_consumer(settings, storage_settings, executor_factory):
    from database_admin import check_schema
    from storage import LocalStorage
    from storage_config import StoragePaths, open_repository

    async with AsyncExitStack() as cleanup:
        repository = open_repository(storage_settings)
        cleanup.push_async_callback(repository.close)
        await check_schema(repository.engine)
        runtime = RuntimeStore(repository.engine)
        store = BackgroundStore(runtime)
        await store.initialize()
        paths = StoragePaths.from_settings(storage_settings)
        storage = LocalStorage(paths.files)
        cleanup.push_async_callback(storage.wait_for_pending_writes)
        backend = await cleanup.enter_async_context(executor_factory(store=runtime, repository=repository,
            storage=storage, execution_root=paths.execution))
        from execution_backend import DockerExecutor

        if isinstance(backend, DockerExecutor) and backend.mcp_manager is None:
            from api_config import APISettings
            from mcp_adapter import restricted_mcp_manager

            backend.mcp_manager = await restricted_mcp_manager(storage, **APISettings.mcp_settings_from_env())
            cleanup.push_async_callback(backend.mcp_manager.close)
        yield ExecutionConsumer(store=store, backend=backend, settings=settings,
                                authorize=ExecutionAuthorization(runtime, repository))


def load_executor_factory(value):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("Configure BIOAGENT_EXECUTOR_FACTORY=trusted.module:function")
    module, name = value.split(":")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        raise ValueError("Configured executor factory is not callable")
    return factory


def configured_executor_factory():
    value = os.environ.get("BIOAGENT_EXECUTOR_FACTORY")
    if not value and os.environ.get("BIOAGENT_EXECUTION_CONFIG"):
        value = "execution_config:open_docker_executor"
    return load_executor_factory(value or "")


@asynccontextmanager
async def open_celery_executor(*, runtime, repository, control, settings):
    """API lifespan hook: stage 3 provides control; caller owns all injected services."""
    store = BackgroundStore(runtime)
    await store.initialize()
    await check_broker(settings)
    app = build_celery_app(settings)
    try:
        yield CeleryExecutor(store=store, control=control, settings=settings,
            publisher=CeleryPublisher(app, settings), authorize=ExecutionAuthorization(runtime, repository))
    finally:
        await asyncio.to_thread(app.close)


async def admin(command, storage_settings, settings=None):
    from database_admin import check_schema
    from storage_config import open_repository

    repository = open_repository(storage_settings)
    try:
        await check_schema(repository.engine)
        runtime = RuntimeStore(repository.engine)
        store = BackgroundStore(runtime)
        await store.initialize(create_tables=command == "init-db")
        if command != "recover-pending":
            return {"compute_schema": "ready", "version": 1}
        app = build_celery_app(settings)
        try:
            adapter = CeleryExecutor(store=store, control=None, settings=settings,
                publisher=CeleryPublisher(app, settings), authorize=ExecutionAuthorization(runtime, repository))
            return {"published": await adapter.recover_pending(republish_unstarted=True)}
        finally:
            app.close()
    finally:
        await repository.close()


def main(argv=None):
    from storage_config import StorageSettings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init-db", "check", "recover-pending", "worker"))
    args = parser.parse_args(argv)
    storage_settings = StorageSettings.from_env()
    settings = BackgroundSettings.from_env() if args.command in {"worker", "recover-pending"} else None
    if args.command != "worker":
        print(asyncio.run(admin(args.command, storage_settings, settings)))
        return
    if os.name == "nt":
        parser.error("Production prefork compute workers run in Linux containers; local tests use an explicit test broker")
    factory = configured_executor_factory()
    app = build_celery_app(settings, consumer_factory=lambda: open_consumer(settings, storage_settings, factory))
    try:
        app.worker_main(["worker", "--pool=prefork", "--loglevel=INFO", "--queues=" + settings.queue])
    finally:
        app.close()


if __name__ == "__main__":
    main()
