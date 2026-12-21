"""Operator-only Docker environment configuration shared by API and Celery."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from pydantic import Field, model_validator

from execution_backend import DockerEnvironment, DockerExecutor
from resources import InvalidResource, StrictModel
from public_fetch import PublicFetchPolicy


class DockerExecutionSettings(StrictModel):
    environments: tuple[DockerEnvironment, ...] = Field(min_length=1)
    default_environment: str
    docker_command: str = "docker"
    host_root: Path | None = None
    dependency_preparation: dict | None = None
    environment_manager: dict
    public_fetch_policies: tuple[PublicFetchPolicy, ...] = ()

    @model_validator(mode="after")
    def valid_environments(self):
        names = [item.id for item in self.environments]
        if len(set(names)) != len(names) or self.default_environment not in names:
            raise ValueError("Docker environment IDs must be unique and include the default")
        if any(item.network == "host" for item in self.environments):
            raise ValueError("Generated code environments cannot use host networking")
        return self

    @classmethod
    def from_env(cls):
        value = os.environ.get("BIOAGENT_EXECUTION_CONFIG")
        if not value:
            raise InvalidResource("Set BIOAGENT_EXECUTION_CONFIG to the operator-owned environment JSON file")
        raw = json.loads(Path(value).read_text(encoding="utf-8"))
        if os.environ.get('BIOAGENT_ENABLE_DYNAMIC_PUBLIC_FETCH') == '1':
            network = os.environ.get('BIOAGENT_PUBLIC_FETCH_DYNAMIC_NETWORK', 'bioagent-public-fetch-dynamic')
            subnet = os.environ.get('BIOAGENT_PUBLIC_FETCH_DYNAMIC_SUBNET', '172.30.88.0/24')
            proxy = os.environ.get('BIOAGENT_PUBLIC_FETCH_DYNAMIC_PROXY_IP', '172.30.88.2')
            raw.setdefault('public_fetch_policies', []).append({'id': 'public-dynamic', 'dynamic': True,
                'allowed_hosts': [], 'network': network, 'subnet': subnet, 'proxy_url': f'http://{proxy}:3128'})
        return cls.model_validate(raw)

    def build(self, *, store, storage, root, credential_provider=None):
        return DockerExecutor(store=store, storage=storage, root=root, environments=self.environments,
            default_environment=self.default_environment, docker_command=self.docker_command, host_root=self.host_root,
            credential_provider=credential_provider,
            dependency_preparation=self.dependency_preparation, environment_manager_options=self.environment_manager,
            public_fetch_policies=self.public_fetch_policies)


@asynccontextmanager
async def open_docker_executor(*, store, repository, storage, execution_root, credential_provider=None):
    """Factory compatible with celery_worker.open_consumer; no model credentials."""
    settings = DockerExecutionSettings.from_env()
    isolated = all(environment.attempt_isolation for environment in settings.environments)
    if isolated:
        if any(environment.credential_provider_module for environment in settings.environments):
            raise InvalidResource('Isolated computation cannot load an MCP credential module')
        credential_provider = None
    elif credential_provider is None and (path := os.environ.get("BIOAGENT_MCP_CREDENTIALS_FILE")):
        from mcp_credentials import FileCredentialProvider

        credential_provider = await asyncio.to_thread(FileCredentialProvider.from_file, path)
    executor = settings.build(store=store, storage=storage, root=execution_root,
                                                       credential_provider=credential_provider)
    from capability_types import EnvironmentPolicy
    executor.environment_policy = EnvironmentPolicy.model_validate(settings.environment_manager.get('policy', {}))
    await executor.check_ready()
    # Runtime/consumer explicitly releases individual runs. Closing a worker must
    # not stop containers still used by another worker or destroy live variables.
    yield executor


async def admin(args):
    from storage import LocalStorage

    config = DockerExecutionSettings.from_env()
    if args.command == 'refresh-platform':
        from environment_conda import conda_template_recipe_digest, refresh_conda_platform
        from environment_contracts import Template
        from package_materials import save_json

        path = Path(os.environ['BIOAGENT_EXECUTION_CONFIG'])
        original = path.read_bytes()
        raw = json.loads(original)
        root = Path(os.environ.get('BIOAGENT_EXECUTION_ROOT', 'runtime/execution'))
        executor = config.build(store=None, storage=LocalStorage(root.parent / 'files'), root=root)
        await executor.check_ready()
        options = raw['environment_manager']
        updated, retained = [], list(options.get('retained_templates', ()))
        refreshed = []
        for value in options['templates']:
            template = Template.model_validate(value)
            if template.family != 'conda' or template.recipe_sha256 == conda_template_recipe_digest():
                updated.append(value)
                continue
            current = await refresh_conda_platform(executor, template)
            retained.append(value)
            updated.append(current.model_dump(mode='json'))
            environment = next(item for item in raw['environments'] if item['id'] == template.id)
            raw['environments'].append({**environment, 'id': current.id, 'image': current.image.image_id})
            if raw['default_environment'] == template.id:
                raw['default_environment'] = current.id
            refreshed.append(current.id)
        if refreshed:
            options['templates'], options['retained_templates'] = updated, retained
            DockerExecutionSettings.model_validate(raw)
            if path.read_bytes() != original:
                raise InvalidResource('Deployment configuration changed while platform images were being prepared')
            backup = path.with_name(path.name + '.before-platform-' + hashlib.sha256(original).hexdigest()[:12])
            if not backup.exists():
                backup.write_bytes(original)
            save_json(path, raw)
        return {'ok': True, 'refreshed_templates': refreshed, 'historical_templates_retained': len(retained)}
    if args.command == "check":
        root = Path(os.environ.get("BIOAGENT_EXECUTION_ROOT", "runtime/execution"))
        executor = config.build(store=None, storage=LocalStorage(root.parent / "files"), root=root)
        await executor.check_ready()
        return {"docker": "ready", "images_present": len(config.environments), "runtime_verified": False}
    from database_admin import check_schema
    from runtime_store import RuntimeStore, scope_key
    from storage_config import StoragePaths, StorageSettings, open_repository

    settings = StorageSettings.from_env()
    paths = StoragePaths.from_settings(settings)
    repository = open_repository(settings)
    try:
        await check_schema(repository.engine)
        store = RuntimeStore(repository.engine)
        key = scope_key(args.owner, args.task, args.run)
        async with store.lease(scope_key("@execution-session", key)):
            state = await store.load(key)
            if not state.get("terminal"):
                raise InvalidResource("Only terminal runs may be released; resume or cancel an unfinished run first")
            executor = config.build(store=store, storage=LocalStorage(paths.files), root=paths.execution)
            await executor.release(owner_id=args.owner, task_id=args.task, run_id=args.run)
        return {"released": key, "persistent_artifacts_retained": True}
    finally:
        await repository.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser('refresh-platform')
    release = commands.add_parser("release-run")
    for flag in ("owner", "task", "run"):
        release.add_argument("--" + flag, required=True)
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(admin(args))
    except Exception as error:
        # Provider/daemon error text can contain environment details; keep CLI output bounded.
        print(json.dumps({"error": type(error).__name__}))
        raise SystemExit(1) from None
    print(json.dumps(result))


if __name__ == "__main__":
    main()
