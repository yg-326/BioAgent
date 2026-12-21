"""Explicit local WSL account-server launcher; not a new execution backend.

Windows entry: .venv/Scripts/python.exe -m scripts.local_docker serve|stop|restart
Uses the account root's EnvironmentManager config. No init or migration command.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import signal
import socket
import sqlite3
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
STATE = PROJECT / 'runtime/local-docker-test'
LINUX_PYTHON = '/home/ytz/bioagent-test-env/bioagent-linux-venv/bin/python'
MODEL_SERVICE_ENV = ('BIOAGENT_MODEL_SERVICE_URL', 'BIOAGENT_MODEL_SERVICE_TOKEN',
                     'BIOAGENT_MODEL_SERVICE_TIMEOUT', 'BIOAGENT_MODEL_SERVICE_STARTUP_SECONDS',
                     'BIOAGENT_MODEL_SERVICE_RETRY_SECONDS')
NETWORK_ENV = ('BIOAGENT_EGRESS_CONFIG', 'BIOAGENT_EGRESS_PROXY_NETWORKS',
               'BIOAGENT_MCP_HOSTS', 'BIOAGENT_MCP_NETWORKS', 'BIOAGENT_MCP_INTERNAL_HOSTS',
               'BIOAGENT_ENABLE_EXTERNAL_DISCOVERY', 'BIOAGENT_ENABLE_DYNAMIC_PUBLIC_FETCH',
               'BIOAGENT_PUBLIC_FETCH_DYNAMIC_NETWORK', 'BIOAGENT_PUBLIC_FETCH_DYNAMIC_SUBNET',
               'BIOAGENT_PUBLIC_FETCH_DYNAMIC_PROXY_IP', 'BIOAGENT_BRAVE_SEARCH_TOKEN_FILE')


def startup_settings():
    path = STATE / 'startup.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def wsl_path(path):
    value = str(Path(path).resolve()).replace('\\', '/')
    if len(value) < 3 or value[1:3] != ':/':
        raise ValueError('Local Docker test requires a drive-qualified Windows path')
    return '/mnt/' + value[0].lower() + value[2:]


def database_path(root):
    # Only the default local account root uses the migrated database.
    path = startup_settings().get('wsl_database')
    if not path or root.resolve() != (PROJECT / 'runtime/website-local').resolve():
        return root / 'api.db'
    target = Path(path)
    if not target.is_absolute() or not target.is_file():
        raise RuntimeError('Configured WSL database is missing; refusing to initialize another one')
    return target


def active_work(root):
    """Read only: never stop a running analysis merely to change the backend."""
    with sqlite3.connect(database_path(root).as_uri() + '?mode=ro', uri=True) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        counts = {}
        for table in ('bioagent_worker_leases', 'bioagent_run_controls'):
            if table in tables:
                counts[table] = db.execute(f'SELECT count(*) FROM {table} WHERE expires > ?', (time.time(),)).fetchone()[0]
        if 'bioagent_compute_dispatches' in tables:
            counts['dispatches'] = db.execute("SELECT count(*) FROM bioagent_compute_dispatches WHERE phase IN ('pending','claimed','running')").fetchone()[0]
        if any(counts.values()):
            raise RuntimeError('Unresolved work; reconcile before restart: ' + json.dumps(counts))
    return counts


def configure(root, origin):
    # Keep the account identity and the operator's explicit execution configuration.
    execution_file = Path(os.environ.get('BIOAGENT_EXECUTION_CONFIG', root / 'execution.json')).resolve()
    from execution_config import DockerExecutionSettings
    execution = DockerExecutionSettings.model_validate_json(execution_file.read_text(encoding='utf-8'))
    options = execution.environment_manager
    if not options or not options.get('templates') or not options.get('source_policies'):
        raise ValueError('The account launcher requires EnvironmentManager templates and source policies')
    model_service = {key: os.environ[key] for key in MODEL_SERVICE_ENV if key in os.environ}
    network_file = STATE / 'network.json'
    configured_network = json.loads(network_file.read_text()) if network_file.exists() else {}
    network = {key: str(value) for key, value in configured_network.items() if key in NETWORK_ENV}
    network.update({key: os.environ[key] for key in NETWORK_ENV if key in os.environ})
    for key in tuple(os.environ):
        if key.startswith('BIOAGENT_'):
            del os.environ[key]
    os.environ.update(BIOAGENT_PROFILE='real', BIOAGENT_API_ROOT=str(root),
        BIOAGENT_INIT_DB='0', BIOAGENT_EXECUTION_CONFIG=str(execution_file),
        BIOAGENT_EXECUTION_ROOT=str(root / 'execution-docker-test'),
        BIOAGENT_WEBSITE_ORIGIN=origin, BIOAGENT_ALLOWED_HOSTS='127.0.0.1,localhost,::1',
        BIOAGENT_PER_USER_ACTIVE_RUNS='2')
    os.environ['BIOAGENT_DATABASE_URL'] = 'sqlite+aiosqlite:///' + database_path(root).resolve().as_posix()
    os.environ.update(network)
    # Preserve the operator's memory configuration, translating paths, without editing it.
    memory = root / 'memory-models.json'
    if memory.is_file():
        config = json.loads(memory.read_text())
        for key in ('embedding_path', 'reranker_path'):
            value = config.get(key)
            if value and len(value) > 2 and value[1] == ':':
                config[key] = '/mnt/' + value[0].lower() + value[2:].replace('\\', '/')
        target = STATE / 'memory-linux.json'
        target.write_text(json.dumps(config, indent=2))
        os.environ['BIOAGENT_MEMORY_CONFIG'] = str(target)
    if model_service.get('BIOAGENT_MODEL_SERVICE_URL'):
        os.environ.update(model_service, BIOAGENT_LOAD_RETRIEVAL='0')
    elif startup_settings().get('linux_inference'):
        from scripts.linux_inference import ensure_service,URL
        token,_=ensure_service()
        os.environ.update(BIOAGENT_MODEL_SERVICE_URL=URL,BIOAGENT_MODEL_SERVICE_TOKEN=token,
            BIOAGENT_LOAD_RETRIEVAL='0',BIOAGENT_MODEL_SERVICE_TIMEOUT='120',BIOAGENT_MODEL_SERVICE_STARTUP_SECONDS='30')


def build_app():
    from api_config import LocalDockerTestLimits
    from website_server import build_app as original
    from execution_backend import DockerExecutor
    limits = LocalDockerTestLimits.model_validate(startup_settings().get('test_limits', {}))
    app = original(local_docker_test_limits=limits)
    lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def verified_lifespan(app):
        async with lifespan(app):
            services = app.state.science_api.state.services
            executor = services.executor
            from environment_manager import EnvironmentManager
            if (not isinstance(services.dependencies, EnvironmentManager)
                    or not services.dependencies.templates or not services.dependencies.source_policies):
                raise RuntimeError('EnvironmentManager templates and source policies did not become ready')
            if type(executor) is not DockerExecutor or services.execution_backend != 'docker-step-sessions':
                raise RuntimeError('Local Docker startup did not select DockerExecutor')
            if executor.recovery_policy_versions != ('code-repair/v1', 'execution-recovery/v1'):
                raise RuntimeError('Docker repair evidence capability unavailable')
            startup_file=STATE/'startup.json'
            if startup_file.exists() and json.loads(startup_file.read_text()).get('linux_inference'):
                if services.retrieval is None or not services.memory.retrieval_available:
                    raise RuntimeError('Configured Linux Memory/RAG did not become ready: '+str(services.retrieval_error or services.memory_error))
            config = executor.environments[executor.default_environment]
            facts = await executor.image_probe(config, ())
            evidence = {'observed_at': time.time(), 'pid': os.getpid(),
                'execution_config': os.environ['BIOAGENT_EXECUTION_CONFIG'],
                'environment_manager': type(services.dependencies).__name__,
                'environment_mode': executor.planning_environment()['environment_mode'],
                'trusted_templates': [{'id': t.id, 'family': t.family} for t in services.dependencies.templates],
                'source_policy_ids': [p.id for p in services.dependencies.source_policies],
                'executor': type(executor).__name__, 'backend': services.execution_backend,
                'profile': services.settings.profile, 'database_initialization': services.settings.create_tables,
                'root': str(services.settings.root), 'execution_root': str(executor.root),
                'recovery_policy_versions': executor.recovery_policy_versions,
                'image': executor.image_identities, 'environment': config.model_dump(mode='json'),
                'test_limits': services.settings.local_docker_test_limits.model_dump(mode='json'),
                'run_input_chars': services.settings.default_run_input_chars,
                'execution_timeout_seconds': services.settings.max_execution_seconds,
                'dependency_timeout_seconds': services.dependencies.policy.timeout_seconds if services.dependencies else None,
                'runtime': facts, 'dependency_backend': type(executor.dependency_backend()).__name__,
                'runtime_contract': 'isolated-runtime/v3',
                'retrieval_backend': services.retrieval_backend, 'retrieval_error': services.retrieval_error,
                'memory_error':services.memory_error,'memory_retrieval_available':services.memory.retrieval_available,
                'embedding_model':services.memory.embeddings.model_id if services.memory.embeddings else None,
                'broker': None}
            (STATE / 'loaded-executor.json').write_text(json.dumps(evidence, indent=2))
            yield
    app.router.lifespan_context = verified_lifespan
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('serve', 'stop', 'restart'))
    parser.add_argument('--root', type=Path, default=PROJECT / 'runtime/website-local')
    parser.add_argument('--port', type=int, default=18082)
    parser.add_argument('--origin', default='http://127.0.0.1:5180')
    args = parser.parse_args()
    root = args.root.resolve()
    if os.name == 'nt':
        startup = startup_settings()
        distro = startup.get('wsl_distro', 'Ubuntu')
        python = startup.get('wsl_python', LINUX_PYTHON)
        if not isinstance(distro, str) or not distro.strip() or not isinstance(python, str) or not python.startswith('/'):
            raise ValueError('Configure a WSL distribution name and an absolute Linux Python path')
        command = ['wsl.exe', '-d', distro, '--cd', wsl_path(PROJECT), '--exec', python,
                   '-m', 'scripts.local_docker', args.command, '--root', wsl_path(root),
                   '--port', str(args.port), '--origin', args.origin]
        env = os.environ.copy()
        entries = env.get('WSLENV', '').split(':')
        names = {entry.split('/')[0] for entry in entries}
        entries.extend(key + '/u' for key in MODEL_SERVICE_ENV if key in env and key not in names)
        entries.extend(key + ('/up' if key in {'BIOAGENT_EGRESS_CONFIG', 'BIOAGENT_BRAVE_SEARCH_TOKEN_FILE'} else '/u')
                       for key in NETWORK_ENV if key in env and key not in names)
        if 'BIOAGENT_EXECUTION_CONFIG' in env and 'BIOAGENT_EXECUTION_CONFIG' not in names:
            entries.append('BIOAGENT_EXECUTION_CONFIG/up')
        env['WSLENV'] = ':'.join(filter(None, entries))
        raise SystemExit(subprocess.call(command, env=env))
    STATE.mkdir(parents=True, exist_ok=True)
    pid_file = STATE / 'server.json'
    if args.command == 'restart' and pid_file.exists():
        subprocess.run([sys.executable, '-m', 'scripts.local_docker', 'stop', '--root', str(root)], check=True)
    if args.command == 'stop':
        active_work(root)
        if not pid_file.exists():
            return
        info = json.loads(pid_file.read_text())
        cmdline = Path(f"/proc/{info['pid']}/cmdline")
        if not cmdline.exists():
            return
        if b'scripts.local_docker' not in cmdline.read_bytes() or info['root'] != str(root):
            raise RuntimeError('PID identity mismatch; refusing to stop')
        os.kill(info['pid'], signal.SIGTERM)
        for _ in range(100):
            if not cmdline.exists():
                return
            time.sleep(.1)
        raise RuntimeError('Server did not stop; inspect before restarting')
    active_work(root)
    if pid_file.exists():
        previous = json.loads(pid_file.read_text())
        if Path(f"/proc/{previous['pid']}/cmdline").exists():
            raise RuntimeError('Previous local Docker server still exists; stop it first')
    # Probe in the backend's network namespace, not Windows' WSL forwarding layer.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', args.port))
    configure(root, args.origin)
    from execution_config import DockerExecutionSettings
    config = DockerExecutionSettings.from_env()
    executor = config.build(store=None, storage=None, root=root / 'execution-docker-test')
    asyncio.run(executor.check_ready())
    guard_log = (STATE / 'guard.log').open('ab')
    guard = subprocess.Popen([sys.executable, '-m', 'docker_attempt', '--root', str(executor.root), '--watch',
                              '--docker-command', executor.docker],
                             stdin=subprocess.DEVNULL, stdout=guard_log, stderr=guard_log, start_new_session=True)
    for _ in range(100):
        heartbeat = executor.root / 'attempt-guard.json'
        if heartbeat.exists() and time.time() - json.loads(heartbeat.read_text())['observed_at'] < 2:
            break
        if guard.poll() is not None:
            raise RuntimeError('Attempt guard failed')
        time.sleep(.1)
    else:
        raise RuntimeError('Attempt guard startup timed out')
    pid_file.write_text(json.dumps({'pid': os.getpid(), 'root': str(root), 'guard_pid': guard.pid}))
    try:
        import uvicorn
        uvicorn.run(build_app(), host='127.0.0.1', port=args.port, access_log=False, log_level='warning', proxy_headers=False)
    finally:
        # Leave the separate guard alive if any execution still needs deadline cleanup.
        pending = [p for p in executor.root.glob('*/attempts/*/isolation.json')
                   if not json.loads(p.read_text()).get('stop_confirmed')]
        if not pending:
            guard.terminate()
            guard.wait(timeout=5)
        guard_log.close()


if __name__ == '__main__':
    main()
