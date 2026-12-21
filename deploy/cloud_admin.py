"""Cloud-host operator helper. Standard library only; never starts services on import.

prepare creates new private configuration without overwriting an installation.
validate expands Compose but never contacts the daemon. Other commands are
explicit cloud-host operations; none pulls images or invokes a paid model.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import os
import re
import secrets
import stat
import subprocess
import sys
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
if str(DIRECTORY.parent) not in sys.path:
    sys.path.insert(0, str(DIRECTORY.parent))
SECRET_NAMES = ("MYSQL_PASSWORD", "MYSQL_ROOT_PASSWORD", "REDIS_PASSWORD",
                "QDRANT_API_KEY", "BIOAGENT_MODEL_SERVICE_TOKEN", "MYSQL_API_PASSWORD", "MYSQL_WORKER_PASSWORD")
DIRECTORIES = ("state", "files", "execution", "qdrant", "snapshots", "config", "secrets",
               "weights", "weights/bge-m3", "weights/reranker", "know-how", "mysql", "redis")


class DeploymentError(RuntimeError):
    """Contains only operator-safe messages, never connection/provider errors."""


def read_environment(path):
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) or key in values:
            raise DeploymentError("Environment file must contain unique KEY=value lines")
        if value[:1] in {"'", '"'}:
            if len(value) < 2 or value[-1] != value[0]:
                raise DeploymentError("Environment value has unmatched quotes")
            value = value[1:-1]
        values[key] = value
    return values


def checked_root(value):
    raw = Path(value)
    if not raw.is_absolute() or len(raw.parts) < 3 or any(c in str(raw) for c in "\n\r,$#\t "):
        raise DeploymentError("Use an absolute dedicated data directory without spaces or Compose metacharacters")
    # Refuse symlink traversal before any mkdir/chown. No recursive ownership
    # operation or deletion is ever performed by this helper.
    if any(path.is_symlink() for path in (raw, *raw.parents)):
        raise DeploymentError("Data directory and its ancestors must not be symlinks")
    return raw.resolve()


def private_file(path, text, *, uid=None, gid=None):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())
    if os.name == "posix" and uid is not None:
        os.chown(path, uid, gid)


def prepare(root, *, docker_gid, uid=10001, gid=10001, owner="researcher", domain=None,
            docker_socket="/var/run/docker.sock"):
    root = checked_root(root)
    if uid < 1 or gid < 1 or docker_gid < 0:
        raise DeploymentError("Use a non-root application UID/GID and a valid Docker socket GID")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", owner):
        raise DeploymentError("Invalid initial user ID")
    if domain and (len(domain) > 253 or not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?", domain)):
        raise DeploymentError("Domain must be a DNS hostname without scheme, port or path")
    generated = (root / "deployment.env", root / "config/environments.json",
                 root / "secrets/api-keys.json", root / "secrets/mcp-credentials.json")
    if any(path.exists() or path.is_symlink() for path in generated):
        raise DeploymentError("Installation configuration exists; prepare never overwrites it")
    # Requiring new/empty managed directories avoids taking ownership of an
    # unrelated or previously initialized MySQL, file or execution installation.
    for relative in DIRECTORIES:
        path = root / relative
        if path.is_symlink() or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
            raise DeploymentError("Managed directories must be empty and must not be symlinks")
    root.mkdir(parents=True, exist_ok=True, mode=0o750)
    for relative in DIRECTORIES:
        path = root / relative
        path.mkdir(mode=0o700, exist_ok=True)
        if os.name == "posix":
            # MySQL/Redis entrypoints initialize their own empty data dirs.
            if relative not in {"mysql", "redis"}:
                os.chown(path, uid, gid)
            path.chmod(0o700)
    updates = {name: secrets.token_hex(24) for name in SECRET_NAMES}
    updates.update(BIOAGENT_DATA_ROOT=root.as_posix(), BIOAGENT_UID=str(uid), BIOAGENT_GID=str(gid),
        BIOAGENT_DOCKER_GID=str(docker_gid), BIOAGENT_DOCKER_SOCKET=str(docker_socket),
        API_KEYS_FILE=(root / "secrets/api-keys.json").as_posix(),
        BIOAGENT_CONFIG_ROOT=(root / "config").as_posix(),
        BIOAGENT_KNOW_HOW_ROOT=(root / "know-how").as_posix(),
        BIOAGENT_WEIGHTS_ROOT=(root / "weights").as_posix())
    if domain:
        updates.update(PUBLIC_DOMAIN=domain, GATEWAY_BIND="0.0.0.0", GATEWAY_HTTP_PORT="80",
                       GATEWAY_HTTPS_PORT="443", GATEWAY_TEMPLATE="bootstrap.conf.template")
    lines = []
    for line in (DIRECTORY / "cloud.env.example").read_text(encoding="utf-8").splitlines():
        key = line.partition("=")[0]
        lines.append(key + "=" + updates[key] if key in updates else line)
    private_file(generated[0], "\n".join(lines) + "\n")
    token = secrets.token_urlsafe(32)
    private_file(generated[2], json.dumps({token: {"user_id": owner, "is_system_admin": False}}, indent=2),
                 uid=uid, gid=gid)
    private_file(generated[3], '{"owners": {}}\n', uid=uid, gid=gid)
    config = json.loads((DIRECTORY / "execution/environments.example.json").read_text(encoding="utf-8"))
    config["host_root"] = (root / "execution").as_posix()
    config["environments"][0]["user"] = f"{uid}:{gid}"
    private_file(generated[1], json.dumps(config, indent=2) + "\n", uid=uid, gid=gid)
    from deploy.egress_admin import render
    render(root, updates)
    # Bring the two small bundled documents, not the original desktop BIOMNI.
    for source in (DIRECTORY.parent / "bioagent_knowledge/know_how").glob("*.md"):
        private_file(root / "know-how" / source.name, source.read_text(encoding="utf-8"), uid=uid, gid=gid)
    return {"ok": True, "environment_file": str(generated[0]), "api_keys_file": str(generated[2]),
            "initial_user": owner, "admin": False, "execution_image_pinned": False,
            "services_started": False, "secrets_printed": False}


def run(arguments, values, *, timeout=60):
    environment = dict(os.environ, **values)
    # The deployment is explicitly single-host. Ignore a caller's remote Docker
    # context; bind sources must refer to THIS Linux host's filesystem.
    environment["DOCKER_HOST"] = "unix://" + values.get("BIOAGENT_DOCKER_SOCKET", "/var/run/docker.sock")
    for key in ("DOCKER_CONTEXT", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"):
        environment.pop(key, None)
    try:
        result = subprocess.run(arguments, env=environment, check=False, capture_output=True,
                                text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        raise DeploymentError("Docker command unavailable or timed out") from None
    if result.returncode:
        raise DeploymentError("Docker command failed; verify server prerequisites and local images")
    return result.stdout


def compose_prefix(path):
    command = ["docker", "compose", "--env-file", str(Path(path).resolve()),
               "-f", str(DIRECTORY / "compose.cloud.yml")]
    if read_environment(Path(path)).get('BIOAGENT_ENABLE_DYNAMIC_PUBLIC_FETCH') == '1':
        command.extend(['-f', str(DIRECTORY / 'compose.public-fetch.yml')])
    return command


def configuration(path):
    path = Path(path)
    values = read_environment(path)
    root = checked_root(values.get("BIOAGENT_DATA_ROOT", ""))
    if os.name == "posix" and path.stat().st_mode & 0o077:
        raise DeploymentError("Protect deployment.env with mode 0600")
    secret_values = [values.get(name, "") for name in SECRET_NAMES]
    if any(not re.fullmatch(r"[a-f0-9]{32,128}", value) for value in secret_values):
        raise DeploymentError("Database, Redis, Qdrant and model-service secrets must be generated hex values")
    if len(set(secret_values)) != len(secret_values):
        raise DeploymentError("Use distinct service credentials")
    try:
        uid, gid, docker_gid = (int(values[name]) for name in ("BIOAGENT_UID", "BIOAGENT_GID", "BIOAGENT_DOCKER_GID"))
        maximum = float(values.get("BIOAGENT_MAX_EXECUTION_SECONDS", "300"))
        visibility = float(values.get("BIOAGENT_BACKGROUND_VISIBILITY_TIMEOUT_SECONDS", "3600"))
        grace = float(values.get("BIOAGENT_WORKER_STOP_GRACE_SECONDS", "400"))
        network = ipaddress.IPv4Network(values.get("BIOAGENT_NETWORK_SUBNET", "172.30.80.0/24"))
        proxy = ipaddress.IPv4Address(values.get("BIOAGENT_NGINX_IP", "172.30.80.10"))
    except (KeyError, ValueError):
        raise DeploymentError("Invalid controller identity, timeout or network configuration") from None
    if uid < 1 or gid < 1 or docker_gid < 0 or proxy not in network or proxy in {network.network_address, network.broadcast_address}:
        raise DeploymentError("Invalid non-root identity or Nginx address")
    cleanup = float(values.get("BIOAGENT_BACKGROUND_CLEANUP_SECONDS", "5"))
    if (not all(math.isfinite(value) and value > 0 for value in (maximum, visibility, grace, cleanup))
            or visibility <= maximum + cleanup + 60 or grace < maximum + cleanup + 65):
        raise DeploymentError("Worker grace/visibility must outlive execution and cleanup limits")
    for relative in DIRECTORIES:
        directory = root / relative
        if not directory.is_dir() or directory.is_symlink():
            raise DeploymentError("A prepared persistent directory is unavailable")
    expected = {"API_KEYS_FILE": root / "secrets/api-keys.json", "BIOAGENT_CONFIG_ROOT": root / "config",
                "BIOAGENT_KNOW_HOW_ROOT": root / "know-how", "BIOAGENT_WEIGHTS_ROOT": root / "weights"}
    if any(Path(values.get(key, "")).resolve() != wanted for key, wanted in expected.items()):
        raise DeploymentError("Secret/config/weight roots must match the prepared installation")
    for filename in ("secrets/api-keys.json", "secrets/mcp-credentials.json", "config/environments.json"):
        candidate = root / filename
        if not candidate.is_file() or candidate.is_symlink():
            raise DeploymentError("A prepared configuration file is unavailable")
        if os.name == "posix" and candidate.stat().st_mode & 0o077:
            raise DeploymentError("Protect credential/execution files with mode 0600")
    execution = json.loads((root / "config/environments.json").read_text(encoding="utf-8"))
    if Path(execution.get("host_root", "")).resolve() != root / "execution":
        raise DeploymentError("Execution host_root must match the persistent host execution directory")
    environments = execution.get("environments", [])
    if not environments or execution.get("default_environment") not in {item["id"] for item in environments}:
        raise DeploymentError("Configure a default execution environment")
    if any(item.get("user") != f"{uid}:{gid}" or item.get("network", "none") == "host" for item in environments):
        raise DeploymentError("Execution identity must match controllers; host networking is forbidden")
    return values, root, execution


def pin_execution(path, image):
    values, root, execution = configuration(path)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]*", image):
        raise DeploymentError("Supply a local execution image reference")
    image_id = run(["docker", "image", "inspect", "--format", "{{.Id}}", image], values).strip()
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
        raise DeploymentError("Docker did not return an immutable local image ID")
    for item in execution["environments"]:
        if item["id"] == execution["default_environment"]:
            item["image"] = image_id
    target = root / "config/environments.json"
    temporary = target.with_name(".environments-" + secrets.token_hex(8) + ".json")
    try:
        private_file(temporary, json.dumps(execution, indent=2) + "\n",
                     uid=int(values["BIOAGENT_UID"]), gid=int(values["BIOAGENT_GID"]))
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return {"ok": True, "execution_image": image_id, "host_root": execution["host_root"]}


def validate(path):
    values, root, execution = configuration(path)
    for item in execution["environments"]:
        if not re.fullmatch(r"(?:[A-Za-z0-9_.:/-]+@)?sha256:[a-f0-9]{64}", item.get("image", "")):
            raise DeploymentError("Pin every execution image before starting services")
    version = run(["docker", "compose", "version", "--short"], values).strip()
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", version)
    minimal = (2, 33, 1) if values.get('BIOAGENT_ENABLE_DYNAMIC_PUBLIC_FETCH') == '1' else (2, 20, 0)
    if not match or tuple(map(int, match.groups())) < minimal:
        raise DeploymentError(f'Docker Compose >= {".".join(map(str, minimal))} is required')
    expanded = json.loads(run([*compose_prefix(path), "--profile", "maintenance", "--profile", "models", "--profile", "certificates",
                               "config", "--format", "json"], values))
    services = expanded["services"]
    if {name for name, item in services.items() if item.get("ports")} != {"nginx"}:
        raise DeploymentError("Only Nginx may publish host ports")
    for name, item in services.items():
        sockets = [mount for mount in item.get("volumes", []) if mount["target"] == "/var/run/docker.sock"]
        if bool(sockets) != (name in {"api", "worker"}):
            raise DeploymentError("Docker socket must be limited to trusted controllers")
    for name in ("api", "worker"):
        mounts = {item["target"]: item for item in services[name]["volumes"]}
        for target, relative in (("/data/files", "files"), ("/data/execution", "execution")):
            if Path(mounts[target]["source"]).resolve() != root / relative:
                raise DeploymentError("Controller host volume mappings differ")
        if services[name]["environment"].get("DOCKER_HOST") != "unix:///var/run/docker.sock":
            raise DeploymentError("Controller must use the mounted local Docker socket")
    profiles = set(filter(None, values.get("COMPOSE_PROFILES", "").split(",")))
    local_models = values.get("BIOAGENT_MODEL_SERVICE_URL", "") == "http://models:8081"
    if local_models != ("models" in profiles):
        raise DeploymentError("Enable both COMPOSE_PROFILES=models and the local model-service URL together")
    if local_models:
        for relative in ("weights/bge-m3", "weights/reranker"):
            directory = root / relative
            weights = any(directory.glob("*.safetensors")) or any(directory.glob("pytorch_model*.bin"))
            if not (directory / "config.json").is_file() or not weights:
                raise DeploymentError("Prepare complete local BGE weights before enabling the models profile")
    expected_networks = {
        'api': {'edge-api', 'sql', 'queue', 'vector', 'inference', 'egress-client'},
        'worker': {'sql', 'queue', 'egress-client'}, 'init': {'sql', 'vector'},
        'mysql': {'sql'}, 'redis': {'queue'}, 'qdrant': {'vector'},
        'models': {'inference'}, 'egress': {'egress-client', 'egress-uplink'},
        'nginx': {'edge-api', 'edge-public'}, 'certbot': {'egress-uplink'},
    }
    if values.get('BIOAGENT_ENABLE_DYNAMIC_PUBLIC_FETCH') == '1':
        expected_networks['egress'].update({'public-fetch', 'public-fetch-dynamic'})
        if any(not expanded['networks'][name].get('internal') for name in ('public-fetch', 'public-fetch-dynamic')):
            raise DeploymentError('Public fetch networks must be internal')
    for name, networks in expected_networks.items():
        if set(services[name].get('networks', {})) != networks:
            raise DeploymentError('Service network boundary differs: ' + name)
    for network in ('edge-api', 'sql', 'queue', 'vector', 'inference', 'egress-client'):
        if not expanded['networks'][network].get('internal'):
            raise DeploymentError('Business networks must be internal')
    for filename in ('config/egress/squid.conf', 'config/egress/passwords', 'config/egress/public-acl.sh',
                     'secrets/egress-api.json', 'secrets/egress-worker.json'):
        if not (root / filename).is_file():
            raise DeploymentError('Render the egress configuration before starting services')
    if 'REPLACE' in services['egress']['image']:
        raise DeploymentError('Select a locally verified Squid 6/7 image before starting services')
    return {"ok": True, "compose_version": version, "services": sorted(services),
            "public_services": ["nginx"], "execution_images_pinned": True,
            "local_models_enabled": local_models, "llm_key_configured": bool(values.get("DEEPSEEK_API_KEY")),
            "daemon_contacted": False, "services_started": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--data-root", type=Path, required=True)
    prepare_parser.add_argument("--docker-gid", type=int)
    prepare_parser.add_argument("--docker-socket", default="/var/run/docker.sock")
    prepare_parser.add_argument("--uid", type=int, default=10001)
    prepare_parser.add_argument("--gid", type=int, default=10001)
    prepare_parser.add_argument("--owner", default="researcher")
    prepare_parser.add_argument("--domain")
    for name in ("pin-execution", "validate", "init", "upgrade-db", "refresh-platform", "check", "probe", "database-roles", "egress-config"):
        subparser = commands.add_parser(name)
        subparser.add_argument("--env-file", type=Path, required=True)
        if name == "pin-execution":
            subparser.add_argument("--image", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            if os.name != "posix" or os.geteuid() != 0:
                raise DeploymentError("Run prepare with sudo on the Linux cloud host, not on the developer PC")
            socket = Path(args.docker_socket)
            info = socket.stat()
            if not stat.S_ISSOCK(info.st_mode):
                raise DeploymentError("Docker endpoint must be a local Unix socket")
            if args.docker_gid is not None and args.docker_gid != info.st_gid:
                raise DeploymentError("Docker GID differs from the actual socket group")
            result = prepare(args.data_root, docker_gid=info.st_gid, uid=args.uid, gid=args.gid,
                             owner=args.owner, domain=args.domain, docker_socket=args.docker_socket)
        elif args.command == "pin-execution":
            result = pin_execution(args.env_file, args.image)
        elif args.command == "validate":
            result = validate(args.env_file)
        elif args.command == "egress-config":
            from deploy.egress_admin import render
            values, root, _ = configuration(args.env_file)
            result = render(root, values)
        elif args.command == "database-roles":
            values, _, _ = configuration(args.env_file)
            run([*compose_prefix(args.env_file), 'exec', '-T', 'mysql',
                 'sh', '/etc/bioagent-mysql/roles.sh'], values)
            result = {'ok': True, 'runtime_roles_provisioned': True}
        else:
            validate(args.env_file)
            values, root, _ = configuration(args.env_file)
            service = 'init' if args.command in {'init', 'upgrade-db'} else 'api'
            mounts = ['--volume', str(root / 'config') + ':/etc/bioagent:rw'] if args.command == 'refresh-platform' else []
            run_args = [*compose_prefix(args.env_file), "run", "--rm", "--no-deps", *mounts, service,
                        "python", "/app/deploy/container_admin.py", args.command]
            output = run(run_args, values, timeout=600 if args.command == 'refresh-platform' else 300)
            result = json.loads(output.strip().splitlines()[-1])
            if not result.get("ok"):
                raise DeploymentError("Container maintenance command did not succeed")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except DeploymentError as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        raise SystemExit(1) from None
    except Exception as error:
        print(json.dumps({"ok": False, "error": type(error).__name__,
                          "hint": "See CLOUD_DEPLOYMENT.md; secrets are deliberately omitted"}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
