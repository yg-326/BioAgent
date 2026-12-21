"""Fresh product install helpers; reuse existing probes, initialization and migrations.

Only run in the trusted control image with a dedicated NEW named volume. Never
defaults to a development runtime directory. No analysis tasks or image pulls.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess

INSTALL_ENVIRONMENT = Path("/install/deployment.env")


def configured_root():
    value = os.environ.get("BIOAGENT_RUNTIME_ROOT")
    if not value:
        raise ValueError("Set the exact runtime named-volume mountpoint")
    root = Path(value)
    if not root.is_absolute() or any(c in value for c in ",\r\n "):
        raise ValueError("Use a dedicated absolute Linux volume mountpoint")
    return root


def prepare(root):
    from deploy.cloud_admin import prepare as original_prepare
    destination = INSTALL_ENVIRONMENT
    if not destination.parent.is_dir() or destination.exists() or destination.is_symlink():
        raise ValueError("Mount a reviewed install directory without an existing deployment.env")
    result = subprocess.run(["docker", "volume", "inspect", os.environ.get("BIOAGENT_DATA_VOLUME", "bioagent-data"),
        "--format", "{{.Mountpoint}}"], capture_output=True, text=True, check=True)
    if result.stdout.strip() != str(root):
        raise ValueError("Runtime mount must equal the daemon volume Mountpoint; no path guessing")
    uid, gid = int(os.environ.get("BIOAGENT_UID", "10001")), int(os.environ.get("BIOAGENT_GID", "10001"))
    answer = original_prepare(root, docker_gid=int(os.environ.get("BIOAGENT_DOCKER_GID", "0")), uid=uid, gid=gid)
    env = root / "deployment.env"
    # Original helper exclusively creates files and rejects a nonempty installation.
    extra = {"BIOAGENT_RUNTIME_ROOT": str(root), "BIOAGENT_DATA_VOLUME": os.environ.get("BIOAGENT_DATA_VOLUME", "bioagent-data"),
        "BIOAGENT_WEBSITE_ORIGIN": os.environ.get("BIOAGENT_WEBSITE_ORIGIN", "http://localhost:8080"),
        "BIOAGENT_WEBSITE_HOSTS": os.environ.get("BIOAGENT_WEBSITE_HOSTS", "localhost,127.0.0.1,[::1]"),
        "BIOAGENT_MODEL_SERVICE_URL": "http://models:8081"}
    from deploy.cloud_admin import read_environment
    values = read_environment(env)
    values.update(extra)
    for key in ("BIOAGENT_CONTROL_IMAGE", "BIOAGENT_MODELS_IMAGE", "BIOAGENT_GATEWAY_IMAGE", "BIOAGENT_EGRESS_IMAGE",
                "BIOAGENT_EGRESS_LLM_HOSTS", "BIOAGENT_MCP_HOSTS", "BIOAGENT_MCP_NETWORKS", "BIOAGENT_MCP_INTERNAL_HOSTS",
                "BIOAGENT_NETWORK_SUBNET", "BIOAGENT_NGINX_IP", "BIOAGENT_EGRESS_SUBNET", "BIOAGENT_EGRESS_PROXY_IP",
                "BIOAGENT_PUBLIC_FETCH_NETWORK", "BIOAGENT_PUBLIC_FETCH_SUBNET", "BIOAGENT_PUBLIC_FETCH_PROXY_IP",
                "BIOAGENT_PUBLIC_FETCH_DYNAMIC_NETWORK", "BIOAGENT_PUBLIC_FETCH_DYNAMIC_SUBNET", "BIOAGENT_PUBLIC_FETCH_DYNAMIC_PROXY_IP",
                "PUBLIC_DOMAIN", "GATEWAY_BIND", "GATEWAY_HTTP_PORT"):
        if os.environ.get(key):
            values[key] = os.environ[key]
    # Host-owned reviewed file; secrets never go to stdout.
    with env.open("w", encoding="utf-8") as stream:
        stream.write("".join(f"{k}={v}\n" for k, v in values.items()))
    env.chmod(0o600)
    # Apply reviewed network settings to this new installation's proxy as well.
    from deploy.egress_admin import render
    render(root, values)
    if os.name == "posix":
        # Only the freshly prepared volume is changed; existing installs were
        # rejected by the original exclusive preparation helper above.
        os.chown(root, uid, gid)
        root.chmod(0o750)
        os.chown(env, uid, gid)
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(env.read_text(encoding="utf-8"))
    destination.chmod(0o600)
    if os.name == "posix":
        owner = destination.parent.stat()
        os.chown(destination, owner.st_uid, owner.st_gid)
    return {"ok": answer["ok"], "prepared": True, "services_started": False}


async def configure_science(root, image):
    from deploy.cloud_admin import read_environment, private_file
    from execution_backend import DockerEnvironment, DockerExecutor
    from environment_native_r import native_template
    from network_egress import DEFAULT_PACKAGE_HOSTS
    from execution_config import DockerExecutionSettings
    from deploy.egress_admin import render
    path = root / "config/environments.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("environment_manager", {}).get("templates"):
        raise ValueError("Science configuration already exists; preserve approved environment facts")
    values = read_environment(root / "deployment.env")
    uid, gid = int(values["BIOAGENT_UID"]), int(values["BIOAGENT_GID"])
    environment = DockerEnvironment(id="native-r", image=image, attempt_isolation=True,
        image_dependencies=True, user=f"{uid}:{gid}", network="none", compatible_environment_ids=("python", "r", "bash"))
    executor = DockerExecutor(store=None, storage=None, root=root / "execution", environments=(environment,),
        default_environment=environment.id, host_root=root / "execution",
        environment_manager_options=raw["environment_manager"])
    executor.image_identities[environment.id] = await executor.inspect_image(environment)
    template = await native_template(executor, template_id=environment.id)
    raw.update(default_environment=environment.id, host_root=str(root / "execution"),
        environments=[environment.model_dump(mode="json")],
        dependency_preparation={"root": str(root / "execution/image-cache"), "max_cache_bytes": 64 * 1024**3,
            "max_material_bytes": 16 * 1024**3, "memory_bytes": 4 * 1024**3, "cpus": 2, "pids": 128})
    raw["environment_manager"] = {"templates": [template.model_dump(mode="json")], "retained_templates": [],
        "policy": {"allow_install": True, "allow_unlisted_packages": True, "enforce_limits": True,
            "max_environment_bytes": 32 * 1024**3},
        "source_policies": [{"id": "scientific", "allowed_hosts": sorted(DEFAULT_PACKAGE_HOSTS),
            "allowed_channels": ["pypi", "CRAN", "Bioconductor", "user-upload"], "allow_source": True}], "native_r": {}}
    DockerExecutionSettings.model_validate(raw)
    # Atomic replacement of this fresh configuration only; no database mutation.
    temporary = path.with_name("environments.pending.json")
    private_file(temporary, json.dumps(raw, indent=2) + "\n", uid=uid, gid=gid)
    temporary.replace(path)
    values["BIOAGENT_EXECUTION_CONFIG"] = str(path)
    render(root, values)
    return {"ok": True, "template": template.id, "image": template.image.image_id,
        "packages": len(template.base_packages), "analysis_executed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "configure-science", "egress-config"])
    parser.add_argument("--science-image")
    parser.add_argument("--env-file", type=Path, help="Reviewed deployment environment mounted inside the tool container")
    args = parser.parse_args()
    if os.name == "posix" and os.geteuid() != 0:
        parser.error("Run trusted installation maintenance with Docker --user 0:0; services remain non-root")
    root = configured_root()
    if args.command == "prepare":
        result = prepare(root)
    elif args.command == "configure-science":
        if not args.science_image:
            parser.error("--science-image requires a locally available immutable image")
        result = asyncio.run(configure_science(root, args.science_image))
    else:
        from deploy.cloud_admin import read_environment
        from deploy.egress_admin import render
        values = read_environment(args.env_file or root / "deployment.env")
        values["BIOAGENT_EXECUTION_CONFIG"] = str(root / "config/environments.json")
        result = render(root, values)
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Endpoint/daemon exceptions can include local paths or credentials.
        print(json.dumps({"ok": False, "error": type(error).__name__}))
        raise SystemExit(1) from None
