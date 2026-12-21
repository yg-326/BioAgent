"""Generate product wiring from the existing cloud services. Never contacts Docker."""
from copy import deepcopy
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = "${BIOAGENT_RUNTIME_ROOT:-/var/lib/docker/volumes/bioagent-data/_data}"
IMAGE = "${BIOAGENT_CONTROL_IMAGE:?Set a verified GHCR control image}"


def generate():
    cloud = yaml.safe_load((ROOT / "deploy/compose.cloud.yml").read_text(encoding="utf-8"))
    fragment = yaml.safe_load((ROOT / "deploy/compose.api-network.yml").read_text(encoding="utf-8"))
    services = {}
    for name, original in cloud["services"].items():
        item = deepcopy(original)
        parent = item.pop("extends", None)
        if parent:
            base = deepcopy(fragment["services"][parent["service"]])
            base.update(item)
            base["environment"] = {**fragment["services"][parent["service"]].get("environment", {}), **item.get("environment", {})}
            item = base
        item.pop("build", None)
        services[name] = item
    common = {**cloud["x-control-environment"],
        "BIOAGENT_API_ROOT": RUNTIME + "/state", "BIOAGENT_STORAGE_ROOT": RUNTIME + "/files",
        "BIOAGENT_EXECUTION_ROOT": RUNTIME + "/execution", "BIOAGENT_EXECUTION_CONFIG": RUNTIME + "/config/environments.json",
        "BIOAGENT_ENABLE_DYNAMIC_PUBLIC_FETCH": "${BIOAGENT_ENABLE_DYNAMIC_PUBLIC_FETCH:-1}",
        "BIOAGENT_MCP_CREDENTIALS_FILE": RUNTIME + "/secrets/mcp-credentials.json"}
    common["BIOAGENT_WEBSITE_HOSTS"] = "${BIOAGENT_WEBSITE_HOSTS:-localhost,127.0.0.1,[::1]}"
    for name in ("api", "worker", "init"):
        item = services[name]
        item["image"] = IMAGE
        item["environment"] = {**item.get("environment", {}), **common}
        # Keep the distinct least-privilege database identities from cloud wiring.
        item["environment"]["BIOAGENT_DATABASE_URL"] = cloud["services"][name].get("environment", {}).get(
            "BIOAGENT_DATABASE_URL", cloud["x-control-environment"]["BIOAGENT_DATABASE_URL"])
        role = "worker" if name == "worker" else "api"
        item["environment"]["BIOAGENT_EGRESS_CONFIG"] = RUNTIME + f"/secrets/egress-{role}.json"
        item["volumes"] = [{"type": "volume", "source": "runtime", "target": RUNTIME},
            {"type": "bind", "source": "${BIOAGENT_DOCKER_SOCKET:-/var/run/docker.sock}", "target": "/var/run/docker.sock"}]
        item["group_add"] = ["${BIOAGENT_DOCKER_GID:-0}"]
    api = services["api"]
    api["command"] = ["python", "/app/deploy/container_admin.py", "website"]
    api["environment"].update({"BIOAGENT_WEBSITE_ORIGIN": "${BIOAGENT_WEBSITE_ORIGIN:-http://localhost:8080}",
        "BIOAGENT_API_KEYS_FILE": RUNTIME + "/secrets/api-keys.json",
        "BIOAGENT_KNOW_HOW_DIR": RUNTIME + "/know-how",
        "BIOAGENT_MODEL_SERVICE_URL": "http://models:8081"})
    api["healthcheck"]["test"] = ["CMD", "python", "-c",
        "import os,urllib.request,urllib.parse; host=urllib.parse.urlsplit(os.environ['BIOAGENT_WEBSITE_ORIGIN']).netloc; urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8000/health/live',headers={'Host':host}),timeout=3)"]
    api["depends_on"].update({"models": {"condition": "service_healthy"}, "guard": {"condition": "service_healthy"}})
    services["worker"]["depends_on"]["guard"] = {"condition": "service_healthy"}
    services["guard"] = {"image": IMAGE, "init": True, "restart": "unless-stopped",
        "user": "${BIOAGENT_UID:-10001}:${BIOAGENT_GID:-10001}", "group_add": ["${BIOAGENT_DOCKER_GID:-0}"],
        "security_opt": ["no-new-privileges:true"], "networks": ["queue"],
        "environment": {"BIOAGENT_EXECUTION_ROOT": RUNTIME + "/execution"},
        "volumes": deepcopy(api["volumes"]), "command": ["python", "/app/deploy/container_admin.py", "guard"],
        "healthcheck": {"test": ["CMD", "python", "/app/deploy/container_admin.py", "guard-health"], "interval": "5s", "timeout": "3s", "retries": 6},
        "mem_limit": "256m", "pids_limit": 64}
    models = services["models"]
    models.pop("profiles", None)
    models["image"] = "${BIOAGENT_MODELS_IMAGE:?Set a verified GHCR models image}"
    models["volumes"] = [{"type": "volume", "source": "runtime", "target": "/models", "read_only": True, "volume": {"subpath": "weights"}}]
    models["environment"].update({"BIOAGENT_BGE_MODEL_DIR": "/models/bge-m3",
        "BIOAGENT_RERANKER_MODEL_DIR": "/models/reranker"})
    nginx = services["nginx"]
    nginx["image"] = "${BIOAGENT_GATEWAY_IMAGE:?Set a verified GHCR web image}"
    nginx["volumes"] = [{"type": "volume", "source": "runtime", "target": "/data/files", "read_only": True, "volume": {"subpath": "files"}}]
    nginx["environment"].update({"BIOAGENT_RUNTIME_ROOT": RUNTIME,
        "NGINX_ENVSUBST_FILTER": "^(PUBLIC_DOMAIN|API_MAX_BODY_BYTES|BIOAGENT_RUNTIME_ROOT)$"})
    nginx["ports"] = ["${GATEWAY_BIND:-127.0.0.1}:${GATEWAY_HTTP_PORT:-8080}:80"]
    services.pop("certbot", None)  # Remote HTTPS uses an explicitly configured TLS reverse proxy.
    for name, target in (("mysql", "/var/lib/mysql"), ("redis", "/data"), ("qdrant", "/qdrant/storage")):
        item = services[name]
        item["volumes"] = [v for v in item["volumes"] if isinstance(v, str) and not v.startswith("${") or isinstance(v, dict) and v.get("target", "").startswith("/etc/")]
        item["volumes"].append({"type": "volume", "source": name + "-data", "target": target})
    services["qdrant"]["volumes"].append({"type": "volume", "source": "qdrant-snapshots", "target": "/qdrant/snapshots"})
    services["volume-init"] = {"image": IMAGE, "user": "0:0", "restart": "no", "network_mode": "none",
        "read_only": True, "cap_drop": ["ALL"], "cap_add": ["CHOWN"],
        "security_opt": ["no-new-privileges:true"], "mem_limit": "128m", "pids_limit": 32,
        "environment": {"BIOAGENT_UID": "${BIOAGENT_UID:-10001}", "BIOAGENT_GID": "${BIOAGENT_GID:-10001}"},
        "volumes": [{"type": "volume", "source": "qdrant-data", "target": "/volumes/qdrant"},
            {"type": "volume", "source": "qdrant-snapshots", "target": "/volumes/snapshots"}],
        "command": ["python", "/app/deploy/container_admin.py", "prepare-volumes"]}
    services["qdrant"]["depends_on"] = {"volume-init": {"condition": "service_completed_successfully"}}
    services["egress"]["image"] = "${BIOAGENT_EGRESS_IMAGE:?Set a verified GHCR egress image}"
    services["egress"]["volumes"] = [
        {"type": "volume", "source": "runtime", "target": "/etc/bioagent-egress", "read_only": True, "volume": {"subpath": "config/egress"}},
        {"type": "volume", "source": "runtime", "target": "/run/bioagent-public-egress", "read_only": True, "volume": {"subpath": "execution/public-egress"}}]
    # Reuse the existing dedicated public-fetch networks and isolated gateway mode.
    public = yaml.safe_load((ROOT / "deploy/compose.public-fetch.yml").read_text(encoding="utf-8"))
    services["egress"]["networks"] = public["services"]["egress"]["networks"]
    networks = {**cloud["networks"], **public["networks"]}
    networks["egress-client"]["internal"] = True
    result = {"name": "${BIOAGENT_PROJECT_NAME:-bioagent}", "services": services,
        "volumes": {"runtime": {"name": "${BIOAGENT_DATA_VOLUME:-bioagent-data}", "external": True},
            **{n: {} for n in ("mysql-data", "redis-data", "qdrant-data", "qdrant-snapshots")}}, "networks": networks}
    return result


if __name__ == "__main__":
    (ROOT / "deploy/compose.product.yml").write_text(yaml.safe_dump(generate(), sort_keys=False), encoding="utf-8")
