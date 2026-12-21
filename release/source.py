"""Complete source snapshot excluding secrets and local artifacts. No Git/network."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tomllib

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {"pyproject.toml", "README.md", "LICENSE", "LICENSE.biomni", "NOTICE",
    "THIRD_PARTY_NOTICES.md", "CONTRIBUTING.md", ".gitignore", ".dockerignore"}
FOLDERS = {"bioagent_knowledge", "release", "contracts", "deploy", "frontend", "tools", "examples"}
SUFFIXES = {".py", ".json", ".toml", ".yaml", ".yml", ".md", ".txt", ".R", ".r",
    ".ts", ".tsx", ".mjs", ".js", ".css", ".html", ".svg", ".sh", ".template", ".example", ".product", ".conf"}
BANNED = {".git", ".venv", "__pycache__", "node_modules", "dist", "build", "runtime",
    "weights", "secrets", "data", "config", ".pytest_cache", ".ruff_cache", ".task-backups"}
SCRIPTS = {"scripts/export_capability_schema.py", "scripts/local_docker.py", "scripts/linux_inference.py"}


def permitted(name):
    path = Path(name)
    parts = path.parts
    if path.is_absolute() or ".." in parts or not parts:
        return False
    if any(p in BANNED or p.startswith((".test", "test-results", "playwright-report")) for p in parts):
        return False
    if path.name in {"api-keys.json", "mcp-credentials.json", "deployment.env"}:
        return False
    if path.name.startswith(".env") or path.suffix == ".env":
        return path.name.endswith(".example")
    if parts[0] == "bioagent_knowledge" and len(parts) >= 2 and parts[1] == "protocols":
        return False  # Third-party protocol full-texts are not redistributed; citations stay in protocol_citations.json
    if len(parts) == 1:
        return path.suffix == ".py" or path.name in ROOT_FILES
    if parts[0] == "docs":
        return len(parts) > 2 and parts[1] == "product" and path.suffix == ".md"
    if parts[0] == "scripts":
        return path.as_posix() in SCRIPTS
    if parts[0] == "tools":
        return path.name in {"http_contract.py", "check_component_handoffs.py"}
    if parts[0] == "examples":
        return path.suffix == ".py"
    if parts[0] == "frontend" and len(parts) == 2 and path.suffix == ".md":
        return path.name == "README.md"
    return parts[0] in FOLDERS and (path.suffix in SUFFIXES or path.name in {"Dockerfile", ".gitignore"})


def files(root=ROOT):
    root = Path(root).resolve()
    for directory, folders, names in os.walk(root, followlinks=False):
        folders[:] = sorted(p for p in folders if p not in BANNED
            and not p.startswith((".test", "test-results", "playwright-report"))
            and not (Path(directory) / p).is_symlink()
            and (Path(directory) != root or p in FOLDERS | {"docs", "scripts"}))
        for name in sorted(names):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if permitted(relative):
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    raise ValueError("Source snapshot refuses links: " + relative)
                yield relative, path


def findings(root=ROOT):
    result = []
    for name, path in files(root):
        payload = path.read_bytes()
        # Report locations, never matched values. A scan is not a guarantee.
        for match in re.finditer(rb"-----BEGIN (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{30,}|\bAKIA[A-Z0-9]{16}\b|\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}", payload):
            result.append({"path": name, "line": payload[:match.start()].count(b"\n") + 1, "kind": "credential_pattern"})
    return result


def inventory(root=ROOT):
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files(root)}


def version(root=ROOT):
    return tomllib.loads((Path(root) / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def export(destination, root=ROOT):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination == root or destination.is_relative_to(root):
        raise ValueError("Use a new directory outside the working tree")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Source snapshot never overwrites an existing directory")
    issues = findings(root)
    if issues:
        raise ValueError("Credential findings require review: " + json.dumps(issues))
    destination.mkdir(parents=True, exist_ok=True)
    for name, source in files(root):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    record = {"format": "bioagent-source/v2", "version": version(root), "license": "Apache-2.0",
        "scope": "complete-product-source", "published": False, "files": inventory(root),
        "excluded": "credentials, local config, runtime/history, downloaded data/weights, caches, case-specific probes and third-party protocol full-texts"}
    (destination / "source-manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["export", "check"])
    parser.add_argument("destination", nargs="?", type=Path)
    args = parser.parse_args()
    if args.command == "check":
        issues = findings()
        print(json.dumps({"findings": issues, "files": len(inventory())}))
        raise SystemExit(bool(issues))
    if args.destination is None:
        parser.error("export requires a destination")
    record = export(args.destination)
    print(json.dumps({"files": len(record["files"]), "published": False}))
