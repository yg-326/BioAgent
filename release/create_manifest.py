"""Local manifest generation/validation. Does not assign unverified digests."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    from .source import inventory
except ImportError:
    from source import inventory


def create(source_directory):
    source = Path(source_directory)
    snapshot = json.loads((source / "source-manifest.json").read_text(encoding="utf-8"))
    records = inventory(source)
    if records != snapshot["files"]:
        raise ValueError("Source snapshot differs from its manifest")
    tree = ast.parse((ROOT / "database_admin.py").read_text(encoding="utf-8"))
    schema = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SCHEMA_VERSION" for t in n.targets))
    return {"format": "bioagent-release/v2", "product_version": snapshot["version"], "license": "Apache-2.0", "status": "local-preview",
        "source_commit": None, "source_tree_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
        "source_scope": "complete-product-source",
        "schema_version": schema, "platforms": ["linux/amd64"], "platforms_validated": [],
        "images": {name: {"registry": "docker.io" if name in {"mysql", "redis", "qdrant"} else "ghcr.io",
            "reference": None, "repo_digest": None, "sbom_sha256": None,
            "layer_audit_passed": False, "licenses_reviewed": False}
            for name in ["control", "web", "models", "egress", "science", "mysql", "redis", "qdrant"]},
        "models": {name: {"revision": None, "files_sha256": None, "license_reviewed": False}
            for name in ["BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"]},
        "deployment_acceptance": {"linux-amd64": False, "windows-docker-desktop-linux-amd64": False},
        "science_inventory_sha256": None, "source_sensitive_reviewed": False,
        "third_party_reviewed": False, "publication_authorized": False}


def validate(record):
    if not record["publication_authorized"]:
        raise ValueError("Final publication authorization is pending")
    if not record["source_sensitive_reviewed"] or not record["third_party_reviewed"]:
        raise ValueError("Source sensitive-material or third-party review is incomplete")
    if "linux/amd64" not in record["platforms_validated"]:
        raise ValueError("Target platform acceptance is incomplete")
    if not all(record.get("deployment_acceptance", {}).get(host)
            for host in ("linux-amd64", "windows-docker-desktop-linux-amd64")):
        raise ValueError("Host deployment acceptance is incomplete")
    for item in record["images"].values():
        if not all(item.get(k) for k in ["reference", "repo_digest", "sbom_sha256", "layer_audit_passed", "licenses_reviewed"]):
            raise ValueError("Image verification or immutable digest missing")
    for item in record["models"].values():
        if not all(item.values()):
            raise ValueError("Pinned model artifact/license verification missing")
    if not record["science_inventory_sha256"]:
        raise ValueError("Scientific environment inventory missing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["create", "validate"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--source-directory", type=Path)
    args = parser.parse_args()
    if args.command == "create":
        if not args.source_directory:
            parser.error("--source-directory required")
        args.path.write_text(json.dumps(create(args.source_directory), indent=2), encoding="utf-8")
    else:
        validate(json.loads(args.path.read_text(encoding="utf-8")))
