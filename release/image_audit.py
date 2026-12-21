"""Read-only final-image layer/SBOM inspection. No pulls, pushes or container start."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def inspect_saved_image(path):
    findings, layers = [], 0
    with tarfile.open(path, "r:*") as outer:
        names = {entry.name for entry in outer.getmembers()}
        expected_layers, configurations = set(), set()
        if "manifest.json" in names:
            manifest = json.load(outer.extractfile("manifest.json"))
            for item in manifest:
                expected_layers.update(item.get("Layers", []))
                if item.get("Config"):
                    configurations.add(item["Config"])
        for entry in outer:
            if entry.name in expected_layers or entry.name.endswith("/layer.tar") or entry.name == "layer.tar":
                layers += 1
                with tarfile.open(fileobj=outer.extractfile(entry), mode="r|*") as layer:
                    for member in layer:
                        name = PurePosixPath(member.name)
                        parts = set(name.parts)
                        if name.is_absolute() or ".." in parts:
                            findings.append({"layer": entry.name, "path": member.name, "kind": "unsafe_archive_path"})
                        banned = {".git", ".venv", ".pytest_cache", ".task-backups", "node_modules"}
                        if parts & banned or (str(name).startswith("app/") and parts & {"tests", "runtime", "docs", "design", "frontend"}):
                            findings.append({"layer": entry.name, "path": member.name, "kind": "development_or_user_material"})
                        public_certificate = str(name).startswith("etc/ssl/certs/") and name.suffix == ".pem"
                        if str(name) in {"etc/ssl/cert.pem", "etc/ssl1.1/cert.pem", "usr/lib/ssl/cert.pem"} and member.issym():
                            public_certificate = member.linkname in {"/etc/ssl/certs/ca-certificates.crt", "certs/ca-certificates.crt", "/etc/ssl/cert.pem"}
                        if str(name).endswith(("site-packages/certifi/cacert.pem", "pip/_vendor/certifi/cacert.pem", "grpc/_cython/_credentials/roots.pem")):
                            public_certificate = True  # Reviewed public CA stores; content still scanned below.
                        public_r_document = str(name) in {"usr/share/R/doc/KEYWORDS.db", "usr/share/R/share/licenses/license.db"}
                        if (name.suffix in {".db", ".sqlite", ".sqlite3", ".pem", ".key", ".map"} and not public_certificate and not public_r_document) or name.name in {"api-keys.json", "mcp-credentials.json", ".env", "deployment.env"}:
                            findings.append({"layer": entry.name, "path": member.name, "kind": "sensitive_filename"})
                        if member.isfile() and name.suffix in {".py", ".json", ".yaml", ".yml", ".env", ".conf", ".txt", ".pem", ".key"}:
                            if member.size > 8 * 1024**2:
                                findings.append({"layer": entry.name, "path": member.name, "kind": "text_scan_size_requires_review"})
                                continue
                            payload = layer.extractfile(member).read()
                            if re.search(rb"-----BEGIN (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----[\r\n]+[A-Za-z0-9+/=\r\n]{64,}-----END (?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{30,}|\bAKIA[A-Z0-9]{16}\b|\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}", payload):
                                findings.append({"layer": entry.name, "path": member.name, "kind": "secret_pattern"})
            elif entry.name in configurations or (entry.name.endswith(".json") and "/" not in entry.name):
                content = json.load(outer.extractfile(entry))
                if isinstance(content, dict):
                    for env in (content.get("config") or {}).get("Env", []):
                        key, _, value = env.partition("=")
                        if re.search(r"(?:PASSWORD|SECRET|API_KEY|TOKEN)$", key) and value:
                            findings.append({"path": "image-config:" + key, "kind": "embedded_secret_environment"})
        missing = expected_layers - names
        for name in sorted(missing):
            findings.append({"path": name, "kind": "declared_image_layer_missing"})
    return {"layers_checked": layers, "findings": findings, "passed": layers > 0 and not findings}


def audit(image, output):
    metadata = json.loads(subprocess.check_output(["docker", "image", "inspect", image], text=True))[0]
    identity = metadata["Id"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bioagent-image-audit-") as directory:
        archive = Path(directory) / "image.tar"
        subprocess.run(["docker", "image", "save", "--output", str(archive), identity], check=True)
        report = inspect_saved_image(archive)
    report.update(image_id=metadata["Id"], repo_digests=metadata.get("RepoDigests", []),
        runtime_smoke_test=False, full_secret_detection_guaranteed=False)
    (output / "image-audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Use local-only Scout resolution when the older sbom plugin is unavailable.
    sbom = subprocess.run(["docker", "sbom", "--format", "cyclonedx-json", identity], capture_output=True, text=True)
    if sbom.returncode:
        sbom = subprocess.run(["docker", "scout", "sbom", "--format", "cyclonedx", "local://" + identity],
            capture_output=True, text=True)
    if sbom.returncode == 0:
        inventory = json.loads(sbom.stdout)
        (output / "sbom.cdx.json").write_text(sbom.stdout, encoding="utf-8")
        licenses = [{"name": component.get("name"), "version": component.get("version"),
            "purl": component.get("purl"), "licenses": component.get("licenses", [])}
            for component in inventory.get("components", [])]
        (output / "third-party-licenses.json").write_text(json.dumps(licenses, indent=2), encoding="utf-8")
        report["sbom_generated"] = True
        report["license_obligations_reviewed"] = False
    else:
        report["sbom_generated"] = False
        report["passed"] = False
    (output / "image-audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if audit(args.image, args.output) else 1)
