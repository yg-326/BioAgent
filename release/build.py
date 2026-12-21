"""Build local images from one complete sanitized source snapshot. Never pushes."""
import argparse
import json
from pathlib import Path
import re
import subprocess

try:
    from .source import inventory
except ImportError:
    from source import inventory


def build(source, output, prefix="bioagent-local", only=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    manifest = json.loads((source / "source-manifest.json").read_text(encoding="utf-8"))
    if inventory(source) != manifest["files"]:
        raise ValueError("Source snapshot does not match manifest")
    if not re.fullmatch(r"[a-z0-9][a-z0-9./_-]*", prefix):
        raise ValueError("Invalid local image prefix")
    version = manifest["version"]
    output.mkdir(parents=True, exist_ok=True)
    targets = {"control": "api", "web": "nginx", "models": "models", "egress": "egress", "science": "execution"}
    results = []
    for name, folder in targets.items():
        if only and name not in only:
            continue
        image = f"{prefix}-{name}:{version}"
        command = ["docker", "build", "--progress=plain", "-f", f"deploy/{folder}/Dockerfile", "-t", image]
        if name == "control":
            command.extend(["--target", "control"])
        if name == "models":
            command.extend(["--build-arg", f"CONTROL_IMAGE={prefix}-control:{version}"])
        command.append(".")
        with (output / f"build-{name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=source, stdout=log, stderr=subprocess.STDOUT)
        results.append({"image": image, "exit_code": result.returncode, "log": f"build-{name}.log"})
        (output / "build-results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        if result.returncode:
            return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", default="bioagent-local")
    parser.add_argument("--only", nargs="+", choices=["control", "web", "models", "egress", "science"])
    args = parser.parse_args()
    raise SystemExit(0 if build(args.source, args.output, args.prefix, args.only) else 1)
