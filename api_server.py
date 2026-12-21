"""Local CLI: explicit token provisioning, then one low-load Uvicorn worker."""

from __future__ import annotations

import argparse
import json
import os
import secrets
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="BioAgent HTTP service (single worker)")
    parser.add_argument("command", choices=("init-local", "serve"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.root is not None:
        os.environ["BIOAGENT_API_ROOT"] = str(args.root.resolve())
    if args.command == "init-local":
        from api_config import APISettings

        root = Path(os.environ.get("BIOAGENT_API_ROOT", str(APISettings.model_fields["root"].default))).resolve()
        root.mkdir(parents=True, exist_ok=True)
        path = root / "api-keys.json"
        # Exclusive creation: never replace an operator's existing identities/tokens.
        if not path.exists():
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump({secrets.token_urlsafe(32): {"user_id": "local-dev", "is_system_admin": False}}, output, indent=2)
        print(f"API key file: {path}")
        return
    import uvicorn

    uvicorn.run("api:create_app", factory=True, host=args.host, port=args.port, workers=1,
                access_log=False, log_level="warning", proxy_headers=True,
                forwarded_allow_ips=os.environ.get("BIOAGENT_FORWARDED_ALLOW_IPS", "127.0.0.1"))


if __name__ == "__main__":
    main()
