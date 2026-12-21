"""Explicit local account server. No public hosting or guessed product policy."""
from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
from pathlib import Path

from website_config import init_website_settings, load_website_settings, local_origin


def build_app(*, local_docker_test_limits=None):
    from api_config import APISettings
    from website import create_website
    settings = APISettings.from_env(local_docker_test_limits=local_docker_test_limits)
    website = load_website_settings(settings.root)
    settings = settings.model_copy(update={"per_user_active_runs": website.per_user_concurrency})
    return create_website(settings, website,
        origin=os.environ.get("BIOAGENT_WEBSITE_ORIGIN", "http://127.0.0.1:5180"))


def main():
    parser = argparse.ArgumentParser(description="BioAgent local-computer account testing")
    parser.add_argument("command", choices=["init-local", "serve", "pending", "mail"])
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "runtime/website-local")
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--origin", default="http://127.0.0.1:5180")
    parser.add_argument("--email")
    args = parser.parse_args()
    root = args.root.resolve()
    os.environ["BIOAGENT_API_ROOT"] = str(root)
    os.environ["BIOAGENT_WEBSITE_ORIGIN"] = local_origin(args.origin)
    if args.command == "init-local":
        subprocess.run([sys.executable, "-m", "api_server", "init-local", "--root", str(root)], check=True)
        path = init_website_settings(root)
        from website_store import WebsiteStore
        async def initialize():
            store = WebsiteStore(root, load_website_settings(root))
            try:
                await store.initialize(create=True)
            finally:
                await store.close()
        asyncio.run(initialize())
        print(f"Website settings: {path}")
        return
    if (args.command == "serve" and (root / "execution.json").is_file()
            and os.environ.get("BIOAGENT_PROFILE") != "lite"):
        raise SystemExit(subprocess.call([sys.executable, "-m", "scripts.local_docker", "serve",
            "--root", str(root), "--port", str(args.port), "--origin", args.origin],
            cwd=Path(__file__).resolve().parent))
    settings = load_website_settings(root)
    if args.command == "pending":
        print("Pending account configuration: " + ", ".join(settings.capabilities()["pending_configuration"]))
        return
    if args.command == "mail":
        import json
        # Print file paths only. Testers can open them intentionally; tokens are
        # never echoed into application logs or exposed through a web endpoint.
        files = sorted((root / "test-mail").glob("*.json"), reverse=True)
        for path in files:
            if not args.email or json.loads(path.read_text(encoding="utf-8"))["to"] == args.email.strip().casefold():
                print(path)
        return
    import uvicorn
    uvicorn.run("website_server:build_app", factory=True, host="127.0.0.1", port=args.port,
        workers=1, access_log=False, log_level="warning", proxy_headers=False)


if __name__ == "__main__":
    main()
