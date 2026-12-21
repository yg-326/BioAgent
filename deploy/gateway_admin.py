"""Operator-only certificate bootstrap/renewal. No shell interpolation or Docker socket mount."""

import argparse
import os
import re
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("bootstrap", "https", "renew"))
    parser.add_argument("--domain", required=True)
    parser.add_argument("--email")
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--compose-file", type=Path, action="append",
                        help="Compose file(s), in order; defaults to the stage-5/6 fragment")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9.-]*[a-zA-Z0-9])?", args.domain):
        parser.error("Supply a DNS hostname, without scheme, port, wildcard or path")
    if args.command == "bootstrap" and (not args.email or "@" not in args.email or args.email.startswith("-")):
        parser.error("bootstrap requires --email")
    env = dict(os.environ, PUBLIC_DOMAIN=args.domain)
    compose = ["docker", "compose", "--env-file", str(args.env_file.resolve())]
    for path in args.compose_file or [Path(__file__).with_name("compose.api-network.yml")]:
        compose.extend(["-f", str(path.resolve())])

    def run(*arguments):
        subprocess.run([*compose, *arguments], env=env, check=True)

    if args.command == "bootstrap":
        env["GATEWAY_TEMPLATE"] = "bootstrap.conf.template"
        run("up", "-d", "--no-deps", "nginx")
        run("run", "--rm", "--no-deps", "certbot", "certonly", "--webroot", "-w", "/var/www/acme",
            "--non-interactive", "--agree-tos", "--email", args.email, "-d", args.domain)
        print("Certificate saved. Use the https command after verifying API/storage setup.")
    elif args.command == "https":
        env["GATEWAY_TEMPLATE"] = "https.conf.template"
        run("run", "--rm", "--no-deps", "nginx", "nginx", "-t")
        run("up", "-d", "--no-deps", "nginx")
        run("exec", "-T", "nginx", "nginx", "-t")
    else:
        run("run", "--rm", "--no-deps", "certbot", "renew", "--quiet")
        run("exec", "-T", "nginx", "nginx", "-t")
        run("exec", "-T", "nginx", "nginx", "-s", "reload")


if __name__ == "__main__":
    main()
