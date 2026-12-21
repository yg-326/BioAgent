"""Exercise a running lite API. Never auto-approve a real/unrecognized workflow."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

import httpx


async def check(args):
    keys = json.loads(args.key_file.read_text(encoding="utf-8"))
    token = next(iter(keys))
    async with httpx.AsyncClient(base_url=args.url, headers={"Authorization": f"Bearer {token}"}, timeout=120) as client:
        async def call(method, path, **kwargs):
            response = await client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()

        caps = await call("GET", "/v1/capabilities")
        if caps["profile"] != "lite" or not caps["chat"]["simulated"]:
            raise RuntimeError("This example only accepts the explicit offline lite profile")
        task_id = "http-demo-" + uuid4().hex[:10]
        answer = await call("POST", "/v1/runs?wait=true", json={"task_id": task_id, "query": "Check the HTTP interface",
            "mode": "answer"})
        setup = await call("POST", "/v1/demo/setup", json={"task_id": task_id})
        request = setup["request"]
        view = await call("POST", "/v1/runs?wait=true", json=request)
        base = f"/v1/tasks/{task_id}/runs/{request['run_id']}"
        if args.accept_demo_reviews:
            for expected in ("plan", "result", "result"):
                pending = view.get("pending_decision")
                if view["status"] != "blocked" or not pending or pending["kind"] != expected:
                    raise RuntimeError("Unexpected workflow; no review was submitted")
                view = await call("POST", base + "/decisions?wait=true", json={"decision": {
                    "decision_id": pending["id"], "fingerprint": pending["fingerprint"], "action": "accept"}})
        result = {"task_id": task_id, "run_id": request["run_id"], "answer_status": answer["status"],
                  "agent_status": view["status"], "pending_decision": view.get("pending_decision"),
                  "report_url": args.url.rstrip("/") + base + "/report"}
        if view["status"] == "complete":
            result["actual_metrics"] = json.loads(view["result"]["executions"][0]["result"]["stdout"])
        print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="HTTP lite demo, no real models or downloads")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--key-file", type=Path,
                        default=Path(__file__).resolve().parents[1] / "runtime" / "api-lite" / "api-keys.json")
    parser.add_argument("--accept-demo-reviews", action="store_true",
                        help="Explicitly accept the three reviews of this exact fixed offline fixture")
    asyncio.run(check(parser.parse_args()))


if __name__ == "__main__":
    main()
