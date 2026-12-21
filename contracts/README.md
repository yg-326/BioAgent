# BioAgent HTTP contract

Provider: the core FastAPI app and the website app. Consumer: frontend/src/api.ts
and frontend/src/auth.ts. The project owner approves incompatible boundary
changes. This change was approved in the conversation on 2026-10-23.

`openapi.json` is the versioned, machine-readable consumer contract. It contains
website routes and the core application's routes mounted under `/api`. Public
models are declared in api_contracts.py; existing request/runtime models are
reused. Do not hand edit the exported JSON or generated TypeScript.

Run `python tools/http_contract.py` to export and generate. Use `--check` to fail
on stale artifacts without writing them. Generation is local, deterministic,
does not start application lifespans or connect to databases/models, and accepts
only local component references. The repository generator supports the JSON
Schema constructs emitted by these models and fails on unsupported constructs.

Run-control contract version: 0.2.0. Submit/query/decision/resume/cancel return
RunView; cancel 200 means settlement was confirmed and 202 means it was not.
Previously cancel 200 returned an unwrapped RunResult. The frontend and HTTP
consumers must migrate together; reports and internal cancellation retain the
existing RunResult. Error responses add code/message/details and temporarily
retain legacy error/detail aliases for existing consumers.

Public terminal states require a committed terminal record. A valid dispatch
lease takes precedence over a stale pending decision. Lease loss means blocked,
not failed or cancelled. Lists and details share one projection; comparisons
are made on stable snapshots rather than across concurrent state transitions.

New HTTP events have server timestamps. Old events may expose null timestamps;
timestamps must never be fabricated during replay. HTTP sequence and runtime
sequence are distinct. Execution success/error and run complete/failed are
different contracts, as are browser-local submission states.

Typed response coverage starts with run control and task directory, plus shared
errors and SSE. Remaining resource/account response models can be added without
creating a second contract. The exporter keeps all routes visible and does not
claim untyped success responses have been validated.
