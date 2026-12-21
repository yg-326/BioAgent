"""One exported HTTP contract including the website's mounted scientific API."""
from copy import deepcopy

from fastapi.openapi.utils import get_openapi

from api_contracts import APIError, HTTPRunEvent


def public_openapi(app, core=None):
    if app.openapi_schema is not None:
        return app.openapi_schema
    schema = get_openapi(title=app.title, version="0.2.0", routes=app.routes)
    schemas = schema.setdefault("components", {}).setdefault("schemas", {})
    if core is not None:
        nested = deepcopy(core.openapi())
        for path, operations in nested["paths"].items():
            mounted = "/api" + path
            if mounted in schema["paths"]:
                raise ValueError(f"Conflicting HTTP path: {mounted}")
            for operation in operations.values():
                if isinstance(operation, dict) and "operationId" in operation:
                    operation["operationId"] = "science_" + operation["operationId"]
            schema["paths"][mounted] = operations
        for section, entries in nested.get("components", {}).items():
            target = schema["components"].setdefault(section, {})
            for name, value in entries.items():
                if name in target and target[name] != value:
                    raise ValueError(f"Conflicting HTTP component: {section}/{name}")
                target[name] = value
    for model in (APIError, HTTPRunEvent):
        if model.__name__ in schemas:
            continue  # FastAPI has already emitted this exact model.
        extra = model.model_json_schema(mode="serialization", ref_template="#/components/schemas/{model}")
        definitions = extra.pop("$defs", {})
        definitions[model.__name__] = extra
        for name, value in definitions.items():
            if name in schemas and schemas[name] != value:
                raise ValueError(f"Conflicting HTTP schema: {name}")
            schemas[name] = value
    for path, methods in schema["paths"].items():
        for method, operation in methods.items():
            if method not in {"get", "post", "put", "patch", "delete"}:
                continue
            for status in (400, 401, 403, 404, 409, 413, 422, 429, 500, 503):
                if path.endswith("/health/ready") and status == 503:
                    continue  # A failed readiness check is still a readiness report.
                operation.setdefault("responses", {})[str(status)] = {
                    "description": "Request failed; code is stable and validation inputs are redacted.",
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/APIError"}}},
                }
            if path.endswith("/events"):
                operation["responses"]["200"] = {"description": "SSE frames containing HTTPRunEvent JSON payloads.",
                    "content": {"text/event-stream": {"schema": {"type": "string"}}},
                    "x-event-schema": {"$ref": "#/components/schemas/HTTPRunEvent"}}
            elif path.endswith("/report"):
                operation["responses"]["200"] = {"description": "Report download in the requested format.",
                    "content": {"text/markdown": {"schema": {"type": "string"}},
                                "text/html": {"schema": {"type": "string"}},
                                "application/json": {"schema": {"$ref": "#/components/schemas/RunResultResponse"}}}}
            elif "/artifacts/" in path and not path.endswith("/content"):
                operation["responses"]["200"] = {"description": "Artifact download or preview.",
                    "content": {"*/*": {"schema": {"type": "string", "format": "binary"}}}}
    app.openapi_schema = schema
    return schema
