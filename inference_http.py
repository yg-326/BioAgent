"""Authenticated shared BGE HTTP service and async Memory/RAG adapters.

One service process owns the existing cancellable inference subprocess. API
replicas own only HTTP clients. No weights, services or clients load on import.
"""

from __future__ import annotations

import asyncio
import hmac
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import Field, SecretStr

from memory_providers import validate_scores, validate_vectors
from memory_types import MemoryError
from model_control import ModelCallGate, ModelQueueFull
from model_defaults import AsyncEmbeddingAdapter, DefaultRetrievalModels, load_default_retrieval_models
from resources import StrictModel


class InferenceSettings(StrictModel):
    token: SecretStr = Field(repr=False)
    profile: Literal["real", "lite"] = "real"
    embedding_path: Path | None = None
    reranker_path: Path | None = None
    embedding_model_id: str = Field(default="BAAI/bge-m3", min_length=1, max_length=200)
    device: str = "cpu"
    max_body_bytes: int = Field(default=1024 * 1024, ge=1024)
    max_queue_size: int = Field(default=16, ge=0, le=1000)
    timeout_seconds: float = Field(default=60, gt=0)

    @classmethod
    def from_env(cls):
        token = os.environ.get("BIOAGENT_MODEL_SERVICE_TOKEN", "")
        if len(token) < 24:
            raise ValueError("Set BIOAGENT_MODEL_SERVICE_TOKEN to at least 24 characters")
        return cls(token=token, profile=os.environ.get("BIOAGENT_INFERENCE_PROFILE", "real"),
            embedding_path=os.environ.get("BIOAGENT_BGE_MODEL_DIR"),
            reranker_path=os.environ.get("BIOAGENT_RERANKER_MODEL_DIR"),
            embedding_model_id=os.environ.get("BIOAGENT_EMBEDDING_MODEL_ID", "BAAI/bge-m3"),
            device=os.environ.get("BIOAGENT_INFERENCE_DEVICE", "cpu"))


class TextBatch(StrictModel):
    texts: list[str] = Field(min_length=1, max_length=64)


class RankBatch(TextBatch):
    query: str = Field(min_length=1)


class InferenceBoundary:
    def __init__(self, app, *, token, maximum):
        self.app, self.token, self.maximum = app, token, maximum

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope["path"] == "/health/live":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        auth = headers.get(b"authorization", b"")
        if not hmac.compare_digest(auth, ("Bearer " + self.token).encode()):
            return await JSONResponse({"error": "invalid_credentials"}, status_code=401)(scope, receive, send)
        if scope["method"] == "POST":
            parts, size = [], 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                size += len(message.get("body", b""))
                if size > self.maximum:
                    return await JSONResponse({"error": "body_too_large"}, status_code=413)(scope, receive, send)
                parts.append(message.get("body", b""))
                if not message.get("more_body", False):
                    break
            body, consumed = b"".join(parts), False

            async def buffered():
                nonlocal consumed
                if not consumed:
                    consumed = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            return await self.app(scope, buffered, send)
        return await self.app(scope, receive, send)


def create_inference_app(settings=None, *, bundle_factory=None):
    settings = settings or InferenceSettings.from_env()
    if len(settings.token.get_secret_value()) < 24:
        raise ValueError("Inference service token is too short")

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as cleanup:
            if bundle_factory is not None:
                bundle = await cleanup.enter_async_context(bundle_factory())
            elif settings.profile == "lite":
                from local_memory import DevelopmentHashEmbedding, DevelopmentLexicalReranker

                provider = DevelopmentHashEmbedding()
                bundle = DefaultRetrievalModels(provider, DevelopmentLexicalReranker(), AsyncEmbeddingAdapter(provider))
            else:
                async with asyncio.timeout(300):
                    bundle = await load_default_retrieval_models(settings.embedding_path, settings.reranker_path,
                        device=settings.device, embedding_model_id=settings.embedding_model_id)
                cleanup.push_async_callback(bundle.aclose)
            app.state.bundle = bundle
            app.state.gate = ModelCallGate(max_concurrency=1, max_queue_size=settings.max_queue_size)
            yield
            del app.state.bundle

    app = FastAPI(title="BioAgent shared retrieval inference", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(InferenceBoundary, token=settings.token.get_secret_value(), maximum=settings.max_body_bytes)

    @app.get("/health/live")
    async def live():
        return {"alive": True}

    @app.get("/v1/profile")
    async def profile(request: Request):
        provider = request.app.state.bundle.embeddings
        return {"model_id": provider.model_id, "dimension": provider.dimension, "simulated": settings.profile == "lite"}

    async def compute(request, operation):
        from model_input_contracts import ModelInputError
        async def invoke():
            async with request.app.state.gate.slot(), asyncio.timeout(settings.timeout_seconds):
                return await operation()

        async def watch():
            # The JSON body has been consumed. Wait directly for disconnect;
            # Request.is_disconnected() uses an AnyIO cancel scope which can
            # swallow a simultaneous task cancellation during final cleanup.
            while True:
                if (await request.receive())["type"] == "http.disconnect":
                    return

        task, disconnect = asyncio.create_task(invoke()), asyncio.create_task(watch())
        try:
            done, _ = await asyncio.wait((task, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                return await task
            return JSONResponse({"error": "client_disconnected"}, status_code=499)
        except ModelQueueFull:
            return JSONResponse({"error": "inference_queue_full"}, status_code=429)
        except TimeoutError:
            return JSONResponse({"error": "inference_timeout"}, status_code=504)
        except ModelInputError as error:
            return JSONResponse({'error': error.envelope()}, status_code=422)
        except Exception as error:
            from execution_evidence import exception_facts

            facts = getattr(error, 'remote_error', None) if isinstance(error, MemoryError) else None
            return JSONResponse({"error": "inference_failed", "category": type(error).__name__,
                "facts": facts if isinstance(facts, dict) else exception_facts(error)}, status_code=503)
        finally:
            task.cancel()
            disconnect.cancel()
            await asyncio.gather(task, disconnect, return_exceptions=True)

    @app.post("/v1/embed")
    async def embed(body: TextBatch, request: Request):
        async def operation():
            provider = request.app.state.bundle.embeddings
            vectors = await provider.embed_documents(body.texts)
            return {"vectors": validate_vectors(vectors, len(body.texts), provider.dimension)}

        return await compute(request, operation)

    @app.post("/v1/rank")
    async def rank(body: RankBatch, request: Request):
        async def operation():
            scores = await request.app.state.bundle.reranker.score(body.query, body.texts)
            return {"scores": validate_scores(scores, len(body.texts))}

        return await compute(request, operation)

    return app


def _model_input_response(response):
    if response.status_code == 422:
        from model_input_contracts import ModelInputError
        value = response.json().get('error')
        if isinstance(value, dict) and value.get('code') in {'model_input_context_exceeded', 'model_input_configuration_unknown'}:
            raise ModelInputError.from_envelope(value)
    if response.is_error:
        try:
            value = response.json()
        except ValueError:
            return  # Legacy/non-JSON gateway failures retain normal HTTP classification.
        facts = value.get('facts') if isinstance(value, dict) and value.get('error') == 'inference_failed' else None
        if isinstance(facts, dict) and isinstance(facts.get('type'), str):
            from dependency_diagnostics import redact
            from execution_evidence import excerpt

            error = MemoryError('Inference service failed: ' + excerpt(redact(facts.get('message', '')), 2000))
            error.remote_error = facts
            # The HTTP status is transport framing, not the cause of the remote failure.
            raise error


class RemoteEmbedding:
    def __init__(self, client, *, model_id, dimension):
        self.client, self.model_id, self.dimension = client, model_id, dimension

    async def embed_documents(self, texts):
        result = []
        for start in range(0, len(texts), 64):
            batch = list(texts[start:start + 64])
            response = await self.client.post("/v1/embed", json={"texts": batch})
            _model_input_response(response)
            response.raise_for_status()
            result.extend(validate_vectors(response.json()["vectors"], len(batch), self.dimension))
        return result

    async def embed_query(self, text):
        return (await self.embed_documents([text]))[0]

    async def aclose(self):
        await self.client.aclose()


class RemoteReranker:
    def __init__(self, client):
        self.client = client

    async def score(self, query, texts):
        scores = []
        for start in range(0, len(texts), 64):
            batch = list(texts[start:start + 64])
            response = await self.client.post("/v1/rank", json={"query": query, "texts": batch})
            _model_input_response(response)
            response.raise_for_status()
            scores.extend(validate_scores(response.json()["scores"], len(batch)))
        return scores


async def open_remote_retrieval(url, *, token, timeout=60, transport=None, allow_simulated=False,
                                startup_timeout=0, retry_seconds=1):
    if startup_timeout < 0 or retry_seconds <= 0:
        raise ValueError("Startup timeout must be nonnegative and retry interval positive")
    client = httpx.AsyncClient(base_url=url, headers={"Authorization": "Bearer " + token},
        timeout=timeout, transport=transport, follow_redirects=False, trust_env=False,
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=4))
    try:
        deadline = asyncio.get_running_loop().time() + startup_timeout
        while True:
            try:
                # Only the startup handshake is retried. Inference requests keep
                # their normal timeout and are never replayed by this helper.
                if startup_timeout:
                    async with asyncio.timeout(max(0, deadline - asyncio.get_running_loop().time())):
                        response = await client.get("/v1/profile")
                else:
                    response = await client.get("/v1/profile")
                response.raise_for_status()
                break
            except (httpx.TransportError, httpx.HTTPStatusError, TimeoutError) as error:
                remaining = deadline - asyncio.get_running_loop().time()
                transient = (not isinstance(error, httpx.HTTPStatusError)
                    or error.response.status_code == 429 or error.response.status_code >= 500)
                if not startup_timeout or remaining <= 0 or not transient:
                    raise
                await asyncio.sleep(min(retry_seconds, remaining))
        profile = response.json()
        if (not isinstance(profile.get("model_id"), str) or not profile["model_id"]
                or type(profile.get("dimension")) is not int or not 1 <= profile["dimension"] <= 8192
                or (profile.get("simulated", True) and not allow_simulated)):
            raise MemoryError("Invalid or simulated shared inference profile")
        provider = RemoteEmbedding(client, model_id=profile["model_id"], dimension=profile["dimension"])
        return DefaultRetrievalModels(provider, RemoteReranker(client), AsyncEmbeddingAdapter(provider))
    except BaseException:
        await client.aclose()
        raise


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("inference_http:create_inference_app", factory=True, host="0.0.0.0", port=8081,
                workers=1, access_log=False, proxy_headers=False)
