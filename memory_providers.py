"""Injected inference/index protocols and explicit BGE/Qdrant adapters. No fallback embeddings."""

from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from memory_types import Episode, MemoryDataIntegrityError, MemoryError, digest
from model_control import ModelCallGate, ModelQueueFull


class EmbeddingProvider(Protocol):
    model_id: str
    dimension: int

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one finite normalized [0,1] relevance score per text."""
        ...


@dataclass(frozen=True)
class EpisodeHit:
    memory_id: str
    score: float


class EpisodeIndex(Protocol):
    async def initialize(self, *, create_collection: bool = False): ...

    async def upsert(self, episode: Episode, vector: list[float]): ...

    async def search(self, vector: list[float], *, user_id: str, scope_keys: tuple[str, ...],
                     limit: int) -> list[EpisodeHit]: ...

    async def delete(self, memory_id: str, *, user_id: str): ...


class LocalQdrantClient:
    """Own embedded Qdrant and its SQLite connections on one dedicated thread.

    The SDK's AsyncQdrantLocal methods execute synchronous work inline. Creating
    and using that client on the same worker thread keeps SQLite's thread check
    intact while allowing the application's event loop to remain responsive.
    """

    def __init__(self, *, location: str | None = None, path: str | None = None):
        if (location == ":memory:") == (path is not None):
            raise ValueError("Select exactly one embedded Qdrant location or path")
        self._options = {"location": location} if location is not None else {"path": path}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bioagent-qdrant")
        self._gate = ModelCallGate(max_concurrency=1, max_queue_size=16)
        self._client = None  # Accessed only on the dedicated worker thread.
        self._closed = False
        self._close_future = None

    @classmethod
    async def open(cls, *, location: str | None = None, path: str | None = None):
        instance = cls(location=location, path=path)
        try:
            await instance._submit("__open__")
        except BaseException as primary:
            try:
                await instance.close()
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary, error, source='Qdrant startup cleanup')
            raise
        return instance

    def _invoke(self, method, args, kwargs):
        if method == "__open__":
            from qdrant_client import AsyncQdrantClient

            self._client = AsyncQdrantClient(**self._options)
            return None
        if self._client is None:
            if method == "close":
                return None
            raise MemoryError("Qdrant is not open")
        return asyncio.run(getattr(self._client, method)(*args, **kwargs))

    @staticmethod
    async def _settle(future):
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError as primary:
            # Local SQLite work cannot be killed. Keep the admission slot until
            # the operation finishes so writes cannot surface after cancellation.
            while not future.done():
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not future.cancelled():
                try:
                    future.result()
                except Exception as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(primary, error, source='cancelled local Qdrant operation')
            raise

    async def _submit(self, method, *args, **kwargs):
        try:
            async with self._gate.slot():
                if self._closed:
                    raise MemoryError("Local Qdrant client is closed")
                loop = asyncio.get_running_loop()
                future = loop.run_in_executor(self._executor, self._invoke, method, args, kwargs)
                return await self._settle(future)
        except ModelQueueFull as exc:
            raise MemoryError("Local Qdrant work queue is full") from exc

    async def collection_exists(self, *args, **kwargs):
        return await self._submit("collection_exists", *args, **kwargs)

    async def create_collection(self, *args, **kwargs):
        return await self._submit("create_collection", *args, **kwargs)

    async def get_collection(self, *args, **kwargs):
        return await self._submit("get_collection", *args, **kwargs)

    async def create_payload_index(self, *args, **kwargs):
        return await self._submit("create_payload_index", *args, **kwargs)

    async def upsert(self, *args, **kwargs):
        return await self._submit("upsert", *args, **kwargs)

    async def query_points(self, *args, **kwargs):
        return await self._submit("query_points", *args, **kwargs)

    async def count(self, *args, **kwargs):
        return await self._submit("count", *args, **kwargs)

    async def delete(self, *args, **kwargs):
        return await self._submit("delete", *args, **kwargs)

    async def close(self):
        self._closed = True
        if self._close_future is None:
            loop = asyncio.get_running_loop()
            self._close_future = loop.run_in_executor(self._executor, self._invoke, "close", (), {})
        try:
            await self._settle(self._close_future)
        finally:
            if self._close_future.done():
                self._executor.shutdown(wait=False, cancel_futures=True)


def validate_vectors(vectors, count: int, dimension: int) -> list[list[float]]:
    if len(vectors) != count:
        raise MemoryDataIntegrityError("Embedding provider returned the wrong vector count")
    result = []
    for vector in vectors:
        try:
            values = [float(value) for value in vector]
        except (TypeError, ValueError) as error:
            raise MemoryDataIntegrityError("Embedding values must be finite numbers") from error
        if (len(values) != dimension or not all(math.isfinite(value) for value in values)
                or not any(values)):
            raise MemoryDataIntegrityError("Embedding must be a finite, nonzero vector with the configured dimension")
        result.append(values)
    return result


def validate_scores(scores, count: int) -> list[float]:
    if len(scores) != count:
        raise MemoryDataIntegrityError("Reranker returned the wrong score count")
    try:
        values = [float(value) for value in scores]
    except (TypeError, ValueError) as error:
        raise MemoryDataIntegrityError("Reranker scores must be numbers") from error
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise MemoryDataIntegrityError("Reranker scores must be normalized finite values in [0,1]")
    return values


def native_model_length(model):
    """Use loaded model/tokenizer capabilities, never an application Query cap."""
    candidates = []
    tokenizer = getattr(model, "tokenizer", None)
    config = getattr(getattr(model, "model", None), "config", None) or getattr(model, "config", None)
    for obj, field in ((tokenizer, "model_max_length"), (config, "max_position_embeddings")):
        value = getattr(obj, field, None)
        if (obj is config and getattr(config, 'model_type', None) in {'xlm-roberta', 'roberta'}
                and type(value) is int and type(getattr(config, 'pad_token_id', None)) is int):
            value -= config.pad_token_id + 1
        # HuggingFace's huge sentinel is 'unspecified', not a supported context.
        if type(value) is int and 0 < value < 10**9:
            candidates.append(value)
    if not candidates:
        raise MemoryError("Loaded BGE model has no verifiable native context length")
    return min(candidates)


class BGEEmbedding:
    dimension = 1024

    def __init__(self, model: Any, *, model_id: str = "BAAI/bge-m3", batch_size: int = 16,
                 max_length: int | None = None):
        if not model_id or batch_size < 1:
            raise ValueError("Invalid BGE embedding configuration")
        self.model, self.model_id = model, model_id
        self.batch_size, self.max_length = batch_size, native_model_length(model)
        # A cancelled await cannot stop native inference; this lock stays held by its worker thread.
        self._lock = threading.Lock()

    def _encode(self, texts):
        with self._lock:
            from model_input_contracts import validate_model_inputs
            validate_model_inputs(self.model, texts, self.max_length, model_id=self.model_id)
            result = self.model.encode(list(texts), batch_size=self.batch_size, max_length=self.max_length,
                                       return_dense=True, return_sparse=False, return_colbert_vecs=False)
        return validate_vectors(result["dense_vecs"], len(texts), self.dimension)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode, tuple(texts)) if texts else []

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]


class BGEReranker:
    def __init__(self, model: Any, *, batch_size: int = 16, max_length: int | None = None,
                 model_id: str = 'BAAI/bge-reranker-v2-m3'):
        if batch_size < 1:
            raise ValueError("Invalid BGE reranker configuration")
        self.model, self.batch_size, self.max_length = model, batch_size, native_model_length(model)
        self.model_id = model_id
        self._lock = threading.Lock()

    def _score(self, query, texts):
        with self._lock:
            from model_input_contracts import validate_model_inputs
            pairs = [[query, text] for text in texts]
            validate_model_inputs(self.model, pairs, self.max_length, model_id=self.model_id, pairs=True)
            scores = self.model.compute_score(pairs, normalize=True, query_max_length=self.max_length,
                                             batch_size=self.batch_size, max_length=self.max_length)
        if isinstance(scores, (float, int)):
            scores = [scores]
        return validate_scores(scores, len(texts))

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return await asyncio.to_thread(self._score, query, tuple(texts)) if texts else []


async def load_local_bge(embedding_path: str | Path, reranker_path: str | Path, *,
                         embedding_model_id: str, use_fp16: bool = False, device: str = "cpu"):
    """Load explicit local weights in an owned process; cancellation terminates inference."""
    paths = [Path(path).resolve() for path in (embedding_path, reranker_path)]
    if not all(path.is_dir() for path in paths):
        raise MemoryError("Supply predownloaded local BGE-M3 and bge-reranker-v2-m3 directories")

    from inference_process import InferenceProcess

    backend = InferenceProcess({"embedding_path": str(paths[0]), "reranker_path": str(paths[1]),
                                "use_fp16": use_fp16, "device": device, 'embedding_model_id': embedding_model_id})
    await backend.start()
    return ProcessBGEEmbedding(backend, model_id=embedding_model_id), ProcessBGEReranker(backend)


class ProcessBGEEmbedding:
    dimension = 1024

    def __init__(self, backend, *, model_id):
        if not model_id:
            raise ValueError("Embedding model ID must not be empty")
        self.backend, self.model_id = backend, model_id

    async def embed_documents(self, texts: Sequence[str]):
        if not texts:
            return []
        values = await self.backend.request("embed", {"texts": list(texts)})
        return validate_vectors(values, len(texts), self.dimension)

    async def embed_query(self, text):
        return (await self.embed_documents([text]))[0]

    async def aclose(self):
        await self.backend.aclose()


class ProcessBGEReranker:
    def __init__(self, backend):
        self.backend = backend

    async def score(self, query: str, texts: Sequence[str]):
        if not texts:
            return []
        values = await self.backend.request("rank", {"query": query, "texts": list(texts)})
        return validate_scores([values] if isinstance(values, (float, int)) else values, len(texts))

    async def aclose(self):
        await self.backend.aclose()


class QdrantEpisodeIndex:
    def __init__(self, client: Any, *, embedding_model_id: str, dimension: int = 1024,
                 collection_prefix: str = "bioagent_episodes"):
        if not embedding_model_id or dimension < 1:
            raise ValueError("Qdrant requires an embedding model/version and dimension")
        try:
            from qdrant_client import models
            from qdrant_client.local.async_qdrant_local import AsyncQdrantLocal
        except ImportError as exc:
            raise MemoryError("Qdrant requires the optional memory dependencies") from exc
        if not isinstance(client, LocalQdrantClient) and isinstance(getattr(client, "_client", None), AsyncQdrantLocal):
            raise MemoryError("Embedded Qdrant blocks the event loop; use await LocalQdrantClient.open(...)")
        self.client, self.models, self.dimension = client, models, dimension
        self.profile = digest([embedding_model_id, dimension, "dense-cosine-v1"])
        self.collection_name = collection_prefix + "_" + self.profile[:16]

    async def initialize(self, *, create_collection: bool = False):
        exists = await self.client.collection_exists(self.collection_name)
        if not exists:
            if not create_collection:
                raise MemoryError("Episode collection is absent; explicitly initialize it at deployment")
            try:
                await self.client.create_collection(self.collection_name,
                    vectors_config=self.models.VectorParams(size=self.dimension, distance=self.models.Distance.COSINE))
            except Exception:
                # Concurrent deployment may have created it; never swallow other failures.
                if not await self.client.collection_exists(self.collection_name):
                    raise
        info = await self.client.get_collection(self.collection_name)
        vectors = info.config.params.vectors
        if (not isinstance(vectors, self.models.VectorParams) or vectors.size != self.dimension
                or vectors.distance != self.models.Distance.COSINE):
            raise MemoryError("Episode collection vector configuration does not match this embedding profile")
        if create_collection:
            for name in ("user_id", "scope_key", "profile"):
                await self.client.create_payload_index(self.collection_name, name,
                                                       field_schema=self.models.PayloadSchemaType.KEYWORD,
                                                       wait=True)

    async def upsert(self, episode: Episode, vector: list[float]):
        vector = validate_vectors([vector], 1, self.dimension)[0]
        # SQL owns summary/provenance. Qdrant stores only the search vector and filtering metadata.
        point = self.models.PointStruct(id=episode.id, vector=vector, payload={
            "user_id": episode.user_id, "scope_key": episode.scope.key, "profile": self.profile,
        })
        await self.client.upsert(self.collection_name, points=[point], wait=True)

    async def search(self, vector: list[float], *, user_id: str, scope_keys: tuple[str, ...],
                     limit: int) -> list[EpisodeHit]:
        if not user_id or not scope_keys:
            return []
        vector = validate_vectors([vector], 1, self.dimension)[0]
        models = self.models
        filters = models.Filter(must=[
            models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
            models.FieldCondition(key="profile", match=models.MatchValue(value=self.profile)),
            models.FieldCondition(key="scope_key", match=models.MatchAny(any=list(scope_keys))),
        ])
        result = await self.client.query_points(self.collection_name, query=vector, query_filter=filters,
                                                limit=limit, with_payload=False, with_vectors=False)
        return [EpisodeHit(str(point.id), float(point.score)) for point in result.points]

    async def delete(self, memory_id: str, *, user_id: str, profile: str | None = None):
        # An ID alone never authorizes a vector deletion.
        models = self.models
        profile = profile or self.profile
        if len(profile) != 64 or any(character not in "0123456789abcdef" for character in profile):
            raise MemoryDataIntegrityError("Invalid SQL memory index profile")
        collection = self.collection_name[:-16] + profile[:16]
        if profile != self.profile and not await self.client.collection_exists(collection):
            return
        selector = models.FilterSelector(filter=models.Filter(must=[
            models.HasIdCondition(has_id=[memory_id]),
            models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
            models.FieldCondition(key="profile", match=models.MatchValue(value=profile)),
        ]))
        await self.client.delete(collection, points_selector=selector, wait=True)
