"""User-selected defaults. Importing never creates clients or downloads weights."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from langchain_core.embeddings import Embeddings

from agent_types import AgentNotConfigured, ModelSnapshot, RoleModelSettings
from memory_providers import EmbeddingProvider, load_local_bge

# Official API alias for DeepSeek-V4.1-Flash-1017 (verified 2026-10-25).
# The dated release name is not the API model identifier.
DEFAULT_CHAT_MODEL = "deepseek-flash"
DEFAULT_MAIN_MODEL = DEFAULT_CHAT_MODEL
DEFAULT_AUXILIARY_MODEL = DEFAULT_CHAT_MODEL
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_EMBEDDING_DIMENSION = 1024
DEFAULT_API_BASE = "https://api.deepseek.com"
DEFAULT_API_KEY_ENV = "DEEPSEEK_API_KEY"
# Omitting max_tokens selects a smaller provider default (8K for structured,
# non-thinking calls). An uncapped application must request the provider maximum.
# https://api-docs.deepseek.com/api/create-chat-completion/
DEEPSEEK_MAX_OUTPUT_TOKENS = 393216

DEFAULT_ROLE_MODELS = MappingProxyType({
    "main": DEFAULT_MAIN_MODEL, "planner": DEFAULT_MAIN_MODEL, "critic": DEFAULT_MAIN_MODEL,
    "answer": DEFAULT_AUXILIARY_MODEL, "output": DEFAULT_AUXILIARY_MODEL,
    "history_summary": DEFAULT_AUXILIARY_MODEL, "memory_extract": DEFAULT_AUXILIARY_MODEL,
    "rag_query": DEFAULT_AUXILIARY_MODEL, "rag_category": DEFAULT_AUXILIARY_MODEL,
})


def default_model_snapshot(*, model: str | None = None) -> ModelSnapshot:
    """Fresh non-secret snapshot, compatible with default RunRequest.model_config_id."""
    return ModelSnapshot(id="default", roles={
        # A real plan includes per-step parameters, schemas and deliverables.
        # The former shared 4096 cap truncated the first generated Seurat plan.
        # User-selected Main/Planner/Output policy: omit the application output cap.
        # Other roles retain their explicit caps; null survives account routing.
        role: RoleModelSettings(model=model or model_id,
            max_output_tokens=None)
        for role, model_id in DEFAULT_ROLE_MODELS.items()
    })


@dataclass
class DefaultModels:
    roles: dict[str, Any]
    snapshot: ModelSnapshot

    async def aclose(self):
        """Close owned SDK transports; shared role references are closed once."""
        clients = {id(model): model for model in self.roles.values()}
        first_error = None
        closed = set()
        for model in clients.values():
            try:
                if (client := getattr(model, "root_async_client", None)) is not None and id(client) not in closed:
                    await client.close()
                    closed.add(id(client))
            except Exception as error:
                if first_error is None:
                    first_error = error
                else:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(first_error, error, source='additional asynchronous model transport close')
            finally:
                try:
                    if (client := getattr(model, "root_client", None)) is not None and id(client) not in closed:
                        await asyncio.to_thread(client.close)
                        closed.add(id(client))
                except Exception as error:
                    if first_error is None:
                        first_error = error
                    else:
                        from execution_evidence import record_cleanup_failure
                        record_cleanup_failure(first_error, error, source='additional model transport close')
        if first_error is not None:
            raise first_error

    def runtime_settings(self) -> dict:
        return {
            "llm": self.roles["main"], "answer_llm": self.roles["answer"],
            "planner_llm": self.roles["planner"], "review_llm": self.roles["critic"],
            "capability_llm": self.roles["rag_query"],
            "output_llm": self.roles["output"], "history_llm": self.roles["history_summary"],
            "model_snapshot": self.snapshot.model_dump(mode="json"),
        }

    def memory_extractor(self, **kwargs):
        from memory_llm import LangChainMemoryExtractor

        return LangChainMemoryExtractor(self.roles["memory_extract"], **kwargs)

def build_default_models(*, api_key: str | None = None, chat_factory=None,
                         base_url: str | None = None, model: str | None = None) -> DefaultModels:
    """Share stateless SDK clients with identical model/limits; no inference request.

    Call at application startup and inject runtime_settings per authenticated
    agent. SDK retries are disabled; the run boundary owns retry accounting.
    chat_factory supports explicit offline testing or application-owned clients.
    """
    key = api_key if api_key is not None else os.getenv(DEFAULT_API_KEY_ENV)
    if not key or not key.strip():
        raise AgentNotConfigured(f"Set {DEFAULT_API_KEY_ENV} to use the selected default DeepSeek models")
    generic = base_url is not None or model is not None
    if generic:
        from model_endpoint import validate_endpoint
        base_url, model = validate_endpoint(base_url, model)
    if chat_factory is None and generic:
        from langchain_openai import ChatOpenAI
        chat_factory = ChatOpenAI
    if chat_factory is None:
        try:
            from langchain_deepseek import ChatDeepSeek
        except ImportError as error:
            raise AgentNotConfigured("Install bioagent1[models] to use the default DeepSeek models") from error
        chat_factory = ChatDeepSeek
    snapshot = default_model_snapshot(model=model)
    clients, roles = {}, {}
    for role, settings in snapshot.roles.items():
        # All roles may use one model while retaining different token caps.
        # In particular, direct Memory/RAG adapters must not inherit Main's
        # uncapped constructor merely because their model IDs now match.
        identity = (settings.model, settings.max_output_tokens)
        if identity not in clients:
            from network_egress import model_clients
            clients[identity] = chat_factory(
                model=settings.model, api_key=key, base_url=base_url or DEFAULT_API_BASE,
                timeout=None, max_retries=0,
                **({"use_responses_api": False} if generic else {}),
                **({"max_tokens": settings.max_output_tokens} if settings.max_output_tokens is not None else
                   {} if generic else {"max_tokens": DEEPSEEK_MAX_OUTPUT_TOKENS}),
                **model_clients(),
            )
        roles[role] = clients[identity]
    return DefaultModels(roles=roles, snapshot=snapshot)


class AsyncEmbeddingAdapter(Embeddings):
    """Share Memory's embedding provider/profile with LangChain's async RAG API."""

    def __init__(self, provider: EmbeddingProvider):
        self.provider = provider

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("Use await aembed_documents(); this adapter is async-only")

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError("Use await aembed_query(); this adapter is async-only")

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self.provider.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return await self.provider.embed_query(text)


@dataclass
class DefaultRetrievalModels:
    embeddings: EmbeddingProvider
    reranker: Any
    rag_embeddings: AsyncEmbeddingAdapter

    async def aclose(self):
        """Both adapters share one owned BGE process."""
        close = getattr(self.embeddings, "aclose", None)
        if close is not None:
            await close()


async def load_default_retrieval_models(
    embedding_path: str | Path | None = None, reranker_path: str | Path | None = None,
    *, device: str = "cpu", use_fp16: bool = False, embedding_model_id: str = DEFAULT_EMBEDDING_MODEL,
) -> DefaultRetrievalModels:
    """Load explicitly provisioned BGE directories in an owned process; never download."""
    embedding_path = embedding_path or os.getenv("BIOAGENT_BGE_MODEL_DIR")
    reranker_path = reranker_path or os.getenv("BIOAGENT_RERANKER_MODEL_DIR")
    if not embedding_path or not reranker_path:
        raise AgentNotConfigured(
            "Provide local BGE-M3 and bge-reranker-v2-m3 paths, or set "
            "BIOAGENT_BGE_MODEL_DIR and BIOAGENT_RERANKER_MODEL_DIR"
        )
    embeddings, reranker = await load_local_bge(
        embedding_path, reranker_path, embedding_model_id=embedding_model_id,
        use_fp16=use_fp16, device=device,
    )
    return DefaultRetrievalModels(embeddings, reranker, AsyncEmbeddingAdapter(embeddings))
