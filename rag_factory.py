"""Assemble the Know-how Schema index and historical evidence reader."""

from __future__ import annotations

from agent_types import AgentNotConfigured
from rag import RAGWorkflow
from rag_index import RAGIndex


def assemble_rag(agent, *, retrieval=None, config=None, use_dense=True, use_reranker=True,
                 include_know_how=True, token_counter=None, schema_vectors=None,
                 know_how_dense=False):
    """Use injected retrieval providers. The caller owns table initialization."""
    if (use_dense or use_reranker) and retrieval is None:
        raise AgentNotConfigured("Dense/reranked RAG requires an injected retrieval bundle")
    if use_dense and (getattr(retrieval, "rag_embeddings", None) is None or getattr(retrieval, "embeddings", None) is None):
        raise AgentNotConfigured("Selected dense retrieval requires actual embedding adapters")
    if use_reranker and getattr(retrieval, "reranker", None) is None:
        raise AgentNotConfigured("Selected reranking requires an actual reranker")
    index = RAGIndex(agent.repository.engine, config=config,
        embeddings=retrieval.rag_embeddings if use_dense else None,
        embedding_model_id=retrieval.embeddings.model_id if use_dense else None,
        reranker=retrieval.reranker if use_reranker else None,
        schema_vectors=schema_vectors if use_dense else None, know_how_dense=know_how_dense)
    return RAGWorkflow(agent, index, include_know_how=include_know_how, token_counter=token_counter)
