"""Persistent parent/child index, BM25 postings, optional dense retrieval and review CAS.

Uses the resource repository's SQLAlchemy engine; schema creation is explicit.
Dense retrieval is an exact, bounded candidate scan, NOT an ANN vector database.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import threading
import weakref
from collections import Counter, defaultdict

from langchain_core.embeddings import Embeddings
from sqlalchemy import JSON, ForeignKey, Index, Integer, String, Text, case, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from know_how import read_utf8, structural_schemas, validate_schemas
from memory_providers import Reranker, validate_scores
from model_control import ModelCallGate, ModelQueueFull
from rag_types import (
    RAGBudgetExceeded,
    RAGConfig,
    RAGError,
    RAGRun,
    SourceDocument,
    SourceReference,
    digest,
)
from repository import identifier_type
from resources import ResourceNotFound, UserContext


class RAGBase(DeclarativeBase):
    pass


class SourceRow(RAGBase):
    __tablename__ = "bioagent_rag_sources"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    scope_key: Mapped[str] = mapped_column(String(64), index=True)
    profile: Mapped[str] = mapped_column(String(64), index=True)
    data: Mapped[dict] = mapped_column(JSON)


class CategoryRow(RAGBase):
    __tablename__ = "bioagent_rag_categories"
    source_key: Mapped[str] = mapped_column(ForeignKey(SourceRow.key), primary_key=True)
    path: Mapped[str] = mapped_column(identifier_type(192), primary_key=True)
    __table_args__ = (Index("ix_rag_category_path", "path"),)


class ManifestRow(RAGBase):
    __tablename__ = "bioagent_rag_manifests"
    scope_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    profile: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_keys: Mapped[list] = mapped_column(JSON)


class NodeRow(RAGBase):
    __tablename__ = "bioagent_rag_nodes"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_key: Mapped[str] = mapped_column(ForeignKey(SourceRow.key), index=True)
    parent_key: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    start: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text().with_variant(Text(length=16_777_215), "mysql"))
    length: Mapped[int] = mapped_column(Integer)
    vector: Mapped[list | None] = mapped_column(JSON(none_as_null=True), nullable=True)


class TermRow(RAGBase):
    __tablename__ = "bioagent_rag_terms"
    term: Mapped[str] = mapped_column(String(64), primary_key=True)
    node_key: Mapped[str] = mapped_column(ForeignKey(NodeRow.key), primary_key=True)
    frequency: Mapped[int] = mapped_column(Integer)


class RunRow(RAGBase):
    __tablename__ = "bioagent_rag_runs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    owner_key: Mapped[str] = mapped_column(String(64), index=True)
    revision: Mapped[int] = mapped_column(Integer)
    payload: Mapped[dict] = mapped_column(JSON)


class RunRevisionRow(RAGBase):
    __tablename__ = "bioagent_rag_run_revisions"
    run_id: Mapped[str] = mapped_column(ForeignKey(RunRow.id), primary_key=True)
    revision: Mapped[int] = mapped_column(Integer, primary_key=True)
    payload: Mapped[dict] = mapped_column(JSON)


_cpu_gates = weakref.WeakKeyDictionary()


async def _run_cpu(function, *args):
    """Bound CPU work and keep its slot until a cancelled worker has stopped."""
    loop = asyncio.get_running_loop()
    gate = _cpu_gates.setdefault(loop, ModelCallGate(max_concurrency=2, max_queue_size=16))
    try:
        async with gate.slot():
            stopped = threading.Event()
            future = asyncio.create_task(asyncio.to_thread(function, *args, cancel_event=stopped))
            try:
                return await asyncio.shield(future)
            except asyncio.CancelledError as primary:
                stopped.set()
                # A thread cannot be killed. Wait without blocking the loop so
                # later requests cannot fill the executor behind a freed slot.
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
                        record_cleanup_failure(primary, error, source='cancelled RAG CPU operation')
                raise
    except ModelQueueFull as exc:
        raise RAGError("RAG CPU work queue is full") from exc


def _check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("RAG CPU work was cancelled")


def tokenize(text: str, *, cancel_event=None) -> Counter:
    """Biomedical identifiers plus Chinese characters/bigrams, hashed for SQL equality."""
    terms = re.findall(r"[A-Za-z0-9]+(?:[_.-][A-Za-z0-9]+)*|[\u3400-\u9fff]+", text.casefold())
    expanded = []
    for term in terms:
        _check_cancelled(cancel_event)
        if re.fullmatch(r"[\u3400-\u9fff]+", term):
            expanded.extend(term)
            expanded.extend(term[i:i + 2] for i in range(len(term) - 1))
        else:
            expanded.append(term)
    return Counter(digest(term) for term in expanded)


def validate_vectors(vectors, expected_count: int, dimension: int | None = None, *, cancel_event=None):
    """Reject mismatched, empty, nonfinite or changing embedding dimensions."""
    if len(vectors) != expected_count:
        raise RAGError("Embedding count does not match the documents")
    result = []
    for vector in vectors:
        _check_cancelled(cancel_event)
        values = [float(value) for value in vector]
        dimension = dimension or len(values)
        if not values or len(values) != dimension or not all(math.isfinite(value) for value in values):
            raise RAGError("Invalid embedding vector/dimension")
        result.append(values)
    return result


def _dense_ranking(query_vector, vectors, limit: int, *, cancel_event=None):
    norm = math.sqrt(sum(value * value for value in query_vector))
    scores = []
    for key, vector in vectors:
        _check_cancelled(cancel_event)
        vector = validate_vectors([vector], 1, len(query_vector), cancel_event=cancel_event)[0]
        denominator = norm * math.sqrt(sum(value * value for value in vector))
        similarity = sum(a * b for a, b in zip(query_vector, vector, strict=True)) / denominator if denominator else 0
        if similarity > 0:
            scores.append((similarity, key))
    return [key for _, key in sorted(scores, key=lambda pair: (-pair[0], pair[1]))[:limit]]


class RAGIndex:
    def __init__(self, engine: AsyncEngine, *, config: RAGConfig | None = None,
                 embeddings: Embeddings | None = None, embedding_model_id: str | None = None,
                 reranker: Reranker | None = None, schema_vectors=None, know_how_dense: bool = False):
        """Inject a shared engine and optional embedding provider; no downloads or DDL."""
        self.engine = engine
        self.sessions = async_sessionmaker(engine, expire_on_commit=False)
        self.config = config or RAGConfig()
        if embeddings is not None and not embedding_model_id:
            raise ValueError("Embeddings require an explicit model/version identifier")
        if embeddings is None and embedding_model_id is not None:
            raise ValueError("An embedding model ID requires an embedding provider")
        self.embeddings = embeddings
        self.reranker = reranker
        self.storage = None  # Bound by RAGWorkflow to the deployment's shared file store.
        if schema_vectors is not None and not know_how_dense:
            raise ValueError("Know-how vectors require explicit know_how_dense=True")
        self.know_how_dense = know_how_dense
        self.schema_vectors = schema_vectors  # Optional deployment-owned Qdrant collection.
        settings = {"splitter": "recursive-v1", "parent": self.config.parent_chars,
                               "child": self.config.child_chars, "overlap": self.config.child_overlap,
                               "embedding": embedding_model_id, "tokenizer": "bio-cjk-v1"}
        self.legacy_profile = digest(settings)
        previous = {**settings, "know_how": "selection-schema-full-file-v1",
                    "schema_vectors": schema_vectors.profile if schema_vectors is not None else "sql-exact"}
        self.profile = digest(previous if know_how_dense or embeddings is None else {**previous, "know_how_dense": False})
        # Exact, already-approved packets survive this policy change. New retrieval
        # must use the current profile and cannot read old Know-how SQL vectors.
        self.readable_profiles = {digest(previous)}
        dimension = getattr(getattr(embeddings, "provider", None), "dimension", None)
        if dimension is not None:
            vector_profile = digest([embedding_model_id, dimension, "dense-cosine-v1"])
            self.readable_profiles.add(digest({**previous, "schema_vectors": vector_profile}))

    async def initialize(self, *, create_tables: bool = False):
        """Explicitly create only RAG tables; the injected engine remains caller-owned."""
        if create_tables:
            async with self.engine.begin() as connection:
                await connection.run_sync(RAGBase.metadata.create_all)

    def split_document(self, document: SourceDocument, *, cancel_event=None):
        """Index Selection Schema cards and keep a reference to the immutable parent."""
        if self.config.max_source_chars is not None and len(document.text) > self.config.max_source_chars:
            raise RAGBudgetExceeded("Source exceeds max_source_chars; split it explicitly before indexing")
        if document.kind != "know_how":
            raise RAGError("Only Know-how Selection Schemas can be indexed")
        key = digest({"document": document.model_dump(mode="json", exclude={"document_artifact"}), "profile": self.profile})
        nodes, terms = [], []
        cards = document.selection_schemas or structural_schemas(document.name, document.description or document.name, document.text)
        validate_schemas(cards, document.text)
        parent_key = digest([key, "whole-document"])
        # Whole Markdown is an immutable file, not a duplicated SQL text chunk.
        nodes.append(NodeRow(key=parent_key, source_key=key, parent_key=None, start=0, text="", length=0, vector=None))
        for card in cards:
            _check_cancelled(cancel_event)
            text = card.search_text()
            child_key = digest([parent_key, "selection-schema", text])
            counts = tokenize(text, cancel_event=cancel_event)
            nodes.append(NodeRow(key=child_key, source_key=key, parent_key=parent_key,
                                 start=0, text=text, length=max(1, sum(counts.values())), vector=None))
            terms.extend(TermRow(term=term, node_key=child_key, frequency=count) for term, count in counts.items())
        return key, nodes, terms

    async def index_document(self, document: SourceDocument) -> str:
        """Atomically store immutable text, memberships, child postings and optional vectors."""
        if not set(document.category_paths) <= set(self.config.taxonomy) or not document.category_paths:
            raise ValueError("Source categories must be leaves in the configured taxonomy")
        key, nodes, terms = await _run_cpu(self.split_document, document)
        async with self.sessions() as session:
            if await session.get(SourceRow, key) is not None:
                return key
        if self.storage is None:
            raise RAGError("Know-how indexing requires the shared file store")
        artifact = document.document_artifact
        if artifact is None:
            artifact = await self.storage.save_bytes(document.owner_id, "know-how.md", document.text.encode("utf-8"))
            document = document.model_copy(update={"document_artifact": artifact})
        await self.storage.verify(artifact, owner_id=document.owner_id)
        children = [node for node in nodes if node.parent_key is not None]
        if self.know_how_dense and self.embeddings is not None and children:
            vectors = await _run_cpu(validate_vectors, await asyncio.wait_for(self.embeddings.aembed_documents(
                [document.name + "\n" + node.text for node in children]),
                self.config.model_timeout_seconds), len(children))
            if self.schema_vectors is not None:
                await self.schema_vectors.upsert_schemas(children, vectors, source_key=key)
            else:
                for node, vector in zip(children, vectors, strict=True):
                    node.vector = vector
        try:
            async with self.sessions() as session, session.begin():
                session.add(SourceRow(key=key, scope_key=document.scope_key, profile=self.profile,
                                      data=document.model_dump(mode="json", exclude={"text", "selection_schemas"})))
                await session.flush()
                session.add_all(CategoryRow(source_key=key, path=path) for path in sorted(set(document.category_paths)))
                session.add_all(nodes)
                await session.flush()
                session.add_all(terms)
        except IntegrityError:
            # Concurrent indexing of the exact same immutable document is idempotent.
            async with self.sessions() as session:
                if await session.get(SourceRow, key) is None:
                    raise
        return key

    async def publish_scope(self, scope_key: str, keys: tuple[str, ...]):
        """Publish a complete document set; old immutable rows remain usable by existing runs."""
        async with self.sessions() as session:
            actual = set(await session.scalars(select(SourceRow.key).where(
                SourceRow.key.in_(keys), SourceRow.scope_key == scope_key, SourceRow.profile == self.profile)))
            if actual != set(keys):
                raise RAGError("Manifest contains a source outside its scope/profile")
        try:
            async with self.sessions() as session, session.begin():
                row = await session.get(ManifestRow, (scope_key, self.profile))
                if row is None:
                    session.add(ManifestRow(scope_key=scope_key, profile=self.profile, source_keys=list(keys)))
                else:
                    row.source_keys = list(keys)
        except IntegrityError:
            async with self.sessions() as session, session.begin():
                await session.execute(update(ManifestRow).where(
                    ManifestRow.scope_key == scope_key, ManifestRow.profile == self.profile).values(source_keys=list(keys)))

    async def published_sources(self, scope_keys: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
        if not scope_keys:
            return {}
        async with self.sessions() as session:
            rows = (await session.scalars(select(ManifestRow).where(
                ManifestRow.scope_key.in_(scope_keys), ManifestRow.profile == self.profile))).all()
            return {row.scope_key: tuple(row.source_keys) for row in rows}

    async def _rank_children(self, query: str, source_keys: tuple[str, ...]):
        """BM25 via indexed postings, optional bounded cosine, then reciprocal-rank fusion."""
        terms = tuple(await _run_cpu(tokenize, query))
        conditions = (NodeRow.source_key.in_(source_keys), NodeRow.parent_key.is_not(None))
        lexical, dense = [], []
        async with self.sessions() as session:
            count, average = (await session.execute(select(func.count(), func.avg(NodeRow.length))
                                                    .select_from(NodeRow).where(*conditions))).one()
            if not count:
                return []
            if terms:
                frequencies = (await session.execute(select(TermRow.term, func.count())
                    .join(NodeRow, NodeRow.key == TermRow.node_key).where(*conditions, TermRow.term.in_(terms))
                    .group_by(TermRow.term))).all()
                weights = {term: math.log(1 + (count - frequency + .5) / (frequency + .5))
                           for term, frequency in frequencies}
                if weights:
                    idf = case(weights, value=TermRow.term, else_=0.0)
                    tf = TermRow.frequency
                    score = func.sum(idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * NodeRow.length / float(average))))
                    lexical = list(await session.scalars(select(NodeRow.key)
                        .join(TermRow, TermRow.node_key == NodeRow.key)
                        .where(*conditions, TermRow.term.in_(weights)).group_by(NodeRow.key)
                        .order_by(score.desc(), NodeRow.key).limit(self.config.candidates_per_query)))
            if self.know_how_dense and self.embeddings is not None:
                vectors = []
                stream = await session.stream(select(NodeRow.key, NodeRow.vector).where(*conditions, NodeRow.vector.is_not(None)))
                async for batch in stream.partitions(64):
                    # Older SQL JSON columns may contain JSON null rather than
                    # SQL NULL. Qdrant-backed Schemas have no SQL dense vector.
                    vectors.extend((key, vector) for key, vector in batch if vector is not None)
                    if self.config.max_dense_candidates is not None and len(vectors) > self.config.max_dense_candidates:
                        raise RAGBudgetExceeded("Dense candidates exceed the exact-scan limit; narrow routes or use an ANN backend")
                vector_sources = tuple(await session.scalars(select(NodeRow.source_key).where(*conditions).distinct())) if self.schema_vectors is not None else ()
        if self.know_how_dense and self.embeddings is not None and (vectors or vector_sources):
            query_vector = (await _run_cpu(validate_vectors, [await asyncio.wait_for(
                self.embeddings.aembed_query(query), self.config.model_timeout_seconds)], 1))[0]
            dense = await _run_cpu(_dense_ranking, query_vector, vectors, self.config.candidates_per_query)
            if self.schema_vectors is not None:
                schema_hits = await self.schema_vectors.search_schemas(query_vector, vector_sources,
                                                                       limit=self.config.candidates_per_query)
                # Validate ANN identifiers against the same SQL authorization and
                # category filters before using them in the final parent lookup.
                async with self.sessions() as session:
                    allowed = set(await session.scalars(select(NodeRow.key).where(*conditions, NodeRow.key.in_(schema_hits))))
                dense = list(dict.fromkeys([*(key for key in schema_hits if key in allowed), *dense]))
        fused = defaultdict(float)
        for ranking in (lexical, dense):
            for rank, key in enumerate(ranking, 1):
                fused[key] += 1 / (60 + rank)
        ranking = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))[:self.config.candidates_per_query]
        if self.reranker is None or not ranking:
            return ranking
        # Bound cross-encoder work before reading/passing text. SQL enforces the
        # same source/category scope as recall; identifiers never come from LLMs.
        ranking = ranking[:self.config.max_rerank_candidates]
        async with self.sessions() as session:
            texts = dict((await session.execute(select(NodeRow.key, NodeRow.text).where(
                *conditions, NodeRow.key.in_([key for key, _ in ranking])))).all())
        from execution_evidence import exception_text, model_call_unconfirmed
        from memory import _read_failure

        try:
            scores = validate_scores(await asyncio.wait_for(self.reranker.score(query,
                [texts[key] for key, _ in ranking]), self.config.model_timeout_seconds), len(ranking))
        except Exception as error:
            failure = _read_failure(error)
            if (model_call_unconfirmed(error) or failure is None
                    or (failure[0] not in {"transient", "unavailable"}
                        and failure[2] != "model_input_context_exceeded")):
                raise
            logging.getLogger(__name__).warning("Know-how reranking %s (%s); using retrieval order\n%s",
                                                failure[0], failure[2], exception_text(error))
            return ranking
        ordered = sorted(zip(ranking, scores, strict=True), key=lambda item: (-item[1], -item[0][1], item[0][0]))
        # Parent aggregation consumes rank-based relevance, preserving the new
        # order without treating cross-encoder scores as scientific confidence.
        return [(item[0][0], 1 / (60 + rank)) for rank, item in enumerate(ordered, 1)]

    async def search(self, source_keys: tuple[str, ...], query: str) -> tuple[SourceReference, ...]:
        """Return ranked document references from Schema hits, without reading their bodies."""
        if not source_keys:
            return ()
        ranking = await self._rank_children(query, source_keys)
        if not ranking:
            return ()
        async with self.sessions() as session:
            rows = (await session.execute(select(NodeRow.key, NodeRow.source_key, SourceRow.data)
                .join(SourceRow, SourceRow.key == NodeRow.source_key)
                .where(NodeRow.key.in_([key for key, _ in ranking])))).all()
        matches = {key: (source, metadata) for key, source, metadata in rows}
        selected = {}
        for key, _ in ranking:
            if key in matches:
                source, metadata = matches[key]
                selected.setdefault(source, metadata)
            if len(selected) == self.config.max_parents:
                break
        return tuple(SourceReference.model_validate(metadata) for metadata in selected.values())

    async def get_run(self, context: UserContext, run_id: str) -> RAGRun:
        """Read a run only for its exact authenticated owner."""
        async with self.sessions() as session:
            row = await session.scalar(select(RunRow).where(
                RunRow.id == run_id, RunRow.owner_key == digest(context.user_id)))
            if row is None:
                raise ResourceNotFound("RAG run not found")
            if row.payload.get("owner_id") != context.user_id:
                raise ResourceNotFound("RAG run not found")
            run = await self._decode_run(row.payload, context.user_id)
            if run.owner_id != context.user_id or run.revision != row.revision:
                raise ResourceNotFound("RAG run not found")
            return run

    async def get_history(self, context: UserContext, run_id: str) -> tuple[RAGRun, ...]:
        """Owner-checked, ordered audit history of drafts, confirmations and retrieval transitions."""
        await self.get_run(context, run_id)
        async with self.sessions() as session:
            values = await session.scalars(select(RunRevisionRow.payload).where(
                RunRevisionRow.run_id == run_id).order_by(RunRevisionRow.revision))
            return tuple([await self._decode_run(value, context.user_id) for value in values])

    async def _decode_run(self, payload, owner_id):
        import copy

        value = copy.deepcopy(payload)
        restore = value.pop("_restore_context", False)
        for item in value.get("evidence", []):
            source = SourceReference.model_validate(item["source"])
            if source.owner_id not in {owner_id, "@system"}:
                raise ResourceNotFound("RAG source not found")
            if source.kind == "know_how" and source.document_artifact is not None:
                path = await self.storage.verify(source.document_artifact, owner_id=source.owner_id)
                item["parent_text"] = await asyncio.to_thread(read_utf8, path)
        run = RAGRun.model_validate(value)
        if restore:
            from rag import format_rag_context

            run = run.model_copy(update={"approved_context": format_rag_context(run)})
        return run
