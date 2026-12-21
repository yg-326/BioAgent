"""Deduplicate large strings in immutable run history in the existing SQL store.

Current RunRow and public ORM state remain unchanged. Old JSON rows stay readable.
No old rows are rewritten. Checkpoint serialization remains LangGraph-owned.
"""
import hashlib
from sqlalchemy import JSON, String, event, inspect, select
from sqlalchemy.orm import Mapped, mapped_column, attributes
from runtime_store import RuntimeBase, RunSaveRow
from agent_types import AgentError

REF = '__bioagent_history_text_v1__'
LITERAL = '__bioagent_history_literal_v1__'
FORMAT = '_bioagent_history_storage_v1'

class HistoryTextRow(RuntimeBase):
    __tablename__ = 'bioagent_history_texts'
    run_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    payload: Mapped[dict] = mapped_column(JSON)


def pack_history(value):
    texts = {}
    def pack(item):
        if isinstance(item, str) and len(item) >= 4096:
            digest = hashlib.sha256(item.encode()).hexdigest()
            texts[digest] = item
            return {REF: digest}
        if isinstance(item, list):
            return [pack(i) for i in item]
        if isinstance(item, dict):
            result = {k: pack(v) for k, v in item.items()}
            return {LITERAL: result} if set(result) in ({REF}, {LITERAL}) else result
        return item
    return pack(value), texts


def unpack_history(value, texts):
    def expand(item, literal=False):
        if isinstance(item, list):
            return [expand(i) for i in item]
        if isinstance(item, dict):
            if not literal and set(item) == {LITERAL}:
                return expand(item[LITERAL], literal=True)
            if not literal and set(item) == {REF}:
                digest = item[REF]
                text = texts.get(digest)
                if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != digest:
                    raise AgentError('Run history content is missing or has an invalid digest')
                return text
            return {k: expand(v) for k, v in item.items()}
        return item
    return expand(value)


@event.listens_for(RunSaveRow, 'before_insert')
def store_history(mapper, connection, target):
    # Existing deployments can remain in the legacy format until normal schema
    # initialization creates this optional table. Never migrate historical rows here.
    if not connection.info.get("history_text_table_ready"):
        if not inspect(connection).has_table(HistoryTextRow.__tablename__):
            return
        connection.info["history_text_table_ready"] = True
    if FORMAT in target.state:
        raise AgentError('Reserved run history storage field')
    packed, texts = pack_history(target.state)
    if not texts:
        return
    dialect = connection.dialect.name
    if dialect == 'sqlite':
        from sqlalchemy.dialects.sqlite import insert
    elif dialect in {'mysql', 'mariadb'}:
        from sqlalchemy.dialects.mysql import insert
    else:
        return  # Keep the unchanged legacy representation on other backends.
    existing = set()
    digests = list(texts)
    for offset in range(0, len(digests), 400):
        existing.update(connection.execute(select(HistoryTextRow.digest).where(
            HistoryTextRow.run_key == target.key,
            HistoryTextRow.digest.in_(digests[offset:offset + 400]))).scalars())
    for digest, content in texts.items():
        if digest in existing:
            continue
        statement = insert(HistoryTextRow).values(run_key=target.key, digest=digest, payload={'text': content})
        if dialect == 'sqlite':
            statement = statement.on_conflict_do_nothing(index_elements=['run_key', 'digest'])
        else:
            statement = statement.on_duplicate_key_update(digest=statement.inserted.digest)
        connection.execute(statement)
    target._history_original = target.state
    target.state = {**packed, FORMAT: 1}


@event.listens_for(RunSaveRow, 'after_insert')
def restore_inserted_history(mapper, connection, target):
    original = target.__dict__.pop('_history_original', None)
    if original is not None:
        attributes.set_committed_value(target, 'state', original)


def hydrate_history(target, context, *args):
    if target.state.get(FORMAT) != 1:
        return
    connection = context.session.connection()
    refs = set()
    def collect(value, literal=False):
        if isinstance(value, list):
            for item in value: collect(item)
        elif isinstance(value, dict):
            if not literal and set(value) == {LITERAL}:
                collect(value[LITERAL], literal=True)
            elif not literal and set(value) == {REF}:
                refs.add(value[REF])
            else:
                for item in value.values(): collect(item)
    stored = {k: v for k, v in target.state.items() if k != FORMAT}
    collect(stored)
    rows, digests = [], list(refs)
    for offset in range(0, len(digests), 400):
        rows.extend(connection.execute(select(HistoryTextRow.digest, HistoryTextRow.payload).where(
            HistoryTextRow.run_key == target.key,
            HistoryTextRow.digest.in_(digests[offset:offset + 400]))).all())
    hydrated = unpack_history(stored, {digest: payload['text'] for digest, payload in rows})
    attributes.set_committed_value(target, 'state', hydrated)


event.listen(RunSaveRow, 'load', hydrate_history, restore_load_context=True)
event.listen(RunSaveRow, 'refresh', hydrate_history, restore_load_context=True)
