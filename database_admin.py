"""Explicit SQL baseline migration and read-only startup validation.

DDL is operator-owned. Existing unversioned databases require explicit adoption;
the baseline never changes an existing column or fabricates a successful upgrade.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    insert,
    inspect,
    select,
    text,
)
from sqlalchemy.exc import IntegrityError

SCHEMA_VERSION = 8
RESOURCE_ID_COLUMNS = (("bioagent_resources", "id"),
                       ("bioagent_resource_revisions", "resource_id"),
                       ("bioagent_task_resources", "resource_id"))
MEMORY_V5_COLUMNS = (("bioagent_memory", "validation"), ("bioagent_memory_facts", "validation"),
                     ("bioagent_memory_events", "audit"))
_metadata = MetaData()
schema_versions = Table("bioagent_schema_versions", _metadata,
    Column("version", Integer, primary_key=True), Column("fingerprint", String(64), nullable=False),
    Column("applied_at", DateTime, nullable=False))


class SchemaMismatch(RuntimeError):
    pass


def application_metadata():
    # Import only table definitions. No model clients, files or remote services.
    import api_store  # noqa: F401
    import conversation_deletion  # noqa: F401 -- explicit deletion outbox migration
    import run_control  # noqa: F401 -- platform dispatch table shares RuntimeBase
    import shared_checkpointer  # noqa: F401
    import external_authorization  # noqa: F401 -- external grants share RuntimeBase
    from memory_repository import MemoryBase
    from rag_index import RAGBase
    from repository import Base
    from runtime_store import RuntimeBase

    return (Base.metadata, MemoryBase.metadata, RAGBase.metadata, RuntimeBase.metadata)


def schema_fingerprint(*, exclude_tables=(), exclude_columns=(), column_lengths=None):
    column_lengths = column_lengths or {}
    tables = []
    for metadata in application_metadata():
        for table in metadata.sorted_tables:
            if table.name in exclude_tables:
                continue
            tables.append({"name": table.name, "columns": [
                [c.name, str(String(column_lengths[(table.name, c.name)]))
                 if (table.name, c.name) in column_lengths else str(c.type), c.nullable, c.primary_key] for c in table.columns
                if (table.name, c.name) not in exclude_columns],
                "indexes": sorted([[list(index.columns.keys()), bool(index.unique)] for index in table.indexes],
                                  key=lambda item: (tuple(item[0]), item[1])),
                "unique": sorted([list(c.columns.keys()) for c in table.constraints if c.__class__.__name__ == "UniqueConstraint"])})
    return hashlib.sha256(json.dumps(sorted(tables, key=lambda t: t["name"]), sort_keys=True).encode()).hexdigest()


def _structure(connection):
    inspector = inspect(connection)
    existing = set(inspector.get_table_names())
    problems = []
    for metadata in application_metadata():
        for table in metadata.sorted_tables:
            if table.name not in existing:
                problems.append(table.name + ": missing table")
                continue
            columns = {column["name"]: column for column in inspector.get_columns(table.name)}
            collations = {}
            if connection.dialect.name in {"mysql", "mariadb"}:
                collations = dict(connection.execute(text(
                    "SELECT COLUMN_NAME, COLLATION_NAME FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=:table"), {"table": table.name}).all())
            for expected in table.columns:
                actual = columns.get(expected.name)
                if actual is None:
                    problems.append(f"{table.name}.{expected.name}: missing column")
                    continue
                expected_type = expected.type.dialect_impl(connection.dialect)
                boolean_integer = (connection.dialect.name in {"mysql", "mariadb"}
                    and isinstance(expected.type, Boolean) and actual["type"].__class__.__name__ == "TINYINT"
                    and getattr(actual["type"], "display_width", None) in {None, 1})
                if actual["type"]._type_affinity is not expected_type._type_affinity and not boolean_integer:
                    problems.append(f"{table.name}.{expected.name}: type mismatch")
                expected_collation = getattr(expected_type, "collation", None)
                if expected_collation and collations.get(expected.name) != expected_collation:
                    problems.append(f"{table.name}.{expected.name}: identity collation mismatch")
                if actual["nullable"] != expected.nullable:
                    problems.append(f"{table.name}.{expected.name}: nullability mismatch")
                # VARCHAR widths matter for identities. TEXT lengths are dialect-specific.
                if type(expected.type) is String and actual["type"].length != expected.type.length:
                    problems.append(f"{table.name}.{expected.name}: string length mismatch")
            if set(inspector.get_pk_constraint(table.name)["constrained_columns"]) != set(table.primary_key.columns.keys()):
                problems.append(table.name + ": primary key mismatch")
            indexes = inspector.get_indexes(table.name)
            uniques = inspector.get_unique_constraints(table.name)
            available = {(tuple(index["column_names"]), bool(index.get("unique"))) for index in indexes}
            available.update((tuple(unique["column_names"]), True) for unique in uniques)
            for index in table.indexes:
                if (tuple(index.columns.keys()), bool(index.unique)) not in available:
                    problems.append(table.name + ": missing index " + str(index.name))
            for constraint in table.constraints:
                if constraint.__class__.__name__ == "UniqueConstraint" and (tuple(constraint.columns.keys()), True) not in available:
                    problems.append(table.name + ": missing unique constraint")
            foreign_keys = {(tuple(item["constrained_columns"]), item["referred_table"], tuple(item["referred_columns"]))
                            for item in inspector.get_foreign_keys(table.name)}
            for constraint in table.foreign_key_constraints:
                expected_key = (tuple(item.parent.name for item in constraint.elements),
                    constraint.referred_table.name, tuple(item.column.name for item in constraint.elements))
                if expected_key not in foreign_keys:
                    problems.append(table.name + ": missing foreign key")
    return existing, problems


async def check_schema(engine):
    async with engine.connect() as connection:
        existing, problems = await connection.run_sync(_structure)
        if schema_versions.name not in existing:
            raise SchemaMismatch("Schema is unversioned; run storage_admin init-db or explicitly adopt-db")
        rows = (await connection.execute(select(schema_versions).order_by(schema_versions.c.version))).mappings().all()
        if not rows or rows[-1]["version"] != SCHEMA_VERSION:
            raise SchemaMismatch("Database schema version is unsupported; run the matching deployment migration")
        if rows[-1]["fingerprint"] != schema_fingerprint():
            raise SchemaMismatch("Model definitions changed without a versioned migration")
        if problems:
            raise SchemaMismatch("Schema structure mismatch: " + "; ".join(problems[:10]))
        from types import SimpleNamespace

        from capability_persistence import require_guards
        await require_guards(SimpleNamespace(engine=engine), connection)
        return {"version": SCHEMA_VERSION, "tables": sum(len(m.tables) for m in application_metadata()),
                "versioned": True, "structurally_checked": True}


async def initialize_schema(engine, *, adopt_existing=False):
    async with engine.connect() as connection:
        existing = set(await connection.run_sync(lambda conn: inspect(conn).get_table_names()))
    if schema_versions.name in existing:
        return await check_schema(engine)
    expected = {name for metadata in application_metadata() for name in metadata.tables}
    if existing & expected:
        if not adopt_existing:
            raise SchemaMismatch("Existing unversioned tables detected; back up and run storage_admin adopt-db")
        async with engine.connect() as connection:
            _, problems = await connection.run_sync(_structure)
        problems = [problem for problem in problems if not problem.endswith(": missing table")]
        if problems:
            raise SchemaMismatch("Cannot adopt incompatible schema: " + "; ".join(problems[:10]))
    async with engine.begin() as connection:
        for metadata in application_metadata():
            await connection.run_sync(metadata.create_all)
        from capability_persistence import install_guards
        await install_guards(connection)
    # Validate before stamping. MySQL DDL may autocommit; a partial failed
    # initialization remains visibly unversioned and needs operator inspection.
    async with engine.connect() as connection:
        _, problems = await connection.run_sync(_structure)
    if problems:
        raise SchemaMismatch("Baseline validation failed: " + "; ".join(problems[:10]))
    async with engine.begin() as connection:
        await connection.run_sync(_metadata.create_all)
    try:
        async with engine.begin() as connection:
            await connection.execute(insert(schema_versions).values(version=SCHEMA_VERSION,
                fingerprint=schema_fingerprint(), applied_at=datetime.now(UTC).replace(tzinfo=None)))
    except IntegrityError:
        pass  # Another explicit initializer may have stamped the same baseline.
    return await check_schema(engine)


def _resource_id_layout(connection):
    """Only the known identity columns may differ during this migration."""
    inspector = inspect(connection)
    lengths = {}
    for name, column in RESOURCE_ID_COLUMNS:
        columns = {c['name']: c for c in inspector.get_columns(name)}
        length = getattr(columns[column]['type'], 'length', None)
        if length not in {36, 64}:
            raise SchemaMismatch(f"{name}.{column}: unsupported resource identity width")
        if columns[column].get('default') is not None:
            raise SchemaMismatch(f'{name}.{column}: custom identity default requires migration review')
        lengths[(name, column)] = length
    expected = {(name, 'resource_id') for name, _ in RESOURCE_ID_COLUMNS[1:]}
    for name in inspector.get_table_names():
        for fk in inspector.get_foreign_keys(name):
            if fk['referred_table'] != 'bioagent_resources':
                continue
            if ((name, 'resource_id') not in expected or fk['constrained_columns'] != ['resource_id']
                    or fk['referred_columns'] != ['id']):
                raise SchemaMismatch('Unrecognized resource foreign key; explicit migration review required')
    quote = connection.dialect.identifier_preparer.quote
    length_function = 'CHAR_LENGTH' if connection.dialect.name in {'mysql', 'mariadb'} else 'LENGTH'
    for name, column in RESOURCE_ID_COLUMNS:
        if connection.execute(text(f'SELECT 1 FROM {quote(name)} WHERE {length_function}({quote(column)}) > 64 LIMIT 1')).first():
            raise SchemaMismatch(f'{name}.{column}: existing identity exceeds 64; no identity was truncated')
    return lengths


def _sqlite_widen_resource_ids(connection):
    """Rebuild only three known tables, retaining original values and constraints."""
    from sqlalchemy.schema import CreateIndex, CreateTable

    from repository import Base
    inspector = inspect(connection)
    names = [name for name, _ in RESOURCE_ID_COLUMNS]
    if connection.execute(text('PRAGMA foreign_key_check')).first():
        raise SchemaMismatch('Existing foreign-key violations; resource migration refused')
    # Refuse extensions that a table rebuild would otherwise silently discard.
    for name in names:
        expected = Base.metadata.tables[name]
        if {c['name'] for c in inspector.get_columns(name)} != set(expected.c.keys()):
            raise SchemaMismatch(f'{name}: unrecognized columns; migration refused')
        if any(c.get('default') is not None for c in inspector.get_columns(name)):
            raise SchemaMismatch(f'{name}: custom defaults require explicit migration review')
        if {i['name'] for i in inspector.get_indexes(name)} != {i.name for i in expected.indexes}:
            raise SchemaMismatch(f'{name}: unrecognized indexes; migration refused')
        if inspector.get_unique_constraints(name) or inspector.get_check_constraints(name):
            raise SchemaMismatch(f'{name}: custom constraints require explicit migration review')
        expected_fks = {(tuple(fk.column_keys), fk.referred_table.name) for fk in expected.foreign_key_constraints}
        if {(tuple(fk['constrained_columns']), fk['referred_table']) for fk in inspector.get_foreign_keys(name)} != expected_fks:
            raise SchemaMismatch(f'{name}: unrecognized foreign keys; migration refused')
        if any(fk.get('options') or fk.get('name') for fk in inspector.get_foreign_keys(name)):
            raise SchemaMismatch(f'{name}: custom foreign-key behavior requires migration review')
        if connection.execute(text("SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name=:name"),
                              {'name': name}).first():
            raise SchemaMismatch(f'{name}: custom triggers require explicit migration review')
    quote = connection.dialect.identifier_preparer.quote
    temporary = MetaData()
    for name in names:
        Base.metadata.tables[name].to_metadata(temporary)
    for name in names:
        table = Base.metadata.tables[name]
        target = '_id64_' + name
        if inspector.has_table(target):
            raise SchemaMismatch('Unexpected resource migration staging table; inspect before retrying')
        clone = table.to_metadata(temporary, name=target)
        connection.execute(CreateTable(clone))
        columns = ', '.join(quote(c.name) for c in table.columns)
        connection.execute(text(f'INSERT INTO {quote(target)} ({columns}) SELECT {columns} FROM {quote(name)}'))
    for name in reversed(names):
        connection.execute(text(f'DROP TABLE {quote(name)}'))
    for name in names:
        connection.execute(text(f'ALTER TABLE {quote("_id64_" + name)} RENAME TO {quote(name)}'))
        for index in Base.metadata.tables[name].indexes:
            connection.execute(CreateIndex(index))
    if connection.execute(text('PRAGMA foreign_key_check')).first():
        raise SchemaMismatch('Resource migration failed foreign-key validation')


async def _mysql_widen_resource_ids(connection, lengths):
    """Restore original FKs even after a partially committed MySQL ALTER fails."""
    from sqlalchemy.schema import CreateColumn

    from repository import Base
    foreign_keys = await connection.run_sync(lambda c: [(name, fk)
        for name, _ in RESOURCE_ID_COLUMNS[1:] for fk in inspect(c).get_foreign_keys(name)
        if fk['referred_table'] == 'bioagent_resources'])
    quote = connection.dialect.identifier_preparer.quote
    restore = []
    for name, fk in foreign_keys:
        if not fk.get('name'):
            raise SchemaMismatch('MySQL resource foreign key has no recoverable name')
        statement = (f'ALTER TABLE {quote(name)} ADD CONSTRAINT {quote(fk["name"])} '
                     f'FOREIGN KEY ({quote("resource_id")}) REFERENCES {quote("bioagent_resources")} ({quote("id")})')
        for option in ('ondelete', 'onupdate'):
            value = (fk.get('options') or {}).get(option)
            if value:
                if value.upper() not in {'CASCADE', 'RESTRICT', 'NO ACTION', 'SET NULL', 'SET DEFAULT'}:
                    raise SchemaMismatch('Unsupported resource foreign-key action')
                statement += f' ON {option[2:].upper()} {value.upper()}'
        restore.append((name, fk['name'], statement))
    dropped, errors = [], []
    try:
        for name, constraint, statement in restore:
            await connection.execute(text(f'ALTER TABLE {quote(name)} DROP FOREIGN KEY {quote(constraint)}'))
            dropped.append(statement)
        for name, column in RESOURCE_ID_COLUMNS:
            if lengths[(name, column)] == 64:
                continue
            definition = str(CreateColumn(Base.metadata.tables[name].c[column]).compile(dialect=connection.dialect))
            await connection.execute(text(f'ALTER TABLE {quote(name)} MODIFY COLUMN {definition}'))
    except BaseException as error:
        errors.append(error)
    for statement in dropped:
        try:
            await connection.execute(text(statement))
        except BaseException as error:
            errors.append(error)
    if errors:
        raise BaseExceptionGroup('Resource ID migration failed; schema version was not advanced', errors)


async def _widen_resource_ids(engine):
    async with engine.connect() as connection:
        lengths = await connection.run_sync(_resource_id_layout)
        if all(length == 64 for length in lengths.values()):
            return
        await connection.commit()
        if engine.dialect.name == 'sqlite':
            enabled = (await connection.execute(text('PRAGMA foreign_keys'))).scalar_one()
            await connection.commit()
            await connection.execute(text('PRAGMA foreign_keys=OFF'))
            await connection.commit()
            try:
                await connection.execute(text('BEGIN IMMEDIATE'))
                await connection.run_sync(_sqlite_widen_resource_ids)
                await connection.commit()
            finally:
                if connection.in_transaction():
                    await connection.rollback()
                await connection.execute(text(f'PRAGMA foreign_keys={int(enabled)}'))
                await connection.commit()
        elif engine.dialect.name in {'mysql', 'mariadb'}:
            await _mysql_widen_resource_ids(connection, lengths)
            await connection.commit()
        else:
            raise SchemaMismatch('Resource ID widening requires an explicit migration for this dialect')


async def upgrade_schema(engine):
    """Explicit versioned migrations; never stamp unrelated model drift."""
    from conversation_deletion import ConversationDeletionRow
    from memory_repository import MemoryIndexRow

    from state_content import HistoryTextRow
    from external_authorization import ExternalGrantRow
    additions = {2: ConversationDeletionRow.__table__, 3: MemoryIndexRow.__table__,
                 7: HistoryTextRow.__table__, 8: ExternalGrantRow.__table__}
    async with engine.connect() as connection:
        existing, problems = await connection.run_sync(_structure)
        if schema_versions.name not in existing:
            raise SchemaMismatch("Schema is unversioned; initialize or explicitly adopt it first")
        rows = (await connection.execute(select(schema_versions).order_by(schema_versions.c.version))).mappings().all()
    if rows and rows[-1]["version"] == SCHEMA_VERSION:
        return await check_schema(engine)
    if not rows or rows[-1]["version"] not in {1, 2, 3, 4, 5, 6, 7}:
        raise SchemaMismatch("No supported upgrade path for this schema version")
    new_tables = [table for version, table in additions.items() if version > rows[-1]["version"]]
    excluded = tuple(table.name for table in new_tables)
    new_columns = ([('bioagent_task_binding_heads', 'selection_metadata')] if rows[-1]["version"] < 4 else [])
    if rows[-1]["version"] < 5:
        new_columns += list(MEMORY_V5_COLUMNS)
    if rows[-1]["fingerprint"] != schema_fingerprint(exclude_tables=excluded, exclude_columns=tuple(new_columns),
            column_lengths={column: 36 for column in RESOURCE_ID_COLUMNS} if rows[-1]["version"] < 6 else {}):
        raise SchemaMismatch("Previous model fingerprint differs; migration refused")
    problems = [problem for problem in problems if problem not in {table.name + ": missing table" for table in new_tables}]
    problems = [problem for problem in problems if problem not in {'.'.join(column) + ': missing column' for column in new_columns}]
    problems = [problem for problem in problems if problem not in {
        '.'.join(column) + ': string length mismatch' for column in RESOURCE_ID_COLUMNS}]
    async with engine.connect() as connection:
        await connection.run_sync(_resource_id_layout)
    if problems:
        raise SchemaMismatch("Cannot upgrade incompatible schema: " + "; ".join(problems[:10]))
    await _widen_resource_ids(engine)
    async with engine.begin() as connection:
        for table in new_tables:
            await connection.run_sync(lambda conn, table=table: table.create(conn, checkfirst=True))
        from sqlalchemy.schema import CreateColumn
        for table_name, column_name in new_columns:
            columns = await connection.run_sync(lambda conn, name=table_name: {c['name'] for c in inspect(conn).get_columns(name)})
            if column_name not in columns:
                table = next(metadata.tables[table_name] for metadata in application_metadata() if table_name in metadata.tables)
                definition = str(CreateColumn(table.c[column_name]).compile(dialect=connection.dialect))
                quoted = connection.dialect.identifier_preparer.quote(table_name)
                await connection.execute(text(f'ALTER TABLE {quoted} ADD COLUMN {definition}'))
        from capability_persistence import install_guards
        await install_guards(connection)
    # DDL may autocommit on MySQL. Validate before recording the new version.
    async with engine.connect() as connection:
        _, problems = await connection.run_sync(_structure)
    if problems:
        raise SchemaMismatch("Upgrade validation failed: " + "; ".join(problems[:10]))
    try:
        async with engine.begin() as connection:
            await connection.execute(insert(schema_versions).values(version=SCHEMA_VERSION,
                fingerprint=schema_fingerprint(), applied_at=datetime.now(UTC).replace(tzinfo=None)))
    except IntegrityError:
        pass  # A concurrent explicit upgrader must still pass the complete check.
    return await check_schema(engine)
