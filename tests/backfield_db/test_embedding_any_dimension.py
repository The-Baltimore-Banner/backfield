"""Embedding columns that store vectors of any length.

The SQLite tests always run. The migration test at the end needs
``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL with pgvector. It builds the five
tables in a scratch schema inside one transaction and rolls it back, so the shared database
keeps nothing.
"""

from __future__ import annotations

import importlib.util
import json
import os
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import uuid4

import pytest
from backfield_db import (
    SubstrateArticleEmbedding,
    SubstrateImageEmbedding,
    SubstrateLocationSemanticDocument,
    SubstrateOrganizationSemanticDocument,
    SubstratePersonSemanticDocument,
)
from backfield_db.pgvector import _PostgresVector
from sqlalchemy import Column, MetaData, Table, create_engine, text
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Connection
from sqlalchemy.schema import CreateTable

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

_EMBEDDING_MODELS = (
    SubstratePersonSemanticDocument,
    SubstrateLocationSemanticDocument,
    SubstrateOrganizationSemanticDocument,
    SubstrateArticleEmbedding,
    SubstrateImageEmbedding,
)


def _ddl(column_type: _PostgresVector, dialect: Any) -> str:
    table = Table("t", MetaData(), Column("embedding", column_type))
    return str(CreateTable(table).compile(dialect=dialect))


def test_dimensionless_vector_renders_vector_on_postgres_and_text_elsewhere() -> None:
    assert "embedding VECTOR" in _ddl(_PostgresVector(None), postgresql.dialect())
    assert "VECTOR(" not in _ddl(_PostgresVector(None), postgresql.dialect())
    assert "embedding TEXT" in _ddl(_PostgresVector(None), sqlite.dialect())


def test_fixed_vector_still_renders_its_length() -> None:
    assert "embedding VECTOR(1536)" in _ddl(_PostgresVector(1536), postgresql.dialect())


@pytest.mark.parametrize("model", _EMBEDDING_MODELS, ids=lambda m: m.__tablename__)
def test_every_embedding_column_is_dimensionless(model: Any) -> None:
    column_type = model.__table__.c.embedding.type
    assert isinstance(column_type, _PostgresVector)
    assert column_type.dimensions is None


def _migration_module() -> ModuleType:
    path = (
        Path(__file__).resolve().parents[2]
        / "packages"
        / "backfield-db"
        / "alembic"
        / "versions"
        / "089_embedding_any_dimension.py"
    )
    spec = importlib.util.spec_from_file_location("embedding_any_dimension_migration", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _ConnectionOperations:
    """The two ``alembic.op`` calls the migration makes, bound to one connection."""

    def __init__(self, connection: Connection) -> None:
        self.connection = connection

    def get_bind(self) -> Connection:
        return self.connection

    def execute(self, statement: str) -> None:
        self.connection.execute(text(statement))


def test_migration_names_the_five_tables_and_follows_the_current_head() -> None:
    module = _migration_module()
    assert len(module.revision) <= 32  # alembic_version.version_num is VARCHAR(32)
    assert module.down_revision == "banner_005_boundary_store"
    assert set(module.EMBEDDING_TABLES) == {m.__tablename__ for m in _EMBEDDING_MODELS}


def test_migration_is_a_no_op_on_sqlite(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _migration_module()
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE substrate_article_embedding (embedding TEXT)"))
        connection.execute(
            text("INSERT INTO substrate_article_embedding VALUES (:v)"),
            {"v": json.dumps([0.5] * 1024)},
        )
        monkeypatch.setattr(module, "op", _ConnectionOperations(connection))
        module.upgrade()
        module.downgrade()
        stored = connection.execute(text("SELECT embedding FROM substrate_article_embedding"))
        assert len(json.loads(stored.scalar_one())) == 1024


requires_postgres = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL with pgvector",
)


@pytest.fixture
def scratch_connection() -> Iterator[Connection]:
    """One connection with the five tables (``vector(1536)``) in a scratch schema; rolled back."""
    engine = create_engine(_DATABASE_URL)
    schema = f"embedding_any_dim_{uuid4().hex[:8]}"
    module = _migration_module()
    with engine.connect() as connection:
        outer = connection.begin()
        try:
            connection.execute(text(f"CREATE SCHEMA {schema}"))
            connection.execute(text(f"SET LOCAL search_path TO {schema}, public"))
            for table in module.EMBEDDING_TABLES:
                connection.execute(
                    text(f"CREATE TABLE {table} (id serial PRIMARY KEY, embedding vector(1536))")
                )
            yield connection
        finally:
            outer.rollback()
    engine.dispose()


def _column_type(connection: Connection, table: str) -> str:
    return str(
        connection.execute(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = to_regclass(:t) AND attname = 'embedding'"
            ),
            {"t": table},
        ).scalar_one()
    )


def _vector_literal(length: int) -> str:
    return "[" + ",".join(["0.25"] * length) + "]"


@requires_postgres
def test_postgres_upgrade_keeps_values_and_downgrade_refuses_other_lengths(
    scratch_connection: Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = scratch_connection
    module = _migration_module()
    monkeypatch.setattr(module, "op", _ConnectionOperations(connection))
    tables = module.EMBEDDING_TABLES
    for table in tables:
        connection.execute(
            text(f"INSERT INTO {table} (embedding) VALUES (CAST(:v AS vector))"),
            {"v": _vector_literal(1536)},
        )

    module.upgrade()

    for table in tables:
        assert _column_type(connection, table) == "vector"
        dims = connection.execute(text(f"SELECT vector_dims(embedding) FROM {table}"))
        assert dims.scalar_one() == 1536

    # Two tables now hold 1,024-value vectors: the downgrade must name both and alter nothing.
    for table, count in ((tables[0], 2), (tables[3], 1)):
        for _ in range(count):
            connection.execute(
                text(f"INSERT INTO {table} (embedding) VALUES (CAST(:v AS vector))"),
                {"v": _vector_literal(1024)},
            )
    with pytest.raises(RuntimeError) as refused:
        module.downgrade()
    message = str(refused.value)
    assert f"{tables[0]}: 2" in message
    assert f"{tables[3]}: 1" in message
    for table in (tables[1], tables[2], tables[4]):
        assert table not in message
    for table in tables:
        assert _column_type(connection, table) == "vector"
    total = sum(
        int(connection.execute(text(f"SELECT count(*) FROM {table}")).scalar_one())
        for table in tables
    )
    assert total == len(tables) + 3  # nothing was deleted

    # With only 1,536-value vectors left, the downgrade restores vector(1536).
    for table in tables:
        connection.execute(text(f"DELETE FROM {table} WHERE vector_dims(embedding) <> 1536"))
    module.downgrade()
    for table in tables:
        assert _column_type(connection, table) == "vector(1536)"
