"""Pgvector column type with SQLite-safe fallback for tests."""

from __future__ import annotations

from sqlalchemy.types import Text, TypeDecorator

# Length of the default embedding model (OpenAI ``text-embedding-3-small``). The embedding
# columns themselves are dimensionless, so other models store their native length.
DEFAULT_SEMANTIC_EMBEDDING_DIMENSIONS = 1536


class _PostgresVector(TypeDecorator):
    """Render pgvector ``vector`` (or ``vector(n)``) on Postgres and plain text elsewhere.

    With ``dimensions=None`` the column accepts vectors of any length. Each row then records its
    own model and length, and readers compare only vectors with the same model and length.
    """

    impl = Text
    cache_ok = True

    def __init__(self, dimensions: int | None = None) -> None:
        self.dimensions = int(dimensions) if dimensions is not None else None
        super().__init__()

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            from pgvector.sqlalchemy import Vector

            return dialect.type_descriptor(Vector(self.dimensions))
        return dialect.type_descriptor(Text())
