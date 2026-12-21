"""Let the five embedding columns store vectors of any length.

Migrations 038, 039, 041 and 044 typed every ``embedding`` column as ``vector(1536)``, the
length of the default OpenAI model. Other embedding models return other lengths (for example
1,024), so those vectors could not be stored. Backfield has no vector index and computes
similarity in Python, so nothing else depends on one fixed length. Each row already records
``embedding_model`` and ``embedding_dimensions``.

Upgrade: change each column to the dimensionless pgvector ``vector`` type. Existing values do
not change, and Postgres does not rewrite the table (only the type modifier changes).

Downgrade: restore ``vector(1536)``. It first locks all five tables, then counts rows whose
vector length is not 1,536. When any table has such rows, it stops with a message that names
each table and its count, before it alters anything. It never deletes data. Run it only with
the worker and every API process stopped.

On non-Postgres dialects (SQLite in tests) the columns are plain text, so both directions are
no-ops.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "089_embedding_any_dimension"
down_revision: str | None = "banner_005_boundary_store"
branch_labels: Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EMBEDDING_TABLES: tuple[str, ...] = (
    "substrate_person_semantic_document",
    "substrate_location_semantic_document",
    "substrate_organization_semantic_document",
    "substrate_article_embedding",
    "substrate_image_embedding",
)

LEGACY_DIMENSIONS = 1536


def _is_postgres() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return
    for table in EMBEDDING_TABLES:
        op.execute(f"ALTER TABLE {table} ALTER COLUMN embedding TYPE vector")


def _rows_with_other_lengths(bind: sa.engine.Connection) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table in EMBEDDING_TABLES:
        count = bind.execute(
            sa.text(
                f"SELECT count(*) FROM {table} "
                "WHERE embedding IS NOT NULL AND vector_dims(embedding) <> :dims"
            ),
            {"dims": LEGACY_DIMENSIONS},
        ).scalar_one()
        if int(count):
            counts[table] = int(count)
    return counts


def downgrade() -> None:
    if not _is_postgres():
        return
    bind = op.get_bind()
    # Lock every table before the check, so no writer can add a vector of another length
    # between the check and the alter. The locks last until the migration commits.
    op.execute(f"LOCK TABLE {', '.join(EMBEDDING_TABLES)} IN ACCESS EXCLUSIVE MODE")
    blocked = _rows_with_other_lengths(bind)
    if blocked:
        detail = "; ".join(f"{table}: {count}" for table, count in blocked.items())
        raise RuntimeError(
            f"Cannot restore vector({LEGACY_DIMENSIONS}): rows hold vectors of another length "
            f"({detail}). Nothing was altered or deleted. Re-embed or remove those rows with a "
            f"{LEGACY_DIMENSIONS}-dimension model first, then run the downgrade again."
        )
    for table in EMBEDDING_TABLES:
        op.execute(
            f"ALTER TABLE {table} ALTER COLUMN embedding TYPE vector({LEGACY_DIMENSIONS})"
        )
