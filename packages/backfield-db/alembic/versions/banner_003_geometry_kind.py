"""Record the kind of each stored geometry: boundary, viewport_box, llm_box, caller_box, or line.

The column is added to the three tables that hold a geometry: the stylebook canonical
place, the per-article location, and the geocode cache. The cache is read back into
new locations, so it must carry the label too.

**No backfill in this revision.** Every existing row stays NULL after the migration.
The labels come from ``backfield_entities.geo.geometry_kind_backfill``, which the
operator runs. It is re-runnable: a second run changes no row. Keeping the data step
out of the migration lets the operator review the counts before the write.

Nullable Text, matching ``geocode_layer``. The valid values are checked in Python
(``GEOMETRY_KIND_VALUES``), not by a CHECK constraint, so a new kind does not need a
migration.

Banner fork revision. Fork revisions are namespaced ``banner_NNN_`` so they can never
collide with an upstream ``0NN_`` id; an upstream merge that forks the chain is
resolved with an ``alembic merge`` revision, never by re-pointing a ``down_revision``.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "banner_003_geometry_kind"
down_revision: str | None = "banner_002_mention_extent"
branch_labels: Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLES: tuple[str, ...] = (
    "stylebook_location_canonical",
    "substrate_location",
    "substrate_location_cache",
)


def upgrade() -> None:
    for table in _TABLES:
        op.add_column(table, sa.Column("geometry_kind", sa.Text(), nullable=True))


def downgrade() -> None:
    for table in reversed(_TABLES):
        op.drop_column(table, "geometry_kind")
