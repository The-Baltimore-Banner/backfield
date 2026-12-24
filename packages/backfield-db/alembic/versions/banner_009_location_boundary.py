"""Let a location name the stored boundary that it stands for.

``substrate_location.boundary_id`` and ``stylebook_location_canonical.boundary_id`` are
nullable references to ``backfield_boundary``. A location that names a boundary, such as a
county, is compared with a search boundary through the stored overlap table and not through
its own geometry. Existing rows get ``NULL``: nothing is linked by this revision.

Deleting a boundary clears the link and keeps the location.

The downgrade drops both columns and their values.

Banner fork revision. Fork revisions are namespaced ``banner_NNN_`` so they can never
collide with an upstream ``0NN_`` id; an upstream merge that forks the chain is
resolved with an ``alembic merge`` revision, never by re-pointing a ``down_revision``.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "banner_009_location_boundary"
down_revision: str | None = "banner_008_image_credit"
branch_labels: Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLES = ("substrate_location", "stylebook_location_canonical")


def upgrade() -> None:
    for table in _TABLES:
        op.add_column(
            table,
            sa.Column(
                "boundary_id",
                sa.Integer(),
                sa.ForeignKey(
                    "backfield_boundary.id",
                    ondelete="SET NULL",
                    name=f"{table}_boundary_id_fkey",
                ),
                nullable=True,
            ),
        )
        op.create_index(f"ix_{table}_boundary_id", table, ["boundary_id"])


def downgrade() -> None:
    for table in _TABLES:
        op.drop_index(f"ix_{table}_boundary_id", table_name=table)
        op.drop_column(table, "boundary_id")
