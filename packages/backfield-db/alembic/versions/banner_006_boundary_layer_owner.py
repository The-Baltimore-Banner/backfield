"""Give each boundary layer an owner: shared reference data, or one organization.

``backfield_boundary_layer.organization_id`` is nullable. ``NULL`` keeps a layer shared by every
organization, which is right for public reference data such as TIGER states, counties, and
places. A value makes a layer that only that organization sees, such as its neighborhood map or
a named region. Deleting an organization deletes its layers, their boundaries, and their
overlaps; shared layers stay.

The layer key was unique across the table. It is now unique for each owner: one shared layer
per key, and one layer per key in each organization. Two partial unique indexes replace the
unique constraint.

Every existing layer becomes shared, which is what it was.

The downgrade refuses while any organization layer exists, because the old schema cannot hold
an owner and would make those layers visible to every organization.

Banner fork revision. Fork revisions are namespaced ``banner_NNN_`` so they can never
collide with an upstream ``0NN_`` id; an upstream merge that forks the chain is
resolved with an ``alembic merge`` revision, never by re-pointing a ``down_revision``.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "banner_006_boundary_layer_owner"
down_revision: str | None = "banner_005_boundary_store"
branch_labels: Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "backfield_boundary_layer",
        sa.Column(
            "organization_id",
            sa.Integer(),
            sa.ForeignKey(
                "backfield_organization.id",
                ondelete="CASCADE",
                name="backfield_boundary_layer_organization_id_fkey",
            ),
            nullable=True,
        ),
    )
    op.create_index(
        "ix_backfield_boundary_layer_organization_id",
        "backfield_boundary_layer",
        ["organization_id"],
    )
    op.drop_constraint(
        "backfield_boundary_layer_key_key", "backfield_boundary_layer", type_="unique"
    )
    op.create_index(
        "uq_backfield_boundary_layer_shared_key",
        "backfield_boundary_layer",
        ["key"],
        unique=True,
        postgresql_where=sa.text("organization_id IS NULL"),
        sqlite_where=sa.text("organization_id IS NULL"),
    )
    op.create_index(
        "uq_backfield_boundary_layer_organization_key",
        "backfield_boundary_layer",
        ["organization_id", "key"],
        unique=True,
        postgresql_where=sa.text("organization_id IS NOT NULL"),
        sqlite_where=sa.text("organization_id IS NOT NULL"),
    )


def downgrade() -> None:
    owned = (
        op.get_bind()
        .execute(
            sa.text(
                "SELECT count(*) FROM backfield_boundary_layer WHERE organization_id IS NOT NULL"
            )
        )
        .scalar_one()
    )
    if owned:
        raise RuntimeError(
            f"{owned} boundary layer(s) belong to an organization. The previous schema has no "
            "owner and would show them to every organization. Delete or reassign them first."
        )
    op.drop_index(
        "uq_backfield_boundary_layer_organization_key", table_name="backfield_boundary_layer"
    )
    op.drop_index("uq_backfield_boundary_layer_shared_key", table_name="backfield_boundary_layer")
    op.create_unique_constraint(
        "backfield_boundary_layer_key_key", "backfield_boundary_layer", ["key"]
    )
    op.drop_index(
        "ix_backfield_boundary_layer_organization_id", table_name="backfield_boundary_layer"
    )
    op.drop_column("backfield_boundary_layer", "organization_id")
