"""Add the boundary store: unit types, licenses, layers, boundaries, and boundary overlaps.

The store holds real boundary shapes (TIGER states, counties, and places, and operator layers
such as a city's neighborhood map) apart from the geometries that locations store. It is
reference data shared by every organization, so the tables carry no ``organization_id``.

- ``backfield_unit_type`` is a registry. ``is_administrative`` separates units of government
  from statistical areas and neighborhoods. The seed rows are below; an operator can add more.
- ``backfield_boundary_license`` records the terms of each source. A layer cannot be stored
  without one, and a boundary cannot be stored without a layer.
- ``backfield_boundary_layer`` is one loaded file: source, vintage, license, and an optional
  declared parent (with who declared it and when).
- ``backfield_boundary`` is one MultiPolygon in SRID 4326. A CHECK rejects an invalid or empty
  shape. A GiST index serves the overlap computation and later the containment search.
- ``backfield_boundary_overlap`` stores, for each pair of boundaries that share area, the share
  of each inside the other and the containment decision made at load time.

No data is loaded here except the unit-type seed rows.

Banner fork revision. Fork revisions are namespaced ``banner_NNN_`` so they can never
collide with an upstream ``0NN_`` id; an upstream merge that forks the chain is
resolved with an ``alembic merge`` revision, never by re-pointing a ``down_revision``.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from geoalchemy2 import Geometry

revision: str = "banner_005_boundary_store"
down_revision: str | None = "banner_004_merge_upstream_088"
branch_labels: Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# key, label, is_administrative, description
_UNIT_TYPES: tuple[tuple[str, str, bool, str], ...] = (
    ("state", "State", True, "A state or state equivalent."),
    ("county", "County", True, "A county or county equivalent, such as an independent city."),
    (
        "city",
        "City or town",
        True,
        "An incorporated place: a city, town, village, or borough.",
    ),
    (
        "cdp",
        "Census designated place",
        False,
        "A statistical area that the Census Bureau draws for an unincorporated community.",
    ),
    ("neighborhood", "Neighborhood", False, "A neighborhood or community area below a city."),
)


def _created_at() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def upgrade() -> None:
    unit_type = op.create_table(
        "backfield_unit_type",
        sa.Column("key", sa.Text(), primary_key=True),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("is_administrative", sa.Boolean(), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
    )
    op.bulk_insert(
        unit_type,
        [
            {"key": key, "label": label, "is_administrative": admin, "description": description}
            for key, label, admin, description in _UNIT_TYPES
        ],
    )

    op.create_table(
        "backfield_boundary_license",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("key", sa.Text(), nullable=False, unique=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("attribution", sa.Text(), nullable=True),
        _created_at(),
    )

    # The declared-parent foreign key is added after backfield_boundary exists.
    op.create_table(
        "backfield_boundary_layer",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("key", sa.Text(), nullable=False, unique=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("vintage_year", sa.Integer(), nullable=False),
        sa.Column(
            "license_id",
            sa.Integer(),
            sa.ForeignKey("backfield_boundary_license.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("declared_parent_boundary_id", sa.Integer(), nullable=True),
        sa.Column("declared_by", sa.Text(), nullable=True),
        sa.Column("declared_on", sa.Date(), nullable=True),
        _created_at(),
        sa.CheckConstraint(
            "(declared_parent_boundary_id IS NULL AND declared_by IS NULL AND declared_on IS NULL)"
            " OR (declared_parent_boundary_id IS NOT NULL AND declared_by IS NOT NULL"
            " AND declared_on IS NOT NULL)",
            name="ck_backfield_boundary_layer_declared_parent_complete",
        ),
    )
    op.create_index(
        "ix_backfield_boundary_layer_license_id", "backfield_boundary_layer", ["license_id"]
    )
    op.create_index(
        "ix_backfield_boundary_layer_declared_parent_boundary_id",
        "backfield_boundary_layer",
        ["declared_parent_boundary_id"],
    )
    op.create_index(
        "ix_backfield_boundary_layer_source_vintage",
        "backfield_boundary_layer",
        ["source", "vintage_year"],
    )

    op.create_table(
        "backfield_boundary",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "layer_id",
            sa.Integer(),
            sa.ForeignKey("backfield_boundary_layer.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "unit_type",
            sa.Text(),
            sa.ForeignKey("backfield_unit_type.key", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("external_id", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("nesting_level", sa.Integer(), nullable=True),
        sa.Column("effective_from", sa.Date(), nullable=True),
        sa.Column("effective_to", sa.Date(), nullable=True),
        sa.Column(
            "geometry",
            Geometry(geometry_type="MULTIPOLYGON", srid=4326, spatial_index=False),
            nullable=False,
        ),
        sa.Column(
            "parent_boundary_id",
            sa.Integer(),
            sa.ForeignKey("backfield_boundary.id", ondelete="SET NULL"),
            nullable=True,
        ),
        _created_at(),
        sa.UniqueConstraint("layer_id", "external_id", name="uq_backfield_boundary_layer_external"),
        sa.CheckConstraint(
            "effective_from IS NULL OR effective_to IS NULL OR effective_from <= effective_to",
            name="ck_backfield_boundary_effective_range",
        ),
        sa.CheckConstraint(
            "nesting_level IS NULL OR nesting_level >= 0",
            name="ck_backfield_boundary_nesting_level",
        ),
        sa.CheckConstraint(
            "ST_IsValid(geometry) AND NOT ST_IsEmpty(geometry)",
            name="ck_backfield_boundary_geometry_valid",
        ),
    )
    op.create_index("ix_backfield_boundary_layer_id", "backfield_boundary", ["layer_id"])
    op.create_index("ix_backfield_boundary_unit_type", "backfield_boundary", ["unit_type"])
    op.create_index(
        "ix_backfield_boundary_parent_boundary_id", "backfield_boundary", ["parent_boundary_id"]
    )
    op.create_index(
        "ix_backfield_boundary_geometry_gist",
        "backfield_boundary",
        ["geometry"],
        postgresql_using="gist",
    )

    op.create_foreign_key(
        "fk_backfield_boundary_layer_declared_parent",
        "backfield_boundary_layer",
        "backfield_boundary",
        ["declared_parent_boundary_id"],
        ["id"],
        ondelete="RESTRICT",
    )

    op.create_table(
        "backfield_boundary_overlap",
        sa.Column(
            "boundary_a_id",
            sa.Integer(),
            sa.ForeignKey("backfield_boundary.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "boundary_b_id",
            sa.Integer(),
            sa.ForeignKey("backfield_boundary.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("share_a_in_b", sa.Float(), nullable=False),
        sa.Column("share_b_in_a", sa.Float(), nullable=False),
        sa.Column("a_inside_b", sa.Boolean(), nullable=False),
        sa.Column("b_inside_a", sa.Boolean(), nullable=False),
        sa.Column("method", sa.Text(), nullable=False),
        sa.Column(
            "computed_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "boundary_a_id < boundary_b_id", name="ck_backfield_boundary_overlap_ordered"
        ),
        sa.CheckConstraint(
            "share_a_in_b >= 0 AND share_a_in_b <= 1 AND share_b_in_a >= 0 AND share_b_in_a <= 1",
            name="ck_backfield_boundary_overlap_share_range",
        ),
        sa.CheckConstraint(
            "method IN ('same_source', 'declared_parent')",
            name="ck_backfield_boundary_overlap_method",
        ),
    )
    op.create_index(
        "ix_backfield_boundary_overlap_boundary_b_id",
        "backfield_boundary_overlap",
        ["boundary_b_id"],
    )


def downgrade() -> None:
    op.drop_table("backfield_boundary_overlap")
    op.drop_constraint(
        "fk_backfield_boundary_layer_declared_parent",
        "backfield_boundary_layer",
        type_="foreignkey",
    )
    op.drop_table("backfield_boundary")
    op.drop_table("backfield_boundary_layer")
    op.drop_table("backfield_boundary_license")
    op.drop_table("backfield_unit_type")
