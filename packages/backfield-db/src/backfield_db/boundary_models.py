"""Boundary store tables (``backfield_boundary*``, ``backfield_unit_type``).

Real administrative and operator-supplied boundaries, kept apart from the geometries that
locations store. Each layer records its own source and license, and its owner. A layer with no
``organization_id`` is shared reference data, such as a TIGER county, which is the same shape
for every newsroom. A layer with an ``organization_id`` belongs to that organization, such as
its neighborhood map, and other organizations do not see it.

Containment between boundaries is decided once, when a layer is loaded, and stored in
``backfield_boundary_overlap``. Search reads the stored decision; it does not recompute it and
it uses no distance tolerance. ``docs/architecture/boundary-containment.md`` gives the rules
and the measurements behind them.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import ConfigDict
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlmodel import Field, SQLModel

from backfield_db.model_types import PostgresMultiPolygon

#: ``backfield_boundary_overlap.method`` for two boundaries from one source and vintage.
OVERLAP_METHOD_SAME_SOURCE = "same_source"
#: ``backfield_boundary_overlap.method`` for a shape and its layer's declared parent or an
#: ancestor of that parent.
OVERLAP_METHOD_DECLARED_PARENT = "declared_parent"
OVERLAP_METHODS: frozenset[str] = frozenset(
    {OVERLAP_METHOD_SAME_SOURCE, OVERLAP_METHOD_DECLARED_PARENT}
)


class BackfieldUnitType(SQLModel, table=True):
    """Registry of boundary unit types, such as ``state``, ``county``, or ``neighborhood``.

    ``is_administrative`` separates units of government (state, county, incorporated city) from
    other layers: statistical areas such as a Census designated place, and neighborhoods.
    """

    __tablename__ = "backfield_unit_type"

    key: str = Field(sa_column=Column(Text, primary_key=True))
    label: str = Field(sa_column=Column(Text, nullable=False))
    is_administrative: bool = Field(sa_column=Column(Boolean, nullable=False))
    description: str | None = Field(default=None, sa_column=Column(Text, nullable=True))


class BackfieldBoundaryLicense(SQLModel, table=True):
    """The license and attribution under which a boundary layer may be stored and shown."""

    __tablename__ = "backfield_boundary_license"

    id: int | None = Field(default=None, primary_key=True)
    key: str = Field(sa_column=Column(Text, nullable=False, unique=True))
    name: str = Field(sa_column=Column(Text, nullable=False))
    url: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    attribution: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    created_at: datetime = Field(
        sa_column=Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    )


class BackfieldBoundaryLayer(SQLModel, table=True):
    """One loaded file of boundaries: one source, one vintage, one license.

    ``source`` and ``vintage_year`` decide which overlap rule applies. Two layers with the same
    source and vintage, such as the TIGER 2026 county and place files, share their edges, so
    their overlaps are compared by share of area. A layer from another source, such as a city's
    own neighborhood map, names a ``declared_parent_boundary_id`` instead: one boundary that
    contains every shape in the layer. ``declared_by`` and ``declared_on`` record who made that
    decision and when; the three fields are set together or not at all.

    ``organization_id`` is the owner. ``NULL`` makes a shared reference layer that every
    organization sees; a value makes a layer that only that organization sees. The key is unique
    for each owner. Overlaps are only recorded between layers that one organization can see
    together (``docs/architecture/boundary-containment.md``).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    __tablename__ = "backfield_boundary_layer"
    __table_args__ = (
        CheckConstraint(
            "(declared_parent_boundary_id IS NULL AND declared_by IS NULL AND declared_on IS NULL)"
            " OR (declared_parent_boundary_id IS NOT NULL AND declared_by IS NOT NULL"
            " AND declared_on IS NOT NULL)",
            name="ck_backfield_boundary_layer_declared_parent_complete",
        ),
        Index("ix_backfield_boundary_layer_source_vintage", "source", "vintage_year"),
        Index(
            "uq_backfield_boundary_layer_shared_key",
            "key",
            unique=True,
            postgresql_where=text("organization_id IS NULL"),
            sqlite_where=text("organization_id IS NULL"),
        ),
        Index(
            "uq_backfield_boundary_layer_organization_key",
            "organization_id",
            "key",
            unique=True,
            postgresql_where=text("organization_id IS NOT NULL"),
            sqlite_where=text("organization_id IS NOT NULL"),
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    organization_id: int | None = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("backfield_organization.id", ondelete="CASCADE"),
            nullable=True,
            index=True,
        ),
    )
    key: str = Field(sa_column=Column(Text, nullable=False))
    name: str = Field(sa_column=Column(Text, nullable=False))
    source: str = Field(sa_column=Column(Text, nullable=False))
    source_url: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    vintage_year: int = Field(sa_column=Column(Integer, nullable=False))
    license_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("backfield_boundary_license.id", ondelete="RESTRICT"),
            nullable=False,
            index=True,
        )
    )
    declared_parent_boundary_id: int | None = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey(
                "backfield_boundary.id",
                ondelete="RESTRICT",
                use_alter=True,
                name="fk_backfield_boundary_layer_declared_parent",
            ),
            nullable=True,
            index=True,
        ),
    )
    declared_by: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    declared_on: date | None = Field(default=None, sa_column=Column(Date, nullable=True))
    created_at: datetime = Field(
        sa_column=Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    )


class BackfieldBoundary(SQLModel, table=True):
    """One boundary shape: a state, a county, a city, a neighborhood.

    ``nesting_level`` is a descriptive label for the civil chain (state, county, county
    subdivision). It is never used to decide containment. ``parent_boundary_id`` is computed
    from the overlap table: the smallest boundary that contains this one and is not equivalent
    to it. ``effective_from`` and ``effective_to`` record when the lines were in force, which
    can differ from the layer's vintage.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    __tablename__ = "backfield_boundary"
    __table_args__ = (
        UniqueConstraint("layer_id", "external_id", name="uq_backfield_boundary_layer_external"),
        CheckConstraint(
            "effective_from IS NULL OR effective_to IS NULL OR effective_from <= effective_to",
            name="ck_backfield_boundary_effective_range",
        ),
        CheckConstraint(
            "nesting_level IS NULL OR nesting_level >= 0",
            name="ck_backfield_boundary_nesting_level",
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    layer_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("backfield_boundary_layer.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    unit_type: str = Field(
        sa_column=Column(
            Text,
            ForeignKey("backfield_unit_type.key", ondelete="RESTRICT"),
            nullable=False,
            index=True,
        )
    )
    external_id: str = Field(sa_column=Column(Text, nullable=False))
    name: str = Field(sa_column=Column(Text, nullable=False))
    nesting_level: int | None = Field(default=None, sa_column=Column(Integer, nullable=True))
    effective_from: date | None = Field(default=None, sa_column=Column(Date, nullable=True))
    effective_to: date | None = Field(default=None, sa_column=Column(Date, nullable=True))
    geometry: object = Field(sa_column=Column(PostgresMultiPolygon(), nullable=False))
    parent_boundary_id: int | None = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("backfield_boundary.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    created_at: datetime = Field(
        sa_column=Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    )


class BackfieldBoundaryOverlap(SQLModel, table=True):
    """Two boundaries that share area, with the share of each inside the other.

    One row per unordered pair, stored with ``boundary_a_id < boundary_b_id``. ``a_inside_b``
    and ``b_inside_a`` are the containment decision made at load time by ``method``; search
    reads them. Two boundaries that are each inside the other are equivalent.
    """

    __tablename__ = "backfield_boundary_overlap"
    __table_args__ = (
        CheckConstraint(
            "boundary_a_id < boundary_b_id", name="ck_backfield_boundary_overlap_ordered"
        ),
        CheckConstraint(
            "share_a_in_b >= 0 AND share_a_in_b <= 1 AND share_b_in_a >= 0 AND share_b_in_a <= 1",
            name="ck_backfield_boundary_overlap_share_range",
        ),
        CheckConstraint(
            "method IN ('same_source', 'declared_parent')",
            name="ck_backfield_boundary_overlap_method",
        ),
    )

    boundary_a_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("backfield_boundary.id", ondelete="CASCADE"),
            primary_key=True,
        )
    )
    boundary_b_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("backfield_boundary.id", ondelete="CASCADE"),
            primary_key=True,
            index=True,
        )
    )
    share_a_in_b: float = Field(sa_column=Column(Float, nullable=False))
    share_b_in_a: float = Field(sa_column=Column(Float, nullable=False))
    a_inside_b: bool = Field(sa_column=Column(Boolean, nullable=False))
    b_inside_a: bool = Field(sa_column=Column(Boolean, nullable=False))
    method: str = Field(sa_column=Column(Text, nullable=False))
    computed_at: datetime = Field(
        sa_column=Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    )
