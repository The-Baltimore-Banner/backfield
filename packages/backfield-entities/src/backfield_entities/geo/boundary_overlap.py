"""Decide containment between stored boundaries, once, when a layer is loaded.

The decision is stored in ``backfield_boundary_overlap``: one row for each pair of boundaries
that share area, with the share of each inside the other and two flags, ``a_inside_b`` and
``b_inside_a``. Search reads the flags. It does not recompute them, and it uses no distance
tolerance. ``docs/architecture/boundary-containment.md`` gives the measurements behind the
rules.

Two rules make the decision:

- **Same source and vintage.** TIGER/Line states, counties, and places come from one database
  and share their vertices. A is inside B when at least ``INSIDE_SHARE`` of A's area is inside
  B. A pair where neither share is above ``NO_OVERLAP_SHARE`` is no overlap and gets no row.
  Any other share is a real split. When the smaller shape's share falls in
  ``SUSPECT_SHARE_BANDS``, which one vintage should not produce, the pair is reported as a
  likely data problem. The larger shape's share is not checked: it is small whenever the
  smaller shape is small, such as a state's share inside one town.
- **Declared parent.** A layer from another source (a city's neighborhood map) names one
  boundary that contains all its shapes. Each shape is inside that parent and every boundary
  that contains the parent. The geometry is only a check: the load stops when a shape has less
  than ``DECLARED_PARENT_MIN_SHARE`` of its area inside the parent. No row is written between a
  shape and any other boundary, so a drawing sliver over a neighboring city makes no overlap.

Both rules stay inside what one organization can see. A layer's owner is its
``organization_id``: ``NULL`` for a shared reference layer, or one organization. Same-source
peers have the same owner. A declared parent is in a shared layer or in a layer of the same
organization, and a shared layer's declared parent is shared. So a shared boundary is never
inside an organization's boundary, and no row joins the layers of two organizations.

Two boundaries that are each inside the other are equivalent (a city that is also its county).
The parent of a boundary is the smallest boundary that contains it and is not equivalent to it.

Areas are measured on the spheroid (``geography``), so the shares do not depend on a local
projection. The functions here write in the caller's transaction and never commit.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from backfield_db.boundary_models import (
    OVERLAP_METHOD_DECLARED_PARENT,
    OVERLAP_METHOD_SAME_SOURCE,
    BackfieldBoundary,
    BackfieldBoundaryLayer,
)
from pydantic import BaseModel, Field
from sqlalchemy import bindparam, text
from sqlmodel import Session

#: A is inside B when at least this share of A's area is inside B (same source and vintage).
INSIDE_SHARE = 0.9999
#: A share at or below this is no overlap (same source and vintage).
NO_OVERLAP_SHARE = 0.0001
#: The load of a declared-parent layer stops when a shape has less of its area inside the parent.
DECLARED_PARENT_MIN_SHARE = 0.5
#: Same-source shares in these open ranges point to a data problem, such as mixed vintages.
SUSPECT_SHARE_BANDS: tuple[tuple[float, float], ...] = (
    (0.99, INSIDE_SHARE),
    (NO_OVERLAP_SHARE, 0.01),
)


class SuspectShare(BaseModel):
    """A same-source share that one vintage should not produce."""

    boundary_id: int
    other_boundary_id: int
    share: float = Field(description="Share of boundary_id's area inside other_boundary_id.")


class ShapeShare(BaseModel):
    """The share of one shape's area inside its layer's declared parent."""

    boundary_id: int
    external_id: str
    name: str
    share: float


class SameSourceReport(BaseModel):
    pairs_recorded: int
    suspect_shares: list[SuspectShare] = Field(default_factory=list)


class DeclaredParentReport(BaseModel):
    parent_boundary_id: int
    container_boundary_ids: list[int] = Field(
        description="The declared parent and every boundary that contains it."
    )
    shares: list[ShapeShare] = Field(
        default_factory=list, description="Each shape's share inside the parent, lowest first."
    )

    def lowest(self, count: int = 10) -> list[ShapeShare]:
        return self.shares[:count]


class LayerOverlapReport(BaseModel):
    layer_id: int
    same_source: SameSourceReport
    declared_parent: DeclaredParentReport | None = None
    transitive_flags_set: int
    parents_changed: int


class DeclaredParentSourceError(ValueError):
    """A layer declares a parent from its own source, vintage, and owner."""


class DeclaredParentOwnerError(ValueError):
    """A layer declares a parent that its owner cannot see, or a shared layer an owned parent."""


class DeclaredParentShareTooLowError(ValueError):
    """A shape has less than ``DECLARED_PARENT_MIN_SHARE`` of its area inside the parent."""

    def __init__(self, layer_key: str, shares: Sequence[ShapeShare]) -> None:
        self.layer_key = layer_key
        self.shares = list(shares)
        listed = ", ".join(f"{s.name} ({s.external_id}) {s.share:.1%}" for s in self.shares[:10])
        super().__init__(
            f"Layer {layer_key!r}: {len(self.shares)} shape(s) have less than "
            f"{DECLARED_PARENT_MIN_SHARE:.0%} of their area inside the declared parent: {listed}"
        )


@dataclass(frozen=True)
class PairDecision:
    """The containment decision for one same-source pair."""

    record: bool
    a_inside_b: bool
    b_inside_a: bool


def decide_same_source_pair(share_a_in_b: float, share_b_in_a: float) -> PairDecision:
    """Apply the same-source thresholds to the two shares of one pair."""
    if share_a_in_b <= NO_OVERLAP_SHARE and share_b_in_a <= NO_OVERLAP_SHARE:
        return PairDecision(record=False, a_inside_b=False, b_inside_a=False)
    return PairDecision(
        record=True,
        a_inside_b=share_a_in_b >= INSIDE_SHARE,
        b_inside_a=share_b_in_a >= INSIDE_SHARE,
    )


def is_suspect_share(share: float) -> bool:
    """True when a same-source share falls in a band that one vintage should not produce."""
    return any(low < share < high for low, high in SUSPECT_SHARE_BANDS)


def pair_suspect_share(share_a_in_b: float, share_b_in_a: float) -> tuple[str, float] | None:
    """Return ``("a", share)`` or ``("b", share)`` when the pair is suspect, else ``None``.

    The two shares have one shared area over two different areas, so the larger share belongs
    to the smaller shape. Only that share says how much of a shape crosses a line. The other is
    small whenever the smaller shape is small: Maryland has 0.06% of its area inside Aberdeen,
    which is no data problem. So only the larger share is checked against the bands.
    """
    side, share = ("a", share_a_in_b) if share_a_in_b >= share_b_in_a else ("b", share_b_in_a)
    return (side, share) if is_suspect_share(share) else None


# Shares of each pair that intersects, among the layers with the same source, vintage, and
# owner. Two organizations can load files under one source label; they are not compared.
# Polygons that only touch give an empty polygon intersection, so both shares are 0 and the
# pair is dropped.
_PAIR_SHARES_SQL = text(
    """
    WITH mine AS (
        SELECT id, geometry FROM backfield_boundary WHERE layer_id = :layer_id
    ),
    peers AS (
        SELECT b.id, b.geometry
        FROM backfield_boundary b
        JOIN backfield_boundary_layer l ON l.id = b.layer_id
        WHERE l.source = :source
          AND l.vintage_year = :vintage_year
          AND l.organization_id IS NOT DISTINCT FROM CAST(:organization_id AS integer)
    ),
    pairs AS (
        SELECT DISTINCT LEAST(m.id, p.id) AS a_id, GREATEST(m.id, p.id) AS b_id
        FROM mine m
        JOIN peers p ON p.id <> m.id AND ST_Intersects(m.geometry, p.geometry)
    ),
    measured AS (
        SELECT
            pairs.a_id,
            pairs.b_id,
            ST_Area(
                ST_CollectionExtract(ST_Intersection(a.geometry, b.geometry), 3)::geography
            ) AS shared_area,
            ST_Area(a.geometry::geography) AS area_a,
            ST_Area(b.geometry::geography) AS area_b
        FROM pairs
        JOIN backfield_boundary a ON a.id = pairs.a_id
        JOIN backfield_boundary b ON b.id = pairs.b_id
    )
    SELECT
        a_id,
        b_id,
        LEAST(shared_area / NULLIF(area_a, 0), 1.0) AS share_a_in_b,
        LEAST(shared_area / NULLIF(area_b, 0), 1.0) AS share_b_in_a
    FROM measured
    ORDER BY a_id, b_id
    """
)

# Same-source rows of the layer: every row with one of the layer's boundaries on either side.
# The same-source step recomputes all of them, against every peer.
_DELETE_SAME_SOURCE_ROWS_SQL = text(
    """
    DELETE FROM backfield_boundary_overlap o
    WHERE o.method = 'same_source'
      AND (
        o.boundary_a_id IN (SELECT id FROM backfield_boundary WHERE layer_id = :layer_id)
        OR o.boundary_b_id IN (SELECT id FROM backfield_boundary WHERE layer_id = :layer_id)
      )
    """
)

# Declared-parent rows that this layer wrote: the layer's shape is the inside side. A row where
# one of the layer's shapes is the container belongs to another layer that declared it as a
# parent, and stays.
_DELETE_DECLARED_ROWS_SQL = text(
    """
    DELETE FROM backfield_boundary_overlap o
    WHERE o.method = 'declared_parent'
      AND (
        (o.a_inside_b AND o.boundary_a_id IN (
            SELECT id FROM backfield_boundary WHERE layer_id = :layer_id))
        OR (o.b_inside_a AND o.boundary_b_id IN (
            SELECT id FROM backfield_boundary WHERE layer_id = :layer_id))
      )
    """
)

_UPSERT_COLUMNS = """
    INSERT INTO backfield_boundary_overlap (
        boundary_a_id, boundary_b_id, share_a_in_b, share_b_in_a, a_inside_b, b_inside_a, method
    )
    VALUES (:a_id, :b_id, :share_a_in_b, :share_b_in_a, :a_inside_b, :b_inside_a, :method)
    ON CONFLICT (boundary_a_id, boundary_b_id) DO UPDATE SET
        share_a_in_b = EXCLUDED.share_a_in_b,
        share_b_in_a = EXCLUDED.share_b_in_a,
        a_inside_b = EXCLUDED.a_inside_b,
        b_inside_a = EXCLUDED.b_inside_a,
        method = EXCLUDED.method,
        computed_at = now()
"""

# A declaration is an approval, so a declared-parent row replaces any row for the same pair.
_UPSERT_DECLARED_SQL = text(_UPSERT_COLUMNS)

# A share comparison never replaces a declared-parent row for the same pair.
_UPSERT_SAME_SOURCE_SQL = text(
    _UPSERT_COLUMNS + "    WHERE backfield_boundary_overlap.method = 'same_source'\n"
)

# Containment is transitive: when A is inside B and B is inside C, set A inside C. Each run
# extends chains by one step, so the caller repeats it until no row changes. Only rows that
# touch the listed boundaries are updated.
_TRANSITIVE_A_IN_B_SQL = text(
    """
    WITH edges AS (
        SELECT boundary_a_id AS child_id, boundary_b_id AS container_id
        FROM backfield_boundary_overlap WHERE a_inside_b
        UNION
        SELECT boundary_b_id, boundary_a_id FROM backfield_boundary_overlap WHERE b_inside_a
    )
    UPDATE backfield_boundary_overlap o
    SET a_inside_b = TRUE, computed_at = now()
    WHERE NOT o.a_inside_b
      AND (o.boundary_a_id IN :boundary_ids OR o.boundary_b_id IN :boundary_ids)
      AND EXISTS (
        SELECT 1 FROM edges first_step
        JOIN edges second_step ON second_step.child_id = first_step.container_id
        WHERE first_step.child_id = o.boundary_a_id
          AND second_step.container_id = o.boundary_b_id
      )
    """
).bindparams(bindparam("boundary_ids", expanding=True))

_TRANSITIVE_B_IN_A_SQL = text(
    """
    WITH edges AS (
        SELECT boundary_a_id AS child_id, boundary_b_id AS container_id
        FROM backfield_boundary_overlap WHERE a_inside_b
        UNION
        SELECT boundary_b_id, boundary_a_id FROM backfield_boundary_overlap WHERE b_inside_a
    )
    UPDATE backfield_boundary_overlap o
    SET b_inside_a = TRUE, computed_at = now()
    WHERE NOT o.b_inside_a
      AND (o.boundary_a_id IN :boundary_ids OR o.boundary_b_id IN :boundary_ids)
      AND EXISTS (
        SELECT 1 FROM edges first_step
        JOIN edges second_step ON second_step.child_id = first_step.container_id
        WHERE first_step.child_id = o.boundary_b_id
          AND second_step.container_id = o.boundary_a_id
      )
    """
).bindparams(bindparam("boundary_ids", expanding=True))

#: Upper bound on transitive passes. A chain of boundaries is a few levels deep.
_MAX_TRANSITIVE_PASSES = 20

# Every boundary that contains the start boundary, following stored inside flags. UNION
# (not UNION ALL) stops the walk at equivalent pairs, which point at each other.
_CONTAINERS_SQL = text(
    """
    WITH RECURSIVE containers(id) AS (
        SELECT CAST(:start_id AS integer)
        UNION
        SELECT CASE WHEN o.boundary_a_id = c.id THEN o.boundary_b_id ELSE o.boundary_a_id END
        FROM containers c
        JOIN backfield_boundary_overlap o
          ON (o.boundary_a_id = c.id AND o.a_inside_b)
          OR (o.boundary_b_id = c.id AND o.b_inside_a)
    )
    SELECT id FROM containers ORDER BY id
    """
)

_SHAPE_SHARES_SQL = text(
    """
    SELECT
        s.id AS shape_id,
        c.id AS container_id,
        s.external_id,
        s.name,
        LEAST(
            ST_Area(ST_CollectionExtract(ST_Intersection(s.geometry, c.geometry), 3)::geography)
            / NULLIF(ST_Area(s.geometry::geography), 0),
            1.0
        ) AS share_shape_in_container,
        LEAST(
            ST_Area(ST_CollectionExtract(ST_Intersection(s.geometry, c.geometry), 3)::geography)
            / NULLIF(ST_Area(c.geometry::geography), 0),
            1.0
        ) AS share_container_in_shape
    FROM backfield_boundary s
    JOIN backfield_boundary c ON c.id IN :container_ids
    WHERE s.layer_id = :layer_id
    ORDER BY s.id, c.id
    """
).bindparams(bindparam("container_ids", expanding=True))

# For each listed boundary: the smallest boundary that contains it and is not equivalent.
# Only the containers of the listed boundaries are measured: an area on the spheroid of a
# detailed state outline takes seconds, so measuring every container in the store does not
# scale.
_ASSIGN_PARENTS_SQL = text(
    """
    WITH containers AS (
        SELECT boundary_a_id AS child_id, boundary_b_id AS container_id
        FROM backfield_boundary_overlap
        WHERE a_inside_b AND NOT b_inside_a AND boundary_a_id IN :boundary_ids
        UNION
        SELECT boundary_b_id, boundary_a_id
        FROM backfield_boundary_overlap
        WHERE b_inside_a AND NOT a_inside_b AND boundary_b_id IN :boundary_ids
    ),
    container_area AS (
        SELECT b.id, ST_Area(b.geometry::geography) AS area
        FROM backfield_boundary b
        WHERE b.id IN (SELECT container_id FROM containers)
    ),
    smallest AS (
        SELECT DISTINCT ON (c.child_id) c.child_id, c.container_id
        FROM containers c
        JOIN container_area a ON a.id = c.container_id
        ORDER BY c.child_id, a.area, c.container_id
    ),
    wanted AS (
        SELECT b.id, s.container_id
        FROM backfield_boundary b
        LEFT JOIN smallest s ON s.child_id = b.id
        WHERE b.id IN :boundary_ids
    )
    UPDATE backfield_boundary t
    SET parent_boundary_id = wanted.container_id
    FROM wanted
    WHERE t.id = wanted.id
      AND t.parent_boundary_id IS DISTINCT FROM wanted.container_id
    """
).bindparams(bindparam("boundary_ids", expanding=True))

_AFFECTED_BOUNDARIES_SQL = text(
    """
    SELECT id FROM backfield_boundary WHERE layer_id = :layer_id
    UNION
    SELECT o.boundary_b_id
    FROM backfield_boundary_overlap o
    JOIN backfield_boundary b ON b.id = o.boundary_a_id
    WHERE b.layer_id = :layer_id
    UNION
    SELECT o.boundary_a_id
    FROM backfield_boundary_overlap o
    JOIN backfield_boundary b ON b.id = o.boundary_b_id
    WHERE b.layer_id = :layer_id
    """
)


def _load_layer(session: Session, layer_id: int) -> BackfieldBoundaryLayer:
    layer = session.get(BackfieldBoundaryLayer, layer_id)
    if layer is None:
        raise ValueError(f"No boundary layer with id {layer_id}")
    return layer


def _upsert(
    session: Session,
    *,
    first_id: int,
    second_id: int,
    share_first_in_second: float,
    share_second_in_first: float,
    first_inside_second: bool,
    second_inside_first: bool,
    method: str,
) -> bool:
    """Write one overlap row, putting the lower boundary id in the ``a`` columns.

    Returns False when a same-source row was not written because a declared-parent row
    already holds the pair.
    """
    if first_id < second_id:
        a_id, b_id = first_id, second_id
        share_a, share_b = share_first_in_second, share_second_in_first
        a_inside, b_inside = first_inside_second, second_inside_first
    else:
        a_id, b_id = second_id, first_id
        share_a, share_b = share_second_in_first, share_first_in_second
        a_inside, b_inside = second_inside_first, first_inside_second
    statement = (
        _UPSERT_DECLARED_SQL
        if method == OVERLAP_METHOD_DECLARED_PARENT
        else _UPSERT_SAME_SOURCE_SQL
    )
    result = session.execute(
        statement,
        {
            "a_id": a_id,
            "b_id": b_id,
            "share_a_in_b": share_a,
            "share_b_in_a": share_b,
            "a_inside_b": a_inside,
            "b_inside_a": b_inside,
            "method": method,
        },
    )
    return bool(result.rowcount)


def _record_same_source_overlaps(
    session: Session, layer: BackfieldBoundaryLayer
) -> SameSourceReport:
    assert layer.id is not None
    rows = session.execute(
        _PAIR_SHARES_SQL,
        {
            "layer_id": layer.id,
            "source": layer.source,
            "vintage_year": layer.vintage_year,
            "organization_id": layer.organization_id,
        },
    ).all()
    session.execute(_DELETE_SAME_SOURCE_ROWS_SQL, {"layer_id": layer.id})
    report = SameSourceReport(pairs_recorded=0)
    for row in rows:
        share_a = float(row.share_a_in_b or 0.0)
        share_b = float(row.share_b_in_a or 0.0)
        decision = decide_same_source_pair(share_a, share_b)
        if not decision.record:
            continue
        suspect = pair_suspect_share(share_a, share_b)
        if suspect is not None:
            side, share = suspect
            boundary_id, other_id = (row.a_id, row.b_id) if side == "a" else (row.b_id, row.a_id)
            report.suspect_shares.append(
                SuspectShare(boundary_id=boundary_id, other_boundary_id=other_id, share=share)
            )
        written = _upsert(
            session,
            first_id=row.a_id,
            second_id=row.b_id,
            share_first_in_second=share_a,
            share_second_in_first=share_b,
            first_inside_second=decision.a_inside_b,
            second_inside_first=decision.b_inside_a,
            method=OVERLAP_METHOD_SAME_SOURCE,
        )
        if written:
            report.pairs_recorded += 1
    return report


def _container_ids(session: Session, start_id: int, exclude_layer_id: int) -> list[int]:
    ids = [int(row.id) for row in session.execute(_CONTAINERS_SQL, {"start_id": start_id})]
    layer_ids = set(
        session.execute(
            text("SELECT id FROM backfield_boundary WHERE layer_id = :layer_id"),
            {"layer_id": exclude_layer_id},
        ).scalars()
    )
    return [boundary_id for boundary_id in ids if boundary_id not in layer_ids]


def _record_declared_parent_overlaps(
    session: Session, layer: BackfieldBoundaryLayer
) -> DeclaredParentReport:
    """Check the shares inside the declared parent, then write rows to it and its containers.

    Raises ``DeclaredParentShareTooLowError`` before any write when a shape is mostly outside.
    """
    assert layer.id is not None and layer.declared_parent_boundary_id is not None
    parent_id = layer.declared_parent_boundary_id
    container_ids = _container_ids(session, parent_id, exclude_layer_id=layer.id)
    rows = session.execute(
        _SHAPE_SHARES_SQL, {"layer_id": layer.id, "container_ids": container_ids}
    ).all()

    parent_shares = sorted(
        (
            ShapeShare(
                boundary_id=row.shape_id,
                external_id=row.external_id,
                name=row.name,
                share=float(row.share_shape_in_container or 0.0),
            )
            for row in rows
            if row.container_id == parent_id
        ),
        key=lambda share: (share.share, share.boundary_id),
    )
    too_low = [share for share in parent_shares if share.share < DECLARED_PARENT_MIN_SHARE]
    if too_low:
        raise DeclaredParentShareTooLowError(layer.key, too_low)

    session.execute(_DELETE_DECLARED_ROWS_SQL, {"layer_id": layer.id})
    for row in rows:
        _upsert(
            session,
            first_id=row.shape_id,
            second_id=row.container_id,
            share_first_in_second=float(row.share_shape_in_container or 0.0),
            share_second_in_first=float(row.share_container_in_shape or 0.0),
            first_inside_second=True,
            second_inside_first=False,
            method=OVERLAP_METHOD_DECLARED_PARENT,
        )
    return DeclaredParentReport(
        parent_boundary_id=parent_id,
        container_boundary_ids=container_ids,
        shares=parent_shares,
    )


def _check_declared_parent(session: Session, layer: BackfieldBoundaryLayer) -> None:
    """Refuse a declared parent that the owner cannot see, or one from the layer's own peers.

    The parent must be in a shared layer or in a layer of the same organization. A shared
    layer's parent must be shared, so that a shared boundary is never inside an organization's
    boundary.

    Shapes with one source, vintage, and owner are compared by share of area, so a declaration
    there would contradict the share rule. Such a layer needs no declaration. A layer of another
    owner with the same source label is not a peer, and can declare a parent.
    """
    parent = session.get(BackfieldBoundary, layer.declared_parent_boundary_id)
    if parent is None:
        raise ValueError(f"Layer {layer.key!r}: the declared parent does not exist")
    parent_layer = _load_layer(session, parent.layer_id)
    if parent_layer.organization_id is not None and (
        parent_layer.organization_id != layer.organization_id
    ):
        raise DeclaredParentOwnerError(
            f"Layer {layer.key!r} (owner {layer.organization_id or 'shared'}) declares a parent in "
            f"layer {parent_layer.key!r}, which belongs to organization "
            f"{parent_layer.organization_id}. A declared parent must be in a shared layer or in a "
            "layer of the same organization, and a shared layer's parent must be shared."
        )
    if (parent_layer.source, parent_layer.vintage_year, parent_layer.organization_id) == (
        layer.source,
        layer.vintage_year,
        layer.organization_id,
    ):
        raise DeclaredParentSourceError(
            f"Layer {layer.key!r} declares a parent from its own source, vintage, and owner "
            f"({layer.source!r}, {layer.vintage_year}). Same-source shapes are compared by "
            "share of area; remove the declaration."
        )


def apply_transitive_containment(session: Session, boundary_ids: Iterable[int]) -> int:
    """Set the inside flags that follow from chains of stored inside flags.

    Returns the number of flags set.
    """
    ids = sorted({int(boundary_id) for boundary_id in boundary_ids})
    if not ids:
        return 0
    total = 0
    for _ in range(_MAX_TRANSITIVE_PASSES):
        changed = 0
        for statement in (_TRANSITIVE_A_IN_B_SQL, _TRANSITIVE_B_IN_A_SQL):
            changed += int(session.execute(statement, {"boundary_ids": ids}).rowcount or 0)
        total += changed
        if changed == 0:
            return total
    raise RuntimeError("Transitive containment did not settle; check for a malformed chain")


def assign_parents(session: Session, boundary_ids: Iterable[int]) -> int:
    """Set ``parent_boundary_id`` for the listed boundaries from the stored overlap flags.

    Returns the number of boundaries whose parent changed.
    """
    ids = sorted({int(boundary_id) for boundary_id in boundary_ids})
    if not ids:
        return 0
    result = session.execute(_ASSIGN_PARENTS_SQL, {"boundary_ids": ids})
    return int(result.rowcount or 0)


def record_layer_overlaps(session: Session, layer_id: int) -> LayerOverlapReport:
    """Record the overlaps of one loaded layer and update the affected parents.

    Run it after the layer's boundaries are inserted and after the layers it depends on (the
    declared parent's layer and its containers) have their own overlaps. It can run again: the
    layer's rows are replaced.

    A declared-parent layer copies the containers of its parent when it runs. After a layer on
    that chain is reloaded with different shapes, run the declared-parent layers below it again.

    It writes in the caller's transaction and does not commit. On
    ``DeclaredParentShareTooLowError``, ``DeclaredParentSourceError``, or
    ``DeclaredParentOwnerError`` it has written nothing,
    and the caller should roll back the inserted shapes.
    """
    layer = _load_layer(session, layer_id)
    declared: DeclaredParentReport | None = None
    if layer.declared_parent_boundary_id is not None:
        # The checks come first so that a stopped load writes no overlap row at all.
        _check_declared_parent(session, layer)
        declared = _record_declared_parent_overlaps(session, layer)
    same_source = _record_same_source_overlaps(session, layer)
    affected = [
        int(row.id) for row in session.execute(_AFFECTED_BOUNDARIES_SQL, {"layer_id": layer_id})
    ]
    transitive_flags_set = apply_transitive_containment(session, affected)
    parents_changed = assign_parents(session, affected)
    return LayerOverlapReport(
        layer_id=layer_id,
        same_source=same_source,
        declared_parent=declared,
        transitive_flags_set=transitive_flags_set,
        parents_changed=parents_changed,
    )
