"""Decide whether a location is inside one stored boundary, partly inside it, or neither.

Every search by a stored boundary uses the one predicate in this module. It has no distance
tolerance. ``docs/architecture/boundary-containment.md`` gives the measurements behind the
rules, which depend on what the location is:

- **Linked to a stored boundary** (``boundary_id`` is set). The overlap table decides, and the
  location's own geometry is not read. The location is contained when it names the search
  boundary itself or when the table records its boundary as inside. It is partial, with the
  table's share, when the table records only an overlap. With no overlap row there is no match,
  even where the shapes touch or cross on a map: two maps of one line leave slivers, and the
  loader has already decided that they mean nothing.
- **Point.** Contained when the stored polygon covers it. A point is never partial.
- **Line.** Contained when the whole line is covered. Otherwise partial, with the share of its
  length that is inside.
- **Any other shape.** This is a box in practice (``viewport_box``, ``llm_box``,
  ``caller_box``, or a polygon with no kind). A box is larger than the place it stands for, so
  a covered box means that the place is covered too. A box that only overlaps is partial and
  approximate. It has no share, because the box's share is not the place's share. A polygon
  that is labeled ``boundary`` but names no stored boundary follows the same rule: its source
  is not known, so a share of it would claim more than the data supports.

The predicate needs PostGIS. ``require_search_boundary`` refuses another database, because an
empty result there would look like an answer.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from backfield_db import BackfieldProject
from backfield_db.boundary_models import BackfieldBoundary, BackfieldBoundaryLayer
from backfield_entities.geo.boundary_layers import layer_visible_to
from sqlmodel import Session, col, select


class BoundaryMatchClass(StrEnum):
    contained = "contained"
    partial = "partial"


@dataclass(frozen=True)
class BoundaryMatch:
    """How one location relates to the search boundary.

    ``share`` is the part of the location that is inside: of its area for a linked boundary, of
    its length for a line. It is set only on a partial match that is not ``approximate``.
    """

    match_class: BoundaryMatchClass
    share: float | None = None
    approximate: bool = False

    @property
    def is_contained(self) -> bool:
        return self.match_class is BoundaryMatchClass.contained


class SearchBoundaryNotFoundError(LookupError):
    """No boundary with this id exists in a layer that the project's organization can see."""

    def __init__(self, boundary_id: int) -> None:
        self.boundary_id = boundary_id
        super().__init__(f"Boundary {boundary_id} was not found.")


class BoundarySearchUnsupportedError(RuntimeError):
    """The database is not PostgreSQL, so the stored polygons cannot be searched."""


def require_search_boundary(session: Session, *, project_id: int, boundary_id: int) -> None:
    """Raise unless the project's organization can search ``boundary_id``.

    A boundary in another organization's layer gives the same error as one that does not exist,
    so the error does not reveal it.
    """
    if session.get_bind().dialect.name != "postgresql":
        raise BoundarySearchUnsupportedError("A search by stored boundary needs PostgreSQL.")
    organization_id = session.exec(
        select(BackfieldProject.organization_id).where(BackfieldProject.id == project_id)
    ).first()
    if organization_id is None:
        raise SearchBoundaryNotFoundError(boundary_id)
    found = session.exec(
        select(BackfieldBoundary.id)
        .join(BackfieldBoundaryLayer, col(BackfieldBoundaryLayer.id) == BackfieldBoundary.layer_id)
        .where(BackfieldBoundary.id == boundary_id, layer_visible_to(int(organization_id)))
    ).first()
    if found is None:
        raise SearchBoundaryNotFoundError(boundary_id)


#: The search boundary, for the ``WITH`` clause of a query that uses ``boundary_match_join``.
SEARCH_BOUNDARY_CTE = """
    search_boundary AS (
        SELECT id, geometry FROM backfield_boundary WHERE id = :search_boundary_id
    )
"""

# Notes on the SQL below:
# - The overlap table holds each pair once, with the lower id first, and has no row for a
#   boundary with itself. So the link is compared with the search boundary before the table.
# - Inside comes from the stored flag, never from the share. A neighborhood can be inside its
#   declared parent with 98.6% of its area.
# - The comparisons use geometry, not geography, so a polygon's edges are the straight lines
#   between its stored vertices. Only lengths use geography, to be in meters.
# - An invalid stored shape is repaired for the comparison, because PostGIS can raise on it and
#   one bad row would then fail the whole search.
# - Two shapes that intersect but do not touch share interior points. A box that only shares an
#   edge with the search boundary is outside it.
_MATCH_JOIN = """
    CROSS JOIN search_boundary sb
    LEFT JOIN backfield_boundary_overlap ov
        ON {loc}.boundary_id IS NOT NULL
       AND ov.boundary_a_id = LEAST({loc}.boundary_id, sb.id)
       AND ov.boundary_b_id = GREATEST({loc}.boundary_id, sb.id)
    CROSS JOIN LATERAL (
        SELECT CASE
            WHEN {loc}.boundary_id IS NOT NULL OR {loc}.geometry IS NULL THEN NULL
            WHEN NOT ({loc}.geometry && sb.geometry) THEN NULL
            WHEN ST_IsValid({loc}.geometry) THEN {loc}.geometry
            ELSE ST_MakeValid({loc}.geometry)
        END AS geometry,
        ST_Dimension({loc}.geometry) AS dimension
    ) shape
    CROSS JOIN LATERAL (
        SELECT CASE
            WHEN {loc}.boundary_id = sb.id THEN 'contained'
            WHEN {loc}.boundary_id IS NOT NULL THEN CASE
                WHEN ov.boundary_a_id IS NULL THEN NULL
                WHEN ov.boundary_a_id = {loc}.boundary_id AND ov.a_inside_b THEN 'contained'
                WHEN ov.boundary_b_id = {loc}.boundary_id AND ov.b_inside_a THEN 'contained'
                ELSE 'partial'
            END
            WHEN shape.geometry IS NULL THEN NULL
            WHEN ST_CoveredBy(shape.geometry, sb.geometry) THEN 'contained'
            WHEN shape.dimension = 0 THEN NULL
            WHEN ST_Intersects(shape.geometry, sb.geometry)
                 AND NOT ST_Touches(shape.geometry, sb.geometry) THEN 'partial'
            ELSE NULL
        END AS match_class
    ) verdict
    CROSS JOIN LATERAL (
        SELECT CASE
            WHEN verdict.match_class IS DISTINCT FROM 'partial' THEN NULL
            WHEN {loc}.boundary_id IS NOT NULL THEN CASE
                WHEN ov.boundary_a_id = {loc}.boundary_id THEN ov.share_a_in_b
                ELSE ov.share_b_in_a
            END
            WHEN shape.dimension = 1 THEN LEAST(
                ST_Length(
                    ST_CollectionExtract(
                        ST_Intersection(shape.geometry, sb.geometry), 2
                    )::geography
                ) / NULLIF(ST_Length(shape.geometry::geography), 0),
                1.0
            )
        END AS share
    ) measured
"""

#: The columns that ``boundary_match_from_row`` reads.
BOUNDARY_MATCH_COLUMNS = "verdict.match_class AS match_class, measured.share AS match_share"

#: Keeps only the locations that match. Add it to the ``WHERE`` clause.
BOUNDARY_MATCH_FILTER = "verdict.match_class IS NOT NULL"


def boundary_match_join(location_alias: str) -> str:
    """The joins that classify each row of ``location_alias`` against ``search_boundary``.

    ``location_alias`` is a table alias in the caller's SQL, never input from a request. The
    table needs the columns ``boundary_id`` and ``geometry``.
    """
    if not location_alias.isidentifier():
        raise ValueError(f"Not a table alias: {location_alias!r}")
    return _MATCH_JOIN.format(loc=location_alias)


def boundary_match_from_row(match_class: str, share: float | None) -> BoundaryMatch:
    """Build the match from the columns in ``BOUNDARY_MATCH_COLUMNS``."""
    kind = BoundaryMatchClass(match_class)
    if kind is BoundaryMatchClass.contained:
        return BoundaryMatch(kind)
    if share is None:
        return BoundaryMatch(kind, approximate=True)
    return BoundaryMatch(kind, share=float(share))


def best_boundary_match(matches: Iterable[BoundaryMatch]) -> BoundaryMatch:
    """The strongest of several matches: contained, then the highest share, then approximate."""
    return max(
        matches,
        key=lambda match: (match.is_contained, not match.approximate, match.share or 0.0),
    )
