"""Record what kind of shape a stored geometry is.

A stored geometry is one of five things. Its kind decides how a search may read it:

- ``boundary``: a polygon that follows a real edge (an administrative unit, for example).
- ``viewport_box``: a rectangle from a provider's bounding box or viewport.
- ``llm_box``: a rectangle that a language model estimated. It is not a source fact.
- ``caller_box``: a rectangle that a person drew in the Stylebook editor.
- ``line``: a LineString, such as a street.

Point geometries have no kind in this set. A point is neither a box nor a boundary,
so their kind stays NULL. A NULL kind on a point means "not a box".

This module is pure. It has no database access. The geocode agent, the worker, the
stylebook API, and the backfill all call the same rules, so they cannot drift.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

GEOMETRY_KIND_BOUNDARY = "boundary"
GEOMETRY_KIND_VIEWPORT_BOX = "viewport_box"
GEOMETRY_KIND_LLM_BOX = "llm_box"
GEOMETRY_KIND_CALLER_BOX = "caller_box"
GEOMETRY_KIND_LINE = "line"

GEOMETRY_KIND_VALUES: tuple[str, ...] = (
    GEOMETRY_KIND_BOUNDARY,
    GEOMETRY_KIND_VIEWPORT_BOX,
    GEOMETRY_KIND_LLM_BOX,
    GEOMETRY_KIND_CALLER_BOX,
    GEOMETRY_KIND_LINE,
)

_LINE_TYPES = frozenset({"linestring", "multilinestring"})
_POLYGON_TYPES = frozenset({"polygon", "multipolygon"})


def normalize_geometry_kind(raw: object | None) -> str | None:
    """Return a valid kind value, or None when the value is missing or unknown."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    return cleaned if cleaned in GEOMETRY_KIND_VALUES else None


def is_llm_geocoder(geocoder: str | None) -> bool:
    """True when the geocoder name marks a language-model estimate."""
    return bool(geocoder) and "llm" in str(geocoder).lower()


def is_axis_aligned_rectangle(geometry_json: Mapping[str, Any] | None) -> bool:
    """True for a single-ring Polygon whose four corners form an axis-aligned rectangle."""
    if not isinstance(geometry_json, Mapping):
        return False
    if str(geometry_json.get("type") or "").lower() != "polygon":
        return False
    rings = geometry_json.get("coordinates")
    if not isinstance(rings, Sequence) or len(rings) != 1:
        return False
    ring = rings[0]
    if not isinstance(ring, Sequence):
        return False
    corners = _open_ring_corners(ring)
    if corners is None or len(corners) != 4:
        return False
    xs = {corner[0] for corner in corners}
    ys = {corner[1] for corner in corners}
    if len(xs) != 2 or len(ys) != 2:
        return False
    # The four corners must be the four distinct corners of the box. A retraced ring
    # such as (0,0),(1,0),(0,0),(0,1) has the right extent but repeats a corner.
    box_corners = {(x, y) for x in xs for y in ys}
    if set(corners) != box_corners or len(set(corners)) != 4:
        return False
    for index, start in enumerate(corners):
        end = corners[(index + 1) % 4]
        if start[0] != end[0] and start[1] != end[1]:
            return False
    return True


def _open_ring_corners(ring: Sequence[Any]) -> list[tuple[float, float]] | None:
    """Return the ring's corners without the closing repeat, or None when malformed."""
    points: list[tuple[float, float]] = []
    for position in ring:
        if not isinstance(position, Sequence) or len(position) < 2:
            return None
        try:
            points.append((float(position[0]), float(position[1])))
        except (TypeError, ValueError):
            return None
    if len(points) > 1 and points[0] == points[-1]:
        points = points[:-1]
    return points


def same_geometry_shape(
    incoming: Mapping[str, Any] | None, stored: Mapping[str, Any] | None
) -> bool:
    """True when two GeoJSON objects have the same type and coordinates.

    A bbox, a foreign member, or key order does not change the shape, so it must not change
    the kind either. Every writer and the backfill use this rule.
    """
    if not isinstance(incoming, Mapping) or not isinstance(stored, Mapping):
        return False
    return incoming.get("type") == stored.get("type") and incoming.get("coordinates") == stored.get(
        "coordinates"
    )


def geometry_kind_for_stored(
    geocoder: str | None,
    geometry_json: Mapping[str, Any] | None,
) -> str | None:
    """Return the kind to store beside a geometry, or None for a point or no geometry.

    An LLM geocoder always labels its polygon ``llm_box``. The label is the reason the
    value is stored at all, so an estimate never reaches a place without its label.
    Other polygons are ``viewport_box`` when they are rectangles and ``boundary``
    otherwise. The caller decides ``caller_box`` for an editor path, because only the
    caller knows the input came from a person.
    """
    if not isinstance(geometry_json, Mapping):
        return None
    geometry_type = str(geometry_json.get("type") or "").lower()
    if geometry_type in _LINE_TYPES:
        return GEOMETRY_KIND_LINE
    if geometry_type not in _POLYGON_TYPES:
        return None
    if is_llm_geocoder(geocoder):
        return GEOMETRY_KIND_LLM_BOX
    if is_axis_aligned_rectangle(geometry_json):
        return GEOMETRY_KIND_VIEWPORT_BOX
    return GEOMETRY_KIND_BOUNDARY


def kind_fits_shape(kind: str | None, geometry_json: Mapping[str, Any] | None) -> bool:
    """True when ``kind`` can describe ``geometry_json``.

    A line takes only ``line``. A point takes no kind. A polygon takes ``boundary`` or
    ``llm_box``. ``viewport_box`` and ``caller_box`` need an axis-aligned rectangle: one
    ring, four distinct corners, no holes, and no MultiPolygon.
    """
    if kind is None or not isinstance(geometry_json, Mapping):
        return False
    geometry_type = str(geometry_json.get("type") or "").lower()
    if geometry_type in _LINE_TYPES:
        return kind == GEOMETRY_KIND_LINE
    if geometry_type not in _POLYGON_TYPES:
        return False
    if kind in (GEOMETRY_KIND_VIEWPORT_BOX, GEOMETRY_KIND_CALLER_BOX):
        # A box is one ring of four corners, axis-aligned, with no holes. A caller box is
        # a rectangle a person drew, so it follows the same rule as a viewport box.
        return is_axis_aligned_rectangle(geometry_json)
    return kind in (GEOMETRY_KIND_BOUNDARY, GEOMETRY_KIND_LLM_BOX)


def resolve_stored_kind(
    geocoder: str | None,
    geometry_json: Mapping[str, Any] | None,
    label: str | None = None,
) -> str | None:
    """Choose the kind to store with a geometry from a geocoder, a shape, and an optional label.

    The rules, in order:

    1. A point or missing geometry has no kind.
    2. A geometry from an LLM geocoder is always ``llm_box`` (or ``line``). Its
       provenance is known, so no incoming label may replace it.
    3. Otherwise a label is used when it fits the shape.
    4. Otherwise the kind comes from the shape alone.
    """
    derived = geometry_kind_for_stored(geocoder, geometry_json)
    if derived is None:
        return None
    if is_llm_geocoder(geocoder):
        return derived
    normalized = normalize_geometry_kind(label)
    if normalized is not None and kind_fits_shape(normalized, geometry_json):
        return normalized
    return derived
