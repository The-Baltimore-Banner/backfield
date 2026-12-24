"""Tell a real outline from a stored rectangle, and measure how far a point is from an outline.

An outline and a provider's bounding box are both stored as polygons. ``geometry_kind`` does not
separate them safely: it is NULL on older rows, and ``boundary`` is allowed on a rectangle. So the
shape decides, with one rule for Python and one for PostGIS that must agree.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from itertools import pairwise
from typing import Any

from backfield_entities.canonical.jurisdiction import haversine_km
from backfield_entities.geo.geometry_kind import is_axis_aligned_rectangle


def is_real_outline(geometry_json: Mapping[str, Any]) -> bool:
    """True for a Polygon or MultiPolygon that is not a plain rectangle.

    A MultiPolygon always counts, even with one rectangular part: a bounding box is stored as a
    Polygon, and a copy of a stored boundary is a MultiPolygon.
    """
    geometry_type = str(geometry_json.get("type") or "").lower()
    return geometry_type == "multipolygon" or (
        geometry_type == "polygon" and not is_axis_aligned_rectangle(geometry_json)
    )


def real_outline_sql(column: str) -> str:
    """The rule of :func:`is_real_outline` as a PostGIS expression over a geometry column.

    ``ST_Equals`` with the envelope is not the same rule: it also accepts a rectangle with an
    extra point on an edge. ``ST_Normalize`` removes only the start point and the direction.
    """
    return f"""CASE GeometryType({column})
            WHEN 'MULTIPOLYGON' THEN TRUE
            WHEN 'POLYGON' THEN NOT (
                ST_NPoints({column}) = 5
                AND ST_OrderingEquals(
                    ST_Normalize({column}), ST_Normalize(ST_Envelope({column}))
                )
            )
            ELSE FALSE
        END"""


def _rings(geometry_json: Mapping[str, Any]) -> Iterator[list[tuple[float, float]]]:
    coordinates = geometry_json["coordinates"]
    is_multi = str(geometry_json["type"]).lower() == "multipolygon"
    for polygon in coordinates if is_multi else [coordinates]:
        for ring in polygon:
            points = [(float(p[0]), float(p[1])) for p in ring]
            if points[0] != points[-1]:
                points.append(points[0])
            yield points


def _wrap_degrees(delta: float) -> float:
    return (delta + 180.0) % 360.0 - 180.0


def outline_distance_km(lon: float, lat: float, geometry_json: Mapping[str, Any]) -> float:
    """Distance (km) from a point to a Polygon or MultiPolygon. It is 0 inside and on the edge.

    A point in a hole is outside. The nearest point of each edge is found on a flat map centered
    on the query point, and the distance to it is then measured on the sphere, so the flat map
    adds very little error. Edges are straight in longitude and latitude, as GeoJSON defines them.
    PostGIS ``geography`` draws them as great circles, which matters only for very long edges.
    """
    inside = False
    nearest = math.inf
    lon_scale = math.cos(math.radians(lat))
    for ring in _rings(geometry_json):
        for (lon1, lat1), (lon2, lat2) in pairwise(ring):
            if (lat1 > lat) != (lat2 > lat) and (
                lon < lon1 + (lat - lat1) * (lon2 - lon1) / (lat2 - lat1)
            ):
                # Every ring counts, so a hole turns "inside" off again.
                inside = not inside
            # Wrap the start, then step to the end, so an edge never jumps across the map.
            x1 = _wrap_degrees(lon1 - lon)
            y1 = lat1 - lat
            step_x = _wrap_degrees(lon2 - lon1)
            step_y = lat2 - lat1
            flat_dx = step_x * lon_scale
            length_squared = flat_dx * flat_dx + step_y * step_y
            along = 0.0
            if length_squared > 0:
                along = -(x1 * lon_scale * flat_dx + y1 * step_y) / length_squared
                along = min(1.0, max(0.0, along))
            nearest = min(
                nearest,
                haversine_km(lon, lat, lon + x1 + along * step_x, lat1 + along * step_y),
            )
    return 0.0 if inside else nearest
