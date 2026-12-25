"""Tests for native H3 index derivation from GeoJSON geometry."""

from __future__ import annotations

from typing import Any

import pytest
from backfield_entities.geo.h3_index import (
    POINT_H3_RESOLUTION,
    H3IndexResult,
    _representative_lat_lon,
    derive_h3_index,
)
from h3 import latlng_to_cell
from shapely.geometry import Point, shape

CHICAGO_POINT = {"type": "Point", "coordinates": [-87.6298, 41.8781]}


def test_derive_h3_index_returns_none_for_missing_geometry() -> None:
    assert derive_h3_index(None) is None
    assert derive_h3_index({}) is None


def test_derive_h3_index_uses_block_resolution_for_points() -> None:
    result = derive_h3_index(CHICAGO_POINT)
    assert result is not None
    assert result.h3_resolution == POINT_H3_RESOLUTION
    assert isinstance(result.h3_cell, str)
    assert len(result.h3_cell) > 0


def test_derive_h3_index_uses_coarser_resolution_for_large_polygons() -> None:
    city_bbox = {
        "type": "Polygon",
        "coordinates": [
            [
                [-87.9, 41.6],
                [-87.5, 41.6],
                [-87.5, 42.0],
                [-87.9, 42.0],
                [-87.9, 41.6],
            ]
        ],
    }
    result = derive_h3_index(city_bbox)
    assert result is not None
    assert result.h3_resolution < POINT_H3_RESOLUTION


def test_derive_h3_index_supports_bbox_style_polygon_coordinates() -> None:
    bbox_polygon = {
        "type": "Polygon",
        "coordinates": [-87.9, 41.6, -87.5, 42.0],
    }
    result = derive_h3_index(bbox_polygon)
    assert result is not None
    assert result.h3_resolution < POINT_H3_RESOLUTION


def test_derive_h3_index_parent_cells_are_derivable() -> None:
    h3 = pytest.importorskip("h3")
    result = derive_h3_index(CHICAGO_POINT)
    assert result is not None
    parent = h3.cell_to_parent(result.h3_cell, result.h3_resolution - 1)
    assert isinstance(parent, str)
    assert parent != result.h3_cell


# One degree on each side, so every shape has the same bounding box and the same box center.
_WEST, _SOUTH, _EAST, _NORTH = -77.0, 39.0, -76.0, 40.0
_BOX_RING = [[_WEST, _SOUTH], [_EAST, _SOUTH], [_EAST, _NORTH], [_WEST, _NORTH], [_WEST, _SOUTH]]
_BOX_CENTER_CELL = "842aac7ffffffff"


def _strip(west: float, east: float) -> list[list[list[float]]]:
    return [[[west, _SOUTH], [east, _SOUTH], [east, _NORTH], [west, _NORTH], [west, _SOUTH]]]


# Open on the east side. The box center and the centroid are in the opening.
_CRESCENT = {
    "type": "Polygon",
    "coordinates": [
        [
            [_WEST, _SOUTH],
            [_EAST, _SOUTH],
            [_EAST, 39.2],
            [-76.8, 39.2],
            [-76.8, 39.8],
            [_EAST, 39.8],
            [_EAST, _NORTH],
            [_WEST, _NORTH],
            [_WEST, _SOUTH],
        ]
    ],
}
# The box center and the centroid are in the hole.
_RING_AROUND_A_CITY = {
    "type": "Polygon",
    "coordinates": [
        _BOX_RING,
        [[-76.8, 39.2], [-76.8, 39.8], [-76.2, 39.8], [-76.2, 39.2], [-76.8, 39.2]],
    ],
}
# The box center and the centroid are in the water between the two parts.
_TWO_ISLANDS = {"type": "MultiPolygon", "coordinates": [_strip(-77.0, -76.8), _strip(-76.2, -76.0)]}
# The centroid is inside, and the box center is not in the same cell.
_L_SHAPE = {
    "type": "Polygon",
    "coordinates": [
        [
            [_WEST, _SOUTH],
            [_EAST, _SOUTH],
            [_EAST, 39.6],
            [-76.4, 39.6],
            [-76.4, _NORTH],
            [_WEST, _NORTH],
            [_WEST, _SOUTH],
        ]
    ],
}


@pytest.mark.parametrize("outline", [_CRESCENT, _RING_AROUND_A_CITY, _TWO_ISLANDS, _L_SHAPE])
def test_an_outline_gets_the_cell_of_a_point_inside_it(outline: dict[str, Any]) -> None:
    lat_lon = _representative_lat_lon(outline)
    assert lat_lon is not None
    lat, lon = lat_lon
    assert shape(outline).contains(Point(lon, lat))

    result = derive_h3_index(outline)
    assert result is not None
    assert result.h3_cell == latlng_to_cell(lat, lon, 4)
    assert result.h3_cell != _BOX_CENTER_CELL
    # The size of the box still sets the resolution: the zoom levels that show a place stay.
    assert result.h3_resolution == 4


def test_the_centroid_is_used_when_it_is_inside() -> None:
    centroid = shape(_L_SHAPE).centroid
    assert _representative_lat_lon(_L_SHAPE) == (centroid.y, centroid.x)


@pytest.mark.parametrize(
    ("geometry", "cell", "resolution"),
    [
        (CHICAGO_POINT, "8b2664c1a8c3fff", 11),
        ({"type": "Polygon", "coordinates": [_BOX_RING]}, _BOX_CENTER_CELL, 4),
        ({"type": "Polygon", "coordinates": [-87.9, 41.6, -87.5, 42.0]}, "852664cffffffff", 5),
        ({"type": "LineString", "coordinates": _CRESCENT["coordinates"][0]}, _BOX_CENTER_CELL, 4),
        ({"type": "MultiLineString", "coordinates": _CRESCENT["coordinates"]}, _BOX_CENTER_CELL, 4),
        # Not usable outlines: a ring that crosses itself, two points, and a text coordinate.
        (
            {
                "type": "Polygon",
                "coordinates": [
                    [_BOX_RING[0], [-76.8, _NORTH], [_WEST, _NORTH], [_EAST, _SOUTH], _BOX_RING[0]]
                ],
            },
            _BOX_CENTER_CELL,
            4,
        ),
        (
            {"type": "Polygon", "coordinates": [[[_WEST, _SOUTH], [_EAST, _NORTH]]]},
            _BOX_CENTER_CELL,
            4,
        ),
        (
            {"type": "Polygon", "coordinates": [[*_BOX_RING[:2], ["x", 39.6], *_BOX_RING[2:]]]},
            _BOX_CENTER_CELL,
            4,
        ),
    ],
    ids=["point", "box", "flat box", "line", "lines", "crossed", "two points", "text"],
)
def test_everything_that_is_not_an_outline_keeps_the_box_center(
    geometry: dict[str, Any], cell: str, resolution: int
) -> None:
    # The cells are the output of the code before outlines had a rule of their own.
    assert derive_h3_index(geometry) == H3IndexResult(h3_cell=cell, h3_resolution=resolution)


def test_a_box_keeps_its_exact_center() -> None:
    # The computed centroid of this box differs from its center in the last digit, so a box on
    # the edge of a cell could move.
    west, south, east, north = -113.2818, 44.491, -112.518, 44.7461
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    center = ((south + north) / 2, (west + east) / 2)
    centroid = shape({"type": "Polygon", "coordinates": [ring]}).centroid
    assert (centroid.y, centroid.x) != center
    assert _representative_lat_lon({"type": "Polygon", "coordinates": [ring]}) == center


@pytest.mark.parametrize("coordinates", [None, "text", {"a": 1}, [None], [[]], [[[None, 39.0]]]])
def test_unreadable_coordinates_give_no_cell(coordinates: object) -> None:
    for kind in ("Polygon", "MultiPolygon"):
        assert derive_h3_index({"type": kind, "coordinates": coordinates}) is None
