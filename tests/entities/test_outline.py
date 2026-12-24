"""The distance from a point to a Polygon or MultiPolygon, with no database."""

from __future__ import annotations

import pytest
from backfield_entities.canonical.jurisdiction import haversine_km
from backfield_entities.geo.outline import outline_distance_km


def _box(west: float, south: float, east: float, north: float) -> list[list[float]]:
    return [[west, south], [east, south], [east, north], [west, north], [west, south]]


def _polygon(*rings: list[list[float]]) -> dict:
    return {"type": "Polygon", "coordinates": list(rings)}


def test_distance_is_zero_inside_and_on_the_edge() -> None:
    triangle = _polygon([[0, 0], [10, 0], [0, 10], [0, 0]])
    assert outline_distance_km(2, 2, triangle) == 0
    assert outline_distance_km(0, 0, triangle) == 0
    assert outline_distance_km(5, 0, triangle) == 0


def test_a_ring_without_its_closing_point_is_closed() -> None:
    open_ring = _polygon([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert outline_distance_km(1, 5, open_ring) == 0
    assert outline_distance_km(-1, 5, open_ring) == pytest.approx(110.8, abs=0.2)


def test_a_hole_is_outside_and_measures_to_its_own_edge() -> None:
    ring_road = _polygon(_box(0, -5, 10, 5), _box(2, -3, 8, 3))
    assert outline_distance_km(1, 0, ring_road) == 0
    assert outline_distance_km(5, 0, ring_road) == pytest.approx(333.6, abs=0.5)


def test_each_part_of_a_multipolygon_counts() -> None:
    parts = {"type": "MultiPolygon", "coordinates": [[_box(0, 0, 1, 1)], [_box(9, 0, 10, 1)]]}
    assert outline_distance_km(0.5, 0.5, parts) == 0
    assert outline_distance_km(9.5, 0.5, parts) == 0
    assert outline_distance_km(7, 0.5, parts) == pytest.approx(222.4, abs=0.5)


@pytest.mark.parametrize("lat", [0.0, 39.0, 60.0, 70.0])
def test_nearest_point_on_a_slanted_edge_near_the_threshold(lat: float) -> None:
    """The flat map finds the same distance as 20,000 samples along the edge."""
    west, south, east, north = 1.0, lat - 2.0, 5.0, lat + 3.0
    outline = _polygon([[west, south], [east, north], [east + 1, south], [west, south]])
    steps = 20_000
    sampled = min(
        haversine_km(
            0.0, lat, west + (east - west) * i / steps, south + (north - south) * i / steps
        )
        for i in range(steps + 1)
    )
    assert 80 < sampled < 300
    assert outline_distance_km(0.0, lat, outline) == pytest.approx(sampled, abs=0.5)


def test_distance_crosses_the_antimeridian_the_short_way() -> None:
    # The nearest point is 1.74 degrees away, in the middle of the slanted edge.
    outline = _polygon([[176, -8], [180, 4], [176, 4], [176, -8]])
    assert outline_distance_km(-179.5, 0, outline) == pytest.approx(193.4, abs=0.5)


def test_an_edge_on_the_far_side_of_the_world_stays_far() -> None:
    """Its two ends wrap to +179 and -179 degrees, and the edge must not pass through the point."""
    assert outline_distance_km(-76, 0, _polygon(_box(103, -1, 105, 1))) > 19_000
