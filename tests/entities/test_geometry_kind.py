"""Rules that give each stored geometry a kind.

The kinds are boundary, viewport_box, llm_box, caller_box, and line.

These are pure tests. They need no database.
"""

from __future__ import annotations

import pytest
from backfield_entities.geo.geometry_kind import (
    GEOMETRY_KIND_BOUNDARY,
    GEOMETRY_KIND_CALLER_BOX,
    GEOMETRY_KIND_LINE,
    GEOMETRY_KIND_LLM_BOX,
    GEOMETRY_KIND_VALUES,
    GEOMETRY_KIND_VIEWPORT_BOX,
    geometry_kind_for_stored,
    is_axis_aligned_rectangle,
    kind_fits_shape,
    normalize_geometry_kind,
    resolve_stored_kind,
)


def _rectangle() -> dict:
    return {
        "type": "Polygon",
        "coordinates": [
            [[-76.7, 39.2], [-76.5, 39.2], [-76.5, 39.4], [-76.7, 39.4], [-76.7, 39.2]]
        ],
    }


def _tilted_quad() -> dict:
    return {
        "type": "Polygon",
        "coordinates": [
            [[-76.7, 39.2], [-76.5, 39.25], [-76.5, 39.4], [-76.7, 39.4], [-76.7, 39.2]]
        ],
    }


def _point() -> dict:
    return {"type": "Point", "coordinates": [-76.6, 39.3]}


def _line() -> dict:
    return {"type": "LineString", "coordinates": [[-76.7, 39.2], [-76.5, 39.4]]}


def test_the_value_set_is_exactly_the_five_agreed_kinds() -> None:
    assert set(GEOMETRY_KIND_VALUES) == {
        "boundary",
        "viewport_box",
        "llm_box",
        "caller_box",
        "line",
    }


def test_an_llm_geocoder_polygon_is_labeled_llm_box_even_when_it_is_not_a_rectangle() -> None:
    assert geometry_kind_for_stored("natural_llm_estimate", _rectangle()) == GEOMETRY_KIND_LLM_BOX
    assert geometry_kind_for_stored("region_llm", _tilted_quad()) == GEOMETRY_KIND_LLM_BOX
    assert geometry_kind_for_stored("nominatim_llm_raw", _rectangle()) == GEOMETRY_KIND_LLM_BOX


def test_a_provider_rectangle_is_a_viewport_box() -> None:
    assert geometry_kind_for_stored("nominatim_natural", _rectangle()) == GEOMETRY_KIND_VIEWPORT_BOX


def test_a_non_rectangle_polygon_is_a_boundary() -> None:
    assert geometry_kind_for_stored("nominatim", _tilted_quad()) == GEOMETRY_KIND_BOUNDARY


def test_a_line_is_a_line_whatever_the_geocoder() -> None:
    assert geometry_kind_for_stored("pelias_street_union", _line()) == GEOMETRY_KIND_LINE
    assert (
        geometry_kind_for_stored(None, {"type": "MultiLineString", "coordinates": []})
        == GEOMETRY_KIND_LINE
    )


def test_a_point_has_no_kind() -> None:
    assert geometry_kind_for_stored("pelias_structured", _point()) is None
    assert geometry_kind_for_stored("intersection_llm_estimate", _point()) is None


def test_no_geometry_has_no_kind() -> None:
    assert geometry_kind_for_stored("natural_llm_estimate", None) is None
    assert geometry_kind_for_stored("natural_llm_estimate", {}) is None


def test_the_type_name_is_matched_regardless_of_case() -> None:
    assert geometry_kind_for_stored(None, {"type": "MULTIPOLYGON", "coordinates": []}) == (
        GEOMETRY_KIND_BOUNDARY
    )


@pytest.mark.parametrize(
    ("geometry", "expected"),
    [
        (_rectangle(), True),
        (
            {
                "type": "Polygon",
                "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1]]],
            },
            True,
        ),
        (_tilted_quad(), False),
        (
            {
                "type": "Polygon",
                "coordinates": [
                    [[0, 0], [1, 0], [1, 1], [0, 1]],
                    [[0.2, 0.2], [0.4, 0.2], [0.4, 0.4], [0.2, 0.4]],
                ],
            },
            False,
        ),
        ({"type": "Polygon", "coordinates": [[[0, 0], [0, 0], [0, 0], [0, 0]]]}, False),
        (_point(), False),
    ],
)
def test_axis_aligned_rectangle_detection(geometry: dict, expected: bool) -> None:
    assert is_axis_aligned_rectangle(geometry) is expected


def test_normalize_accepts_only_the_known_values() -> None:
    assert normalize_geometry_kind(" CALLER_BOX ") == GEOMETRY_KIND_CALLER_BOX
    assert normalize_geometry_kind("unknown") is None
    assert normalize_geometry_kind(None) is None
    assert normalize_geometry_kind(3) is None


def test_a_retraced_ring_is_not_a_rectangle() -> None:
    """F9: the extent is a box, but the ring repeats corners and covers two of them twice."""
    retraced = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [0, 0], [0, 1], [0, 0]]]}
    assert is_axis_aligned_rectangle(retraced) is False


def test_a_retraced_ring_is_a_boundary_not_a_viewport_box() -> None:
    retraced = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [0, 0], [0, 1], [0, 0]]]}
    assert geometry_kind_for_stored("nominatim", retraced) == GEOMETRY_KIND_BOUNDARY


@pytest.mark.parametrize(
    ("kind", "geometry", "expected"),
    [
        (GEOMETRY_KIND_LINE, _line(), True),
        (GEOMETRY_KIND_BOUNDARY, _line(), False),
        (GEOMETRY_KIND_CALLER_BOX, _point(), False),
        (GEOMETRY_KIND_LLM_BOX, _point(), False),
        (GEOMETRY_KIND_VIEWPORT_BOX, _tilted_quad(), False),
        (GEOMETRY_KIND_VIEWPORT_BOX, _rectangle(), True),
        (GEOMETRY_KIND_CALLER_BOX, _rectangle(), True),
        (GEOMETRY_KIND_BOUNDARY, _tilted_quad(), True),
        (None, _rectangle(), False),
        (GEOMETRY_KIND_BOUNDARY, None, False),
    ],
)
def test_a_label_must_fit_its_shape(
    kind: str | None, geometry: dict | None, expected: bool
) -> None:
    assert kind_fits_shape(kind, geometry) is expected


def test_an_llm_geocoder_keeps_llm_box_against_a_boundary_label() -> None:
    """F3: LLM provenance is not replaced by an incoming label."""
    assert resolve_stored_kind("natural_llm_estimate", _tilted_quad(), "boundary") == (
        GEOMETRY_KIND_LLM_BOX
    )
    assert resolve_stored_kind("region_llm", _rectangle(), "caller_box") == GEOMETRY_KIND_LLM_BOX


def test_a_non_llm_label_that_fits_is_used() -> None:
    assert resolve_stored_kind("pelias_structured", _rectangle(), "caller_box") == (
        GEOMETRY_KIND_CALLER_BOX
    )


def test_a_label_that_does_not_fit_falls_back_to_the_shape() -> None:
    assert resolve_stored_kind("pelias_structured", _point(), "caller_box") is None
    assert (
        resolve_stored_kind("nominatim", _tilted_quad(), "viewport_box") == GEOMETRY_KIND_BOUNDARY
    )


def test_no_label_and_no_geometry_resolve_to_none() -> None:
    assert resolve_stored_kind("natural_llm_estimate", None, "llm_box") is None
    assert resolve_stored_kind("pelias_structured", _point()) is None


_TRIANGLE = {"type": "Polygon", "coordinates": [[[0, 0], [2, 0], [1, 2], [0, 0]]]}
_WITH_HOLE = {
    "type": "Polygon",
    "coordinates": [
        [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]],
        [[1, 1], [2, 1], [2, 2], [1, 2], [1, 1]],
    ],
}
_MULTIPOLYGON = {
    "type": "MultiPolygon",
    "coordinates": [[[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]],
}
_RETRACED = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [0, 0], [0, 1], [0, 0]]]}


@pytest.mark.parametrize(
    ("label", "geometry"),
    [
        pytest.param(GEOMETRY_KIND_CALLER_BOX, _TRIANGLE, id="caller-triangle"),
        pytest.param(GEOMETRY_KIND_CALLER_BOX, _WITH_HOLE, id="caller-hole"),
        pytest.param(GEOMETRY_KIND_CALLER_BOX, _MULTIPOLYGON, id="caller-multipolygon"),
        pytest.param(GEOMETRY_KIND_CALLER_BOX, _RETRACED, id="caller-retraced"),
        pytest.param(GEOMETRY_KIND_VIEWPORT_BOX, _TRIANGLE, id="viewport-triangle"),
        pytest.param(GEOMETRY_KIND_VIEWPORT_BOX, _WITH_HOLE, id="viewport-hole"),
        pytest.param(GEOMETRY_KIND_VIEWPORT_BOX, _RETRACED, id="viewport-retraced"),
    ],
)
def test_a_box_label_is_refused_for_a_shape_that_is_not_a_rectangle(
    label: str, geometry: dict
) -> None:
    """A caller or viewport box must be one axis-aligned rectangle with no holes."""
    assert kind_fits_shape(label, geometry) is False


def test_a_caller_box_fits_a_single_axis_aligned_rectangle() -> None:
    assert kind_fits_shape(GEOMETRY_KIND_CALLER_BOX, _rectangle()) is True


def test_a_boundary_still_fits_a_triangle() -> None:
    assert kind_fits_shape(GEOMETRY_KIND_BOUNDARY, _TRIANGLE) is True
