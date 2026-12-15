"""An LLM estimate reaches a stored place only with the label ``llm_box``.

The geocode agent labels each result it consolidates. The worker reads the label when
it writes the row. When a result arrives without a label, the worker derives one from
the geocoder and the shape, so no polygon becomes a place without a kind.
"""

from __future__ import annotations

import asyncio
from typing import Any

from agate_nodes.geocode_agent.nodes.consolidate import consolidate_node
from agate_utils.geocoding.geocoding_types import (
    GeocodingResult,
    GeocodingResultData,
    GeometryPoint,
    GeometryPolygon,
)
from worker.substrate.entities.location.upsert import _location_fields_for_entry


def _llm_box_result(geocoder: str = "natural_llm_estimate") -> GeocodingResult:
    return GeocodingResult(
        geocoder=geocoder,
        input_str="Druid Hill Park",
        result=GeocodingResultData(
            id="llm-box-1",
            processed_str="Druid Hill Park (LLM natural estimate)",
            geometry=GeometryPolygon(
                type="Polygon",
                coordinates=[
                    [
                        [-76.65, 39.31],
                        [-76.62, 39.31],
                        [-76.62, 39.33],
                        [-76.65, 39.33],
                        [-76.65, 39.31],
                    ]
                ],
            ),
            confidence={"method": "llm_natural_estimate"},
        ),
    )


def _point_result() -> GeocodingResult:
    return GeocodingResult(
        geocoder="pelias_structured",
        input_str="Fells Point",
        result=GeocodingResultData(
            id="point-1",
            processed_str="Fells Point, Baltimore, MD, USA",
            geometry=GeometryPoint(type="Point", coordinates=[-76.59, 39.28]),
            confidence={},
        ),
    )


def _consolidated_geocode_result(gr: GeocodingResult) -> dict[str, Any]:
    """Run consolidation and return the geocode result of the one entry it produced."""
    state = {
        "geocoding_result": gr,
        "location_type": "neighborhood",
        "location_text": gr.input_str,
        "original_text": gr.input_str,
        "extra_fields": {},
    }
    out = asyncio.run(consolidate_node(state))
    places = (out.get("final_output") or {}).get("places") or {}
    entries: list[dict[str, Any]] = []
    for key, value in places.items():
        if key == "areas" and isinstance(value, dict):
            for area_entries in value.values():
                entries.extend(area_entries or [])
        elif isinstance(value, list):
            entries.extend(value)
    assert len(entries) == 1, f"expected one consolidated entry, got {len(entries)}"
    return entries[0]["geocode"]["result"]


# --- the agent labels what it stores ----------------------------------------


def test_consolidate_labels_an_llm_estimate_as_llm_box() -> None:
    result = _consolidated_geocode_result(_llm_box_result())
    assert result["geometry_kind"] == "llm_box"


def test_consolidate_labels_the_llm_estimate_for_every_llm_geocoder() -> None:
    for geocoder in ("natural_llm_estimate", "region_llm", "nominatim_llm_raw"):
        result = _consolidated_geocode_result(_llm_box_result(geocoder))
        assert result["geometry_kind"] == "llm_box", geocoder


def test_consolidate_leaves_a_point_without_a_kind() -> None:
    result = _consolidated_geocode_result(_point_result())
    assert "geometry_kind" not in result


# --- the worker keeps the label, and never writes an unlabeled polygon -------


def _entry(
    geocode_type: str, result: dict[str, Any], geometry: dict[str, Any] | None
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": "entry-1",
        "location": "Druid Hill Park",
        "type": "neighborhood",
        "geocode": {"geocode_type": geocode_type, "result": result},
    }
    if geometry is not None:
        entry["geocode"]["result"]["geometry"] = geometry
    return entry


_LLM_POLYGON = {
    "type": "Polygon",
    "coordinates": [
        [[-76.65, 39.31], [-76.62, 39.31], [-76.62, 39.33], [-76.65, 39.33], [-76.65, 39.31]]
    ],
}


def test_worker_stores_the_agent_label_on_an_llm_polygon() -> None:
    entry = _entry(
        "natural_llm_estimate",
        {"id": "x", "geometry_kind": "llm_box"},
        _LLM_POLYGON,
    )
    fields = _location_fields_for_entry(project_id=1, bucket="points", entry=entry)
    assert fields is not None
    assert fields.geometry_kind == "llm_box"


def test_worker_keeps_a_caller_box_label_on_a_non_llm_rectangle() -> None:
    """A rectangle from a non-LLM geocoder would be labeled viewport_box from its shape alone.

    The supplied label must win, so the test proves the worker reads the label. Without the
    label the same rectangle is viewport_box.
    """
    labeled = _entry(
        "nominatim",
        {"id": "x", "geometry_kind": "caller_box"},
        _LLM_POLYGON,
    )
    labeled_fields = _location_fields_for_entry(project_id=1, bucket="points", entry=labeled)
    assert labeled_fields is not None
    assert labeled_fields.geometry_kind == "caller_box"

    unlabeled = _entry("nominatim", {"id": "x"}, _LLM_POLYGON)
    unlabeled_fields = _location_fields_for_entry(project_id=1, bucket="points", entry=unlabeled)
    assert unlabeled_fields is not None
    assert unlabeled_fields.geometry_kind == "viewport_box"


def test_worker_labels_an_unlabeled_llm_polygon_as_llm_box() -> None:
    """A result from before the agent change carries no label. It must still not be unlabeled."""
    entry = _entry("natural_llm_estimate", {"id": "x"}, _LLM_POLYGON)
    fields = _location_fields_for_entry(project_id=1, bucket="points", entry=entry)
    assert fields is not None
    assert fields.geometry_json is not None
    assert fields.geometry_kind == "llm_box"


def test_worker_leaves_a_point_without_a_kind() -> None:
    point = {"type": "Point", "coordinates": [-76.59, 39.28]}
    entry = _entry("pelias_structured", {"id": "p"}, point)
    fields = _location_fields_for_entry(project_id=1, bucket="points", entry=entry)
    assert fields is not None
    assert fields.geometry_json == point
    assert fields.geometry_kind is None


def test_worker_drops_the_kind_when_the_row_has_no_geometry() -> None:
    entry = _entry("natural_llm_estimate", {"id": "x", "geometry_kind": "llm_box"}, None)
    fields = _location_fields_for_entry(project_id=1, bucket="points", entry=entry)
    assert fields is not None
    assert fields.geometry_json is None
    assert fields.geometry_kind is None
