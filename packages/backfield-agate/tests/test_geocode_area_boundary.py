"""An area is linked to a stored boundary, or it is stored with no shape. It never gets a box."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import requests
from agate_nodes.geocode_agent.agent import run_advanced_geocoding_agent, run_geocoding_agent
from agate_nodes.geocode_agent.models import (
    City,
    Country,
    County,
    NaturalPlace,
    Neighborhood,
    Region,
    Span,
    State,
    StreetRoad,
)
from agate_utils.geocoding import nominatim
from agate_utils.geocoding.geocoding_types import (
    GeocodingResult,
    GeocodingResultData,
    GeometryPoint,
    GeometryPolygon,
    bbox_west_south_east_north_to_polygon_coordinates,
)

_BOX = bbox_west_south_east_north_to_polygon_coordinates([-76.72, 39.19, -76.52, 39.38])
_OUTLINE = [[[-76.7, 39.2], [-76.5, 39.2], [-76.55, 39.4], [-76.7, 39.2]]]
_LINK = {
    "boundary_id": 42,
    "reference": "boundary:census-tiger-line:city:2404000",
    "name": "Baltimore city",
    "label": "Baltimore, MD, USA",
}
_US = {"name": "United States", "abbr": "US"}
_MD = {"name": "Maryland", "abbr": "MD"}

AREAS: list[tuple[str, str, dict[str, Any], type, str]] = [
    ("state", "Maryland", {"state": _MD, "country": _US}, State, "states"),
    (
        "county",
        "Carroll County, MD",
        {"county": "Carroll County", "state": _MD},
        County,
        "counties",
    ),
    ("city", "Baltimore, MD", {"city": "Baltimore", "state": _MD}, City, "cities"),
    (
        "neighborhood",
        "Canton, Baltimore, MD",
        {"neighborhood": "Canton", "city": "Baltimore", "state": _MD},
        Neighborhood,
        "neighborhoods",
    ),
    ("region_state", "Eastern Shore, MD", {"state": _MD}, Region, "regions"),
    ("political_district", "District 46, MD", {"state": _MD}, Region, "other"),
    ("span", "I-95 from Laurel to Baltimore", {"span": {}}, Span, "other"),
]


def _result(
    geometry: Any, *, geocoder: str = "pelias_structured", **confidence: Any
) -> GeocodingResult:
    return GeocodingResult(
        geocoder=geocoder,
        input_str="x",
        result=GeocodingResultData(
            id="gid:1", processed_str="X, MD, USA", geometry=geometry, confidence=confidence
        ),
    )


def _lookup(status: str = "not_found", link: dict[str, Any] | None = None) -> Any:
    calls: list[tuple[str, str, dict[str, Any]]] = []

    def look_up(text: str, location_type: str, components: dict[str, Any]) -> dict[str, Any]:
        calls.append((text, location_type, components))
        return {"status": status, "link": link}

    look_up.calls = calls  # type: ignore[attr-defined]
    return look_up


def _cached(source: str, shape: dict[str, Any], **confidence: Any) -> dict[str, Any]:
    """A cache bundle with one strict hit."""
    match = {
        "id": "canon-1",
        "label": "Baltimore, MD",
        "name": "Baltimore, MD",
        "boundaries": [shape],
        "type": shape["type"],
        "bbox": None,
        "canonical_location_type": "city",
        "formatted_address": "Baltimore, MD, USA",
        "confidence": {"source": source, **confidence},
    }
    return {
        "strict_resolve_with_outcome": lambda *_: {
            "match_dict": match,
            "ambiguous_tier1": False,
            "tier2_sanity_failed": False,
        }
    }


def _run(
    location_type: str,
    text: str,
    components: dict[str, Any],
    *,
    advanced: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    run = run_advanced_geocoding_agent if advanced else run_geocoding_agent
    output = asyncio.run(run(text, location_type, components, text, **kwargs))
    assert output is not None
    return output["places"]


def _only_entry(places: dict[str, Any], bucket: str) -> dict[str, Any]:
    assert places["needs_review"] == []
    assert places["points"] == []
    filled = {name: rows for name, rows in places["areas"].items() if rows}
    assert list(filled) == [bucket]
    assert len(filled[bucket]) == 1
    return filled[bucket][0]


def _baltimore(**kwargs: Any) -> dict[str, Any]:
    places = _run("city", "Baltimore, MD", {"city": "Baltimore", "state": _MD}, **kwargs)
    return _only_entry(places, "cities")


@pytest.mark.parametrize("advanced", [True, False])
@pytest.mark.parametrize(("location_type", "text", "components", "model", "bucket"), AREAS)
def test_no_boundary_means_no_shape_and_no_geocoder_call(
    location_type: str,
    text: str,
    components: dict[str, Any],
    model: type,
    bucket: str,
    advanced: bool,
) -> None:
    box = AsyncMock(return_value=_result(GeometryPolygon(coordinates=_BOX)))
    with patch.object(model, "geocode", new=box):
        places = _run(location_type, text, components, advanced=advanced, boundary_lookup=_lookup())
    entry = _only_entry(places, bucket)
    box.assert_not_awaited()
    assert "geocode" not in entry
    assert "geocoded" not in entry
    assert entry["geocode_disposition"] == "abstained_no_boundary"


@pytest.mark.parametrize("advanced", [True, False])
@pytest.mark.parametrize(("location_type", "text", "components", "model", "bucket"), AREAS[:4])
def test_a_stored_boundary_is_linked(
    location_type: str,
    text: str,
    components: dict[str, Any],
    model: type,
    bucket: str,
    advanced: bool,
) -> None:
    lookup = _lookup("linked", _LINK)
    geocoder = AsyncMock(return_value=_result(GeometryPolygon(coordinates=_BOX)))
    with patch.object(model, "geocode", new=geocoder):
        places = _run(location_type, text, components, advanced=advanced, boundary_lookup=lookup)
    entry = _only_entry(places, bucket)
    geocoder.assert_not_awaited()
    assert lookup.calls == [(text, location_type, components)]
    assert entry["geocode_disposition"] == "linked_boundary"
    # The outline is not in the entry. The worker copies it from the store.
    assert entry["geocode"] == {
        "geocode_type": "boundary_store",
        "result": {
            "id": _LINK["reference"],
            "formatted_address": "Baltimore, MD, USA",
            "boundary_id": 42,
            "geometry_kind": "boundary",
        },
    }


def test_an_ambiguous_name_is_not_linked() -> None:
    entry = _baltimore(boundary_lookup=_lookup("ambiguous"))
    assert "geocode" not in entry
    assert entry["geocode_disposition"] == "abstained_ambiguous_boundary"


def test_a_run_without_a_database_says_that_nobody_looked() -> None:
    entry = _baltimore()
    assert "geocode" not in entry
    assert entry["geocode_disposition"] == "abstained_no_boundary_lookup"


def test_a_failed_lookup_is_an_error_and_not_an_abstention() -> None:
    def broken(*_: Any) -> dict[str, Any]:
        raise RuntimeError("database is down")

    with pytest.raises(RuntimeError, match="database is down"):
        _baltimore(boundary_lookup=broken)


def test_a_country_keeps_its_identity_and_gets_no_box() -> None:
    box = AsyncMock(return_value=_result(GeometryPolygon(coordinates=_BOX)))
    components = {"country": {"name": "Canada", "abbr": "CA"}}
    with patch.object(Country, "geocode", new=box):
        places = _run("country", "Canada", components, boundary_lookup=_lookup())
    entry = _only_entry(places, "other")
    box.assert_not_awaited()
    assert "geocode" not in entry
    assert entry["geocode_disposition"] == "accepted_authoritative_identity"


# --- the cache does not bring a box back -------------------------------------


@pytest.mark.parametrize("source", ["location_cache", "canonical_db"])
def test_a_cached_box_does_not_hide_the_boundary(source: str) -> None:
    ids = {"canonical_id": "canon-1"} if source == "canonical_db" else {"cache_id": 1}
    bundle = _cached(source, {"type": "Polygon", "coordinates": _BOX}, **ids)
    entry = _baltimore(
        use_cache=True, geocode_cache_bundle=bundle, boundary_lookup=_lookup("linked", _LINK)
    )
    result = entry["geocode"]["result"]
    assert result["boundary_id"] == 42
    assert "geometry" not in result
    assert result.get("canonical_id") == ("canon-1" if source == "canonical_db" else None)


@pytest.mark.parametrize(
    ("source", "kind"),
    [
        ("location_cache", None),
        ("canonical_db", None),
        ("canonical_db", "viewport_box"),
        ("canonical_db", "llm_box"),
    ],
)
def test_a_cached_box_is_dropped_when_no_boundary_exists(source: str, kind: str | None) -> None:
    ids = {"canonical_id": "canon-1"} if source == "canonical_db" else {"cache_id": 1}
    bundle = _cached(source, {"type": "Polygon", "coordinates": _BOX}, geometry_kind=kind, **ids)
    entry = _baltimore(use_cache=True, geocode_cache_bundle=bundle, boundary_lookup=_lookup())
    assert entry["geocode_disposition"] == "abstained_no_boundary"
    if source == "canonical_db":
        # The place is still known. Only its box is gone.
        assert entry["geocode"]["result"] == {
            "id": "stylebook:canon-1",
            "canonical_id": "canon-1",
        }
    else:
        assert "geocode" not in entry


@pytest.mark.parametrize(("kind", "coordinates"), [("caller_box", _BOX), ("boundary", _OUTLINE)])
def test_a_shape_that_an_editor_drew_is_kept_and_not_linked(
    kind: str, coordinates: list[Any]
) -> None:
    lookup = _lookup("linked", _LINK)
    bundle = _cached(
        "canonical_db",
        {"type": "Polygon", "coordinates": coordinates},
        canonical_id="canon-1",
        geometry_kind=kind,
    )
    entry = _baltimore(use_cache=True, geocode_cache_bundle=bundle, boundary_lookup=lookup)
    result = entry["geocode"]["result"]
    assert result["geometry"]["coordinates"] == coordinates
    assert result["geometry_kind"] == kind
    assert "boundary_id" not in result


def test_a_linked_stylebook_record_gives_its_link_when_the_name_is_ambiguous() -> None:
    bundle = _cached(
        "canonical_db",
        {"type": "Polygon", "coordinates": _OUTLINE},
        canonical_id="canon-1",
        geometry_kind="boundary",
        boundary_id=7,
    )
    entry = _baltimore(
        use_cache=True, geocode_cache_bundle=bundle, boundary_lookup=_lookup("ambiguous")
    )
    assert entry["geocode"]["result"]["boundary_id"] == 7
    assert entry["geocode"]["result"]["canonical_id"] == "canon-1"


# --- natural places ----------------------------------------------------------

_LAKE = {"place": {"name": "Lake Roland", "natural": True}, "state": _MD}


def _candidate(**box: str) -> dict[str, Any]:
    edges = {"south": "39.38", "north": "39.40", "west": "-76.66", "east": "-76.63", **box}
    return {
        "display_name": "Lake Roland, Baltimore County, Maryland, United States",
        "lat": "39.39",
        "lon": "-76.64",
        "osm_type": "way",
        "osm_id": 1,
        "address": {"state": "Maryland", "country_code": "us"},
        "boundingbox": [edges["south"], edges["north"], edges["west"], edges["east"]],
    }


def test_a_small_natural_feature_keeps_its_point() -> None:
    small = _candidate(south="39.3900", north="39.3901", west="-76.6401", east="-76.6400")
    with patch.object(NaturalPlace, "_search_nominatim", new=AsyncMock(return_value=[small])):
        places = _run("natural", "Lake Roland, MD", _LAKE, boundary_lookup=_lookup())
    geometry = _only_entry(places, "other")["geocode"]["result"]["geometry"]
    assert geometry == {"type": "Point", "coordinates": [-76.64, 39.39]}


def test_a_large_natural_feature_gets_no_box_from_a_geocoder_or_a_model() -> None:
    with (
        patch.object(NaturalPlace, "_search_nominatim", new=AsyncMock(return_value=[_candidate()])),
        patch.object(NaturalPlace, "_estimate_bbox_with_llm") as estimate,
    ):
        places = _run("natural", "Lake Roland, MD", _LAKE, boundary_lookup=_lookup())
    entry = _only_entry(places, "other")
    estimate.assert_not_called()
    assert "geocode" not in entry
    assert entry["geocode_disposition"] == "abstained_no_boundary"


@pytest.mark.parametrize("cooling_down", [True, False])
def test_a_failed_natural_search_goes_to_review_and_is_not_an_abstention(
    cooling_down: bool,
) -> None:
    """The search returns an empty list when the service is down, not an error."""
    with (
        patch.object(nominatim, "get_cached_search", return_value=None),
        patch.object(nominatim, "provider_cooldown_active", return_value=cooling_down),
        patch.object(nominatim.NominatimGeocoder, "_enforce_rate_limit"),
        patch.object(nominatim.requests, "get", side_effect=requests.ConnectionError("down")),
    ):
        places = _run("natural", "Lake Roland, MD", _LAKE, boundary_lookup=_lookup())
    assert len(places["needs_review"]) == 1
    assert "geocode_disposition" not in places["needs_review"][0]


def test_an_answered_natural_search_with_no_result_is_an_abstention() -> None:
    with patch.object(nominatim, "get_cached_search", return_value=[]):
        places = _run("natural", "Lake Roland, MD", _LAKE, boundary_lookup=_lookup())
    assert _only_entry(places, "other")["geocode_disposition"] == "abstained_no_boundary"


def test_other_types_do_not_use_the_boundary_step() -> None:
    lookup = _lookup("linked", _LINK)
    street = AsyncMock(return_value=_result(GeometryPoint(coordinates=[-76.6, 39.3])))
    with patch.object(StreetRoad, "geocode", new=street):
        places = _run(
            "street_road",
            "Charles Street, Baltimore, MD",
            {"street_road": {"name": "Charles Street"}, "city": "Baltimore", "state": _MD},
            boundary_lookup=lookup,
        )
    street.assert_awaited_once()
    assert lookup.calls == []
    assert "geometry" in _only_entry(places, "other")["geocode"]["result"]
