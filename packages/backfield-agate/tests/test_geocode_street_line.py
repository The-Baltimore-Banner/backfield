"""A street is stored as its line from OpenStreetMap, or with no shape. It never gets a box."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import pytest
import requests
from agate_nodes.geocode_agent.agent import run_advanced_geocoding_agent, run_geocoding_agent
from agate_nodes.geocode_agent.models.area import street_road
from agate_nodes.geocode_agent.models.area.street_road import (
    StreetRoad,
    street_name_heads_compatible,
)
from agate_utils.geocoding import nominatim
from agate_utils.geocoding.geocoding_types import (
    GeocodingResult,
    cache_match_to_geocoding_result,
    stylebook_match_to_geocoding_result,
)
from agate_utils.geocoding.nominatim import NominatimGeocoder

_MD = {"name": "Maryland", "abbr": "MD"}
_BOX = {
    "type": "Polygon",
    "coordinates": [[[-76.7, 39.2], [-76.5, 39.2], [-76.5, 39.4], [-76.7, 39.4], [-76.7, 39.2]]],
}
_OUTLINE = {
    "type": "Polygon",
    "coordinates": [[[-76.7, 39.2], [-76.5, 39.2], [-76.55, 39.4], [-76.7, 39.2]]],
}
_LINE = {"type": "LineString", "coordinates": [[-76.61, 39.28], [-76.61, 39.29]]}
_LINES = {
    "type": "MultiLineString",
    "coordinates": [_LINE["coordinates"], [[-76.6, 39], [-76, 39]]],
}


def _way(
    osm_id: int,
    name: str = "Light Street",
    *,
    start: float = 39.28,
    end: float = 39.29,
    lon: float = -76.61,
    city: str = "Baltimore",
    county: str | None = None,
    state: str = "MD",
    kind: str = "primary",
    ref: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """One OpenStreetMap way that runs north, as Nominatim returns it."""
    address = {"city": city, "ISO3166-2-lvl4": f"US-{state}", "country_code": "us"}
    if county:
        address["county"] = county
    return {
        "osm_type": "way",
        "osm_id": osm_id,
        "category": "highway",
        "type": kind,
        "name": name,
        "namedetails": {"name": name, **({"ref": ref} if ref else {})},
        "address": address,
        "lat": str(start),
        "lon": str(lon),
        "boundingbox": [str(start), str(end), str(lon - 0.01), str(lon)],
        "geojson": {"type": "LineString", "coordinates": [[lon, start], [lon, end]]},
        **fields,
    }


class _Nominatim:
    """Answers like Nominatim: at most ``limit`` rows, without the excluded ones."""

    def __init__(self, rows: dict[str, list[dict[str, Any]]], fail_on_call: int = 0) -> None:
        self.rows = rows
        self.fail_on_call = fail_on_call
        self.queries: list[str] = []
        self.options: list[dict[str, Any]] = []

    def search(self, geocoder: NominatimGeocoder, query: str, **options: Any) -> list[Any]:
        self.queries.append(query)
        self.options.append(options)
        geocoder.last_search_failed = len(self.queries) == self.fail_on_call
        if geocoder.last_search_failed:
            return []
        excluded = set(options["exclude_place_ids"])
        left = [r for r in self.rows.get(query, []) if f"W{r['osm_id']}" not in excluded]
        return left[: options["limit"]]


def _geocode(
    service: _Nominatim, name: str = "Light Street", city: str = "Baltimore"
) -> tuple[StreetRoad, dict[str, Any] | None]:
    street = StreetRoad(name=name, city=city, state="MD")
    with patch.object(NominatimGeocoder, "search_raw", new=_as_method(service)):
        result = asyncio.run(street.geocode(pelias_api_key="key", openai_api_key="key"))
    return street, result.to_dict()["result"]["geometry"] if result else None


def _as_method(service: _Nominatim) -> Any:
    def search_raw(self: NominatimGeocoder, query: str, **options: Any) -> list[Any]:
        return service.search(self, query, **options)

    return search_raw


_QUERY = "Light Street, Baltimore, MD, US"


# --- the line ----------------------------------------------------------------


def test_connected_ways_become_one_line() -> None:
    service = _Nominatim({_QUERY: [_way(1), _way(2, start=39.29, end=39.30)]})
    _, geometry = _geocode(service)
    assert geometry is not None
    assert geometry["type"] == "LineString"
    assert sorted(geometry["coordinates"]) == [[-76.61, 39.28], [-76.61, 39.30]]


def test_two_roadways_become_two_lines() -> None:
    service = _Nominatim({_QUERY: [_way(1), _way(2, lon=-76.6101)]})
    _, geometry = _geocode(service)
    assert geometry is not None
    assert geometry["type"] == "MultiLineString"
    assert len(geometry["coordinates"]) == 2


def test_the_search_asks_for_real_shapes_and_for_every_way() -> None:
    service = _Nominatim({_QUERY: [_way(1)]})
    _geocode(service)
    assert service.options[0]["polygon_geojson"] is True
    assert service.options[0]["dedupe"] == 0


def test_a_street_with_more_ways_than_one_page_is_read_to_the_end() -> None:
    ways = [_way(n, start=39 + n / 1000, end=39 + (n + 1) / 1000) for n in range(1, 91)]
    service = _Nominatim({_QUERY: ways})
    _, geometry = _geocode(service)
    assert len(service.queries) == 3
    assert geometry is not None
    assert sorted(geometry["coordinates"])[0] == [-76.61, 39.001]
    assert sorted(geometry["coordinates"])[-1] == [-76.61, 39.091]


def test_a_street_with_too_many_ways_is_not_stored_in_part() -> None:
    ways = [_way(n, start=39 + n / 1000, end=39 + (n + 1) / 1000) for n in range(1, 91)]
    with patch.object(street_road, "_MAX_PAGES", 2):
        street, geometry = _geocode(_Nominatim({_QUERY: ways}))
    assert geometry is None
    assert street.abstention == "abstained_incomplete_line"


def test_an_interstate_is_found_by_its_number() -> None:
    service = _Nominatim(
        {
            "Interstate 70, MD, US": [_way(1, "Interstate Avenue")],
            "I 70, MD, US": [_way(2, "Dwight D Eisenhower Highway", ref="I 70;US 40")],
        }
    )
    _, geometry = _geocode(service, "Interstate 70", "")
    assert geometry is not None


@pytest.mark.parametrize(
    ("story", "query", "ref"),
    [
        ("Maryland Route 32", "MD-32, MD, US", "MD 32"),
        ("U.S. Route 40", "US-40, MD, US", "I 70;US 40"),
    ],
)
def test_a_numbered_route_is_found_by_its_number(story: str, query: str, ref: str) -> None:
    service = _Nominatim({query: [_way(1, "Patuxent Freeway", ref=ref)]})
    _, geometry = _geocode(service, story, "")
    assert geometry is not None
    # The full name first, and then the number, because each spelling costs a request.
    assert service.queries == [f"{story}, MD, US", query]


def test_a_route_of_another_state_or_system_is_refused() -> None:
    rows = [_way(1, "Main Street", ref="US 32"), _way(2, "High Street", ref="32")]
    _, geometry = _geocode(_Nominatim({"MD-32, MD, US": rows}), "Maryland Route 32", "")
    assert geometry is None


# --- which ways are the street -----------------------------------------------


@pytest.mark.parametrize(
    "other",
    [
        _way(1, "Light Street Court"),
        _way(1, kind="track"),
        _way(1, state="PA"),
        _way(1, category="building"),
        _way(1, osm_type="relation"),
        _way(1, geojson=_BOX),
    ],
    ids=["other name", "track", "other state", "not a road", "not a way", "not a line"],
)
def test_a_result_that_is_not_the_street_is_refused(other: dict[str, Any]) -> None:
    street, geometry = _geocode(_Nominatim({_QUERY: [other]}))
    assert geometry is None
    assert street.abstention == "abstained_no_line"
    assert street.search_failed is False


@pytest.mark.parametrize(
    ("story", "map_name"),
    [
        ("8th Ave S", "8th Avenue South"),
        ("St. Timothys Lane", "Saint Timothys Lane"),
        ("N. Charles St.", "North Charles Street"),
    ],
)
def test_a_short_spelling_is_the_same_street(story: str, map_name: str) -> None:
    assert street_name_heads_compatible(story, map_name)


def test_a_way_past_the_city_line_stays_with_its_street() -> None:
    ways = [_way(1), _way(2, start=39.29, end=39.30, city="Towson")]
    _, geometry = _geocode(_Nominatim({_QUERY: ways}))
    assert geometry is not None
    assert max(position[1] for position in geometry["coordinates"]) == 39.30


def test_a_street_of_the_same_name_in_another_city_is_left_out() -> None:
    ways = [_way(1), _way(2, start=39.60, end=39.61, city="Bel Air")]
    _, geometry = _geocode(_Nominatim({_QUERY: ways}))
    assert geometry is not None
    assert geometry["type"] == "LineString"
    assert max(position[1] for position in geometry["coordinates"]) == 39.29


def test_a_city_name_can_mean_the_county_when_one_street_has_the_name() -> None:
    row = _way(1, city="Towson", county="Baltimore County")
    _, geometry = _geocode(_Nominatim({_QUERY: [row]}))
    assert geometry is not None


def test_two_streets_of_one_name_in_the_county_are_ambiguous() -> None:
    ways = [
        _way(1, city="Towson", county="Baltimore County"),
        _way(2, start=39.60, end=39.61, city="Parkton", county="Baltimore County"),
    ]
    street, geometry = _geocode(_Nominatim({_QUERY: ways}))
    assert geometry is None
    assert street.abstention == "abstained_ambiguous_line"


def test_a_name_that_is_unique_in_the_state_is_found_without_the_city() -> None:
    row = _way(1, city="Glen Burnie")
    _, geometry = _geocode(_Nominatim({"Light Street, MD, US": [row]}))
    assert geometry is not None


def test_a_name_that_is_not_unique_in_the_state_is_ambiguous() -> None:
    ways = [_way(1, city="Severn"), _way(2, start=39.60, end=39.61, city="Rising Sun")]
    street, geometry = _geocode(_Nominatim({"Light Street, MD, US": ways}))
    assert geometry is None
    assert street.abstention == "abstained_ambiguous_line"


# --- an outage is not an answer ----------------------------------------------


@pytest.mark.parametrize("fail_on_call", [1, 2])
def test_a_failed_page_fails_the_whole_search(fail_on_call: int) -> None:
    """The first page alone would look like a complete, shorter street."""
    ways = [_way(n, start=39 + n / 1000, end=39 + (n + 1) / 1000) for n in range(1, 91)]
    street, geometry = _geocode(_Nominatim({_QUERY: ways}, fail_on_call=fail_on_call))
    assert geometry is None
    assert street.search_failed is True
    assert street.abstention is None


def test_the_shape_options_are_sent_only_when_they_are_set() -> None:
    sent: list[dict[str, str]] = []

    def answer(_url: str, *, params: dict[str, str], **_: Any) -> requests.Response:
        sent.append(params)
        response = requests.Response()
        response.status_code = 200
        response._content = b"[]"
        return response

    with (
        patch.object(nominatim, "get_cached_search", return_value=None),
        patch.object(nominatim, "provider_cooldown_active", return_value=False),
        patch.object(NominatimGeocoder, "_enforce_rate_limit"),
        patch.object(nominatim.requests, "get", side_effect=answer),
    ):
        NominatimGeocoder().search_raw("Lake Roland")
        NominatimGeocoder().search_raw("x", polygon_geojson=True, exclude_place_ids=["W1", "W2"])
    # The parameters are also the cache key, so other searches must not change.
    assert not {"polygon_geojson", "exclude_place_ids"} & set(sent[0])
    assert sent[1]["polygon_geojson"] == "1"
    assert sent[1]["exclude_place_ids"] == "W1,W2"


# --- the shape survives each step --------------------------------------------


@pytest.mark.parametrize("shape", [_LINE, _LINES], ids=["one", "several"])
def test_a_line_survives_the_cache_and_the_result_type(shape: dict[str, Any]) -> None:
    def match() -> dict[str, Any]:
        return {"id": 1, "label": "x", "boundaries": [shape], "type": shape["type"]}

    for convert in (cache_match_to_geocoding_result, stylebook_match_to_geocoding_result):
        result = convert(match(), "x")
        again = GeocodingResult.from_dict(result.to_dict())
        assert again.to_dict()["result"]["geometry"] == shape


def _cached(source: str, shape: dict[str, Any], **confidence: Any) -> dict[str, Any]:
    match = {
        "id": "canon-1",
        "label": "Light Street, Baltimore, MD",
        "name": "Light Street, Baltimore, MD",
        "boundaries": [shape],
        "type": shape["type"],
        "bbox": None,
        "canonical_location_type": "street_road",
        "formatted_address": "Light Street, Baltimore, MD",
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
    service: _Nominatim, bundle: dict[str, Any] | None = None, *, advanced: bool = True
) -> dict[str, Any]:
    run = run_advanced_geocoding_agent if advanced else run_geocoding_agent
    text = "Light Street, Baltimore, MD"
    components = {"street_road": {"name": "Light Street"}, "city": "Baltimore", "state": _MD}
    with patch.object(NominatimGeocoder, "search_raw", new=_as_method(service)):
        output = asyncio.run(
            run(
                text,
                "street_road",
                components,
                text,
                use_cache=bundle is not None,
                geocode_cache_bundle=bundle,
            )
        )
    assert output is not None
    return output["places"]


def _only(places: dict[str, Any]) -> dict[str, Any]:
    assert places["needs_review"] == []
    assert len(places["areas"]["other"]) == 1
    return places["areas"]["other"][0]


@pytest.mark.parametrize("advanced", [True, False])
def test_the_entry_has_the_line_and_its_kind(advanced: bool) -> None:
    entry = _only(_run(_Nominatim({_QUERY: [_way(1)]}), advanced=advanced))
    result = entry["geocode"]["result"]
    assert result["geometry"]["type"] == "LineString"
    assert result["geometry_kind"] == "line"
    assert "geocode_disposition" not in entry


@pytest.mark.parametrize("advanced", [True, False])
def test_no_line_is_a_decision(advanced: bool) -> None:
    entry = _only(_run(_Nominatim({}), advanced=advanced))
    assert "geocode" not in entry
    assert entry["geocode_disposition"] == "abstained_no_line"


@pytest.mark.parametrize("advanced", [True, False])
def test_an_outage_goes_to_review_and_is_not_a_decision(advanced: bool) -> None:
    places = _run(_Nominatim({}, fail_on_call=1), advanced=advanced)
    assert places["areas"]["other"] == []
    assert len(places["needs_review"]) == 1
    assert "geocode_disposition" not in places["needs_review"][0]


@pytest.mark.parametrize("advanced", [True, False])
@pytest.mark.parametrize("kind", [None, "viewport_box", "llm_box"])
@pytest.mark.parametrize("source", ["location_cache", "canonical_db"])
def test_a_cached_box_is_replaced_by_the_line(
    source: str, kind: str | None, advanced: bool
) -> None:
    bundle = _cached(source, _BOX, geometry_kind=kind)
    entry = _only(_run(_Nominatim({_QUERY: [_way(1)]}), bundle, advanced=advanced))
    result = entry["geocode"]["result"]
    assert result["geometry"]["type"] == "LineString"
    assert result.get("canonical_id") == ("canon-1" if source == "canonical_db" else None)


def test_a_stylebook_street_with_a_box_and_no_line_keeps_its_identity() -> None:
    entry = _only(_run(_Nominatim({}), _cached("canonical_db", _BOX)))
    assert entry["geocode_disposition"] == "abstained_no_line"
    assert entry["geocode"]["result"] == {"id": "stylebook:canon-1", "canonical_id": "canon-1"}


@pytest.mark.parametrize(
    ("source", "shape", "kind"),
    [
        ("location_cache", _LINE, None),
        ("canonical_db", _LINES, "line"),
        ("canonical_db", _BOX, "caller_box"),
        ("canonical_db", _OUTLINE, "boundary"),
        ("canonical_db", _OUTLINE, None),
    ],
    ids=["cached line", "stylebook line", "drawn box", "drawn outline", "old drawn outline"],
)
def test_a_cached_line_or_editor_shape_is_kept(
    source: str, shape: dict[str, Any], kind: str | None
) -> None:
    service = _Nominatim({_QUERY: [_way(1)]})
    entry = _only(_run(service, _cached(source, shape, geometry_kind=kind)))
    assert service.queries == []
    assert entry["geocode"]["result"]["geometry"] == shape
