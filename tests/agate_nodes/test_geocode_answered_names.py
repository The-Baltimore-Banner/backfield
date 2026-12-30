"""The geocoding of a place whose state came from an answer, and of one with no answer."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from agate_runtime.context import AgateEnvContext
from agate_utils.geocoding.geocoding_types import (
    GeocodingResult,
    GeocodingResultData,
    GeometryPoint,
)


def _place(name: str, **fallback: Any) -> dict[str, Any]:
    out = {
        "original_text": "x",
        "description": "",
        "location": {"full": name, "type": "city", "components": {"city": "Los Angeles"}},
    }
    if fallback:
        out["place_name_fallback"] = {
            "original_name": "Los Angeles, Calif.",
            "location_type": "city",
            "kind": "state_or_country",
            "story_keys": ["1|url|u"],
            "text_hash": "h",
            **fallback,
        }
    return out


def _geocode(
    monkeypatch: pytest.MonkeyPatch, places: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from agate_nodes.geocode_agent import node

    asked: list[dict[str, Any]] = []

    async def agent(**kwargs: Any) -> dict[str, Any]:
        asked.append(kwargs)
        entry = {"id": "same", "location": kwargs["location_text"], "type": "city"}
        areas = {"cities": [{**entry, **kwargs["extra_fields"]}]}
        return {"places": {"areas": areas, "points": [], "needs_review": []}}

    monkeypatch.setattr(node, "run_advanced_geocoding_agent", agent)
    ctx = AgateEnvContext()
    ctx.metadata["geocode_cache_bundle"] = {"x": "y"}
    out = asyncio.run(
        node.run_geocode_agent_pipeline(
            node.GeocodeAgentInput(up={"text": "t", "locations": places}),
            node.GeocodeAgentParams(useCache=True),
            ctx,
        )
    )
    return out.places, asked


def test_an_unresolved_name_goes_to_review_and_nobody_looks_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    places, asked = _geocode(
        monkeypatch, [_place("Los Angeles, Calif.", review_reason="model_not_sure")]
    )

    assert asked == []
    [entry] = places["needs_review"]
    assert (entry["location"], entry["type"], entry["geocoded"]) == (
        "Los Angeles, Calif.",
        "city",
        False,
    )


@pytest.mark.parametrize("answered_first", [False, True])
def test_an_answered_name_stays_its_own_entry_and_does_not_use_the_cache(
    monkeypatch: pytest.MonkeyPatch, answered_first: bool
) -> None:
    given = [_place("Los Angeles, CA"), _place("Los Angeles, CA", answer_id=1)]
    calls = [(True, {"x": "y"}), (False, None)]
    if answered_first:
        given.reverse()
        calls.reverse()

    places, asked = _geocode(monkeypatch, given)

    assert len(places["areas"]["cities"]) == 2
    assert [(call["use_cache"], call["geocode_cache_bundle"]) for call in asked] == calls


def test_two_entries_of_the_rules_are_still_one(monkeypatch: pytest.MonkeyPatch) -> None:
    ruled = _place("Los Angeles, CA")

    places, _asked = _geocode(monkeypatch, [ruled, dict(ruled)])

    assert len(places["areas"]["cities"]) == 1


@pytest.mark.parametrize(
    ("confidence", "admin"),
    [
        ({"pelias_country_code": "US", "pelias_region_a": "CA"}, ("US", "CA")),
        ({"address_components": {"country": "US", "state": "CA"}}, ("US", "CA")),
        ({"pelias_country_code": "GI", "pelias_region_a": None}, ("GI", "")),
        ({"nominatim_type": "zoo"}, None),
    ],
)
def test_the_state_of_a_point_is_the_one_that_the_geocoder_gave(
    confidence: dict[str, Any], admin: tuple[str, str] | None
) -> None:
    from agate_nodes.geocode_agent.nodes.consolidate import geocoder_admin

    result = GeocodingResult(
        geocoder="g",
        input_str="Los Angeles, CA",
        result=GeocodingResultData(
            id="1",
            processed_str="Los Angeles, CA",
            geometry=GeometryPoint(coordinates=[1.0, 2.0]),
            confidence=confidence,
        ),
    )

    found = geocoder_admin(result)

    expected = admin and {"country": admin[0], "state": admin[1], "point": [1.0, 2.0]}
    assert found == expected
