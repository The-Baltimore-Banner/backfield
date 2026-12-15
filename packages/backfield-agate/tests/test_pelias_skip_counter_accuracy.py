"""``skipped_no_credential`` must mean what it says: Pelias was passed over.

The counter exists so that "the provider was never asked" is distinguishable
from "the provider found nothing". That only holds if it fires exactly where
Pelias would otherwise have been called.

It shipped doing neither reliably. It fired on ``intersection``, which never
calls Pelias at all -- the parameter is unused and the model goes Geocodio,
Overpass, LLM -- and it was absent from ``country``, ``address`` and ``place``,
which all do. So it over-reported one case and under-reported three.

``country`` is the one that mattered: countries are Pelias-only, so a missing
key is the difference between a boundary and no geometry whatsoever. That is
the shape the pilot's "Haiti" and "Syria" rows had.
"""

from __future__ import annotations

import ast
import asyncio
import pathlib

import pytest
from agate_nodes.geocode_agent.models.area.country import Country
from agate_nodes.geocode_agent.models.point.intersection import Intersection
from agate_utils.geocoding.provider_health import (
    begin_geocoder_health_tracking,
    end_geocoder_health_tracking,
    snapshot_geocoder_health,
)

MODELS_DIR = (
    pathlib.Path(__file__).resolve().parents[1]
    / "src/agate_nodes/geocode_agent/models"
)
SKIP_CALL = "record_geocoder_skipped_no_credential"


def _skips(provider: str = "pelias") -> int:
    return int(snapshot_geocoder_health().get(provider, {}).get(
        "skipped_no_credential", 0
    ))


# --------------------------------------------------------------------------
# Behaviour, on the case that matters most.
# --------------------------------------------------------------------------


def test_a_country_without_a_pelias_key_records_one_skip() -> None:
    """Pelias-only, so no key means no geometry. That must not be silent."""
    country = Country(name="Haiti", location="Haiti", country_code="HT")
    token = begin_geocoder_health_tracking()
    try:
        result = asyncio.run(country.geocode(pelias_api_key=None))
        assert result is None
        assert _skips() == 1
    finally:
        end_geocoder_health_tracking(token)


def test_a_country_with_a_key_records_no_skip() -> None:
    """The control. A skip means passed over, not merely unsuccessful."""
    country = Country(name="Haiti", location="Haiti", country_code="HT")
    token = begin_geocoder_health_tracking()
    try:
        # The lookup itself is allowed to fail; only the skip count is asserted.
        try:
            asyncio.run(country.geocode(pelias_api_key="k"))
        except Exception:
            pass
        assert _skips() == 0
    finally:
        end_geocoder_health_tracking(token)


def test_an_intersection_without_a_pelias_key_records_no_skip() -> None:
    """The regression this file exists for.

    ``Intersection.geocode`` accepts ``pelias_api_key`` and ignores it. Claiming
    Pelias was skipped here reports a decision that was never taken.
    """
    intersection = Intersection(name="Howard St and Lombard St", location="Baltimore, MD")
    token = begin_geocoder_health_tracking()
    try:
        try:
            asyncio.run(
                intersection.geocode(
                    pelias_api_key=None, geocodio_api_key=None, openai_api_key=None
                )
            )
        except Exception:
            pass
        assert _skips() == 0, "claimed Pelias was skipped by a model that never calls it"
    finally:
        end_geocoder_health_tracking(token)


# --------------------------------------------------------------------------
# The invariant, across every model.
# --------------------------------------------------------------------------


def _module_facts(path: pathlib.Path) -> tuple[bool, bool]:
    """(calls Pelias, records a Pelias skip) for one model module."""
    tree = ast.parse(path.read_text())
    imports_pelias = any(
        isinstance(node, ast.ImportFrom)
        and (node.module or "").endswith("geocoding.pelias")
        for node in ast.walk(tree)
    )
    records_skip = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == SKIP_CALL
        for node in ast.walk(tree)
    )
    return imports_pelias, records_skip


def _model_modules() -> list[pathlib.Path]:
    return sorted(
        p for p in MODELS_DIR.rglob("*.py")
        if p.name != "__init__.py" and "pelias_api_key" in p.read_text()
    )


@pytest.mark.parametrize(
    "path", _model_modules(), ids=lambda p: f"{p.parent.name}/{p.name}"
)
def test_a_model_records_a_pelias_skip_if_and_only_if_it_calls_pelias(
    path: pathlib.Path,
) -> None:
    """Keyed on what each module imports and calls, not on a hand-written list.

    A list would have to be edited by whoever adds the next model, which is the
    same person who would forget the counter. This reads the source instead, so
    a new model that calls Pelias without recording a skip fails here on the
    day it is written.
    """
    calls_pelias, records_skip = _module_facts(path)
    if calls_pelias and not records_skip:
        pytest.fail(
            f"{path.name} calls Pelias but never records "
            f"{SKIP_CALL}: a keyless run will skip it silently"
        )
    if records_skip and not calls_pelias:
        pytest.fail(
            f"{path.name} records {SKIP_CALL} but never calls Pelias: "
            "it reports a decision that was never taken"
        )


def test_the_invariant_check_sees_several_models() -> None:
    """Guard against the parametrization quietly collecting nothing."""
    modules = _model_modules()
    assert len(modules) >= 6, f"only found {len(modules)} model modules"
    assert any(_module_facts(p)[0] for p in modules), "no module reads as calling Pelias"
    assert any(not _module_facts(p)[0] for p in modules), "no module reads as not calling Pelias"
