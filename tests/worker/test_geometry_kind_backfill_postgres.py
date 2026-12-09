"""PostGIS coverage for the geometry-kind backfill.

The backfill reads the stored ``geocode_type`` and the stored shape. It labels each
unlabeled, non-point row, and a second run must find nothing to write. The rows below
cover each kind, a point that must stay NULL, and a stylebook canonical whose kind
comes from its primary saved place.

These tests need ``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL with PostGIS.
"""

from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

import pytest
from backfield_db import (
    BackfieldOrganization,
    BackfieldProject,
    StylebookLocationCanonical,
    SubstrateLocation,
    SubstrateLocationCache,
)
from backfield_entities.geo.geometry_bind import assign_geojson_geometry
from backfield_entities.geo.geometry_kind_backfill import backfill_geometry_kind
from sqlmodel import Session, create_engine

from tests.project_helpers import project_ownership_fields

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

requires_postgres = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

_RECTANGLE = {
    "type": "Polygon",
    "coordinates": [[[-76.7, 39.2], [-76.5, 39.2], [-76.5, 39.4], [-76.7, 39.4], [-76.7, 39.2]]],
}
_TILTED = {
    "type": "Polygon",
    "coordinates": [[[-76.7, 39.2], [-76.5, 39.25], [-76.5, 39.4], [-76.7, 39.4], [-76.7, 39.2]]],
}
_LINE = {"type": "LineString", "coordinates": [[-76.7, 39.2], [-76.5, 39.4]]}
_POINT = {"type": "Point", "coordinates": [-76.6, 39.3]}


def _project(session: Session, suffix: str) -> tuple[int, int]:
    organization = BackfieldOrganization(name=f"Kind {suffix}", slug=f"kind-{suffix}")
    session.add(organization)
    session.commit()
    session.refresh(organization)
    organization_id = int(organization.id)  # type: ignore[arg-type]
    project = BackfieldProject(
        **project_ownership_fields(session, organization_id),
        organization_id=organization_id,
        name=f"Kind {suffix}",
        slug=f"kind-{suffix}",
    )
    session.add(project)
    session.commit()
    session.refresh(project)
    return int(project.id), int(project.stylebook_id)  # type: ignore[arg-type]


def _location(
    session: Session, project_id: int, name: str, geometry: dict[str, Any], geocode_type: str
) -> int:
    location = SubstrateLocation(
        project_id=project_id,
        name=name,
        normalized_name=name.lower(),
        location_type="place",
        geocode_type=geocode_type,
    )
    assign_geojson_geometry(session, location, geometry)
    # Rows that exist before the migration have no kind. Clear the label the write set.
    location.geometry_kind = None
    session.add(location)
    session.commit()
    session.refresh(location)
    return int(location.id)  # type: ignore[arg-type]


def _cache(
    session: Session, project_id: int, name: str, geometry: dict[str, Any], geocode_type: str
) -> int:
    cache = SubstrateLocationCache(
        project_id=project_id,
        query_text=name,
        normalized_query=name.lower(),
        query_fingerprint=f"fp-{uuid4()}",
        location_name=name,
        geocode_type=geocode_type,
    )
    assign_geojson_geometry(session, cache, geometry)
    cache.geometry_kind = None
    session.add(cache)
    session.commit()
    session.refresh(cache)
    return int(cache.id)  # type: ignore[arg-type]


def _snapshot(session: Session, ids: dict[str, Any]) -> dict[str, str | None]:
    locations = {
        f"location:{key}": session.get(SubstrateLocation, value)
        for key, value in ids.items()
        if key.startswith("loc")
    }
    caches = {
        f"cache:{key}": session.get(SubstrateLocationCache, value)
        for key, value in ids.items()
        if key.startswith("cache")
    }
    canonicals = {
        f"canon:{key}": session.get(StylebookLocationCanonical, value)
        for key, value in ids.items()
        if key.startswith("canon")
    }
    rows = {**locations, **caches, **canonicals}
    return {
        label: (row.geometry_kind if row is not None else "missing") for label, row in rows.items()
    }


@requires_postgres
def test_backfill_labels_each_row_and_a_second_run_changes_nothing() -> None:
    engine = create_engine(_DATABASE_URL)
    ids: dict[str, Any] = {}
    with Session(engine) as session:
        project_id, stylebook_id = _project(session, uuid4().hex[:8])
        ids["loc_llm"] = _location(session, project_id, "Llm Park", _TILTED, "natural_llm_estimate")
        ids["loc_viewport"] = _location(
            session, project_id, "View Park", _RECTANGLE, "nominatim_natural"
        )
        ids["loc_boundary"] = _location(session, project_id, "Bound Town", _TILTED, "nominatim")
        ids["loc_line"] = _location(session, project_id, "Main St", _LINE, "pelias_street_union")
        ids["loc_point"] = _location(session, project_id, "Corner", _POINT, "pelias_structured")
        ids["cache_llm"] = _cache(session, project_id, "Llm Cache", _RECTANGLE, "region_llm")
        ids["cache_point"] = _cache(session, project_id, "Point Cache", _POINT, "pelias_structured")

        canonical = StylebookLocationCanonical(
            stylebook_id=stylebook_id,
            label="Canon Llm",
            slug=f"canon-llm-{uuid4().hex[:8]}",
            location_type="neighborhood",
            primary_substrate_location_id=ids["loc_llm"],
            status="active",
        )
        session.add(canonical)
        session.commit()
        session.refresh(canonical)
        assign_geojson_geometry(session, canonical, _TILTED)
        canonical.geometry_kind = None
        session.add(canonical)
        session.commit()
        ids["canon_llm"] = str(canonical.id)  # canonical ids are UUID strings

    with Session(engine) as session:
        first = backfill_geometry_kind(session)
    with Session(engine) as session:
        after_first = _snapshot(session, ids)

    with Session(engine) as session:
        second = backfill_geometry_kind(session)
    with Session(engine) as session:
        after_second = _snapshot(session, ids)

    assert first.labeled_total > 0
    assert second.labeled_total == 0
    assert after_second == after_first

    assert after_first["location:loc_llm"] == "llm_box"
    assert after_first["location:loc_viewport"] == "viewport_box"
    assert after_first["location:loc_boundary"] == "boundary"
    assert after_first["location:loc_line"] == "line"
    assert after_first["location:loc_point"] is None
    assert after_first["cache:cache_llm"] == "llm_box"
    assert after_first["cache:cache_point"] is None
    assert after_first["canon:canon_llm"] == "llm_box"
