"""Persist-and-reload tests for the geometry kind, through the real worker upsert.

Each test writes rows with ``_upsert_location``, commits, and reloads the row in a new
session. The entries share a ``canonical_id``, so a second entry lands on the same row
even when its geometry differs.

These tests need ``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL with PostGIS.
"""

from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

import pytest
from backfield_db import BackfieldOrganization, BackfieldProject, SubstrateLocation
from backfield_entities.entities.location.geometry_apply import mark_geometry_editorial_override
from backfield_entities.geo.geometry_bind import assign_geojson_geometry
from sqlmodel import Session, create_engine
from worker.substrate.entities.location.upsert import _upsert_location

from tests.project_helpers import project_ownership_fields

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

requires_postgres = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

_LLM_POLYGON = {
    "type": "Polygon",
    "coordinates": [
        [[-76.65, 39.31], [-76.62, 39.31], [-76.62, 39.33], [-76.65, 39.33], [-76.65, 39.31]]
    ],
}
_OTHER_POLYGON = {
    "type": "Polygon",
    "coordinates": [
        [[-76.60, 39.20], [-76.55, 39.20], [-76.55, 39.25], [-76.60, 39.25], [-76.60, 39.20]]
    ],
}
_POINT = {"type": "Point", "coordinates": [-76.59, 39.28]}


def _project(session: Session) -> int:
    suffix = uuid4().hex[:8]
    organization = BackfieldOrganization(name=f"Persist {suffix}", slug=f"persist-{suffix}")
    session.add(organization)
    session.commit()
    session.refresh(organization)
    organization_id = int(organization.id)  # type: ignore[arg-type]
    project = BackfieldProject(
        **project_ownership_fields(session, organization_id),
        organization_id=organization_id,
        name=f"Persist {suffix}",
        slug=f"persist-{suffix}",
    )
    session.add(project)
    session.commit()
    session.refresh(project)
    return int(project.id)  # type: ignore[arg-type]


@pytest.fixture
def scratch_project() -> Any:
    """A project for one test. Its substrate rows are deleted afterward."""
    engine = create_engine(_DATABASE_URL)
    with Session(engine) as session:
        project_id = _project(session)
    yield engine, project_id
    with Session(engine) as session:
        table = SubstrateLocation.__table__
        session.execute(table.delete().where(table.c.project_id == project_id))
        session.commit()


def _entry(
    *,
    canonical_id: str,
    geocode_type: str,
    geometry: dict[str, Any] | None,
    label: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"id": f"rid-{canonical_id}", "canonical_id": canonical_id}
    if geometry is not None:
        result["geometry"] = geometry
    if label is not None:
        result["geometry_kind"] = label
    return {
        "id": f"entry-{canonical_id}",
        "location": "Druid Hill Park",
        "type": "neighborhood",
        "geocoded": True,
        "geocode": {"geocode_type": geocode_type, "result": result},
    }


def _upsert(engine: Any, project_id: int, entry: dict[str, Any]) -> int:
    with Session(engine) as session:
        result = _upsert_location(
            session,
            project_id=project_id,
            bucket="points",
            entry=entry,
            run_id="run-persist",
            graph_id="graph-persist",
        )
        assert result is not None
        session.commit()
        return int(result.location.id)  # type: ignore[arg-type]


def _reload(engine: Any, location_id: int) -> SubstrateLocation:
    with Session(engine) as session:
        row = session.get(SubstrateLocation, location_id)
        assert row is not None
        session.expunge(row)
        return row


@requires_postgres
def test_an_llm_estimate_is_stored_as_llm_box_even_with_a_boundary_label(
    scratch_project: Any,
) -> None:
    """F3: an incoming boundary label must not replace the LLM provenance."""
    engine, project_id = scratch_project
    cid = f"llm-label-{uuid4().hex[:8]}"
    location_id = _upsert(
        engine,
        project_id,
        _entry(
            canonical_id=cid,
            geocode_type="natural_llm_estimate",
            geometry=_LLM_POLYGON,
            label="boundary",
        ),
    )
    row = _reload(engine, location_id)
    assert row.geometry_type == "Polygon"
    assert row.geometry_kind == "llm_box"


@requires_postgres
def test_an_llm_polygon_followed_by_a_point_drops_the_polygon_kind(scratch_project: Any) -> None:
    """F1: a point replaces the polygon, so the polygon's llm_box must not remain."""
    engine, project_id = scratch_project
    cid = f"llm-then-point-{uuid4().hex[:8]}"
    first = _upsert(
        engine,
        project_id,
        _entry(canonical_id=cid, geocode_type="natural_llm_estimate", geometry=_LLM_POLYGON),
    )
    assert _reload(engine, first).geometry_kind == "llm_box"

    second = _upsert(
        engine,
        project_id,
        _entry(canonical_id=cid, geocode_type="pelias_structured", geometry=_POINT),
    )
    assert second == first
    row = _reload(engine, second)
    assert row.geometry_type == "Point"
    assert row.geometry_kind is None


@requires_postgres
def test_an_editor_override_keeps_its_geometry_and_kind_against_a_new_llm_result(
    scratch_project: Any,
) -> None:
    """F1: an override is kept, so a later LLM result must not change its kind or shape."""
    engine, project_id = scratch_project
    cid = f"override-{uuid4().hex[:8]}"
    location_id = _upsert(
        engine,
        project_id,
        _entry(canonical_id=cid, geocode_type="pelias_structured", geometry=_POINT),
    )
    with Session(engine) as session:
        loc = session.get(SubstrateLocation, location_id)
        assert loc is not None
        assign_geojson_geometry(session, loc, _OTHER_POLYGON, geometry_kind="caller_box")
        mark_geometry_editorial_override(loc)
        session.add(loc)
        session.commit()

    _upsert(
        engine,
        project_id,
        _entry(
            canonical_id=cid,
            geocode_type="natural_llm_estimate",
            geometry=_LLM_POLYGON,
            label="llm_box",
        ),
    )
    row = _reload(engine, location_id)
    assert row.geometry_json == _OTHER_POLYGON
    assert row.geometry_kind == "caller_box"


@requires_postgres
def test_a_new_llm_row_is_persisted_with_its_kind(scratch_project: Any) -> None:
    """F7: the new-row path must write the kind. Removing the constructor line fails this."""
    engine, project_id = scratch_project
    location_id = _upsert(
        engine,
        project_id,
        _entry(
            canonical_id=f"new-llm-{uuid4().hex[:8]}",
            geocode_type="region_llm",
            geometry=_LLM_POLYGON,
        ),
    )
    assert _reload(engine, location_id).geometry_kind == "llm_box"
