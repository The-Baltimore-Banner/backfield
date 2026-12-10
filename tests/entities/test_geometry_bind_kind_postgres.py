"""A rejected label leaves the row as it was (finding 4).

``assign_geojson_geometry`` must validate the explicit kind before it writes any field.
These tests need PostgreSQL, because the PostGIS bind runs in SQL.
"""

from __future__ import annotations

import os

import pytest
from backfield_db import SubstrateLocation
from backfield_entities.geo.geometry_bind import GeometryBindError, assign_geojson_geometry
from sqlmodel import Session, create_engine

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

requires_postgres = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

_POLYGON = {
    "type": "Polygon",
    "coordinates": [[[-76.7, 39.2], [-76.5, 39.2], [-76.5, 39.4], [-76.7, 39.4], [-76.7, 39.2]]],
}
_POINT = {"type": "Point", "coordinates": [-76.6, 39.3]}


@requires_postgres
def test_a_rejected_explicit_kind_writes_no_field() -> None:
    engine = create_engine(_DATABASE_URL)
    row = SubstrateLocation(project_id=1, name="Reject", normalized_name="reject")
    with Session(engine) as session:
        assign_geojson_geometry(session, row, _POLYGON, geometry_kind="llm_box")
        before = (row.geometry_json, row.geometry_type, row.geometry_kind, row.h3_cell)
        with pytest.raises(GeometryBindError):
            assign_geojson_geometry(session, row, _POINT, geometry_kind="caller_box")
        after = (row.geometry_json, row.geometry_type, row.geometry_kind, row.h3_cell)
    assert after == before
    assert row.geometry_json == _POLYGON
    assert row.geometry_type == "Polygon"
    assert row.geometry_kind == "llm_box"
