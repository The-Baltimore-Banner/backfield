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
from sqlmodel import Session, select, text
from worker.substrate.entities.location.upsert import _upsert_location

from tests.project_helpers import (
    delete_test_project_tree,
    dispose_test_engines,  # noqa: F401 (autouse fixture)
    make_test_engine,
    project_ownership_fields,
)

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
    """One organization and one project. Any failure removes what already committed."""
    suffix = uuid4().hex[:8]
    organization_id: int | None = None
    project_id: int | None = None
    try:
        organization = BackfieldOrganization(name=f"Persist {suffix}", slug=f"persist-{suffix}")
        session.add(organization)
        session.flush()
        organization_id = int(organization.id)  # type: ignore[arg-type]
        session.commit()
        project = BackfieldProject(
            **project_ownership_fields(session, organization_id),
            organization_id=organization_id,
            name=f"Persist {suffix}",
            slug=f"persist-{suffix}",
        )
        session.add(project)
        session.flush()
        project_id = int(project.id)  # type: ignore[arg-type]
        session.commit()
        return project_id
    except BaseException:
        session.rollback()
        if project_id is not None:
            delete_test_project_tree(session, project_id)
            session.commit()
        if organization_id is not None:
            session.execute(
                BackfieldOrganization.__table__.delete().where(
                    BackfieldOrganization.__table__.c.id == organization_id
                )
            )
            session.commit()
        raise


@pytest.fixture
def scratch_project() -> Any:
    """A project for one test. Its organization and every row under it are deleted afterward."""
    engine = make_test_engine(_DATABASE_URL)
    with Session(engine) as session:
        project_id = _project(session)
    yield engine, project_id
    with Session(engine) as session:
        delete_test_project_tree(session, project_id)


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


@requires_postgres
def test_an_identical_polygon_keeps_its_stored_llm_box_kind(scratch_project: Any) -> None:
    """Merge rule: the same shape keeps its stored kind, even when a non-LLM geocoder reports it."""
    engine, project_id = scratch_project
    cid = f"identical-{uuid4().hex[:8]}"
    location_id = _upsert(
        engine,
        project_id,
        _entry(canonical_id=cid, geocode_type="natural_llm_estimate", geometry=_LLM_POLYGON),
    )
    assert _reload(engine, location_id).geometry_kind == "llm_box"

    same = _upsert(
        engine,
        project_id,
        _entry(canonical_id=cid, geocode_type="nominatim_natural", geometry=_LLM_POLYGON),
    )
    assert same == location_id
    row = _reload(engine, same)
    assert row.geometry_json == _LLM_POLYGON
    assert row.geometry_kind == "llm_box"


def _cache_candidate(geometry: dict[str, Any] | None, geocode_type: str, kind: str | None) -> Any:
    from backfield_db import SubstrateLocationCache

    return SubstrateLocationCache(
        project_id=0,
        query_text="Druid Hill Park",
        normalized_query="druid hill park",
        query_fingerprint="unused",
        location_name="Druid Hill Park",
        geocode_type=geocode_type,
        geometry_json=geometry,
        geometry_type=geometry.get("type") if geometry else None,
        geometry_kind=kind,
    )


def _cache_row(engine: Any, project_id: int, geometry: dict[str, Any], kind: str) -> int:
    from backfield_db import SubstrateLocationCache

    with Session(engine) as session:
        row = SubstrateLocationCache(
            project_id=project_id,
            query_text="Druid Hill Park",
            normalized_query="druid hill park",
            query_fingerprint=f"cache-{uuid4()}",
            location_name="Druid Hill Park",
            geocode_type="natural_llm_estimate",
            geometry_json=geometry,
            geometry_type=geometry.get("type"),
            geometry_kind=kind,
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return int(row.id)  # type: ignore[arg-type]


@requires_postgres
def test_cache_merge_keeps_the_kind_of_an_identical_polygon(scratch_project: Any) -> None:
    from datetime import UTC, datetime

    from backfield_db import SubstrateLocationCache
    from worker.substrate.entities.location.upsert import _merge_location_cache_row

    engine, project_id = scratch_project
    row_id = _cache_row(engine, project_id, _LLM_POLYGON, "llm_box")
    with Session(engine) as session:
        row = session.get(SubstrateLocationCache, row_id)
        assert row is not None
        _merge_location_cache_row(
            row,
            _cache_candidate(_LLM_POLYGON, "nominatim_natural", "viewport_box"),
            now=datetime.now(UTC),
        )
        session.commit()
    with Session(engine) as session:
        assert session.get(SubstrateLocationCache, row_id).geometry_kind == "llm_box"  # type: ignore[union-attr]


@requires_postgres
def test_cache_merge_with_a_point_clears_the_polygon_kind(scratch_project: Any) -> None:
    from datetime import UTC, datetime

    from backfield_db import SubstrateLocationCache
    from worker.substrate.entities.location.upsert import _merge_location_cache_row

    engine, project_id = scratch_project
    row_id = _cache_row(engine, project_id, _LLM_POLYGON, "llm_box")
    with Session(engine) as session:
        row = session.get(SubstrateLocationCache, row_id)
        assert row is not None
        _merge_location_cache_row(
            row,
            _cache_candidate(_POINT, "pelias_structured", None),
            now=datetime.now(UTC),
        )
        session.commit()
    with Session(engine) as session:
        reloaded = session.get(SubstrateLocationCache, row_id)
        assert reloaded is not None
        assert reloaded.geometry_type == "Point"
        assert reloaded.geometry_kind is None


@requires_postgres
def test_cache_merge_without_geometry_keeps_the_stored_geometry_and_kind(
    scratch_project: Any,
) -> None:
    """Missing geometry in a new lookup must not erase the stored shape or its kind."""
    from datetime import UTC, datetime

    from backfield_db import SubstrateLocationCache
    from worker.substrate.entities.location.upsert import _merge_location_cache_row

    engine, project_id = scratch_project
    row_id = _cache_row(engine, project_id, _LLM_POLYGON, "llm_box")
    with Session(engine) as session:
        row = session.get(SubstrateLocationCache, row_id)
        assert row is not None
        _merge_location_cache_row(
            row,
            _cache_candidate(None, "pelias_structured", None),
            now=datetime.now(UTC),
        )
        session.commit()
    with Session(engine) as session:
        reloaded = session.get(SubstrateLocationCache, row_id)
        assert reloaded is not None
        assert reloaded.geometry_json == _LLM_POLYGON
        assert reloaded.geometry_kind == "llm_box"


_LLM_POLYGON_WITH_BBOX = {**_LLM_POLYGON, "bbox": [-76.65, 39.31, -76.62, 39.33]}


@requires_postgres
def test_a_bbox_added_to_a_stored_llm_polygon_keeps_llm_box(scratch_project: Any) -> None:
    """F3 (worker merge): same type and coordinates keep the stored kind, whatever the bbox."""
    engine, project_id = scratch_project
    cid = f"bbox-merge-{uuid4().hex[:8]}"
    location_id = _upsert(
        engine,
        project_id,
        _entry(canonical_id=cid, geocode_type="natural_llm_estimate", geometry=_LLM_POLYGON),
    )
    assert _reload(engine, location_id).geometry_kind == "llm_box"

    same = _upsert(
        engine,
        project_id,
        _entry(canonical_id=cid, geocode_type="nominatim_natural", geometry=_LLM_POLYGON_WITH_BBOX),
    )
    assert same == location_id
    row = _reload(engine, same)
    assert row.geometry_json == _LLM_POLYGON_WITH_BBOX
    assert row.geometry_kind == "llm_box"


@requires_postgres
def test_cache_merge_with_a_bbox_added_keeps_llm_box(scratch_project: Any) -> None:
    """F3 (cache merge): the cache merge applies the same shape rule as the location merge."""
    from datetime import UTC, datetime

    from backfield_db import SubstrateLocationCache
    from worker.substrate.entities.location.upsert import _merge_location_cache_row

    engine, project_id = scratch_project
    row_id = _cache_row(engine, project_id, _LLM_POLYGON, "llm_box")
    with Session(engine) as session:
        row = session.get(SubstrateLocationCache, row_id)
        assert row is not None
        _merge_location_cache_row(
            row,
            _cache_candidate(_LLM_POLYGON_WITH_BBOX, "nominatim_natural", "viewport_box"),
            now=datetime.now(UTC),
        )
        session.commit()
    with Session(engine) as session:
        reloaded = session.get(SubstrateLocationCache, row_id)
        assert reloaded is not None
        assert reloaded.geometry_json == _LLM_POLYGON_WITH_BBOX
        assert reloaded.geometry_kind == "llm_box"


@requires_postgres
def test_cache_insert_path_keeps_llm_box_when_a_later_lookup_adds_a_bbox(
    scratch_project: Any,
) -> None:
    """(c) The production cache insert path: insert a row, then a second lookup merges into it."""
    from backfield_db import SubstrateLocationCache
    from backfield_entities.geo.geometry_bind import geometry_bind_value
    from worker.substrate.entities.location.upsert import _upsert_location_cache

    engine, project_id = scratch_project
    query = f"Druid Hill Park {uuid4().hex[:6]}"
    common = {
        "project_id": project_id,
        "query_text": query,
        "location_type": "neighborhood",
        "entry": {"id": "entry-cache", "location": query},
        "geocode_layer": None,
        "geocode_result": None,
        "formatted_address": None,
        "h3_cell": None,
        "h3_resolution": None,
    }
    with Session(engine) as session:
        _upsert_location_cache(
            session,
            geocode_type="natural_llm_estimate",
            geometry_kind="llm_box",
            geometry_json=_LLM_POLYGON,
            geometry_value=geometry_bind_value(session, _LLM_POLYGON),
            geometry_type_str="Polygon",
            **common,
        )
        session.commit()
    with Session(engine) as session:
        _upsert_location_cache(
            session,
            geocode_type="nominatim_natural",
            geometry_kind="viewport_box",
            geometry_json=_LLM_POLYGON_WITH_BBOX,
            geometry_value=geometry_bind_value(session, _LLM_POLYGON_WITH_BBOX),
            geometry_type_str="Polygon",
            **common,
        )
        session.commit()
    with Session(engine) as session:
        row = session.exec(
            select(SubstrateLocationCache).where(
                SubstrateLocationCache.project_id == project_id,
                SubstrateLocationCache.query_text == query,
            )
        ).one()
        assert row.geometry_json == _LLM_POLYGON_WITH_BBOX
        assert row.geometry_kind == "llm_box"


def _clear_kind(engine: Any, model: Any, row_id: int) -> None:
    """Set a row back to unlabeled, as a row written before the migration is."""
    with Session(engine) as session:
        row = session.get(model, row_id)
        assert row is not None
        row.geometry_kind = None
        session.add(row)
        session.commit()


@requires_postgres
def test_a_merge_sees_a_row_another_session_committed_after_this_session_loaded_it(
    scratch_project: Any,
) -> None:
    """R2: a merge must read the committed row, not the copy this session loaded earlier.

    The row is unlabeled. Session A loads it. Session B moves it to the tilted polygon,
    labels it caller_box, and commits. A then merges an LLM estimate of that same polygon.
    The shape is already stored, so B's caller_box must stay. A stale copy still has the
    rectangle and a NULL kind, so the merge writes llm_box over B's label.
    """
    engine, project_id = scratch_project
    cid = f"stale-substrate-{uuid4().hex[:8]}"
    location_id = _upsert(
        engine,
        project_id,
        _entry(canonical_id=cid, geocode_type="natural_llm_estimate", geometry=_LLM_POLYGON),
    )
    _clear_kind(engine, SubstrateLocation, location_id)

    session_a = Session(engine)
    try:
        stale = session_a.get(SubstrateLocation, location_id)
        assert stale is not None
        assert stale.geometry_kind is None

        with Session(engine) as session_b:
            row = session_b.get(SubstrateLocation, location_id)
            assert row is not None
            assign_geojson_geometry(session_b, row, _OTHER_POLYGON, geometry_kind="caller_box")
            session_b.add(row)
            session_b.commit()

        incoming = _entry(
            canonical_id=cid, geocode_type="natural_llm_estimate", geometry=_OTHER_POLYGON
        )
        # An incoming-only change: the stored row still has the old geocode type, and the merge
        # must write the new one. The type is not part of the row's identity, unlike the name.
        incoming["geocode"]["geocode_type"] = "region_llm"
        result = _upsert_location(
            session_a,
            project_id=project_id,
            bucket="points",
            entry=incoming,
            run_id="run-stale",
            graph_id="graph-stale",
        )
        assert result is not None
        assert result.location.id == location_id
        session_a.commit()
    finally:
        session_a.close()

    stored = _reload(engine, location_id)
    assert stored.geocode_type == "region_llm"
    assert stored.geometry_json == _OTHER_POLYGON
    assert stored.geometry_kind == "caller_box"


@requires_postgres
def test_a_cache_merge_sees_a_cache_row_another_session_committed(
    scratch_project: Any,
) -> None:
    """R2: the cache merge must read the committed cache row, not a copy loaded earlier."""
    from backfield_db import SubstrateLocationCache

    engine, project_id = scratch_project
    cid = f"stale-cache-{uuid4().hex[:8]}"
    entry = _entry(canonical_id=cid, geocode_type="natural_llm_estimate", geometry=_LLM_POLYGON)
    location_id = _upsert(engine, project_id, entry)
    with Session(engine) as session:
        cache_id = int(
            session.exec(
                select(SubstrateLocationCache).where(
                    SubstrateLocationCache.project_id == project_id
                )
            )
            .first()
            .id  # type: ignore[union-attr]
        )
    _clear_kind(engine, SubstrateLocationCache, cache_id)

    session_a = Session(engine)
    try:
        stale = session_a.get(SubstrateLocationCache, cache_id)
        assert stale is not None
        assert stale.geometry_kind is None

        with Session(engine) as session_b:
            row = session_b.get(SubstrateLocationCache, cache_id)
            assert row is not None
            assign_geojson_geometry(session_b, row, _OTHER_POLYGON, geometry_kind="caller_box")
            session_b.add(row)
            session_b.commit()

        incoming = _entry(
            canonical_id=cid, geocode_type="natural_llm_estimate", geometry=_OTHER_POLYGON
        )
        # An incoming-only change: the stored row still has the old geocode type. The merge must
        # write the new one. The type is not part of the row's identity, unlike the name.
        incoming["geocode"]["geocode_type"] = "region_llm"
        result = _upsert_location(
            session_a,
            project_id=project_id,
            bucket="points",
            entry=incoming,
            run_id="run-stale-cache",
            graph_id="graph-stale-cache",
        )
        assert result is not None
        assert result.location.id == location_id
        session_a.commit()
    finally:
        session_a.close()

    with Session(engine) as session:
        stored_cache = session.get(SubstrateLocationCache, cache_id)
        assert stored_cache is not None
        assert stored_cache.geometry_json == _OTHER_POLYGON
        assert stored_cache.geometry_kind == "caller_box"
        assert stored_cache.geocode_type == "region_llm"


@requires_postgres
def test_an_identical_polygon_keeps_a_null_kind_on_an_unlabeled_legacy_place(
    scratch_project: Any,
) -> None:
    """Only the backfill labels a legacy row. A repeat upsert of the same shape must not."""
    engine, project_id = scratch_project
    cid = f"legacy-null-{uuid4().hex[:8]}"
    location_id = _upsert(
        engine,
        project_id,
        _entry(canonical_id=cid, geocode_type="natural_llm_estimate", geometry=_LLM_POLYGON),
    )
    # Simulate a legacy row: the shape is stored but the kind was never backfilled.
    with Session(engine) as session:
        session.execute(
            text("UPDATE substrate_location SET geometry_kind = NULL WHERE id = :i"),
            {"i": location_id},
        )
        session.commit()
    assert _reload(engine, location_id).geometry_kind is None

    same = _upsert(
        engine,
        project_id,
        _entry(
            canonical_id=cid,
            geocode_type="nominatim_natural",
            geometry=_LLM_POLYGON,
            label="boundary",
        ),
    )
    assert same == location_id
    row = _reload(engine, same)
    assert row.geometry_json == _LLM_POLYGON
    assert row.geometry_kind is None
