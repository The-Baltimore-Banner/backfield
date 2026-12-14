"""A failed lookup must not be cached as if it were an answer.

The pilot carried ``substrate_location_cache`` rows for "Haiti" and "Syria"
with no geometry and no ``geocode_type``, written on 2026-12-09 while the
geocoder was returning HTTP 401 for every call. A cache hit skips the
geocoder entirely, so for those queries the row IS the source of truth: the
outage outlives itself, and restoring the account does not undo it.

This is the same collapse the provider-health counters exist to end. "The
provider rejected us" and "there is no such place" are not the same thing, and
only the second would be safe to remember -- so nothing is remembered when
nothing was resolved.
"""

from __future__ import annotations

from backfield_db import BackfieldOrganization, BackfieldProject, SubstrateLocationCache
from sqlmodel import Session, SQLModel, create_engine, select
from worker.substrate.entities.location.upsert import _upsert_location_cache

from tests.project_helpers import project_ownership_fields


def _project(session: Session) -> int:
    org = BackfieldOrganization(name="Cache", slug="cache-neg")
    session.add(org)
    session.commit()
    session.refresh(org)
    oid = int(org.id)  # type: ignore[arg-type]
    project = BackfieldProject(
        **project_ownership_fields(session, oid),
        organization_id=oid,
        name="Cache",
        slug="cache-neg",
    )
    session.add(project)
    session.commit()
    session.refresh(project)
    return int(project.id)  # type: ignore[arg-type]


def _rows(session: Session) -> list[SubstrateLocationCache]:
    return list(session.exec(select(SubstrateLocationCache)).all())


def test_a_lookup_that_resolved_nothing_is_not_cached() -> None:
    engine = create_engine("sqlite://", echo=False)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        project_id = _project(session)
        _upsert_location_cache(
            session,
            project_id=project_id,
            query_text="Haiti",
            location_type="country",
            entry={"location": "Haiti"},
            geocode_type=None,
            geocode_layer=None,
            geocode_result=None,
            geometry_json=None,
            geometry_value=None,
            geometry_type_str=None,
            formatted_address=None,
            h3_cell=None,
            h3_resolution=None,
        )
        session.commit()
        assert _rows(session) == [], (
            "a failed lookup was cached, which suppresses every later retry"
        )


def test_a_resolved_lookup_is_still_cached() -> None:
    """The control: caching must still work, or this would be a silent regression."""
    engine = create_engine("sqlite://", echo=False)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        project_id = _project(session)
        _upsert_location_cache(
            session,
            project_id=project_id,
            query_text="Baltimore",
            location_type="city",
            entry={"location": "Baltimore, MD"},
            geocode_type="pelias_structured",
            geocode_layer="locality",
            geocode_result={"id": "pelias:baltimore"},
            geometry_json={"type": "Point", "coordinates": [-76.61, 39.29]},
            geometry_value=None,
            geometry_type_str="ST_Point",
            formatted_address="Baltimore, MD, USA",
            h3_cell=None,
            h3_resolution=None,
        )
        session.commit()
        rows = _rows(session)
        assert len(rows) == 1
        assert rows[0].normalized_query == "baltimore"


def test_a_lookup_that_named_a_provider_but_resolved_nothing_is_not_cached() -> None:
    """The guard keys on geometry, not on ``geocode_type``.

    Whether a provider name can survive onto a lookup that failed is not
    established anywhere in this codebase, so the guard does not depend on it.
    Nothing came back here -- no geometry and no result payload -- so nothing
    is remembered, even though the entry names a provider.

    The cost is that a genuine "no such place" is re-queried next run. This
    layer cannot tell a rejection from a real absence, which is the subject of
    this whole change, and only the second would be safe to cache.
    """
    engine = create_engine("sqlite://", echo=False)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        project_id = _project(session)
        _upsert_location_cache(
            session,
            project_id=project_id,
            query_text="Nowhere At All",
            location_type="city",
            entry={"location": "Nowhere At All"},
            geocode_type="nominatim",
            geocode_layer=None,
            geocode_result=None,
            geometry_json=None,
            geometry_value=None,
            geometry_type_str=None,
            formatted_address=None,
            h3_cell=None,
            h3_resolution=None,
        )
        session.commit()
        assert _rows(session) == []


def test_a_result_with_no_geometry_is_still_cached() -> None:
    """Geometry alone is the wrong test, and this is why.

    Five existing tests in this repo -- in ``test_geocode_layer_persisted``
    and ``test_persist_lock_order`` -- write a cache row from a result that
    carries no geometry. Keying the guard on geometry alone broke all five.

    Honest limit on this shape: it does not appear in the pilot's 243 cache
    rows at all (2 have neither geometry nor result, 3 have geometry without a
    result, 238 have both). So this pins the contract those tests encode
    rather than a case measured in production data.
    """
    engine = create_engine("sqlite://", echo=False)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        project_id = _project(session)
        _upsert_location_cache(
            session,
            project_id=project_id,
            query_text="El Salvador",
            location_type="country",
            entry={"location": "El Salvador"},
            geocode_type="pelias_structured",
            geocode_layer=None,
            geocode_result={"id": "iso-country:SV"},
            geometry_json=None,
            geometry_value=None,
            geometry_type_str=None,
            formatted_address="El Salvador",
            h3_cell=None,
            h3_resolution=None,
        )
        session.commit()
        assert len(_rows(session)) == 1
