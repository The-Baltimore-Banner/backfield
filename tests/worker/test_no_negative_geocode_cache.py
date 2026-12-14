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


def test_a_known_no_match_from_a_working_provider_is_still_cached() -> None:
    """A provider that answered "no such place" told us something worth keeping.

    It is identified by ``geocode_type`` being set: the router recorded which
    provider answered. Only the case where nothing at all came back is dropped.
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
        assert len(_rows(session)) == 1
