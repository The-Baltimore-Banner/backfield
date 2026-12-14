"""PostgreSQL lock order: the backfill against a worker that links a saved place to a canonical.

The backfill locks a canonical row first (FOR UPDATE), then its primary saved place (FOR SHARE).
A worker that links a saved place to a canonical locks the saved place first (its UPDATE), then
checks the canonical's foreign key (FOR KEY SHARE). When the canonical's primary is that saved
place, the two sessions take the same two rows in opposite orders.

Every test creates its own organization, project, stylebook, and rows, and deletes them afterward.
``lock_timeout`` bounds every wait, so a wait cannot hang the run.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any
from uuid import uuid4

import pytest
from backfield_db import (
    BackfieldOrganization,
    BackfieldProject,
    BackfieldWorkspace,
    Stylebook,
    StylebookLocationCanonical,
    SubstrateLocation,
)
from backfield_entities.geo import geometry_kind_backfill as backfill_module
from backfield_entities.geo.geometry_bind import assign_geojson_geometry
from sqlalchemy import text
from sqlmodel import Session, create_engine

from tests.project_helpers import project_ownership_fields

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

requires_postgres = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

_TILTED = {
    "type": "Polygon",
    "coordinates": [[[-76.7, 39.2], [-76.5, 39.25], [-76.5, 39.4], [-76.7, 39.4], [-76.7, 39.2]]],
}


def _engine() -> Any:
    return create_engine(_DATABASE_URL, connect_args={"options": "-c lock_timeout=10s"})


def _wait_for_lock_waiter(engine: Any, marker: str, timeout: float = 10.0) -> bool:
    statement = text(
        "SELECT count(*) FROM pg_stat_activity "
        "WHERE datname = current_database() AND pid <> pg_backend_pid() "
        "AND wait_event_type = 'Lock' AND query ILIKE :marker"
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with engine.connect() as connection:
            if connection.execute(statement, {"marker": f"%{marker}%"}).scalar_one() > 0:
                return True
        time.sleep(0.05)
    return False


def _seed(engine: Any) -> dict[str, Any]:
    """Create one org, project, stylebook, saved place, and canonical whose primary is the place."""
    suffix = uuid4().hex[:8]
    with Session(engine) as session:
        organization = BackfieldOrganization(name=f"Order {suffix}", slug=f"order-{suffix}")
        session.add(organization)
        session.commit()
        session.refresh(organization)
        organization_id = int(organization.id)  # type: ignore[arg-type]
        project = BackfieldProject(
            **project_ownership_fields(session, organization_id),
            organization_id=organization_id,
            name=f"Order {suffix}",
            slug=f"order-{suffix}",
        )
        session.add(project)
        session.commit()
        session.refresh(project)
        project_id = int(project.id)  # type: ignore[arg-type]
        stylebook_id = int(project.stylebook_id)  # type: ignore[arg-type]
        place = SubstrateLocation(
            project_id=project_id,
            name=f"Order place {suffix}",
            normalized_name=f"order place {suffix}",
            location_type="place",
            geocode_type="natural_llm_estimate",
        )
        assign_geojson_geometry(session, place, _TILTED)
        place.geometry_kind = None
        session.add(place)
        session.commit()
        session.refresh(place)
        place_id = int(place.id)  # type: ignore[arg-type]
        canonical = StylebookLocationCanonical(
            stylebook_id=stylebook_id,
            label="Order canon",
            slug=f"order-canon-{suffix}",
            location_type="neighborhood",
            primary_substrate_location_id=place_id,
            status="active",
        )
        assign_geojson_geometry(session, canonical, _TILTED)
        canonical.geometry_kind = None
        session.add(canonical)
        session.commit()
        session.refresh(canonical)
        return {
            "organization_id": organization_id,
            "project_id": project_id,
            "stylebook_id": stylebook_id,
            "place_id": place_id,
            "canonical_id": str(canonical.id),
        }


def _cleanup(engine: Any, seeded: dict[str, Any]) -> None:
    """Delete only the rows this test created, by its own ids."""
    with Session(engine) as session:
        session.execute(
            SubstrateLocation.__table__.update()
            .where(SubstrateLocation.__table__.c.project_id == seeded["project_id"])
            .values(stylebook_location_canonical_id=None)
        )
        session.execute(
            StylebookLocationCanonical.__table__.delete().where(
                StylebookLocationCanonical.__table__.c.stylebook_id == seeded["stylebook_id"]
            )
        )
        session.execute(
            SubstrateLocation.__table__.delete().where(
                SubstrateLocation.__table__.c.project_id == seeded["project_id"]
            )
        )
        session.execute(
            BackfieldProject.__table__.delete().where(
                BackfieldProject.__table__.c.id == seeded["project_id"]
            )
        )
        session.execute(
            BackfieldWorkspace.__table__.delete().where(
                BackfieldWorkspace.__table__.c.stylebook_id == seeded["stylebook_id"]
            )
        )
        session.execute(
            Stylebook.__table__.delete().where(Stylebook.__table__.c.id == seeded["stylebook_id"])
        )
        session.execute(
            BackfieldOrganization.__table__.delete().where(
                BackfieldOrganization.__table__.c.id == seeded["organization_id"]
            )
        )
        session.commit()


@requires_postgres
@pytest.mark.xfail(
    strict=True,
    reason=(
        "BBA1-5276 lock order: the backfill locks canonical then place; a worker that links a "
        "place to a canonical locks the place then the canonical. Reproduced as a PostgreSQL "
        "deadlock. Remove this marker when the lock order is fixed."
    ),
)
def test_a_worker_that_links_a_place_to_the_canonical_does_not_deadlock_the_backfill() -> None:
    """The backfill holds the canonical and waits for the place. A worker holds the place and waits
    for the canonical. Both must finish without a deadlock error.

    Schedule. The backfill locks the canonical row FOR UPDATE, using the same helper as the
    backfill. The worker updates the place and links it to that canonical, so its foreign-key
    check waits for the canonical. The backfill then takes FOR SHARE on the place, which the
    worker's update holds, so it waits too. PostgreSQL must abort one side with a deadlock error.
    """
    engine = _engine()
    seeded = _seed(engine)
    try:
        table = StylebookLocationCanonical.__table__
        place = seeded["place_id"]
        canon = seeded["canonical_id"]
        with Session(engine) as session:
            primary_tuple = backfill_module._load_primaries(session, {place})[place]

        outcome: dict[str, str] = {}
        worker_started: list[threading.Thread] = []

        def worker() -> None:
            try:
                with engine.connect() as connection:
                    transaction = connection.begin()
                    connection.execute(
                        text(
                            "/* geometry_kind_lock_order_worker */ UPDATE substrate_location "
                            "SET geocode_type = 'nominatim', stylebook_location_canonical_id = :c "
                            "WHERE id = :p"
                        ),
                        {"c": canon, "p": place},
                    )
                    transaction.commit()
                    outcome["worker"] = "committed"
            except Exception as exc:
                outcome["worker"] = f"{type(exc).__name__}: {exc}"

        with Session(engine) as session:
            backfill_module._lock_canonical_row(session, table, canon)
            thread = threading.Thread(target=worker)
            worker_started.append(thread)
            thread.start()
            waiting = _wait_for_lock_waiter(engine, "geometry_kind_lock_order_worker")
            outcome["worker_waited"] = str(waiting)
            try:
                unchanged = backfill_module._primary_unchanged_under_lock(
                    session, place, primary_tuple
                )
                session.commit()
                outcome["backfill"] = f"committed unchanged={unchanged}"
            except Exception as exc:
                session.rollback()
                outcome["backfill"] = f"{type(exc).__name__}: {exc}"
        worker_started[0].join(timeout=20)

        assert outcome.get("worker_waited") == "True", outcome
        assert outcome.get("worker") == "committed", outcome
        assert outcome.get("backfill", "").startswith("committed"), outcome
    finally:
        _cleanup(engine, seeded)
