"""PostgreSQL lock order: the backfill against a worker that links a saved place to a canonical.

The backfill locks a saved place first (FOR SHARE), then its canonical (FOR UPDATE). A worker that
links a saved place to a canonical locks the saved place first (its UPDATE), then checks the
canonical's foreign key (FOR KEY SHARE). The two sessions take the rows in the same order.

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
from sqlmodel import Session

from tests.project_helpers import (
    dispose_test_engines,  # noqa: F401 (autouse fixture)
    make_test_engine,
    project_ownership_fields,
)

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
    return make_test_engine(_DATABASE_URL, connect_args={"options": "-c lock_timeout=10s"})


def _wait_for_backend_lock_wait(engine: Any, pid: int, timeout: float = 10.0) -> bool:
    """True when backend ``pid`` is blocked on a heavyweight lock. Other sessions are ignored."""
    statement = text(
        "SELECT count(*) FROM pg_stat_activity "
        "WHERE datname = current_database() AND pid = :pid AND wait_event_type = 'Lock'"
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with engine.connect() as connection:
            if connection.execute(statement, {"pid": pid}).scalar_one() > 0:
                return True
        time.sleep(0.05)
    return False


def _seed(engine: Any) -> dict[str, Any]:
    """Create one org, project, stylebook, saved place, and canonical whose primary is the place.

    Each id is recorded before the commit that makes it real. A failure at any step removes
    whatever already committed, so a partial seed never leaks.
    """
    suffix = uuid4().hex[:8]
    ids: dict[str, Any] = {}
    try:
        with Session(engine) as session:
            organization = BackfieldOrganization(name=f"Order {suffix}", slug=f"order-{suffix}")
            session.add(organization)
            session.flush()
            ids["organization_id"] = int(organization.id)  # type: ignore[arg-type]
            session.commit()
            session.refresh(organization)
            project = BackfieldProject(
                **project_ownership_fields(session, ids["organization_id"]),
                organization_id=ids["organization_id"],
                name=f"Order {suffix}",
                slug=f"order-{suffix}",
            )
            session.add(project)
            session.flush()
            ids["project_id"] = int(project.id)  # type: ignore[arg-type]
            ids["stylebook_id"] = int(project.stylebook_id)  # type: ignore[arg-type]
            session.commit()
            session.refresh(project)
            place = SubstrateLocation(
                project_id=ids["project_id"],
                name=f"Order place {suffix}",
                normalized_name=f"order place {suffix}",
                location_type="place",
                geocode_type="natural_llm_estimate",
            )
            assign_geojson_geometry(session, place, _TILTED)
            place.geometry_kind = None
            session.add(place)
            session.flush()
            ids["place_id"] = int(place.id)  # type: ignore[arg-type]
            session.commit()
            session.refresh(place)
            canonical = StylebookLocationCanonical(
                stylebook_id=ids["stylebook_id"],
                label="Order canon",
                slug=f"order-canon-{suffix}",
                location_type="neighborhood",
                primary_substrate_location_id=ids["place_id"],
                status="active",
            )
            assign_geojson_geometry(session, canonical, _TILTED)
            canonical.geometry_kind = None
            session.add(canonical)
            session.flush()
            ids["canonical_id"] = str(canonical.id)
            session.commit()
            session.refresh(canonical)
        return ids
    except BaseException:
        _cleanup_partial_seed(engine, ids)
        raise


def _cleanup_partial_seed(engine: Any, ids: dict[str, Any]) -> None:
    """Remove a partial seed: the whole project tree if it committed, else the organization."""
    if {"organization_id", "project_id", "stylebook_id"} <= ids.keys():
        _cleanup(engine, ids)
        return
    if "organization_id" in ids:
        with Session(engine) as session:
            session.execute(
                BackfieldOrganization.__table__.delete().where(
                    BackfieldOrganization.__table__.c.id == ids["organization_id"]
                )
            )
            session.commit()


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
def test_a_worker_that_links_a_place_to_the_canonical_does_not_deadlock_the_backfill() -> None:
    """The backfill and a worker that links a place to a canonical take the same two locks in the
    same order: the place first, then the canonical. Both must finish without a deadlock error.

    Schedule. The worker locks the saved place (its UPDATE) and keeps the transaction open. The
    backfill starts and must wait. The backfill waits on the place with place-first order, or on
    the worker's canonical write with canonical-first order. The schedule waits until some
    backend is blocked on a lock, then the worker writes the canonical link.

    Place-first: the backfill has no canonical lock yet, so the worker's canonical write passes.
    The worker commits, and the backfill then takes the canonical. Both commit.
    Canonical-first: the backfill holds the canonical, the worker's write waits on it, and the
    backfill waits on the worker's place. That is a deadlock, and this test fails.
    """
    engine = _engine()
    seeded = _seed(engine)
    try:
        table = StylebookLocationCanonical.__table__
        place = seeded["place_id"]
        canon = seeded["canonical_id"]
        with Session(engine) as session:
            primary_tuple = backfill_module._load_primaries(session, {place})[place]

        outcome: dict[str, Any] = {}
        worker = engine.connect()
        worker_tx = worker.begin()
        thread: threading.Thread | None = None
        try:
            worker.execute(
                text(
                    "/* geometry_kind_lock_order_worker */ UPDATE substrate_location "
                    "SET geocode_type = 'nominatim' WHERE id = :p"
                ),
                {"p": place},
            )

            def backfill() -> None:
                try:
                    with Session(engine) as session:
                        outcome["backfill_pid"] = int(
                            session.execute(text("SELECT pg_backend_pid()")).scalar_one()
                        )
                        unchanged = backfill_module._lock_primary_then_canonical(
                            session, table, canon, place, primary_tuple
                        )
                        session.commit()
                        outcome["backfill"] = f"committed unchanged={unchanged}"
                except Exception as exc:
                    outcome["backfill"] = f"{type(exc).__name__}: {exc}"

            thread = threading.Thread(target=backfill)
            thread.start()
            deadline = time.monotonic() + 10.0
            while "backfill_pid" not in outcome and time.monotonic() < deadline:
                time.sleep(0.02)
            backfill_pid = int(outcome.get("backfill_pid", -1))
            # Wait for this backfill backend specifically, not for any blocked session.
            outcome["someone_waits"] = _wait_for_backend_lock_wait(engine, backfill_pid)
            try:
                worker.execute(
                    text(
                        "/* geometry_kind_lock_order_worker */ UPDATE substrate_location "
                        "SET stylebook_location_canonical_id = :c WHERE id = :p"
                    ),
                    {"c": canon, "p": place},
                )
                worker_tx.commit()
                outcome["worker"] = "committed"
            except Exception as exc:
                worker_tx.rollback()
                outcome["worker"] = f"{type(exc).__name__}: {exc}"
        finally:
            # Runs on every path: a failed step must not leave the place locked or a thread alive.
            if worker_tx.is_active:
                worker_tx.rollback()
            worker.close()
            if thread is not None:
                thread.join(timeout=20)
                assert not thread.is_alive(), "backfill thread did not finish"

        assert outcome.get("someone_waits") is True, outcome
        assert outcome.get("worker") == "committed", outcome
        assert outcome.get("backfill", "").startswith("committed"), outcome
    finally:
        _cleanup(engine, seeded)
