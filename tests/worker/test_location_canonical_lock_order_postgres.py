"""PostgreSQL lock order: canonical delete, prune, merge, and PostGIS rebind against place writers.

The worker takes a saved place's row lock first (its UPDATE), then the canonical's row lock.
Each test below runs a real function in one thread and a worker in another thread. The worker
holds a place, then waits for the canonical. The function must not hold the canonical while it
waits for that place.

Every test creates its own organization, project, stylebook, and rows, and deletes them with
``delete_test_project_tree``. ``lock_timeout`` bounds every wait.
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
    StylebookActivity,
    StylebookLocationCanonical,
    SubstrateLocation,
)
from backfield_entities.entities.location import delete as delete_module
from backfield_entities.entities.location import merge as merge_module
from backfield_entities.entities.location import persist as persist_module
from backfield_entities.geo import rebind_postgis
from sqlalchemy import text
from sqlmodel import Session, create_engine

from tests.project_helpers import delete_test_project_tree, project_ownership_fields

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


def _blocked_by(engine: Any, pid: int, timeout: float = 10.0) -> bool:
    """True when some session waits on a lock that the session ``pid`` holds."""
    statement = text(
        "SELECT count(*) FROM pg_stat_activity "
        "WHERE wait_event_type = 'Lock' AND :pid = ANY(pg_blocking_pids(pid))"
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with engine.connect() as connection:
            if connection.execute(statement, {"pid": pid}).scalar_one() > 0:
                return True
        time.sleep(0.05)
    return False


def _holds_transaction(engine: Any, pid: int, timeout: float) -> bool:
    """True when session ``pid`` has written in its open transaction (it holds a transaction id)."""
    statement = text(
        "SELECT count(*) FROM pg_locks WHERE pid = :pid AND locktype = 'transactionid' AND granted"
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with engine.connect() as connection:
            if connection.execute(statement, {"pid": pid}).scalar_one() > 0:
                return True
        time.sleep(0.05)
    return False


def _seed(engine: Any, *, places: int = 1) -> dict[str, Any]:
    """One organization, project, and stylebook, with unlinked saved places and two canonicals."""
    suffix = uuid4().hex[:8]
    with Session(engine) as session:
        organization = BackfieldOrganization(name=f"Kind {suffix}", slug=f"lock-{suffix}")
        session.add(organization)
        session.commit()
        session.refresh(organization)
        organization_id = int(organization.id)  # type: ignore[arg-type]
        project = BackfieldProject(
            **project_ownership_fields(session, organization_id),
            organization_id=organization_id,
            name=f"Kind {suffix}",
            slug=f"lock-{suffix}",
        )
        session.add(project)
        session.commit()
        session.refresh(project)
        project_id = int(project.id)  # type: ignore[arg-type]
        stylebook_id = int(project.stylebook_id)  # type: ignore[arg-type]
        place_ids: list[int] = []
        for index in range(places):
            place = SubstrateLocation(
                project_id=project_id,
                name=f"Kind place {suffix} {index}",
                normalized_name=f"kind place {suffix} {index}",
                location_type="place",
                geocode_type="natural_llm_estimate",
                geometry_json=_TILTED,
            )
            session.add(place)
            session.commit()
            session.refresh(place)
            place_ids.append(int(place.id))  # type: ignore[arg-type]
        canonical = StylebookLocationCanonical(
            stylebook_id=stylebook_id,
            label="Kind canon",
            slug=f"kind-canon-{suffix}",
            location_type="neighborhood",
            status="active",
            geometry_json=_TILTED,
        )
        target = StylebookLocationCanonical(
            stylebook_id=stylebook_id,
            label="Kind target",
            slug=f"kind-target-{suffix}",
            location_type="neighborhood",
            status="active",
        )
        session.add(canonical)
        session.add(target)
        session.commit()
        session.refresh(canonical)
        session.refresh(target)
        return {
            "organization_id": organization_id,
            "project_id": project_id,
            "stylebook_id": stylebook_id,
            "place_ids": place_ids,
            "canonical_id": str(canonical.id),
            "target_id": str(target.id),
        }


def _cleanup(engine: Any, seeded: dict[str, Any]) -> None:
    """Delete the rows this test created, by its own ids. The activity rows that a delete or
    merge writes go first, because the stylebook cannot be deleted while they reference it."""
    with Session(engine) as session:
        session.execute(
            StylebookActivity.__table__.delete().where(
                StylebookActivity.__table__.c.stylebook_id == seeded["stylebook_id"]
            )
        )
        delete_test_project_tree(session, seeded["project_id"])
        session.commit()


def _start_worker(
    engine: Any,
    outcome: dict[str, Any],
    *,
    place: int,
    canonical: str,
    label: str,
    holds_place: threading.Event,
) -> threading.Thread:
    """A worker that locks the place, waits until the function under test waits on it, then
    updates the canonical. Without the fix the function holds the canonical while it waits on the
    place, and the two deadlock."""

    def run() -> None:
        try:
            with engine.connect() as connection:
                transaction = connection.begin()
                pid = int(connection.execute(text("SELECT pg_backend_pid()")).scalar_one())
                outcome["worker_pid"] = pid
                connection.execute(
                    text(
                        "/* kind_lock_order_worker */ UPDATE substrate_location "
                        "SET geocode_type = 'nominatim' WHERE id = :p"
                    ),
                    {"p": place},
                )
                holds_place.set()
                outcome["worker_waited"] = _blocked_by(engine, pid)
                connection.execute(
                    text(
                        "/* kind_lock_order_worker */ UPDATE stylebook_location_canonical "
                        "SET label = :label WHERE id = :c"
                    ),
                    {"c": canonical, "label": label},
                )
                transaction.commit()
                outcome["worker"] = "committed"
        except Exception as exc:
            outcome["worker"] = f"{type(exc).__name__}: {exc}"

    thread = threading.Thread(target=run)
    thread.start()
    return thread


@requires_postgres
def test_a_place_linked_after_the_read_does_not_deadlock_the_canonical_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B, delete: a place linked after the delete reads the links must not deadlock the delete.

    Schedule. The delete reads the linked places (none). A hook then commits a link from a
    place to the canonical, and starts a worker. The worker locks the place and waits until
    the delete waits on that place. The worker then updates the canonical. Without the fix the
    delete already holds the canonical, so the two deadlock. With the fix the delete locks the
    place before the canonical, so the worker waits and then both commit.
    """
    engine = _engine()
    seeded = _seed(engine)
    place = seeded["place_ids"][0]
    canonical = seeded["canonical_id"]
    outcome: dict[str, Any] = {}
    workers: list[threading.Thread] = []
    real_record = delete_module.record_canonical_deleted

    def link_then_start_worker(session: Any, **kwargs: Any) -> Any:
        with engine.connect() as connection:
            transaction = connection.begin()
            connection.execute(
                text(
                    "/* kind_lock_order_link */ UPDATE substrate_location "
                    "SET stylebook_location_canonical_id = :c, canonical_link_status = 'linked' "
                    "WHERE id = :p"
                ),
                {"c": canonical, "p": place},
            )
            transaction.commit()
        holds_place = threading.Event()
        workers.append(
            _start_worker(
                engine,
                outcome,
                place=place,
                canonical=canonical,
                label="Worker",
                holds_place=holds_place,
            )
        )
        outcome["worker_holds_place"] = holds_place.wait(timeout=10)
        return real_record(session, **kwargs)

    monkeypatch.setattr(delete_module, "record_canonical_deleted", link_then_start_worker)
    try:
        with Session(engine) as session:
            try:
                delete_module.delete_location_canonical_and_requeue(
                    session,
                    stylebook_id=seeded["stylebook_id"],
                    organization_id=seeded["organization_id"],
                    canonical_id=canonical,
                )
                session.commit()
                outcome["delete"] = "committed"
            except Exception as exc:
                session.rollback()
                outcome["delete"] = f"{type(exc).__name__}: {exc}"
        for thread in workers:
            thread.join(timeout=20)
        assert outcome.get("worker_holds_place") is True, outcome
        assert outcome.get("worker_waited") is True, outcome
        assert outcome.get("delete") == "committed", outcome
        assert outcome.get("worker") == "committed", outcome
    finally:
        _cleanup(engine, seeded)


@requires_postgres
def test_a_place_linked_after_the_read_does_not_deadlock_the_canonical_prune(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B, prune: the same race as the delete, through the ingest prune path."""
    engine = _engine()
    seeded = _seed(engine)
    place = seeded["place_ids"][0]
    canonical = seeded["canonical_id"]
    outcome: dict[str, Any] = {}
    workers: list[threading.Thread] = []
    real_record = persist_module.record_canonical_deleted

    def link_then_start_worker(session: Any, **kwargs: Any) -> Any:
        with engine.connect() as connection:
            transaction = connection.begin()
            connection.execute(
                text(
                    "/* kind_lock_order_link */ UPDATE substrate_location "
                    "SET stylebook_location_canonical_id = :c, canonical_link_status = 'linked' "
                    "WHERE id = :p"
                ),
                {"c": canonical, "p": place},
            )
            transaction.commit()
        holds_place = threading.Event()
        workers.append(
            _start_worker(
                engine,
                outcome,
                place=place,
                canonical=canonical,
                label="Worker",
                holds_place=holds_place,
            )
        )
        outcome["worker_holds_place"] = holds_place.wait(timeout=10)
        return real_record(session, **kwargs)

    monkeypatch.setattr(persist_module, "record_canonical_deleted", link_then_start_worker)
    try:
        with Session(engine) as session:
            try:
                persist_module._delete_pruned_location_canonical(
                    session,
                    stylebook_id=seeded["stylebook_id"],
                    canon=session.get(StylebookLocationCanonical, canonical),  # type: ignore[arg-type]
                )
                session.commit()
                outcome["prune"] = "committed"
            except Exception as exc:
                session.rollback()
                outcome["prune"] = f"{type(exc).__name__}: {exc}"
        for thread in workers:
            thread.join(timeout=20)
        assert outcome.get("worker_holds_place") is True, outcome
        assert outcome.get("worker_waited") is True, outcome
        assert outcome.get("prune") == "committed", outcome
        assert outcome.get("worker") == "committed", outcome
    finally:
        _cleanup(engine, seeded)


@requires_postgres
def test_a_place_linked_after_the_read_does_not_deadlock_the_canonical_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B, merge: the same race as the delete, through the merge of source into target."""
    engine = _engine()
    seeded = _seed(engine)
    place = seeded["place_ids"][0]
    source = seeded["canonical_id"]
    target = seeded["target_id"]
    outcome: dict[str, Any] = {}
    workers: list[threading.Thread] = []
    real_record = merge_module.record_canonical_merged

    def link_then_start_worker(session: Any, **kwargs: Any) -> Any:
        with engine.connect() as connection:
            transaction = connection.begin()
            connection.execute(
                text(
                    "/* kind_lock_order_link */ UPDATE substrate_location "
                    "SET stylebook_location_canonical_id = :c, canonical_link_status = 'linked' "
                    "WHERE id = :p"
                ),
                {"c": source, "p": place},
            )
            transaction.commit()
        holds_place = threading.Event()
        workers.append(
            _start_worker(
                engine,
                outcome,
                place=place,
                canonical=source,
                label="Worker",
                holds_place=holds_place,
            )
        )
        outcome["worker_holds_place"] = holds_place.wait(timeout=10)
        return real_record(session, **kwargs)

    monkeypatch.setattr(merge_module, "record_canonical_merged", link_then_start_worker)
    try:
        with Session(engine) as session:
            try:
                merge_module.merge_location_canonical_into(
                    session,
                    stylebook_id=seeded["stylebook_id"],
                    organization_id=seeded["organization_id"],
                    source_canonical_id=source,
                    target_canonical_id=target,
                )
                session.commit()
                outcome["merge"] = "committed"
            except Exception as exc:
                session.rollback()
                outcome["merge"] = f"{type(exc).__name__}: {exc}"
        for thread in workers:
            thread.join(timeout=20)
        assert outcome.get("worker_holds_place") is True, outcome
        assert outcome.get("worker_waited") is True, outcome
        assert outcome.get("merge") == "committed", outcome
        assert outcome.get("worker") == "committed", outcome
    finally:
        _cleanup(engine, seeded)


@requires_postgres
def test_a_rebind_that_updates_a_canonical_first_does_not_deadlock_a_place_first_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A, rebind: the rebind must not hold a canonical while it waits for a saved place.

    Schedule. The rebind updates the canonical row (its PostGIS column is missing). A hook then
    starts a worker. The worker updates the saved place (which the rebind updates later) and
    then waits, up to a few seconds, until the rebind has written. It then updates the
    canonical. Without the fix the rebind holds the canonical and waits on the place, so the
    two deadlock. With the fix the rebind locks every candidate place before its first
    canonical update, so the worker waits for the rebind to commit and both finish.
    """
    engine = _engine()
    seeded = _seed(engine)
    place = seeded["place_ids"][0]
    canonical = seeded["canonical_id"]
    with Session(engine) as session:
        # A stylebook-scoped rebind only visits saved places linked into that stylebook.
        session.execute(
            text(
                "UPDATE substrate_location SET geometry = NULL, "
                "stylebook_location_canonical_id = :c, canonical_link_status = 'linked' "
                "WHERE id = :p"
            ),
            {"p": place, "c": canonical},
        )
        session.execute(
            text("UPDATE stylebook_location_canonical SET geometry = NULL WHERE id = :c"),
            {"c": canonical},
        )
        session.commit()

    outcome: dict[str, Any] = {}
    workers: list[threading.Thread] = []
    rebind_pid: dict[str, int] = {}
    worker_has_place = threading.Event()

    def worker() -> None:
        try:
            with engine.connect() as connection:
                transaction = connection.begin()
                connection.execute(
                    text(
                        "/* kind_rebind_worker */ UPDATE substrate_location "
                        "SET geocode_type = 'nominatim' WHERE id = :p"
                    ),
                    {"p": place},
                )
                worker_has_place.set()
                # Wait a bounded time for the rebind to write the canonical, then write it too.
                _holds_transaction(engine, rebind_pid["pid"], timeout=3.0)
                connection.execute(
                    text(
                        "/* kind_rebind_worker */ UPDATE stylebook_location_canonical "
                        "SET label = 'Worker label' WHERE id = :c"
                    ),
                    {"c": canonical},
                )
                transaction.commit()
                outcome["worker"] = "committed"
        except Exception as exc:
            outcome["worker"] = f"{type(exc).__name__}: {exc}"

    real_assign = rebind_postgis.assign_geojson_geometry

    def assign_then_start_worker(session: Any, row: Any, geojson: Any) -> Any:
        result = real_assign(session, row, geojson)
        if isinstance(row, StylebookLocationCanonical) and not workers:
            thread = threading.Thread(target=worker)
            workers.append(thread)
            thread.start()
            outcome["worker_has_place"] = worker_has_place.wait(timeout=5)
        return result

    monkeypatch.setattr(rebind_postgis, "assign_geojson_geometry", assign_then_start_worker)
    try:
        with Session(engine) as session:
            try:
                rebind_pid["pid"] = int(
                    session.execute(text("SELECT pg_backend_pid()")).scalar_one()
                )
                report = rebind_postgis.rebind_missing_location_postgis_geometry(
                    session,
                    stylebook_id=seeded["stylebook_id"],
                    project_id=seeded["project_id"],
                    dry_run=False,
                )
                session.commit()
                outcome["rebind"] = "committed"
                outcome["rebound"] = report.rebound_count
                outcome["substrate_ids"] = report.substrate_ids
                outcome["canonical_ids"] = report.canonical_ids
                outcome["skipped"] = [(s.table, s.reason) for s in report.skipped]
            except Exception as exc:
                session.rollback()
                outcome["rebind"] = f"{type(exc).__name__}: {exc}"
        for thread in workers:
            thread.join(timeout=20)
        assert outcome.get("rebind") == "committed", outcome
        assert outcome.get("worker") == "committed", outcome
        assert outcome.get("rebound") == 2, outcome
    finally:
        _cleanup(engine, seeded)
