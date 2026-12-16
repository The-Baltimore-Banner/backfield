"""PostgreSQL lock order: canonical delete, prune, merge, stylebook delete, and PostGIS rebind.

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
    Stylebook,
    StylebookActivity,
    StylebookLocationCanonical,
    SubstrateLocation,
)
from backfield_entities.catalog import stylebook_library
from backfield_entities.catalog.stylebook_library import create_stylebook, delete_stylebook
from backfield_entities.entities.location import delete as delete_module
from backfield_entities.entities.location import merge as merge_module
from backfield_entities.entities.location import persist as persist_module
from backfield_entities.geo import rebind_postgis
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlmodel import Session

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

_TILTED = {
    "type": "Polygon",
    "coordinates": [[[-76.7, 39.2], [-76.5, 39.25], [-76.5, 39.4], [-76.7, 39.4], [-76.7, 39.2]]],
}


def _engine() -> Any:
    return make_test_engine(_DATABASE_URL, connect_args={"options": "-c lock_timeout=10s"})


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


def _row_lock_state(engine: Any, canonical_id: str) -> str:
    """'locked' when another transaction holds the canonical row, else 'free'. Never waits."""
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            connection.execute(
                text("SELECT id FROM stylebook_location_canonical WHERE id = :c FOR UPDATE NOWAIT"),
                {"c": canonical_id},
            )
            return "free"
        except OperationalError as exc:
            sqlstate = getattr(exc.orig, "sqlstate", None) or getattr(exc.orig, "pgcode", None)
            if sqlstate == "55P03":
                return "locked"
            raise
        finally:
            transaction.rollback()


def _rebind_wait_state(
    engine: Any, rebind_pid: int, worker_pid: int, timeout: float
) -> dict[str, Any]:
    """Poll the rebind session until it waits on a lock that the worker holds.

    Returns the last state seen. The caller then probes the canonical row directly, because a
    transaction id does not by itself show that the rebind wrote anything.
    """
    statement = text(
        "SELECT a.wait_event_type, a.wait_event, "
        "COALESCE(CAST(:worker AS integer) = ANY(pg_blocking_pids(a.pid)), false) "
        "AS blocked_by_worker "
        "FROM pg_stat_activity a WHERE a.pid = :rebind"
    )
    state: dict[str, Any] = {}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with engine.connect() as connection:
            row = (
                connection.execute(statement, {"rebind": rebind_pid, "worker": worker_pid})
                .mappings()
                .first()
            )
        if row is not None:
            state = dict(row)
            if state["wait_event_type"] == "Lock" and state["blocked_by_worker"]:
                break
        time.sleep(0.05)
    return state


def _discard_partial(
    engine: Any, organization_id: int | None, project_id: int | None, *, project_committed: bool
) -> None:
    """Remove whatever a failed seed committed.

    The project tree goes only when the project committed; a recorded id alone is not proof.
    The organization is removed on every path, after the tree, since it was committed earlier.
    """
    if project_committed and project_id is not None:
        with Session(engine) as session:
            delete_test_project_tree(session, project_id)
            session.commit()
    if organization_id is None:
        return
    with Session(engine) as session:
        session.execute(
            BackfieldOrganization.__table__.delete().where(
                BackfieldOrganization.__table__.c.id == organization_id
            )
        )
        session.commit()


def _seed(engine: Any, *, places: int = 1) -> dict[str, Any]:
    """One organization, project, and stylebook, with unlinked saved places and two canonicals."""
    suffix = uuid4().hex[:8]
    organization_id: int | None = None
    project_id: int | None = None
    project_committed = False
    try:
        with Session(engine) as session:
            organization = BackfieldOrganization(name=f"Kind {suffix}", slug=f"lock-{suffix}")
            session.add(organization)
            session.flush()
            organization_id = int(organization.id)  # type: ignore[arg-type]
            session.commit()
            session.refresh(organization)
            project = BackfieldProject(
                **project_ownership_fields(session, organization_id),
                organization_id=organization_id,
                name=f"Kind {suffix}",
                slug=f"lock-{suffix}",
            )
            session.add(project)
            session.flush()
            project_id = int(project.id)  # type: ignore[arg-type]
            stylebook_id = int(project.stylebook_id)  # type: ignore[arg-type]
            session.commit()
            project_committed = True
            session.refresh(project)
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
    except BaseException:
        # Setup failed after a commit: remove what it committed, so the organization does not leak.
        _discard_partial(engine, organization_id, project_id, project_committed=project_committed)
        raise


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
                # Make the delete the session that detects a deadlock. The delete keeps the
                # default 1s deadlock_timeout, so its check runs first and it is the victim.
                # Setting deadlock_timeout needs a superuser role; CI and the dev URL use postgres.
                # The pin is reliable only when the cycle forms before the delete's first check.
                connection.execute(text("SET LOCAL deadlock_timeout = '30s'"))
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
def test_a_rebind_that_updates_a_canonical_first_does_not_deadlock_a_place_first_writer() -> None:
    """A, rebind: a rebind that writes a canonical must not hold it while it waits for a place.

    Schedule. A worker updates a saved place and keeps its transaction open. The main thread
    waits until the worker holds the place. It then runs the rebind in its own session. The
    test requires that the rebind waits on the worker's lock and holds no transaction id, so it
    has not written any row yet. Only then does the worker update the canonical and commit.
    Both transactions commit, and the rebind reports two rebound rows.

    If the rebind wrote the canonical before it locked the place, it would hold the canonical
    while it waits on the place. The observation would then fail, and the worker would wait on
    the canonical after it was released.
    """
    engine = _engine()
    seeded = _seed(engine)
    place = seeded["place_ids"][0]
    canonical = seeded["canonical_id"]
    try:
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
    except BaseException:
        # Setup failed after seeding: remove the seeded organization so it does not leak.
        _cleanup(engine, seeded)
        raise

    outcome: dict[str, Any] = {}
    rebind_pid: dict[str, int] = {}
    worker_holds_place = threading.Event()
    release_worker = threading.Event()
    rebind_ready = threading.Event()

    def worker() -> None:
        try:
            with engine.connect() as connection:
                transaction = connection.begin()
                outcome["worker_pid"] = int(
                    connection.execute(text("SELECT pg_backend_pid()")).scalar_one()
                )
                connection.execute(
                    text(
                        "/* kind_rebind_worker */ UPDATE substrate_location "
                        "SET geocode_type = 'nominatim' WHERE id = :p"
                    ),
                    {"p": place},
                )
                worker_holds_place.set()
                # Keep the place locked until the main thread has seen the rebind wait on it.
                if not release_worker.wait(timeout=20):
                    raise TimeoutError("the worker was never released")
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

    def rebind() -> None:
        try:
            with Session(engine) as session:
                try:
                    rebind_pid["pid"] = int(
                        session.execute(text("SELECT pg_backend_pid()")).scalar_one()
                    )
                    rebind_ready.set()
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
        finally:
            rebind_ready.set()

    worker_thread = threading.Thread(target=worker)
    rebind_thread = threading.Thread(target=rebind)
    try:
        worker_thread.start()
        outcome["worker_holds_place"] = worker_holds_place.wait(timeout=10)
        if outcome["worker_holds_place"]:
            rebind_thread.start()
            rebind_ready.wait(timeout=10)
            if "pid" in rebind_pid:
                outcome["rebind_wait"] = _rebind_wait_state(
                    engine,
                    rebind_pid["pid"],
                    int(outcome.get("worker_pid", -1)),
                    timeout=5.0,
                )
                # While the rebind waits on the place, the canonical must still be free. A
                # canonical-first rebind would already hold its row lock here.
                outcome["canonical_while_blocked"] = _row_lock_state(engine, canonical)
    finally:
        release_worker.set()
        worker_thread.join(timeout=20)
        if rebind_thread.ident is not None:
            rebind_thread.join(timeout=20)
        try:
            with Session(engine) as session:
                outcome["canonical_label"] = session.execute(
                    text("SELECT label FROM stylebook_location_canonical WHERE id = :c"),
                    {"c": canonical},
                ).scalar_one_or_none()
        finally:
            _cleanup(engine, seeded)

    wait_state = outcome.get("rebind_wait") or {}
    assert outcome.get("worker_holds_place") is True, outcome
    assert wait_state.get("wait_event_type") == "Lock", outcome
    assert wait_state.get("blocked_by_worker") is True, outcome
    assert outcome.get("canonical_while_blocked") == "free", outcome
    assert outcome.get("worker") == "committed", outcome
    assert outcome.get("rebind") == "committed", outcome
    assert outcome.get("rebound") == 2, outcome
    assert outcome.get("canonical_label") == "Worker label", outcome


def _seed_stylebook_target(engine: Any) -> dict[str, Any]:
    """The seeded organization and project, plus a second stylebook with one canonical.

    ``delete_stylebook`` refuses to delete the last stylebook of an organization, and it deletes
    only the stylebook it is given. The target is the non-default stylebook that holds
    the canonical.
    """
    seeded = _seed(engine)
    seeded["target_stylebook_id"] = None
    seeded["target_canonical_id"] = None
    try:
        suffix = uuid4().hex[:8]
        with Session(engine) as session:
            target = create_stylebook(
                session,
                organization_id=seeded["organization_id"],
                name=f"Kind target book {suffix}",
                is_default=False,
            )
            session.flush()
            target_id = int(target.id)  # type: ignore[arg-type]
            seeded["target_stylebook_id"] = target_id
            session.commit()
            session.refresh(target)
            canonical = StylebookLocationCanonical(
                stylebook_id=target_id,
                label="Kind library canon",
                slug=f"kind-library-canon-{suffix}",
                location_type="neighborhood",
                status="active",
                geometry_json=_TILTED,
            )
            session.add(canonical)
            session.flush()
            seeded["target_canonical_id"] = str(canonical.id)
            session.commit()
            session.refresh(canonical)
    except BaseException:
        # Setup failed after the seed committed: remove the target and the seeded tree.
        _cleanup_stylebook_target(engine, seeded)
        raise
    return seeded


def _cleanup_stylebook_target(engine: Any, seeded: dict[str, Any]) -> None:
    """Remove the target stylebook if a failed delete or seed left it behind, then the shared tree.

    The places of the project keep no link to the target's canonical, so the canonical can go.
    ``delete_test_project_tree`` removes only the project's own stylebook, so this runs first.
    Each step runs only when the seed recorded its id, so a seed that failed early is safe.
    """
    target_id = seeded.get("target_stylebook_id")
    if target_id is not None:
        with Session(engine) as session:
            session.execute(
                StylebookActivity.__table__.delete().where(
                    StylebookActivity.__table__.c.stylebook_id == target_id
                )
            )
            canonical_id = seeded.get("target_canonical_id")
            if canonical_id is not None:
                session.execute(
                    SubstrateLocation.__table__.update()
                    .where(
                        SubstrateLocation.__table__.c.stylebook_location_canonical_id
                        == canonical_id
                    )
                    .values(stylebook_location_canonical_id=None)
                )
            session.execute(
                StylebookLocationCanonical.__table__.delete().where(
                    StylebookLocationCanonical.__table__.c.stylebook_id == target_id
                )
            )
            session.execute(
                Stylebook.__table__.delete().where(Stylebook.__table__.c.id == target_id)
            )
            session.commit()
    _cleanup(engine, seeded)


def _run_library_delete_race(
    monkeypatch: pytest.MonkeyPatch,
    *,
    place_lock_active: bool,
    link_after_lock: bool = False,
    use_retry: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run ``delete_stylebook`` with a place linked after its read and before its canonical DELETE.

    The hook fires before the second call to ``lock_places_linked_to_canonicals``, the call in
    the canonical-tree step. That is the window after the read of the canonical ids. The hook
    commits a link from a place to the target canonical, then starts a worker that locks the
    place and waits for the canonical. ``place_lock_active=False`` removes the place lock, the
    code as it was before the fix.
    """
    engine = _engine()
    seeded = _seed_stylebook_target(engine)
    place = seeded["place_ids"][0]
    canonical = seeded["target_canonical_id"]
    outcome: dict[str, Any] = {}
    workers: list[threading.Thread] = []
    real_lock = stylebook_library.lock_places_linked_to_canonicals
    calls = {"count": 0}

    def link_then_start_worker() -> None:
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

    def hooked_lock(session: Any, canonical_ids: Any) -> None:
        calls["count"] += 1
        if calls["count"] == 2 and not link_after_lock:
            link_then_start_worker()
        if place_lock_active:
            real_lock(session, canonical_ids)
        if calls["count"] == 2 and link_after_lock:
            link_then_start_worker()

    monkeypatch.setattr(stylebook_library, "lock_places_linked_to_canonicals", hooked_lock)
    try:
        with Session(engine) as session:
            try:
                # use_retry=False runs one attempt, so a deadlock stays visible to the control.
                delete_fn = (
                    delete_stylebook if use_retry else stylebook_library._delete_stylebook_once
                )
                delete_fn(session, seeded["target_stylebook_id"])
                session.commit()
                outcome["delete"] = "committed"
            except Exception as exc:
                session.rollback()
                outcome["delete"] = f"{type(exc).__name__}: {exc}"
        for thread in workers:
            thread.join(timeout=20)
        outcome["lock_calls"] = calls["count"]
    finally:
        _cleanup_stylebook_target(engine, seeded)
    return outcome, seeded


@requires_postgres
def test_a_place_linked_after_the_read_does_not_deadlock_the_stylebook_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B, stylebook delete: a place linked after the canonical read must not deadlock the delete.

    The library delete locks the places linked to the canonicals before it deletes them. A
    worker that links a place between the read and the DELETE then waits on the place lock
    instead of holding the canonical, so both transactions commit.
    """
    outcome, _ = _run_library_delete_race(monkeypatch, place_lock_active=True)
    assert outcome.get("lock_calls") == 2, outcome
    assert outcome.get("worker_holds_place") is True, outcome
    assert outcome.get("worker_waited") is True, outcome
    assert outcome.get("delete") == "committed", outcome
    assert outcome.get("worker") == "committed", outcome


@requires_postgres
def test_negative_control_without_the_place_lock_deadlocks_the_stylebook_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control: the same schedule without the place lock must deadlock.

    This shows the race test above discriminates. If this test ever stops seeing a deadlock,
    the schedule no longer reaches the race, and the positive test proves nothing.
    """
    outcome, _ = _run_library_delete_race(monkeypatch, place_lock_active=False, use_retry=False)
    assert outcome.get("lock_calls") == 2, outcome
    assert outcome.get("worker_holds_place") is True, outcome
    failures = [str(outcome.get("delete")), str(outcome.get("worker"))]
    assert any("deadlock detected" in failure for failure in failures), outcome


@requires_postgres
def test_a_place_linked_after_the_place_lock_does_not_deadlock_the_stylebook_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Residual window: a link committed after the place lock, before the canonical DELETE.

    The place lock covers only links that exist when it runs. A link committed after it can
    still deadlock the canonical DELETE. PostgreSQL aborts the delete, and ``delete_stylebook``
    retries the whole transaction, so the delete and the link both commit with no deadlock error.
    """
    outcome, _ = _run_library_delete_race(monkeypatch, place_lock_active=True, link_after_lock=True)
    assert outcome.get("worker_waited") is True, outcome
    assert outcome.get("delete") == "committed", outcome
    assert outcome.get("worker") == "committed", outcome
    # The first attempt is two place-lock calls. More means the delete attempted again.
    assert outcome.get("lock_calls", 0) > 2, outcome
