"""Two-session lock check: the upsert row lock against the backfill's primary share lock.

The geometry-kind backfill takes ``FOR SHARE`` on a primary location row while it computes a
label. The upsert takes ``FOR NO KEY UPDATE`` (``with_for_update(key_share=True)``) before it
merges a location. ``FOR SHARE`` conflicts with ``FOR NO KEY UPDATE``, so a merge waits for the
backfill to finish with that row. ``FOR KEY SHARE`` does not conflict with ``FOR SHARE``.

The test holds the backfill's lock in one session and tries the upsert lock in a second session
with a short ``lock_timeout``. A timeout means the second session waited on the first.

These tests need ``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL. Every row they create
has a unique slug, and the cleanup deletes only those rows.
"""

from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

import pytest
from backfield_db import BackfieldOrganization, BackfieldProject, SubstrateLocation
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, create_engine, select
from worker.substrate.entities.location import upsert as location_upsert

from tests.project_helpers import delete_test_project_tree, project_ownership_fields

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

requires_postgres = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

_CREATED_PROJECTS: list[int] = []


@pytest.fixture(autouse=True)
def _delete_created_rows() -> Any:
    """Delete the organization, project, stylebook, workspace, and rows each test created."""
    yield
    if not _CREATED_PROJECTS:
        return
    engine = create_engine(_DATABASE_URL)
    with Session(engine) as session:
        for project_id in _CREATED_PROJECTS:
            delete_test_project_tree(session, project_id)
    _CREATED_PROJECTS.clear()


def _location_id() -> int:
    """Create one project and one location row with unique identifiers; return the row id."""
    suffix = uuid4().hex[:10]
    engine = create_engine(_DATABASE_URL)
    organization_id: int | None = None
    project_id: int | None = None
    try:
        with Session(engine) as session:
            organization = BackfieldOrganization(name=f"Lock {suffix}", slug=f"lock-{suffix}")
            session.add(organization)
            session.commit()
            session.refresh(organization)
            organization_id = int(organization.id)  # type: ignore[arg-type]
            project = BackfieldProject(
                **project_ownership_fields(session, organization_id),
                organization_id=organization_id,
                name=f"Lock {suffix}",
                slug=f"lock-{suffix}",
            )
            session.add(project)
            session.commit()
            session.refresh(project)
            project_id = int(project.id)  # type: ignore[arg-type]
            _CREATED_PROJECTS.append(project_id)
            location = SubstrateLocation(
                project_id=project_id,
                name=f"Lock place {suffix}",
                normalized_name=f"lock place {suffix}",
                location_type="place",
            )
            session.add(location)
            session.commit()
            session.refresh(location)
            return int(location.id)  # type: ignore[arg-type]
    except BaseException:
        # The organization is committed before its project. Without a project, the fixture
        # cannot find it, so remove it here.
        if project_id is None and organization_id is not None:
            with Session(engine) as session:
                session.execute(
                    BackfieldOrganization.__table__.delete().where(
                        BackfieldOrganization.__table__.c.id == organization_id
                    )
                )
                session.commit()
        raise


def _try_lock(location_id: int, statement_lock: str) -> str:
    """Try one row lock in a fresh session. Return 'acquired' or 'blocked'.

    ``statement_lock`` is 'upsert' (the production helper) or 'key_share_read' (the contrast arm).
    """
    engine = create_engine(_DATABASE_URL)
    with Session(engine) as session:
        session.execute(text("SET LOCAL lock_timeout = '1500ms'"))
        try:
            if statement_lock == "upsert":
                location_upsert._lock_substrate_location_row(session, location_id)
            else:
                session.exec(
                    select(SubstrateLocation)
                    .where(SubstrateLocation.id == location_id)
                    .with_for_update(read=True, key_share=True)
                ).first()
            return "acquired"
        except OperationalError as exc:
            if "lock timeout" in str(exc).lower() or "canceling statement" in str(exc).lower():
                return "blocked"
            raise
        finally:
            session.rollback()


@requires_postgres
def test_upsert_lock_waits_for_backfill_primary_share_lock() -> None:
    """A worker merge blocks while the backfill holds FOR SHARE on the same primary row."""
    location_id = _location_id()
    engine = create_engine(_DATABASE_URL)
    with Session(engine) as holder:
        # The backfill's own primary lock: FOR SHARE (with_for_update(read=True)).
        holder.exec(
            select(SubstrateLocation)
            .where(SubstrateLocation.id == location_id)
            .with_for_update(read=True)
        ).first()
        assert _try_lock(location_id, "upsert") == "blocked"
        holder.rollback()


@requires_postgres
def test_key_share_read_does_not_wait_for_backfill_primary_share_lock() -> None:
    """Contrast arm: FOR KEY SHARE does not conflict with the backfill's FOR SHARE."""
    location_id = _location_id()
    engine = create_engine(_DATABASE_URL)
    with Session(engine) as holder:
        holder.exec(
            select(SubstrateLocation)
            .where(SubstrateLocation.id == location_id)
            .with_for_update(read=True)
        ).first()
        assert _try_lock(location_id, "key_share_read") == "acquired"
        holder.rollback()
