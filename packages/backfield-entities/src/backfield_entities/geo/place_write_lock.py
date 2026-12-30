"""One lock for each organization, held by every transaction that writes its places.

A story save, an edit by a person, a cleanup, and a boundary load all read place rows, decide
something, and write. When two of them run at the same time, one can decide from rows that the
other has just changed. So each transaction that writes a saved place, a location mention, a
location of the Stylebook, or a location search document takes this lock first. Only one of them
runs at a time in an organization. Other organizations do not wait.

It is a PostgreSQL advisory lock that ends with the transaction. Three rules:

1. Take it before any other lock: before ``geo.boundary_lock``, before the turn of a merge
   (``entities.location.linked_locks``), and before a lock on a row. Taking it after the boundary
   lock raises ``PlaceWriteLockOrderError``, because a boundary load takes the two in this order.
2. Take it before you read the rows. When it is taken late, the rows in the session are read
   again at their next use. A row that is gone by then raises an error at that use.
3. Do not call a model, a geocoder, or another service while you hold it. A commit releases it, so
   take it again after a commit that is in the middle of the work.

``tests/place_write_guard.py`` makes a test fail when application code writes without the lock.
"""

from __future__ import annotations

from collections.abc import Iterable

from backfield_db import BackfieldOrganization, BackfieldProject, Stylebook
from backfield_entities.geo.boundary_lock import boundary_lock_is_held
from backfield_entities.geo.transaction_marks import is_marked, mark
from sqlalchemy import text
from sqlmodel import Session, select

_LOCK_KIND = 0x62706C77  # "bplw", the first of the two keys
_ANY = "place_writes"
_ALL = "place_writes:all"


class PlaceWriteLockOrderError(RuntimeError):
    """The transaction already holds the boundary lock, so waiting here could be a deadlock."""


def _mark_name(organization_id: int) -> str:
    return f"place_writes:{organization_id}"


def place_writes_are_held(session: Session, organization_id: int | None = None) -> bool:
    """True when this transaction holds the lock, of this organization or of any."""
    if organization_id is None:
        return is_marked(session, _ANY)
    return is_marked(session, _mark_name(int(organization_id)))


def _database_says_held(session: Session, organization_id: int) -> bool:
    if session.get_bind().dialect.name != "postgresql":
        return False
    return bool(
        session.execute(
            text(
                "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype = 'advisory' "
                "AND pid = pg_backend_pid() AND granted AND objsubid = 2 "
                "AND classid = :kind AND objid = :organization_id)"
            ),
            {"kind": _LOCK_KIND, "organization_id": organization_id},
        ).scalar_one()
    )


def hold_place_writes(session: Session, *, organization_id: int) -> None:
    """Wait for the lock of the organization and hold it until the transaction ends."""
    hold_place_writes_for_organizations(session, [organization_id])


def hold_place_writes_for_organizations(session: Session, organization_ids: Iterable[int]) -> None:
    """Hold the locks of several organizations. They are taken in ascending id order.

    For a transaction that changes rows of more than one organization. Give all of them in one
    call: a second call with a lower id could wait for a transaction that waits for this one.
    """
    wanted = [
        organization_id
        for organization_id in sorted({int(value) for value in organization_ids})
        if not place_writes_are_held(session, organization_id)
    ]
    if not wanted:
        return
    if boundary_lock_is_held(session):
        # A savepoint that ended well took the marks with it, and PostgreSQL kept the locks.
        wanted = [value for value in wanted if not _database_says_held(session, value)]
        if not wanted:
            return
        raise PlaceWriteLockOrderError(
            "Take the place write lock before the boundary lock: see geo.place_write_lock"
        )
    if session.get_bind().dialect.name == "postgresql":
        for organization_id in wanted:
            session.execute(
                text("SELECT pg_advisory_xact_lock(:kind, :organization_id)"),
                {"kind": _LOCK_KIND, "organization_id": organization_id},
            )
    for organization_id in wanted:
        mark(session, _mark_name(organization_id))
    mark(session, _ANY)
    # Another transaction can have changed the rows that this session read before it had the lock.
    session.flush()
    session.expire_all()


def hold_place_writes_for_all_organizations(session: Session) -> None:
    """For a boundary load or a maintenance command that can change places of any organization.

    A second call in the same transaction does nothing. An organization that was made in between
    has no lock here, and its first save waits for the boundary lock.
    """
    if is_marked(session, _ALL):
        return
    with session.no_autoflush:
        organization_ids = session.exec(select(BackfieldOrganization.id)).all()
    hold_place_writes_for_organizations(
        session, [value for value in organization_ids if value is not None]
    )
    mark(session, _ALL)


def hold_place_writes_for_project(session: Session, project_id: int) -> None:
    """``hold_place_writes`` for the organization of the project, if the project exists."""
    with session.no_autoflush:
        organization_id = session.exec(
            select(BackfieldProject.organization_id).where(BackfieldProject.id == project_id)
        ).first()
    if organization_id is not None:
        hold_place_writes(session, organization_id=int(organization_id))


def hold_place_writes_for_stylebook(session: Session, stylebook_id: int) -> None:
    """``hold_place_writes`` for the organization that owns the Stylebook."""
    with session.no_autoflush:
        organization_id = session.exec(
            select(Stylebook.organization_id).where(Stylebook.id == stylebook_id)
        ).first()
    if organization_id is not None:
        hold_place_writes(session, organization_id=int(organization_id))
