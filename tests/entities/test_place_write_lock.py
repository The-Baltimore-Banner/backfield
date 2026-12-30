"""The place write lock: its bookkeeping, and the guard that finds a write without it."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from backfield_db import BackfieldOrganization, StylebookLocationAlias, StylebookLocationCanonical
from backfield_entities.catalog.bootstrap import ensure_default_stylebook_for_organization
from backfield_entities.entities.location.persist import create_standalone_canonical
from backfield_entities.geo.boundary_lock import hold_boundary_shapes
from backfield_entities.geo.place_write_lock import (
    PlaceWriteLockOrderError,
    hold_place_writes,
    hold_place_writes_for_all_organizations,
    hold_place_writes_for_project,
    hold_place_writes_for_stylebook,
    place_writes_are_held,
)
from backfield_entities.geo.transaction_marks import is_marked
from sqlalchemy import delete
from sqlmodel import Session, SQLModel, create_engine, select

from tests.place_write_guard import _violations


@pytest.fixture
def session() -> Iterator[Session]:
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as opened:
        for number in (1, 2):
            opened.add(BackfieldOrganization(id=number, name=f"O{number}", slug=f"o{number}"))
        opened.commit()
        yield opened
    engine.dispose()


def test_the_lock_ends_with_the_transaction(session: Session) -> None:
    assert not place_writes_are_held(session)
    hold_place_writes(session, organization_id=1)
    assert place_writes_are_held(session)
    assert place_writes_are_held(session, 1)
    assert not place_writes_are_held(session, 2)
    session.commit()
    assert not place_writes_are_held(session, 1)
    hold_place_writes(session, organization_id=1)
    session.rollback()
    assert not place_writes_are_held(session)


def test_a_rollback_to_a_savepoint_ends_a_lock_that_was_taken_in_it(session: Session) -> None:
    savepoint = session.begin_nested()
    hold_place_writes(session, organization_id=1)
    assert place_writes_are_held(session, 1)
    savepoint.rollback()
    assert not place_writes_are_held(session, 1)

    hold_place_writes(session, organization_id=1)
    with pytest.raises(ValueError), session.begin_nested():
        assert place_writes_are_held(session, 1)
        raise ValueError
    assert place_writes_are_held(session, 1)


def test_the_lock_comes_before_the_boundary_lock(session: Session) -> None:
    hold_boundary_shapes(session)
    with pytest.raises(PlaceWriteLockOrderError):
        hold_place_writes(session, organization_id=1)
    session.rollback()
    hold_place_writes(session, organization_id=1)
    hold_boundary_shapes(session)
    hold_place_writes(session, organization_id=1)  # it is held already
    with pytest.raises(PlaceWriteLockOrderError):
        hold_place_writes(session, organization_id=2)


def test_rows_are_read_again_after_the_wait_and_a_pending_change_is_kept(session: Session) -> None:
    first = session.get(BackfieldOrganization, 1)
    second = session.get(BackfieldOrganization, 2)
    assert first is not None and second is not None
    session.connection().exec_driver_sql(
        "UPDATE backfield_organization SET name = 'changed by another' WHERE id = 1"
    )
    second.name = "changed here"
    hold_place_writes(session, organization_id=1)
    assert first.name == "changed by another"
    assert second.name == "changed here"


def test_the_organization_is_found_from_a_project_or_a_stylebook(session: Session) -> None:
    book = ensure_default_stylebook_for_organization(session, 2)
    session.commit()
    hold_place_writes_for_stylebook(session, int(book.id))  # type: ignore[arg-type]
    assert place_writes_are_held(session, 2)
    assert not place_writes_are_held(session, 1)
    session.rollback()
    hold_place_writes_for_project(session, 999)
    assert not place_writes_are_held(session)


def test_a_second_call_for_all_organizations_does_nothing(session: Session) -> None:
    hold_place_writes_for_all_organizations(session)
    assert place_writes_are_held(session, 1) and place_writes_are_held(session, 2)
    hold_boundary_shapes(session)
    session.add(BackfieldOrganization(id=3, name="New", slug="new"))
    hold_place_writes_for_all_organizations(session)


def _found_by_the_guard() -> list[str]:
    """What the guard of this test recorded. It is emptied, so that the test does not fail."""
    found = list(_violations)
    _violations.clear()
    return found


def _route(session: Session, *, stylebook_id: int, label: str) -> None:
    """Call the inner function from code that looks like a file of an application."""
    source = "def route(create, **values):\n    create(**values)\n"
    module: dict[str, Any] = {}
    exec(compile(source, "/repo/apps/some-api/src/some_api/route.py", "exec"), module)
    module["route"](
        create_standalone_canonical, session=session, stylebook_id=stylebook_id, label=label
    )


def test_the_guard_finds_application_code_that_writes_without_the_lock(session: Session) -> None:
    book_id = int(ensure_default_stylebook_for_organization(session, 1).id)  # type: ignore[arg-type]
    session.commit()

    create_standalone_canonical(session, stylebook_id=book_id, label="Easton")
    assert _found_by_the_guard() == []  # its caller takes the lock, and this test is the caller

    _route(session, stylebook_id=book_id, label="Dover")
    found = _found_by_the_guard()
    assert found and found[0].endswith("apps/some-api/src/some_api/route.py:2 route")
    session.commit()

    hold_place_writes(session, organization_id=1)
    _route(session, stylebook_id=book_id, label="Salisbury")
    session.commit()
    assert _found_by_the_guard() == []


@pytest.mark.parametrize("kind", ["bulk delete", "row lock", "text", "read"])
def test_the_guard_looks_at_statements(
    session: Session, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    from sqlalchemy import text

    from tests import place_write_guard

    monkeypatch.setattr(place_write_guard, "_application_frames", lambda: ["application"])
    statement = {
        "bulk delete": delete(StylebookLocationAlias),
        "row lock": select(StylebookLocationCanonical).with_for_update(key_share=True),
        "text": text("UPDATE substrate_location SET name = name"),
        "read": select(StylebookLocationCanonical),
    }[kind]
    session.execute(statement)
    assert bool(_found_by_the_guard()) is (kind != "read")
    hold_place_writes(session, organization_id=1)
    session.execute(statement)
    assert _found_by_the_guard() == []


def test_a_test_can_seed_rows_without_the_lock(session: Session) -> None:
    book_id = int(ensure_default_stylebook_for_organization(session, 1).id)  # type: ignore[arg-type]
    session.add(StylebookLocationCanonical(stylebook_id=book_id, label="Dover", slug="dover"))
    session.commit()
    assert _found_by_the_guard() == []


def test_the_marks_of_a_mock_session_end() -> None:
    """A mock makes a new parent for each parent. The search once filled the memory with them."""
    assert is_marked(MagicMock(), "x") is False
