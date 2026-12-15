"""Explicit helpers for test projects under strict tenancy metadata."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Final

import pytest
from backfield_db import (
    BackfieldOrganization,
    BackfieldProject,
    BackfieldWorkspace,
    Stylebook,
    StylebookLocationCanonical,
    SubstrateLocation,
    SubstrateLocationCache,
    SubstrateLocationMention,
    SubstrateLocationMentionOccurrence,
)
from sqlalchemy.engine import Engine
from sqlmodel import Session, col, create_engine, select

_UNSET: Final = object()
_TEST_ENGINES: list[Engine] = []


def make_test_engine(url: str, **kwargs: Any) -> Engine:
    """Create an engine that ``dispose_test_engines`` disposes after the test.

    A closed session returns its connection to the engine's pool, so an engine that is never
    disposed keeps idle PostgreSQL connections until garbage collection.
    """
    engine = create_engine(url, **kwargs)
    _TEST_ENGINES.append(engine)
    return engine


@pytest.fixture(autouse=True)
def dispose_test_engines() -> Iterator[None]:
    """Dispose every engine made by ``make_test_engine`` after each test in the module."""
    yield
    while _TEST_ENGINES:
        _TEST_ENGINES.pop().dispose()


def project_ownership_fields(
    session: Session,
    organization_id: int,
    *,
    workspace_id: int | None | object = _UNSET,
    stylebook_id: int | None | object = _UNSET,
) -> dict[str, int]:
    """Return only missing project ownership fields, creating valid test rows as needed."""
    organization_id = int(organization_id)
    workspace = None
    if workspace_id is not _UNSET and workspace_id is not None:
        workspace = session.get(BackfieldWorkspace, int(workspace_id))
        if workspace is None or int(workspace.organization_id) != organization_id:
            raise ValueError("test project workspace must belong to its organization")

    stylebook = None
    if stylebook_id is not _UNSET and stylebook_id is not None:
        stylebook = session.get(Stylebook, int(stylebook_id))
        if stylebook is None or int(stylebook.organization_id) != organization_id:
            raise ValueError("test project Stylebook must belong to its organization")
    elif workspace is not None:
        stylebook = session.get(Stylebook, int(workspace.stylebook_id))

    if stylebook is None:
        stylebook = session.exec(
            select(Stylebook)
            .where(Stylebook.organization_id == organization_id)
            .order_by(col(Stylebook.is_default).desc(), col(Stylebook.id).asc())
        ).first()
    if stylebook is None:
        stylebook = Stylebook(
            organization_id=organization_id,
            name=f"Test Stylebook {organization_id}",
            slug=f"test-stylebook-{organization_id}",
            is_default=True,
        )
        session.add(stylebook)
        session.flush()

    if workspace is None:
        workspace = session.exec(
            select(BackfieldWorkspace)
            .where(
                BackfieldWorkspace.organization_id == organization_id,
                BackfieldWorkspace.stylebook_id == int(stylebook.id),
            )
            .order_by(col(BackfieldWorkspace.id).asc())
        ).first()
    if workspace is None:
        workspace = BackfieldWorkspace(
            organization_id=organization_id,
            stylebook_id=int(stylebook.id),
            name=f"Test Workspace {organization_id}",
            slug=f"test-workspace-{organization_id}-{int(stylebook.id)}",
        )
        session.add(workspace)
        session.flush()

    fields: dict[str, int] = {}
    if workspace_id is _UNSET or workspace_id is None:
        fields["workspace_id"] = int(workspace.id)
    if stylebook_id is _UNSET or stylebook_id is None:
        fields["stylebook_id"] = int(stylebook.id)
    return fields


def delete_test_project_tree(session: Session, project_id: int) -> None:
    """Delete one test project and every row the test created with it, found by its own ids.

    The rows go in this order: mention rows, cache rows, the canonical link on saved places,
    canonicals of the test stylebook, saved places, the project, the workspace, the stylebook,
    and the organization. The canonical link is cleared before the canonicals are deleted,
    because a saved place and a canonical each hold a foreign key to the other with no
    ON DELETE rule.
    """
    project = session.get(BackfieldProject, int(project_id))
    if project is None:
        return
    organization_id = int(project.organization_id)
    workspace_id = int(project.workspace_id)
    stylebook_id = int(project.stylebook_id)
    location = SubstrateLocation.__table__
    location_ids = select(location.c.id).where(location.c.project_id == int(project_id))
    mention = SubstrateLocationMention.__table__
    mention_ids = select(mention.c.id).where(mention.c.location_id.in_(location_ids))

    session.execute(
        SubstrateLocationMentionOccurrence.__table__.delete().where(
            SubstrateLocationMentionOccurrence.__table__.c.location_mention_id.in_(mention_ids)
        )
    )
    session.execute(mention.delete().where(mention.c.location_id.in_(location_ids)))
    session.execute(
        SubstrateLocationCache.__table__.delete().where(
            SubstrateLocationCache.__table__.c.project_id == int(project_id)
        )
    )
    session.execute(
        location.update()
        .where(location.c.project_id == int(project_id))
        .values(stylebook_location_canonical_id=None)
    )
    session.execute(
        StylebookLocationCanonical.__table__.delete().where(
            StylebookLocationCanonical.__table__.c.stylebook_id == stylebook_id
        )
    )
    session.execute(location.delete().where(location.c.project_id == int(project_id)))
    project_table = BackfieldProject.__table__
    session.execute(project_table.delete().where(project_table.c.id == int(project_id)))
    workspace_table = BackfieldWorkspace.__table__
    session.execute(workspace_table.delete().where(workspace_table.c.id == workspace_id))
    session.execute(Stylebook.__table__.delete().where(Stylebook.__table__.c.id == stylebook_id))
    session.execute(
        BackfieldOrganization.__table__.delete().where(
            BackfieldOrganization.__table__.c.id == organization_id
        )
    )
    session.commit()
