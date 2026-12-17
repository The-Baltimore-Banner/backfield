"""PostgreSQL tests for geometry kind provenance (BBA1-5276 review finding F1).

Policy (operator-approved):

- When a canonical's shape is applied to a saved place and the shape is identical, the place
  keeps its own kind.
- When the shape changes, the place takes the canonical's kind, or NULL if the canonical has none.
  The kind is never derived from the shape alone.

Every test creates its own organization, project, stylebook, and rows, and deletes them afterward.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import pytest
from backfield_db import (
    BackfieldOrganization,
    BackfieldProject,
    StylebookLocationCanonical,
    SubstrateLocation,
)
from backfield_entities.entities.location.geometry_apply import (
    apply_canonical_geometry_to_substrates,
)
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

# Axis-aligned rectangle: fits viewport_box and caller_box.
_BOX_A = {
    "type": "Polygon",
    "coordinates": [
        [[-76.65, 39.31], [-76.62, 39.31], [-76.62, 39.33], [-76.65, 39.33], [-76.65, 39.31]]
    ],
}
_BOX_B = {
    "type": "Polygon",
    "coordinates": [
        [[-76.60, 39.20], [-76.55, 39.20], [-76.55, 39.25], [-76.60, 39.25], [-76.60, 39.20]]
    ],
}
# Tilted quadrilateral: not a rectangle, so a shape-derived kind is boundary.
_TILTED = {
    "type": "Polygon",
    "coordinates": [[[-76.7, 39.2], [-76.5, 39.25], [-76.5, 39.4], [-76.7, 39.4], [-76.7, 39.2]]],
}

pytestmark = requires_postgres


@pytest.fixture
def scratch(request: pytest.FixtureRequest) -> Iterator[tuple[Any, int, int]]:
    """Yield (engine, project_id, stylebook_id). The organization and rows are deleted afterward."""
    # lock_timeout turns an unexpected lock wait into an error, not a hang.
    engine = make_test_engine(_DATABASE_URL, connect_args={"options": "-c lock_timeout=10s"})
    suffix = uuid4().hex[:8]
    organization_id: int | None = None
    project_id: int | None = None
    try:
        with Session(engine) as session:
            organization = BackfieldOrganization(
                name=f"Provenance {suffix}", slug=f"provenance-{suffix}"
            )
            session.add(organization)
            # Record each generated id after flush and before commit, so a failed commit or
            # refresh still leaves the id that the cleanup branch needs.
            session.flush()
            organization_id = int(organization.id)  # type: ignore[arg-type]
            session.commit()
            project = BackfieldProject(
                **project_ownership_fields(session, organization_id),
                organization_id=organization_id,
                name=f"Provenance {suffix}",
                slug=f"provenance-{suffix}",
            )
            session.add(project)
            session.flush()
            project_id = int(project.id)  # type: ignore[arg-type]
            stylebook_id = int(project.stylebook_id)  # type: ignore[arg-type]
            session.commit()
    except BaseException:
        # Setup failed after a commit: remove the organization, or the project tree, so it
        # does not leak. The teardown below runs only after a successful setup.
        # The project tree goes first; it returns at once when the project never committed.
        # The organization is then removed by its recorded id on every path.
        with Session(engine) as session:
            if project_id is not None:
                delete_test_project_tree(session, project_id)
                session.commit()
        if organization_id is not None:
            with Session(engine) as session:
                session.execute(
                    BackfieldOrganization.__table__.delete().where(
                        BackfieldOrganization.__table__.c.id == organization_id
                    )
                )
                session.commit()
        raise
    yield engine, project_id, stylebook_id
    with Session(engine) as session:
        delete_test_project_tree(session, project_id)
        session.commit()


def _canonical(
    session: Session,
    stylebook_id: int,
    *,
    geometry_json: dict[str, Any] | None,
    geometry_kind: str | None,
) -> str:
    suffix = uuid4().hex[:8]
    canon = StylebookLocationCanonical(
        stylebook_id=stylebook_id,
        label=f"Provenance canon {suffix}",
        slug=f"provenance-canon-{suffix}",
        location_type="neighborhood",
        status="active",
        geometry_json=geometry_json,
        geometry_kind=geometry_kind,
    )
    session.add(canon)
    session.commit()
    session.refresh(canon)
    return str(canon.id)


def _place(
    session: Session,
    project_id: int,
    *,
    geometry_json: dict[str, Any] | None,
    geometry_kind: str | None,
    canonical_id: str | None,
) -> int:
    suffix = uuid4().hex[:8]
    place = SubstrateLocation(
        project_id=project_id,
        name=f"Provenance place {suffix}",
        normalized_name=f"provenance place {suffix}",
        location_type="place",
        identity_fingerprint=f"fp-provenance-{suffix}",
        stylebook_location_canonical_id=canonical_id,
        geometry_json=geometry_json,
        geometry_type="Polygon" if geometry_json else None,
        geometry=None,
        geometry_kind=geometry_kind,
    )
    session.add(place)
    session.commit()
    session.refresh(place)
    return int(place.id)  # type: ignore[arg-type]


# F1: apply path keeps the saved place's kind when the shape is identical.


def test_f1_apply_identical_shape_keeps_place_boundary_kind(scratch: Any) -> None:
    engine, project_id, stylebook_id = scratch
    with Session(engine) as session:
        canon_id = _canonical(session, stylebook_id, geometry_json=_BOX_A, geometry_kind="llm_box")
        place_id = _place(
            session,
            project_id,
            geometry_json=_BOX_A,
            geometry_kind="boundary",
            canonical_id=canon_id,
        )
        canon = session.get(StylebookLocationCanonical, canon_id)
        assert canon is not None
        result = apply_canonical_geometry_to_substrates(
            session,
            canon=canon,
            substrate_ids=[place_id],
            visible_project_ids=[project_id],
        )
        session.commit()
        assert result.updated_ids == (place_id,)
    with Session(engine) as session:
        place = session.get(SubstrateLocation, place_id)
        assert place is not None
        assert place.geometry_kind == "boundary"


# F1: a changed shape takes the canonical's kind.


def test_f1_apply_changed_shape_takes_canonical_caller_box(scratch: Any) -> None:
    engine, project_id, stylebook_id = scratch
    with Session(engine) as session:
        canon_id = _canonical(
            session, stylebook_id, geometry_json=_BOX_B, geometry_kind="caller_box"
        )
        place_id = _place(
            session,
            project_id,
            geometry_json=_BOX_A,
            geometry_kind="boundary",
            canonical_id=canon_id,
        )
        canon = session.get(StylebookLocationCanonical, canon_id)
        assert canon is not None
        apply_canonical_geometry_to_substrates(
            session,
            canon=canon,
            substrate_ids=[place_id],
            visible_project_ids=[project_id],
        )
        session.commit()
    with Session(engine) as session:
        place = session.get(SubstrateLocation, place_id)
        assert place is not None
        assert place.geometry_json == _BOX_B
        assert place.geometry_kind == "caller_box"


# F1: a changed shape with a canonical that has no kind gets NULL, not a shape-derived kind.


def test_f1_apply_changed_shape_with_null_canonical_kind_gets_null(scratch: Any) -> None:
    engine, project_id, stylebook_id = scratch
    with Session(engine) as session:
        canon_id = _canonical(session, stylebook_id, geometry_json=_TILTED, geometry_kind=None)
        place_id = _place(
            session,
            project_id,
            geometry_json=_BOX_A,
            geometry_kind="viewport_box",
            canonical_id=canon_id,
        )
        canon = session.get(StylebookLocationCanonical, canon_id)
        assert canon is not None
        apply_canonical_geometry_to_substrates(
            session,
            canon=canon,
            substrate_ids=[place_id],
            visible_project_ids=[project_id],
        )
        session.commit()
    with Session(engine) as session:
        place = session.get(SubstrateLocation, place_id)
        assert place is not None
        assert place.geometry_json == _TILTED
        assert place.geometry_kind is None
