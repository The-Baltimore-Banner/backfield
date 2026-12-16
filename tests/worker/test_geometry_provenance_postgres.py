"""PostgreSQL tests for geometry kind provenance (BBA1-5276 review findings F1, F2, F3).

Policy (operator-approved):

- When a canonical's shape is applied to a saved place and the shape is identical, the place
  keeps its own kind.
- When the shape changes, the place takes the canonical's kind, or NULL if the canonical has none.
  The kind is never derived from the shape alone.
- A rebind never relabels an existing kind.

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
from backfield_entities.geo import rebind_postgis as rebind_module
from backfield_entities.geo.rebind_postgis import rebind_missing_location_postgis_geometry
from sqlmodel import Session, create_engine, text

from tests.project_helpers import delete_test_project_tree, project_ownership_fields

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
    engine = create_engine(_DATABASE_URL, connect_args={"options": "-c lock_timeout=10s"})
    suffix = uuid4().hex[:8]
    organization_id: int | None = None
    project_id: int | None = None
    try:
        with Session(engine) as session:
            organization = BackfieldOrganization(
                name=f"Provenance {suffix}", slug=f"provenance-{suffix}"
            )
            session.add(organization)
            session.commit()
            session.refresh(organization)
            organization_id = int(organization.id)  # type: ignore[arg-type]
            project = BackfieldProject(
                **project_ownership_fields(session, organization_id),
                organization_id=organization_id,
                name=f"Provenance {suffix}",
                slug=f"provenance-{suffix}",
            )
            session.add(project)
            session.commit()
            session.refresh(project)
            project_id = int(project.id)  # type: ignore[arg-type]
            stylebook_id = int(project.stylebook_id)  # type: ignore[arg-type]
    except BaseException:
        # Setup failed after a commit: remove the organization, or the project tree, so it
        # does not leak. The teardown below runs only after a successful setup.
        with Session(engine) as session:
            if project_id is not None:
                delete_test_project_tree(session, project_id)
            elif organization_id is not None:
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


# F2: a rebind never relabels an existing llm_box or caller_box row.


@pytest.mark.parametrize(
    ("shape", "kind"),
    [(_TILTED, "llm_box"), (_BOX_B, "caller_box")],
    ids=["llm_box", "caller_box"],
)
def test_f2_rebind_does_not_relabel_existing_kind(scratch: Any, shape: dict, kind: str) -> None:
    engine, project_id, stylebook_id = scratch
    with Session(engine) as session:
        # The linker holds no geometry, so it is not a rebind candidate. It only lets the
        # stylebook filter pick the place.
        linker_id = _canonical(session, stylebook_id, geometry_json=None, geometry_kind=None)
        place_id = _place(
            session,
            project_id,
            geometry_json=shape,
            geometry_kind=kind,
            canonical_id=linker_id,
        )
        result = rebind_missing_location_postgis_geometry(
            session,
            stylebook_id=stylebook_id,
            project_id=project_id,
            dry_run=False,
        )
        session.commit()
        assert place_id in result.substrate_ids
    with Session(engine) as session:
        place = session.get(SubstrateLocation, place_id)
        assert place is not None
        assert place.geometry is not None
        assert place.geometry_kind == kind


# F3: a place that becomes eligible after the lock, before the update, is not updated.


def test_f3_rebind_skips_place_that_becomes_eligible_after_lock(
    scratch: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, project_id, stylebook_id = scratch
    with Session(engine) as session:
        # A canonical candidate runs first in the rebind. Its geometry call is the hook point,
        # after the place lock and before the saved-place update.
        canon_id = _canonical(session, stylebook_id, geometry_json=_BOX_B, geometry_kind=None)
        eligible_id = _place(
            session,
            project_id,
            geometry_json=_BOX_A,
            geometry_kind="boundary",
            canonical_id=canon_id,
        )
        late_id = _place(
            session,
            project_id,
            geometry_json=None,
            geometry_kind=None,
            canonical_id=canon_id,
        )
        # A JSON None is stored as the JSON literal null, which "IS NOT NULL" still matches.
        # The late row must be SQL NULL, or the rebind's lock select would lock it up front.
        session.execute(
            text("UPDATE substrate_location SET geometry_json = NULL WHERE id = :id"),
            {"id": late_id},
        )
        session.commit()

    real_geojson_to_wkt = rebind_module.geojson_to_wkt
    fired: list[bool] = []

    def make_late_place_eligible(geometry_json: Any) -> Any:
        if not fired:
            fired.append(True)
            # Another transaction commits the change. This row was not locked by the rebind,
            # because it was not eligible when the rebind took its lock.
            with Session(engine) as other:
                late = other.get(SubstrateLocation, late_id)
                assert late is not None
                late.geometry_json = _TILTED
                other.add(late)
                other.commit()
        return real_geojson_to_wkt(geometry_json)

    monkeypatch.setattr(rebind_module, "geojson_to_wkt", make_late_place_eligible)
    with Session(engine) as session:
        result = rebind_missing_location_postgis_geometry(
            session,
            stylebook_id=stylebook_id,
            project_id=project_id,
            dry_run=False,
        )
        session.commit()
    assert fired == [True]
    assert eligible_id in result.substrate_ids
    assert late_id not in result.substrate_ids
    with Session(engine) as session:
        late = session.get(SubstrateLocation, late_id)
        assert late is not None
        assert late.geometry is None
        eligible = session.get(SubstrateLocation, eligible_id)
        assert eligible is not None
        assert eligible.geometry is not None
