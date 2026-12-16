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
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, text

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


# The rebind lock set is bounded by the limit: the excluded place is never locked.


def _lock_state(engine: Any, location_id: int, mode: str = "FOR UPDATE NOWAIT") -> str:
    """Return 'locked' when another transaction blocks ``mode`` on the row, else 'free'.

    ``mode`` is the probe's own lock clause. Use it to test lock strength, not only presence.
    """
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            connection.execute(
                text(f"SELECT id FROM substrate_location WHERE id = :id {mode}"),
                {"id": location_id},
            )
            return "free"
        except OperationalError as exc:
            # psycopg 3 exposes the SQLSTATE as ``sqlstate``; psycopg 2 as ``pgcode``.
            sqlstate = getattr(exc.orig, "sqlstate", None) or getattr(exc.orig, "pgcode", None)
            if sqlstate == "55P03":
                return "locked"
            raise
        finally:
            transaction.rollback()


def test_rebind_with_limit_one_locks_only_the_place_it_updates(
    scratch: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, project_id, _stylebook_id = scratch
    with Session(engine) as session:
        first_id = _place(
            session, project_id, geometry_json=_BOX_A, geometry_kind="boundary", canonical_id=None
        )
        second_id = _place(
            session, project_id, geometry_json=_BOX_B, geometry_kind="boundary", canonical_id=None
        )
        for place_id in (first_id, second_id):
            session.execute(
                text("UPDATE substrate_location SET geometry = NULL WHERE id = :id"),
                {"id": place_id},
            )
        session.commit()

    real_geojson_to_wkt = rebind_module.geojson_to_wkt
    states: dict[str, str] = {}

    def probe_locks_while_rebind_is_open(geometry_json: Any) -> Any:
        # Runs inside the rebind transaction, after its candidate lock is taken.
        if "first" not in states:
            states["first"] = _lock_state(engine, first_id)
            states["second"] = _lock_state(engine, second_id)
        return real_geojson_to_wkt(geometry_json)

    # Strength: the rebind holds FOR NO KEY UPDATE, which lets a FOR KEY SHARE probe through. A
    # regression to FOR UPDATE would block it, and the check below would report "locked".
    states_key_share: dict[str, str] = {}
    real_probe = probe_locks_while_rebind_is_open

    def probe_with_key_share(geometry_json: Any) -> Any:
        if "key_share" not in states_key_share:
            states_key_share["key_share"] = _lock_state(engine, first_id, "FOR KEY SHARE NOWAIT")
        return real_probe(geometry_json)

    monkeypatch.setattr(rebind_module, "geojson_to_wkt", probe_with_key_share)
    with Session(engine) as session:
        result = rebind_missing_location_postgis_geometry(
            session, project_id=project_id, dry_run=False, limit=1
        )
        # Probe again before the commit: the rebind must not have locked the excluded place
        # at any point in its transaction, not only at the first hook call.
        states["after_rebind"] = _lock_state(engine, second_id)
        session.commit()
    # The updated place is locked while the rebind is open; the excluded place stays free.
    assert states == {"first": "locked", "second": "free", "after_rebind": "free"}, states
    assert states_key_share == {"key_share": "free"}, states_key_share
    assert result.substrate_ids == (first_id,), result
