"""The 2026-12-04 loss, through the real persist path.

This test deliberately imports nothing from the guard and names no exception.
It drives ``persist_from_consolidated`` the way DBOutput does, and asserts only
on geometry that is actually stored. So it is a statement about behaviour, not
about implementation, and the SAME FILE runs unchanged against ``origin/main``:
there it fails, because the geometry is gone.

That matters because a test that calls the reset and the guard directly would
still pass if the guard were wired up wrongly -- counting after the delete,
sitting outside the transaction, or running after an intermediate commit.
"""

from __future__ import annotations

import os
from uuid import uuid4

import pytest
from backfield_db import (
    AgateGraph,
    AgateRun,
    BackfieldOrganization,
    BackfieldProject,
    BackfieldWorkspace,
    SubstrateLocation,
    SubstrateLocationMention,
)
from backfield_entities.catalog.bootstrap import (
    ensure_default_stylebook_for_organization,
)
from sqlalchemy import func
from sqlmodel import Session, create_engine, select
from worker.substrate import persist_from_consolidated

from tests.project_helpers import project_ownership_fields

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

requires_postgres = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

ARTICLE_URL = "https://e.test/geoguard-wiring"
CHICAGO_POINT = {"type": "Point", "coordinates": [-87.6298, 41.8781]}


def _places(*, with_geometry: bool) -> dict:
    """One city. With geometry, or with the geocoder having produced none.

    ``with_geometry=False`` is the 2026-12-04 shape, and it is NOT the same as
    an empty payload: the place was still extracted and a mention is still
    written. Only the geometry is missing, because every geocoder call was
    returning HTTP 401.
    """
    geocode: dict | None = None
    if with_geometry:
        geocode = {
            "geocode_type": "pelias",
            "result": {
                "id": "pelias:chicago",
                "formatted_address": "Chicago, IL, USA",
                "geometry": CHICAGO_POINT,
            },
        }
    city = {
        "id": "city:1",
        "original_text": "Chicago",
        "description": "Mentioned as the setting for the story.",
        "role_in_story": "Setting",
        "nature": "primary",
        "nature_secondary_tags": ["context"],
        "location": "Chicago, IL",
        "type": "city",
    }
    if geocode is not None:
        city["geocode"] = geocode
    return {
        "areas": {
            "states": [],
            "counties": [],
            "cities": [city],
            "neighborhoods": [],
            "regions": [],
            "other": [],
        },
        "points": [],
        "needs_review": [],
    }


def _stored_geometry_count(session: Session, *, url: str) -> int:
    """Mentions with real geometry behind them, for the article at ``url``."""
    from backfield_db import SubstrateArticle

    article_id = session.scalar(
        select(SubstrateArticle.id).where(SubstrateArticle.url == url)
    )
    if article_id is None:
        return 0
    return int(
        session.scalar(
            select(func.count())
            .select_from(SubstrateLocationMention)
            .join(
                SubstrateLocation,
                SubstrateLocation.id == SubstrateLocationMention.location_id,
            )
            .where(
                SubstrateLocationMention.article_id == int(article_id),
                SubstrateLocationMention.deleted == False,  # noqa: E712
                SubstrateLocation.geometry.is_not(None),
            )
        )
        or 0
    )


def _bootstrap(session: Session, suffix: str) -> int:
    org = BackfieldOrganization(name=f"GeoWire {suffix}", slug=f"geowire-{suffix}")
    session.add(org)
    session.commit()
    session.refresh(org)
    oid = int(org.id)  # type: ignore[arg-type]
    stylebook = ensure_default_stylebook_for_organization(session, oid)
    workspace = BackfieldWorkspace(
        organization_id=oid,
        stylebook_id=int(stylebook.id),  # type: ignore[arg-type]
        name="Workspace",
        slug=f"geowire-ws-{suffix}",
    )
    session.add(workspace)
    session.commit()
    session.refresh(workspace)
    project = BackfieldProject(
        **project_ownership_fields(session, oid, workspace_id=int(workspace.id)),
        organization_id=oid,
        name=f"GeoWire {suffix}",
        slug=f"geowire-{suffix}",
        workspace_id=int(workspace.id),  # type: ignore[arg-type]
    )
    session.add(project)
    session.commit()
    session.refresh(project)
    return int(project.id)  # type: ignore[arg-type]


@requires_postgres
def test_a_replace_persist_with_no_geometry_leaves_the_stored_geometry_alone() -> None:
    suffix = uuid4().hex[:12]
    url = f"{ARTICLE_URL}-{suffix}"
    engine = create_engine(_DATABASE_URL)
    graph_id = f"graph-geowire-{suffix}"

    with Session(engine) as session:
        project_id = _bootstrap(session, suffix)
        # Postgres enforces the run -> graph foreign key that SQLite does not.
        session.add(
            AgateGraph(
                id=graph_id,
                name=f"GeoWire {suffix}",
                spec_json="{}",
                project_id=project_id,
            )
        )
        session.commit()
        for n in (1, 2):
            session.add(
                AgateRun(
                    id=f"run-geowire-{suffix}-{n}",
                    graph_id=graph_id,
                    status="pending",
                )
            )
        session.commit()

        # First ingest, with a working geocoder.
        persist_from_consolidated(
            session,
            project_id=project_id,
            graph_id=graph_id,
            run_id=f"run-geowire-{suffix}-1",
            consolidated={
                "text": "Hello Chicago.",
                "url": url,
                "places": _places(with_geometry=True),
            },
            db_output_params={"reconciliation_policy": "smart_merge"},
        )
        session.commit()
        assert _stored_geometry_count(session, url=url) == 1

    # Re-ingest with replace, while the geocoder returns nothing. This is the
    # 2026-12-04 run: the delete happens first and the replacement is empty of
    # geometry. The persist raising is what rolls the delete back; the test
    # does not care which exception, only what is left in the database.
    with Session(engine) as session:
        try:
            persist_from_consolidated(
                session,
                project_id=project_id,
                graph_id=graph_id,
                run_id=f"run-geowire-{suffix}-2",
                consolidated={
                    "text": "Hello Chicago.",
                    "url": url,
                    "places": _places(with_geometry=False),
                },
                db_output_params={"reconciliation_policy": "replace"},
            )
            session.commit()
        except Exception:
            session.rollback()

    with Session(engine) as session:
        assert _stored_geometry_count(session, url=url) == 1, (
            "a re-ingest with a failed geocoder replaced stored geometry with nothing"
        )
