"""PostGIS coverage for refusing ``coextensive`` to a containing jurisdiction.

``demote_container_mentions_for_article`` decides with ``ST_Contains``,
``ST_Equals`` and ``ST_Area``. SQLite has none of them, so a SQLite version of
these tests would raise rather than discriminate. They need PostGIS, so they
need ``BACKFIELD_DATABASE_URL_DIRECT``.

The case: Maryland is a superset of its counties, so "Maryland" on a county
story is a container rather than the subject. Left ``coextensive`` it lets a
small search anywhere in the state return that article, which is the behaviour
containment exists to end.
"""

from __future__ import annotations

import os
from datetime import date
from uuid import uuid4

import pytest
from backfield_db import (
    BackfieldOrganization,
    BackfieldProject,
    SubstrateArticle,
    SubstrateLocation,
    SubstrateLocationMention,
)
from backfield_entities.entities.location.container_extent import (
    demote_container_mentions_for_article,
)
from backfield_entities.geo.geometry_bind import assign_geojson_geometry
from sqlmodel import Session, col, create_engine, select

from tests.project_helpers import project_ownership_fields

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

requires_postgres = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

CENTER_LNG = -77.0
CENTER_LAT = 39.0


def _rectangle(*, half_lng: float, half_lat: float) -> dict:
    """The five-point box a geocoder viewport produces."""
    min_lng, max_lng = CENTER_LNG - half_lng, CENTER_LNG + half_lng
    min_lat, max_lat = CENTER_LAT - half_lat, CENTER_LAT + half_lat
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [min_lng, min_lat],
                [max_lng, min_lat],
                [max_lng, max_lat],
                [min_lng, max_lat],
                [min_lng, min_lat],
            ]
        ],
    }


def _point() -> dict:
    return {"type": "Point", "coordinates": [CENTER_LNG, CENTER_LAT]}


def _session() -> Session:
    return Session(create_engine(_DATABASE_URL))


def _article(session: Session, suffix: str) -> int:
    organization = BackfieldOrganization(
        name=f"Container {suffix}", slug=f"container-{suffix}"
    )
    session.add(organization)
    session.commit()
    session.refresh(organization)
    organization_id = int(organization.id)  # type: ignore[arg-type]

    project = BackfieldProject(
        **project_ownership_fields(session, organization_id),
        organization_id=organization_id,
        name=f"Container {suffix}",
        slug=f"container-{suffix}",
    )
    session.add(project)
    session.commit()
    session.refresh(project)

    article = SubstrateArticle(
        project_id=int(project.id),  # type: ignore[arg-type]
        headline=f"Container {suffix}",
        text=f"Container {suffix}",
        pub_date=date(2024, 5, 1),
    )
    session.add(article)
    session.commit()
    session.refresh(article)
    # project_id is needed to build locations in the same project
    article.__dict__["_project_id"] = int(project.id)  # type: ignore[arg-type]
    return int(article.id)  # type: ignore[arg-type]


def _mention(
    session: Session,
    *,
    article_id: int,
    name: str,
    geometry: dict,
    nature: str,
    extent: str | None,
    location_type: str = "state",
) -> int:
    article = session.get(SubstrateArticle, article_id)
    assert article is not None
    location = SubstrateLocation(
        project_id=int(article.project_id),
        name=name,
        normalized_name=name.lower(),
        location_type=location_type,
        formatted_address=name,
    )
    assign_geojson_geometry(session, location, geometry)
    session.add(location)
    session.commit()
    session.refresh(location)

    mention = SubstrateLocationMention(
        article_id=article_id,
        location_id=int(location.id),  # type: ignore[arg-type]
        nature=nature,
        extent=extent,
        source_kind="agate_geocode",
    )
    session.add(mention)
    session.commit()
    session.refresh(mention)
    return int(mention.id)  # type: ignore[arg-type]


def _extent_of(session: Session, mention_id: int) -> str | None:
    session.expire_all()
    row = session.exec(
        select(SubstrateLocationMention).where(
            col(SubstrateLocationMention.id) == mention_id
        )
    ).first()
    assert row is not None
    return row.extent


@requires_postgres
def test_container_of_a_focus_mention_is_demoted() -> None:
    """Maryland contains the county the story is actually about."""
    with _session() as session:
        article_id = _article(session, uuid4().hex[:12])
        state = _mention(
            session,
            article_id=article_id,
            name="Maryland",
            geometry=_rectangle(half_lng=2.0, half_lat=1.0),
            nature="context",
            extent="coextensive",
        )
        county = _mention(
            session,
            article_id=article_id,
            name="Anne Arundel County",
            geometry=_rectangle(half_lng=0.2, half_lat=0.1),
            nature="primary",
            extent="coextensive",
            location_type="county",
        )

        demoted = demote_container_mentions_for_article(session, article_id=article_id)
        session.commit()

        assert demoted == 1
        # The container loses its claim ...
        assert _extent_of(session, state) == "within_place"
        # ... and the focus keeps its own.
        assert _extent_of(session, county) == "coextensive"


@requires_postgres
def test_demotion_writes_within_place_and_never_null() -> None:
    """NULL would be a no-op: the predicate's first arm is IS DISTINCT FROM.

    ``extent IS DISTINCT FROM 'within_place'`` is true for NULL exactly as it is
    for ``coextensive``, so clearing the field changes no search result. Pin the
    stored string so an implementation that nulls instead cannot pass.
    """
    with _session() as session:
        article_id = _article(session, uuid4().hex[:12])
        state = _mention(
            session,
            article_id=article_id,
            name="Maryland",
            geometry=_rectangle(half_lng=2.0, half_lat=1.0),
            nature="subject",
            extent="coextensive",
        )
        _mention(
            session,
            article_id=article_id,
            name="Howard County",
            geometry=_rectangle(half_lng=0.2, half_lat=0.1),
            nature="subject",
            extent="coextensive",
            location_type="county",
        )

        demote_container_mentions_for_article(session, article_id=article_id)
        session.commit()

        stored = _extent_of(session, state)
        assert stored is not None, "cleared the field; NULL does not tighten anything"
        assert stored == "within_place"


@requires_postgres
def test_containing_only_a_context_mention_does_not_demote() -> None:
    """An incidental mention is not evidence of a narrower focus."""
    with _session() as session:
        article_id = _article(session, uuid4().hex[:12])
        state = _mention(
            session,
            article_id=article_id,
            name="Maryland",
            geometry=_rectangle(half_lng=2.0, half_lat=1.0),
            nature="primary",
            extent="coextensive",
        )
        _mention(
            session,
            article_id=article_id,
            name="A town mentioned in passing",
            geometry=_rectangle(half_lng=0.2, half_lat=0.1),
            nature="context",
            extent="coextensive",
            location_type="city",
        )

        demoted = demote_container_mentions_for_article(session, article_id=article_id)
        session.commit()

        assert demoted == 0
        assert _extent_of(session, state) == "coextensive"


@requires_postgres
def test_near_equal_boxes_do_not_demote_each_other() -> None:
    """Two renderings of one place nest without being nested in reality.

    Every stored polygon is a bounding box, so a city box can sit just inside a
    county box that covers nearly the same ground. The area-ratio floor refuses
    to read that as a narrower focus.
    """
    with _session() as session:
        article_id = _article(session, uuid4().hex[:12])
        outer = _mention(
            session,
            article_id=article_id,
            name="Outer",
            geometry=_rectangle(half_lng=1.0, half_lat=1.0),
            nature="primary",
            extent="coextensive",
        )
        # ~90% of the outer area: nested, but plainly the same place.
        _mention(
            session,
            article_id=article_id,
            name="Inner, almost the same box",
            geometry=_rectangle(half_lng=0.95, half_lat=0.95),
            nature="primary",
            extent="coextensive",
            location_type="city",
        )

        demoted = demote_container_mentions_for_article(session, article_id=article_id)
        session.commit()

        assert demoted == 0
        assert _extent_of(session, outer) == "coextensive"


@requires_postgres
def test_a_lone_area_mention_keeps_coextensive() -> None:
    """The storm article: nothing smaller is an event-role area mention."""
    with _session() as session:
        article_id = _article(session, uuid4().hex[:12])
        state = _mention(
            session,
            article_id=article_id,
            name="Maryland",
            geometry=_rectangle(half_lng=2.0, half_lat=1.0),
            nature="primary",
            extent="coextensive",
        )

        demoted = demote_container_mentions_for_article(session, article_id=article_id)
        session.commit()

        assert demoted == 0
        assert _extent_of(session, state) == "coextensive"


@requires_postgres
def test_containing_only_a_point_does_not_demote() -> None:
    """A point has no interior, so containing one is not a narrower area."""
    with _session() as session:
        article_id = _article(session, uuid4().hex[:12])
        state = _mention(
            session,
            article_id=article_id,
            name="Maryland",
            geometry=_rectangle(half_lng=2.0, half_lat=1.0),
            nature="primary",
            extent="coextensive",
        )
        _mention(
            session,
            article_id=article_id,
            name="A courthouse",
            geometry=_point(),
            nature="primary",
            extent="coextensive",
            location_type="place",
        )

        demoted = demote_container_mentions_for_article(session, article_id=article_id)
        session.commit()

        assert demoted == 0
        assert _extent_of(session, state) == "coextensive"


@requires_postgres
def test_a_deleted_mention_is_not_evidence_of_a_focus() -> None:
    """Retirement runs before this pass; a retired mention must not demote."""
    with _session() as session:
        article_id = _article(session, uuid4().hex[:12])
        state = _mention(
            session,
            article_id=article_id,
            name="Maryland",
            geometry=_rectangle(half_lng=2.0, half_lat=1.0),
            nature="primary",
            extent="coextensive",
        )
        county_mention_id = _mention(
            session,
            article_id=article_id,
            name="A county from a superseded ingest",
            geometry=_rectangle(half_lng=0.2, half_lat=0.1),
            nature="primary",
            extent="coextensive",
            location_type="county",
        )
        retired = session.get(SubstrateLocationMention, county_mention_id)
        assert retired is not None
        retired.deleted = True
        session.add(retired)
        session.commit()

        demoted = demote_container_mentions_for_article(session, article_id=article_id)
        session.commit()

        assert demoted == 0
        assert _extent_of(session, state) == "coextensive"
