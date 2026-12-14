"""The destructive re-persist must not be able to replace geometry with nothing.

This reproduces the 2026-12-04 shape. ``replace_article_geography_on_persist``
soft-deletes every mention for an article and disposes the orphaned
``substrate_location`` rows BEFORE the fresh persist runs. The geocoder was
returning HTTP 401 for every call, so the fresh persist had nothing to write.
Articles with geometry fell from 99 to 37, and the transaction committed it.

PostGIS is required: the guard counts mentions whose location carries a real
``geometry`` value, and SQLite has no such column type. A SQLite version would
skip the only thing being measured.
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
from backfield_entities.geo.geometry_bind import assign_geojson_geometry
from sqlmodel import Session, create_engine
from worker.substrate.content.geography_guard import (
    DestructiveGeographyReplaceBlocked,
    assert_geography_retained,
    count_article_geometry,
    count_article_mentions,
)
from worker.substrate.content.geography_reset import (
    replace_machine_geography_for_article,
)

from tests.project_helpers import project_ownership_fields

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

requires_postgres = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

_POINT = {"type": "Point", "coordinates": [-76.61, 39.29]}


def _session() -> Session:
    return Session(create_engine(_DATABASE_URL))


def _article_with_geometry(
    session: Session, suffix: str, *, places: int
) -> tuple[int, int]:
    """One article with ``places`` geometry-bearing mentions. Returns (project, article)."""
    organization = BackfieldOrganization(
        name=f"GeoGuard {suffix}", slug=f"geoguard-{suffix}"
    )
    session.add(organization)
    session.commit()
    session.refresh(organization)
    organization_id = int(organization.id)  # type: ignore[arg-type]

    project = BackfieldProject(
        **project_ownership_fields(session, organization_id),
        organization_id=organization_id,
        name=f"GeoGuard {suffix}",
        slug=f"geoguard-{suffix}",
    )
    session.add(project)
    session.commit()
    session.refresh(project)
    project_id = int(project.id)  # type: ignore[arg-type]

    article = SubstrateArticle(
        project_id=project_id,
        headline=f"GeoGuard {suffix}",
        text=f"GeoGuard {suffix}",
        pub_date=date(2026, 12, 4),
    )
    session.add(article)
    session.commit()
    session.refresh(article)
    article_id = int(article.id)  # type: ignore[arg-type]

    for index in range(places):
        location = SubstrateLocation(
            project_id=project_id,
            name=f"Place {index} {suffix}",
            normalized_name=f"place {index} {suffix}",
            location_type="city",
            formatted_address=f"Place {index}",
            geocode_type="pelias_structured",
        )
        assign_geojson_geometry(session, location, _POINT)
        session.add(location)
        session.commit()
        session.refresh(location)
        session.add(
            SubstrateLocationMention(
                article_id=article_id,
                location_id=int(location.id),  # type: ignore[arg-type]
                source_kind="agate_geocode",
                deleted=False,
            )
        )
    session.commit()
    return project_id, article_id


@requires_postgres
def test_replace_that_writes_nothing_is_refused_and_the_geometry_survives() -> None:
    """The 2026-12-04 sequence, end to end: delete, write nothing, check, roll back."""
    suffix = uuid4().hex[:12]
    with _session() as session:
        _, article_id = _article_with_geometry(session, suffix, places=4)
        assert count_article_geometry(session, article_id=article_id) == 4

    with _session() as session:
        before = count_article_geometry(session, article_id=article_id)
        assert before == 4

        # The destructive half of the persist.
        replace_machine_geography_for_article(
            session, project_id=0, article_id=article_id
        )
        # The fresh persist then runs. The place extractor still found places,
        # so mentions ARE written -- they just have no geometry behind them,
        # because every geocoder call returned HTTP 401. That is the
        # 2026-12-04 shape exactly: 821 mentions, 733 of them empty.
        article = session.get(SubstrateArticle, article_id)
        assert article is not None
        for index in range(4):
            ungeocoded = SubstrateLocation(
                project_id=int(article.project_id),
                name=f"Ungeocoded {index} {suffix}",
                normalized_name=f"ungeocoded {index} {suffix}",
                location_type="city",
            )
            # flush, NOT commit: a commit here would make the delete durable
            # and the rollback below meaningless. The same is true of the real
            # persist path, which is why
            # ``test_geography_replace_wiring_postgres`` drives it end to end
            # rather than trusting this reconstruction.
            session.add(ungeocoded)
            session.flush()
            session.add(
                SubstrateLocationMention(
                    article_id=article_id,
                    location_id=int(ungeocoded.id),  # type: ignore[arg-type]
                    source_kind="agate_geocode",
                    deleted=False,
                )
            )
        session.flush()

        with pytest.raises(DestructiveGeographyReplaceBlocked) as excinfo:
            assert_geography_retained(
                session, article_id=article_id, before=before
            )
        assert "4 geometry-bearing mention(s) to 0" in str(excinfo.value)
        session.rollback()

    # The guard raised inside the persist transaction, so the delete never
    # committed. This assertion is the whole point of the ticket.
    with _session() as session:
        assert count_article_geometry(session, article_id=article_id) == 4


@requires_postgres
def test_a_replace_that_keeps_its_geometry_is_allowed() -> None:
    """The control: a normal re-persist must not be blocked."""
    suffix = uuid4().hex[:12]
    with _session() as session:
        _, article_id = _article_with_geometry(session, suffix, places=4)

    with _session() as session:
        before = count_article_geometry(session, article_id=article_id)
        retention = assert_geography_retained(
            session, article_id=article_id, before=before
        )
        assert retention.after == 4
        assert retention.lost == 0


@requires_postgres
def test_a_first_ingest_with_nothing_to_lose_is_allowed() -> None:
    """An article that had no geometry cannot have lost any."""
    suffix = uuid4().hex[:12]
    with _session() as session:
        _, article_id = _article_with_geometry(session, suffix, places=0)
        retention = assert_geography_retained(
            session, article_id=article_id, before=0
        )
        assert retention.before == 0
        assert retention.after == 0


@requires_postgres
def test_a_partial_drop_above_the_floor_is_allowed() -> None:
    """Re-extraction finding somewhat fewer places is normal, not an outage."""
    suffix = uuid4().hex[:12]
    with _session() as session:
        _, article_id = _article_with_geometry(session, suffix, places=4)

    with _session() as session:
        # Pretend the article used to have 6 and now has 4: 67% retained,
        # above the 50% floor.
        retention = assert_geography_retained(
            session, article_id=article_id, before=6
        )
        assert retention.after == 4


@requires_postgres
def test_the_loss_can_be_forced_deliberately(monkeypatch: pytest.MonkeyPatch) -> None:
    """An operator who means it has a way through. Nothing else does."""
    suffix = uuid4().hex[:12]
    with _session() as session:
        _, article_id = _article_with_geometry(session, suffix, places=4)

    monkeypatch.setenv("BACKFIELD_ALLOW_GEOGRAPHY_REPLACE_LOSS", "1")
    with _session() as session:
        replace_machine_geography_for_article(
            session, project_id=0, article_id=article_id
        )
        retention = assert_geography_retained(
            session, article_id=article_id, before=4
        )
        assert retention.after == 0
        session.rollback()


@requires_postgres
def test_a_mention_without_geometry_does_not_count_as_geometry() -> None:
    """The guard measures geometry, not mentions.

    Without this the 2026-12-04 run would have looked fine: it produced plenty
    of mentions. 733 of 821 of them simply had no geometry behind them.
    """
    suffix = uuid4().hex[:12]
    with _session() as session:
        project_id, article_id = _article_with_geometry(session, suffix, places=2)
        bare = SubstrateLocation(
            project_id=project_id,
            name=f"Ungeocoded {suffix}",
            normalized_name=f"ungeocoded {suffix}",
            location_type="city",
        )
        session.add(bare)
        session.commit()
        session.refresh(bare)
        session.add(
            SubstrateLocationMention(
                article_id=article_id,
                location_id=int(bare.id),  # type: ignore[arg-type]
                source_kind="agate_geocode",
                deleted=False,
            )
        )
        session.commit()
        assert count_article_geometry(session, article_id=article_id) == 2


@requires_postgres
def test_a_deliberate_clear_of_every_place_is_allowed() -> None:
    """An editor emptying an article's geography is a decision, not an outage.

    This is the case the first version of the guard got wrong: it blocked
    ``test_replace_clears_editor_touched_places_and_allows_future_readd``,
    which exists precisely to allow a replace that writes no places.

    The distinction the guard makes is "places present, geometry missing"
    (the 2026-12-04 dependency failure: 821 mentions, 733 with no geometry)
    versus "no places at all" (this).
    """
    suffix = uuid4().hex[:12]
    with _session() as session:
        _, article_id = _article_with_geometry(session, suffix, places=4)

    with _session() as session:
        replace_machine_geography_for_article(
            session, project_id=0, article_id=article_id
        )
        # Nothing is written back, and no mention survives.
        assert count_article_mentions(session, article_id=article_id) == 0
        retention = assert_geography_retained(
            session, article_id=article_id, before=4
        )
        assert retention.after == 0
        session.rollback()
