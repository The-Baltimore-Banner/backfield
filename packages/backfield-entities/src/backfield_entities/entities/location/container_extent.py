"""Refuse ``coextensive`` to a mention whose place contains the places that the story is about."""

from __future__ import annotations

from datetime import UTC, datetime

from backfield_db import SubstrateLocation, SubstrateLocationMention
from backfield_db.boundary_models import BackfieldBoundary
from sqlalchemy import func
from sqlalchemy.orm import aliased
from sqlmodel import Session, col, select

from backfield_entities.entities.location.types import (
    PLACE_MENTION_EXTENT_COEXTENSIVE,
    PLACE_MENTION_EXTENT_WITHIN_PLACE,
)
from backfield_entities.geo.place_shape import has_shape

_POINT_GEOMETRY_TYPE = "point"
#: ``source_details_json`` of a mention that ``demote_container_mentions_for_article`` changed.
_DEMOTED_KEY = "extent_demoted"

# Roles that make a mention evidence of a narrower focus. A ``context`` or
# ``person`` mention is incidental, so containing one says nothing about whether
# the container is the story.
_FOCUS_NATURES = frozenset({"primary", "secondary", "subject"})

# A contained shape bigger than this share of its container is treated as the
# same place drawn twice, not as a narrower focus inside it. Every stored
# polygon is a 5-point bounding box rather than a true boundary, so two renderings
# of one place can nest without being nested in reality. Measured on the pilot
# 2026-12-09: the largest genuine contained/container ratio is 0.3146
# (Anne Arundel County inside "Central Maryland, MD"), so 0.5 excludes nothing
# real while still refusing a near-duplicate.
_CONTAINER_MAX_CONTAINED_AREA_RATIO = 0.5


def _contains_any(session: Session, *, outer_id: int, inner_ids: list[int]) -> bool:
    """True when the outer place contains one of the inner places that is clearly smaller."""
    outer_place, inner_place = aliased(SubstrateLocation), aliased(SubstrateLocation)
    outer_boundary, inner_boundary = aliased(BackfieldBoundary), aliased(BackfieldBoundary)
    # A linked place has its shape in the boundary store.
    outer = func.coalesce(outer_boundary.geometry, outer_place.geometry)
    inner = func.coalesce(inner_boundary.geometry, inner_place.geometry)
    found = session.execute(
        select(inner_place.id)
        .select_from(outer_place)
        .join(inner_place, col(inner_place.id).in_(inner_ids))
        .join(outer_boundary, outer_boundary.id == outer_place.boundary_id, isouter=True)
        .join(inner_boundary, inner_boundary.id == inner_place.boundary_id, isouter=True)
        .where(
            outer_place.id == outer_id,
            func.ST_Contains(outer, inner),
            ~func.ST_Equals(outer, inner),
            func.ST_Area(inner) <= _CONTAINER_MAX_CONTAINED_AREA_RATIO * func.ST_Area(outer),
        )
        .limit(1)
    ).first()
    return found is not None


def demote_container_mentions_for_article(
    session: Session,
    *,
    article_id: int,
) -> int:
    """Refuse ``coextensive`` to a mention that contains the story's own focus.

    A shape cannot *be* the story when the article names a smaller area that is.
    Maryland is a superset of its counties, so "Maryland" on a county race is a
    container, not the subject, and leaving it ``coextensive`` lets a small search
    anywhere in the state return that article -- the behaviour containment exists
    to end.

    Writes ``within_place``; **never** ``None``. The predicate's first arm is
    ``extent IS DISTINCT FROM 'within_place'``, so NULL and ``coextensive`` admit
    a row alike. Clearing the field would be a no-op.

    Like ``_extent_for_mention``, the derivation wins over the extractor, and for
    the same reason: the geometry we stored admits no other reading. Returns the
    number of mentions demoted.
    """
    rows = list(
        session.exec(
            select(SubstrateLocationMention, SubstrateLocation)
            .join(
                SubstrateLocation,
                col(SubstrateLocation.id) == col(SubstrateLocationMention.location_id),
            )
            .where(
                col(SubstrateLocationMention.article_id) == int(article_id),
                col(SubstrateLocationMention.deleted) == False,  # noqa: E712
                has_shape(SubstrateLocation),
            )
        ).all()
    )
    areas: list[tuple[SubstrateLocationMention, SubstrateLocation]] = [
        (mention, location)
        for mention, location in rows
        if str(getattr(location, "geometry_type", "") or "").strip().lower()
        != _POINT_GEOMETRY_TYPE
    ]
    if len(areas) < 2:
        return 0

    focus_ids = [
        int(location.id)
        for mention, location in areas
        if str(mention.nature or "").strip().lower() in _FOCUS_NATURES
        and location.id is not None
    ]
    if not focus_ids:
        return 0

    demoted = 0
    for mention, location in areas:
        if str(mention.extent or "") != PLACE_MENTION_EXTENT_COEXTENSIVE:
            continue
        if location.id is None:
            continue
        inner_ids = [lid for lid in focus_ids if lid != int(location.id)]
        if not inner_ids:
            continue
        if not _contains_any(session, outer_id=int(location.id), inner_ids=inner_ids):
            continue
        mention.extent = PLACE_MENTION_EXTENT_WITHIN_PLACE
        # So that the undo of an answer can decide again without the place that it removed.
        mention.source_details_json = {**(mention.source_details_json or {}), _DEMOTED_KEY: True}
        mention.updated_at = datetime.now(UTC)
        session.add(mention)
        demoted += 1
    if demoted:
        session.flush()
    return demoted


def decide_container_mentions_again(session: Session, *, article_id: int) -> set[int]:
    """Decide the extents of an article again, after one of its places was taken away.

    A demoted mention gets back ``coextensive``, and it keeps it when no place that is left makes
    it a container. Returns the ids of the mentions that have another extent now.
    """
    mentions = session.exec(
        select(SubstrateLocationMention).where(
            col(SubstrateLocationMention.article_id) == int(article_id),
            col(SubstrateLocationMention.deleted).is_(False),
        )
    ).all()
    demoted = [m for m in mentions if (m.source_details_json or {}).get(_DEMOTED_KEY)]
    if not demoted:
        return set()
    for mention in demoted:
        mention.extent = PLACE_MENTION_EXTENT_COEXTENSIVE
        details = dict(mention.source_details_json or {})
        details.pop(_DEMOTED_KEY)
        mention.source_details_json = details
        session.add(mention)
    session.flush()
    demote_container_mentions_for_article(session, article_id=article_id)
    return {
        int(mention.id or 0)
        for mention in demoted
        if mention.extent != PLACE_MENTION_EXTENT_WITHIN_PLACE
    }
