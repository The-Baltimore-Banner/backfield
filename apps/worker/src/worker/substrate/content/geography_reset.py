"""Clear the machine geography of one article before a ``replace`` persist writes the new one."""

from __future__ import annotations

from dataclasses import dataclass

from backfield_db import SubstrateLocationMention
from sqlmodel import Session, col, select

from worker.substrate.content.geography_guard import places_of_article
from worker.substrate.entities.location.mention_sources import clear_mention_sources
from worker.substrate.entities.location.mentions import (
    dispose_orphan_substrates_after_retired_mentions,
    mention_is_from_an_editor,
    suppress_system_occurrences,
)


@dataclass(frozen=True)
class ArticleGeographyReplaceStats:
    mentions_cleared: int
    substrates_disposed: int
    #: Places that stay on the article because an editor added or changed the association.
    kept_location_ids: frozenset[int] = frozenset()
    #: How many of the cleared mentions had a place with a shape.
    geometry_cleared: int = 0
    #: The kept places that had a shape.
    kept_with_shape: frozenset[int] = frozenset()


def replace_machine_geography_for_article(
    session: Session,
    *,
    project_id: int,
    article_id: int,
    stylebook_id: int | None = None,
) -> ArticleGeographyReplaceStats:
    """Soft-delete the machine mentions of ``article_id``; dispose orphan substrates (no re-queue).

    Keeps the mentions that an editor added or changed. Does not delete a ``substrate_location``
    row that another article uses, or one with a shape that an editor drew.
    Fresh ingest in the same persist pass may recreate places for this story.
    """
    del stylebook_id  # unlink uses the canonical row's stylebook when disposing linked rows
    if article_id <= 0:
        return ArticleGeographyReplaceStats(mentions_cleared=0, substrates_disposed=0)

    # Locked and read again: an editor can save one of these while the story runs.
    mentions = session.exec(
        select(SubstrateLocationMention)
        .where(col(SubstrateLocationMention.article_id) == int(article_id))
        .order_by(col(SubstrateLocationMention.id))
        .with_for_update(key_share=True)
        .execution_options(populate_existing=True)
    ).all()

    kept_location_ids = {
        int(mention.location_id)
        for mention in mentions
        if not mention.deleted and mention_is_from_an_editor(mention)
    }
    with_shape = {
        place.location_id
        for place in places_of_article(session, article_id=article_id)
        if place.has_shape
    }
    affected_location_ids: set[int] = set()
    cleared_location_ids: set[int] = set()
    for mention in mentions:
        if int(mention.location_id) in kept_location_ids:
            continue
        if not mention.deleted:
            cleared_location_ids.add(int(mention.location_id))
            suppress_system_occurrences(session, mention_id=int(mention.id))  # type: ignore[arg-type]
            clear_mention_sources(session, int(mention.id))  # type: ignore[arg-type]
        mention.deleted = True
        session.add(mention)
        affected_location_ids.add(int(mention.location_id))
    session.flush()

    disposed = dispose_orphan_substrates_after_retired_mentions(
        session,
        project_id=project_id,
        location_ids=affected_location_ids,
        provenance="agate_rerun_geography_replace",
    )
    return ArticleGeographyReplaceStats(
        mentions_cleared=len(cleared_location_ids),
        substrates_disposed=disposed,
        kept_location_ids=frozenset(kept_location_ids),
        geometry_cleared=len(with_shape & cleared_location_ids),
        kept_with_shape=frozenset(with_shape & kept_location_ids),
    )
