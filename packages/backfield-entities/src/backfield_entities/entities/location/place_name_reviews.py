"""The saved place of a name that nobody could complete, and what happens when a person solves it.

Such a place belongs to one story. It has no state, no shape, and no catalog link, and no search
by name finds it. A person solves it with an edit, a link, or a drawn shape.
"""

from __future__ import annotations

from backfield_db import (
    SubstrateLocation,
    SubstrateLocationMention,
    SubstratePlaceNameAnswerUse,
)
from sqlmodel import Session, col, select

#: ``substrate_location.source_kind`` of a place that waits for a person.
PLACE_NAME_REVIEW_SOURCE = "place_name_review"
#: The same place after a person solved it.
PLACE_NAME_SOLVED_SOURCE = "place_name_solved"


def mark_place_name_solved(session: Session, location: SubstrateLocation) -> None:
    """Call this in the transaction in which a person edits, links, or draws the place.

    The place keeps its mention, and the next run of the story does not take it away. It gives up
    its identity, so that a later review of the same name in the story makes a new place.
    """
    if location.source_kind != PLACE_NAME_REVIEW_SOURCE or location.id is None:
        return
    location.source_kind = PLACE_NAME_SOLVED_SOURCE
    location.identity_fingerprint = None
    if location.status == "needs_review":
        location.status = "provisional"
    details = dict(location.source_details_json or {})
    details.pop("places_bucket", None)
    location.source_details_json = details
    session.add(location)
    mentions = session.exec(
        select(SubstrateLocationMention).where(
            col(SubstrateLocationMention.location_id) == location.id,
            col(SubstrateLocationMention.deleted).is_(False),
        )
    ).all()
    for mention in mentions:
        mention.needs_review = False
        mention.edited = True
        session.add(mention)
        uses = session.exec(
            select(SubstratePlaceNameAnswerUse).where(
                col(SubstratePlaceNameAnswerUse.mention_id) == mention.id,
                col(SubstratePlaceNameAnswerUse.review_reason).is_not(None),
            )
        ).all()
        for use in uses:
            use.kept_mention_id = mention.id
            session.add(use)
    session.flush()
