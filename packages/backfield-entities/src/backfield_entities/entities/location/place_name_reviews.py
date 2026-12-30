"""The saved place of a name that nobody could complete, and what happens when a person solves it.

Such a place belongs to one story. It has no state, no shape, and no catalog link, and no search
by name finds it. A person solves it with an edit, a link, or a drawn shape.
"""

from __future__ import annotations

from hashlib import sha256
from itertools import count
from typing import Any

from backfield_db import (
    SubstrateLocation,
    SubstrateLocationMention,
    SubstratePlaceNameAnswerUse,
)
from backfield_db.text_sanitize import strip_nul_bytes
from sqlmodel import Session, col, select

from backfield_entities.canonical.link import CANONICAL_LINK_PENDING, CANONICAL_LINK_UNLINKED
from backfield_entities.entities.location.mention_rows import mention_is_from_an_editor
from backfield_entities.entities.location.place_name_answers import (
    REVIEW_MESSAGES,
    ReviewReason,
    spelling_key,
)
from backfield_entities.geo.area_disposition import DISPOSITION_KEY, UNRESOLVED_PLACE_NAME

#: ``substrate_location.source_kind`` of a place that waits for a person.
PLACE_NAME_REVIEW_SOURCE = "place_name_review"
#: The same place after a person solved it.
PLACE_NAME_SOLVED_SOURCE = "place_name_solved"


def review_place(
    session: Session,
    *,
    project_id: int,
    article_id: int,
    original_name: str,
    location_type: str,
    reason: ReviewReason,
    in_stylebook: bool,
    details: dict[str, Any],
) -> tuple[SubstrateLocation, bool]:
    """The place of this name in this story that still waits for a person, or a new one.

    Returns True with a new one. The caller adds its mention.
    """
    name = strip_nul_bytes(original_name)
    waiting = session.exec(
        select(SubstrateLocation, SubstrateLocationMention)
        .join(
            SubstrateLocationMention,
            col(SubstrateLocationMention.location_id) == col(SubstrateLocation.id),
        )
        .where(
            col(SubstrateLocationMention.article_id) == article_id,
            col(SubstrateLocation.source_kind) == PLACE_NAME_REVIEW_SOURCE,
            col(SubstrateLocation.location_type) == location_type,
        )
        .order_by(col(SubstrateLocation.id))
        .execution_options(populate_existing=True)
    ).all()
    for place, mention in waiting:
        same_name = spelling_key(place.name) == spelling_key(original_name)
        if same_name and (mention.deleted or not mention_is_from_an_editor(mention)):
            # The place belongs to this story alone, so it can say the latest reason.
            _set_review_reason(session, place, reason)
            return place, False
    # A place that a person changed and did not solve stays, and the name gets another one.
    for number in count():
        fingerprint = _review_fingerprint(
            project_id, article_id, spelling_key(original_name), location_type, number
        )
        taken = session.exec(
            select(SubstrateLocation.id).where(
                col(SubstrateLocation.project_id) == project_id,
                col(SubstrateLocation.identity_fingerprint) == fingerprint,
            )
        ).first()
        if taken is None:
            break
    location = SubstrateLocation(
        project_id=project_id,
        name=name,
        normalized_name=" ".join(name.split()).lower(),
        location_type=location_type,
        status="needs_review",
        identity_fingerprint=fingerprint,
        source_kind=PLACE_NAME_REVIEW_SOURCE,
        source_details_json={**details, "places_bucket": "needs_review"},
        canonical_link_status=CANONICAL_LINK_PENDING if in_stylebook else CANONICAL_LINK_UNLINKED,
    )
    _set_review_reason(session, location, reason)
    session.flush()
    return location, True


def _review_fingerprint(
    project_id: int, article_id: int, name_key: str, location_type: str, number: int
) -> str:
    parts = [PLACE_NAME_REVIEW_SOURCE, str(project_id), str(article_id), name_key, location_type]
    if number:
        parts.append(str(number))
    return sha256("|".join(parts).encode()).hexdigest()


def _set_review_reason(
    session: Session, location: SubstrateLocation, reason: ReviewReason
) -> None:
    # A failed geocoder is no decision, so it must not explain a lost shape.
    decided = reason is not ReviewReason.geocoder
    location.source_details_json = {
        **(location.source_details_json or {}),
        DISPOSITION_KEY: UNRESOLVED_PLACE_NAME if decided else None,
    }
    location.canonical_review_reasons_json = [
        {
            "code": "place_name_unresolved",
            "reason": reason.value,
            "message": REVIEW_MESSAGES[reason],
        }
    ]
    session.add(location)


def mark_place_edited(session: Session, location: SubstrateLocation) -> None:
    """Call this in each transaction in which a person edits, links, unlinks, or draws a place.

    The undo of an answer keeps such a place. A place that waits for a review is solved by it.
    """
    location.edited_by_person = True
    session.add(location)
    mark_place_name_solved(session, location)


def mark_place_name_solved(session: Session, location: SubstrateLocation) -> None:
    """A person solved the review of this place. Editor routes call ``mark_place_edited``.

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
