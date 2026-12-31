"""Notices about new place name answers, and what happened to them at each destination.

A notice is saved with the thing that it is about, in the same transaction. ``due_notices`` says
which ones a sender must send now. It uses only saved times and the clock, so a sender that was
down goes on where it stopped. ``docs/architecture/place-name-fallback.md`` has the rules.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from datetime import UTC, datetime, time, timedelta
from uuid import uuid4

from backfield_db import (
    BackfieldProject,
    StylebookPlaceNameAnswer,
    StylebookPlaceNameNotice,
    StylebookPlaceNameNoticeDelivery,
    StylebookPlaceNameNoticeSender,
    SubstratePlaceNameAnswerUse,
)
from backfield_db.place_answer_models import (
    NOTICE_DESTINATIONS,
    NOTICE_FAILED,
    NOTICE_REVIEW,
    NOTICE_SENT,
    NOTICE_SPELLING,
    NOTICE_STORY,
    NOTICE_WAITING,
)
from sqlalchemy import and_, exists, or_, update
from sqlalchemy.dialects.postgresql import insert
from sqlmodel import Session, col, delete, select

#: The task of the worker that sends what is due.
SEND_NOTICES_TASK = "worker.tasks.send_place_name_notices"
#: The waits after the first failures. After the last one the notice counts as failed.
RETRY_AFTER = (
    timedelta(minutes=5),
    timedelta(minutes=15),
    timedelta(hours=1),
    timedelta(hours=3),
)
#: An answer is saved before its story is. The notice waits this long for the title of the story.
WAIT_FOR_STORY = timedelta(minutes=10)
#: A sender that stopped blocks its destination this long. It asks for more time per message.
SENDER_TURN = timedelta(minutes=5)
#: The service refused the content. Such a notice is sent alone, so that it cannot stop others.
REFUSED = "refused"


def _add(session: Session, notice: StylebookPlaceNameNotice) -> None:
    # The time of the database is the start of the transaction, and a save can wait for its lock
    # over the daily time.
    notice.created_at = datetime.now(UTC)
    session.add(notice)
    session.flush()
    for destination in NOTICE_DESTINATIONS:
        session.add(
            StylebookPlaceNameNoticeDelivery(notice_id=int(notice.id or 0), destination=destination)
        )
    session.flush()


def add_answer_notice(session: Session, answer: StylebookPlaceNameAnswer) -> None:
    _add(
        session,
        StylebookPlaceNameNotice(
            organization_id=answer.organization_id,
            kind=NOTICE_STORY if answer.story_key else NOTICE_SPELLING,
            answer_id=answer.id,
        ),
    )


def add_review_notice(
    session: Session, use: SubstratePlaceNameAnswerUse, *, name_key: str
) -> None:
    """Tell about a place that a story save sent to review, unless the editors know it.

    A new run of a story can make another use record for the same result, for example when it
    replaced the old places. The editors heard about it already, or, when an editor undid the
    answer, the review is what they asked for. A review that a person solved is over, and a later
    one is new.
    """
    from backfield_entities.entities.location.place_name_answers import spelling_key

    row = SubstratePlaceNameAnswerUse
    others = [
        other
        for other in session.exec(
            select(row)
            .where(
                col(row.article_id) == use.article_id,
                col(row.project_id) == use.project_id,
                col(row.location_type) == use.location_type,
                col(row.review_reason) == use.review_reason,
                col(row.kept_mention_id).is_(None),
                col(row.id) != use.id,
            )
            .order_by(col(row.id))
        ).all()
        if spelling_key(other.original_name) == name_key
    ]
    readings = _readings(session, [use.answer_id, *(other.answer_id for other in others)])
    earlier = [other for other in others if _same_result(other, use, readings)]
    if earlier:
        _follow_newest_use(session, [int(other.id or 0) for other in earlier], int(use.id or 0))
        return
    organization_id = session.exec(
        select(BackfieldProject.organization_id).where(BackfieldProject.id == use.project_id)
    ).one()
    _add(
        session,
        StylebookPlaceNameNotice(
            organization_id=int(organization_id), kind=NOTICE_REVIEW, use_id=use.id
        ),
    )


def _same_result(
    left: SubstratePlaceNameAnswerUse,
    right: SubstratePlaceNameAnswerUse,
    readings: Mapping[int, tuple[str, str]],
) -> bool:
    """An empty part is no difference: a run that used a saved result asked nothing.

    Two answers with the same meaning are the same too: a story with a new text gets a new one.
    """
    return all(
        a is None or b is None or a == b
        for a, b in (
            (readings.get(left.answer_id or 0), readings.get(right.answer_id or 0)),
            (left.story_code, right.story_code),
            (left.spelling_code, right.spelling_code),
        )
    )


def _readings(session: Session, answer_ids: Iterable[int | None]) -> dict[int, tuple[str, str]]:
    row = StylebookPlaceNameAnswer
    return {
        int(answer_id or 0): (code, county_state)
        for answer_id, code, county_state in session.exec(
            select(row.id, row.code, row.county_state).where(
                col(row.id).in_({i for i in answer_ids if i is not None})
            )
        ).all()
    }


def _follow_newest_use(session: Session, old_use_ids: list[int], use_id: int) -> None:
    """The notice goes with the place that the story has now, and so do its status and its button.

    The link in a message that was sent still works, because a use record is never deleted.
    """
    notice = StylebookPlaceNameNotice
    found = session.exec(
        select(notice).where(col(notice.use_id).in_(old_use_ids)).order_by(col(notice.id).desc())
    ).first()
    if found is not None:
        found.use_id = use_id
        session.add(found)
        session.flush()


# --- when -----------------------------------------------------------------------------------


def last_daily_time(now: datetime, daily_at: time) -> datetime:
    """The latest set time that has passed."""
    today = datetime.combine(now.astimezone(UTC).date(), daily_at, tzinfo=UTC)
    return today if today <= now else today - timedelta(days=1)


def due_notices(
    session: Session,
    *,
    organization_id: int,
    destination: str,
    now: datetime,
    daily_at: time,
    limit: int = 500,
) -> list[tuple[StylebookPlaceNameNotice, StylebookPlaceNameNoticeDelivery]]:
    """What the destination must get now, the oldest first.

    A new spelling is due at once. The others do not change later stories, so they are due when a
    daily time has passed since they were saved.
    """
    notice, delivery = StylebookPlaceNameNotice, StylebookPlaceNameNoticeDelivery
    use = SubstratePlaceNameAnswerUse
    story_is_known = or_(
        col(notice.created_at) <= now - WAIT_FOR_STORY,
        exists().where(col(use.answer_id) == col(notice.answer_id)),
    )
    rows = session.exec(
        select(notice, delivery)
        .join(delivery, col(delivery.notice_id) == col(notice.id))
        .where(
            col(notice.organization_id) == organization_id,
            col(delivery.destination) == destination,
            col(delivery.status) != NOTICE_SENT,
            col(delivery.next_try_at) <= now,
            or_(
                # It was due before, so only the time of the next try counts.
                col(delivery.error).is_not(None),
                and_(col(notice.kind) == NOTICE_SPELLING, story_is_known),
                and_(
                    col(notice.kind) != NOTICE_SPELLING,
                    col(notice.created_at) <= last_daily_time(now, daily_at),
                ),
            ),
        )
        .order_by(col(notice.id))
        .limit(limit)
    ).all()
    return [(row[0], row[1]) for row in rows]


# --- what happened ----------------------------------------------------------------------------


def _open(notice_ids: Collection[int], destination: str) -> tuple:
    row = StylebookPlaceNameNoticeDelivery
    return (
        col(row.notice_id).in_(notice_ids),
        col(row.destination) == destination,
        col(row.status) != NOTICE_SENT,
    )


def mark_sent(
    session: Session, notice_ids: Collection[int], destination: str, *, now: datetime
) -> None:
    session.exec(
        update(StylebookPlaceNameNoticeDelivery)
        .where(*_open(notice_ids, destination))
        .values(status=NOTICE_SENT, sent_at=now, error=None)
    )


def mark_not_sent(
    session: Session,
    notice_ids: Iterable[int],
    destination: str,
    *,
    error: str,
    now: datetime,
    daily_at: time,
) -> None:
    """Try again later. After some tries the notice counts as failed, and is tried once a day."""
    ids = list(notice_ids)
    row = StylebookPlaceNameNoticeDelivery
    for delivery in session.exec(
        select(row).where(*_open(ids, destination)).with_for_update()
    ).all():
        delivery.attempts += 1
        if delivery.error != REFUSED:  # it goes on alone, whatever happens next
            delivery.error = error
        if delivery.attempts <= len(RETRY_AFTER):
            delivery.next_try_at = now + RETRY_AFTER[delivery.attempts - 1]
        else:
            delivery.status = NOTICE_FAILED
            delivery.next_try_at = last_daily_time(now, daily_at) + timedelta(days=1)
        session.add(delivery)
    session.flush()


def send_again(session: Session, *, organization_id: int, notice_id: int, now: datetime) -> bool:
    """A person asks for another try of what failed. False when the organization has no such notice.

    A delivery that was sent stays as it is.
    """
    notice = session.get(StylebookPlaceNameNotice, notice_id)
    if notice is None or notice.organization_id != organization_id:
        return False
    row = StylebookPlaceNameNoticeDelivery
    session.exec(
        update(row)
        .where(col(row.notice_id) == notice_id, col(row.status) == NOTICE_FAILED)
        .values(status=NOTICE_WAITING, attempts=0, next_try_at=now)
    )
    return True


# --- one sender at a time ---------------------------------------------------------------------


def take_turn(
    session: Session, *, organization_id: int, destination: str, now: datetime
) -> str | None:
    """The token of the turn, or None while another sender works. The caller commits.

    It is a row and not a lock of the database, because no transaction may stay open while a
    service answers.
    """
    row, token = StylebookPlaceNameNoticeSender, uuid4().hex
    new = insert(row).values(
        organization_id=organization_id,
        destination=destination,
        token=token,
        until=now + SENDER_TURN,
    )
    got = session.execute(
        new.on_conflict_do_update(
            index_elements=["organization_id", "destination"],
            set_={"token": new.excluded.token, "until": new.excluded.until},
            where=col(row.until) <= now,
        ).returning(col(row.token))
    ).first()
    return token if got is not None else None


def keep_turn(session: Session, token: str, *, now: datetime) -> bool:
    """More time for one more message. False when another sender has the turn now."""
    row = StylebookPlaceNameNoticeSender
    result = session.exec(
        update(row).where(col(row.token) == token).values(until=now + SENDER_TURN)
    )
    return bool(result.rowcount)


def end_turn(session: Session, token: str) -> None:
    row = StylebookPlaceNameNoticeSender
    session.exec(delete(row).where(col(row.token) == token))


__all__ = [
    "REFUSED",
    "RETRY_AFTER",
    "SENDER_TURN",
    "SEND_NOTICES_TASK",
    "WAIT_FOR_STORY",
    "add_answer_notice",
    "add_review_notice",
    "due_notices",
    "end_turn",
    "keep_turn",
    "last_daily_time",
    "mark_not_sent",
    "mark_sent",
    "send_again",
    "take_turn",
]
