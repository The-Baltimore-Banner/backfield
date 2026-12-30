"""Send every notice that is due, one destination after the other.

For each destination: take the turn, and then prepare a message, send it, and save what happened,
until nothing is due. No transaction is open while a service answers. The result of a message is
saved before the next one is prepared. So a sender that stops can repeat at most the last message,
and it loses none.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from backfield_db import BackfieldOrganization
from backfield_db.place_answer_models import NOTICE_EMAIL, NOTICE_SLACK
from backfield_entities.entities.location import place_name_notices as store
from backfield_entities.entities.location.notice_settings import NoticeSettings
from backfield_entities.entities.location.place_name_notice_text import (
    EMAIL_STYLE,
    SLACK_STYLE,
    Message,
    compose,
    entries_of,
)
from sqlalchemy.engine import Engine
from sqlmodel import Session, select

from worker.notices.transports import SendResult, send_email, send_to_slack

logger = logging.getLogger(__name__)

Send = Callable[[NoticeSettings, str], SendResult]
SENDERS: Mapping[str, Send] = {NOTICE_EMAIL: send_email, NOTICE_SLACK: send_to_slack}
STYLES = {NOTICE_EMAIL: EMAIL_STYLE, NOTICE_SLACK: SLACK_STYLE}
#: Slack takes about one message in a second for each webhook.
PAUSE_BETWEEN_MESSAGES_S = 1.0


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class _Batch:
    message: Message
    #: Everything that is due now, also what does not fit in this message.
    due: tuple[int, ...]


def send_due_notices(
    engine: Engine,
    settings: NoticeSettings,
    *,
    senders: Mapping[str, Send] = SENDERS,
    now: Callable[[], datetime] = _now,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    """Returns how many notices each destination accepted."""
    if settings.paused or not settings.organization:
        return {}
    with Session(engine) as session:
        organization_id = session.exec(
            select(BackfieldOrganization.id).where(
                BackfieldOrganization.slug == settings.organization
            )
        ).first()
    if organization_id is None:
        return {}
    sent: dict[str, int] = {}
    for destination in settings.destinations:
        try:
            sent[destination] = _send_to(
                engine,
                settings,
                int(organization_id),
                destination,
                senders[destination],
                now,
                sleep,
            )
        except Exception as exc:
            # The other destination must still get its messages. The type only: see transports.
            logger.error(
                "Notices were not sent destination=%s error=%s", destination, type(exc).__name__
            )
    return sent


def _send_to(
    engine: Engine,
    settings: NoticeSettings,
    organization_id: int,
    destination: str,
    send: Send,
    now: Callable[[], datetime],
    sleep: Callable[[float], None],
) -> int:
    with Session(engine) as session:
        if not _something_is_due(session, settings, organization_id, destination, now()):
            return 0
        token = store.take_turn(
            session, organization_id=organization_id, destination=destination, now=now()
        )
        session.commit()
    if token is None:
        return 0
    accepted = 0
    try:
        while True:
            with Session(engine) as session:
                if not store.keep_turn(session, token, now=now()):
                    return accepted  # it took too long, and another sender goes on
                batch = _prepare(session, settings, organization_id, destination, now())
                session.commit()
            if batch is None:
                return accepted
            if accepted:
                sleep(PAUSE_BETWEEN_MESSAGES_S)
            result = send(settings, batch.message.text)
            _save(engine, settings, destination, batch, result, now())
            if result.accepted:
                accepted += len(batch.message.notice_ids)
            elif not result.refused:
                return accepted  # the destination does not work now
    finally:
        with Session(engine) as session:
            store.end_turn(session, token)
            session.commit()


def _something_is_due(
    session: Session,
    settings: NoticeSettings,
    organization_id: int,
    destination: str,
    now: datetime,
) -> bool:
    return bool(
        store.due_notices(
            session,
            organization_id=organization_id,
            destination=destination,
            now=now,
            daily_at=settings.daily_at,
            limit=1,
        )
    )


def _prepare(
    session: Session,
    settings: NoticeSettings,
    organization_id: int,
    destination: str,
    now: datetime,
) -> _Batch | None:
    """The next message, with the words that are true now. An answer can be undone meanwhile."""
    due = store.due_notices(
        session,
        organization_id=organization_id,
        destination=destination,
        now=now,
        daily_at=settings.daily_at,
    )
    if not due:
        return None
    # A refused notice goes alone, after the others, so that it cannot stop them again.
    together = [notice for notice, delivery in due if delivery.error != store.REFUSED]
    entries = entries_of(
        session,
        together or [due[0][0]],
        organization_id=organization_id,
        settings=settings,
    )
    message = compose(entries, style=STYLES[destination], link_help=settings.link_help)[0]
    return _Batch(message, tuple(int(notice.id or 0) for notice, _delivery in due))


def _save(
    engine: Engine,
    settings: NoticeSettings,
    destination: str,
    batch: _Batch,
    result: SendResult,
    now: datetime,
) -> None:
    ids = batch.message.notice_ids
    with Session(engine) as session:
        if result.accepted:
            store.mark_sent(session, ids, destination, now=now)
        else:
            store.mark_not_sent(
                session,
                # When the destination does not work, this was a try for everything that is due.
                ids if result.refused else batch.due,
                destination,
                error=store.REFUSED if result.refused else str(result.error),
                now=now,
                daily_at=settings.daily_at,
            )
        session.commit()
    if not result.accepted:
        logger.warning(
            "A message was not accepted destination=%s error=%s notices=%s",
            destination,
            result.error,
            len(ids),
        )
