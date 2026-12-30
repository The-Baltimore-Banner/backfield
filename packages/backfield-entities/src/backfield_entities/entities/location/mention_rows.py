"""Small steps on the mentions of a story that the worker and the undo of an answer share.

The caller holds the lock of the organization (``geo.place_write_lock``).
"""

from __future__ import annotations

from datetime import UTC, datetime

from backfield_db import (
    SubstrateLocationMention,
    SubstrateLocationMentionOccurrence,
    SubstrateLocationMentionSource,
)
from sqlmodel import Session, col, delete, select

#: ``source_details_json`` of an occurrence: the name in the story, when an answer completed it.
ANSWERED_NAME_KEY = "answered_name"


def mention_is_from_an_editor(mention: SubstrateLocationMention) -> bool:
    """True when an editor added or changed the association, so that a re-run must keep it."""
    source_kind = str(mention.source_kind or "").strip()
    return bool(mention.edited or mention.added) or source_kind not in ("", "agate_geocode")


def clear_mention_sources(session: Session, mention_id: int) -> None:
    session.exec(
        delete(SubstrateLocationMentionSource).where(
            col(SubstrateLocationMentionSource.mention_id) == mention_id
        )
    )


def suppress_system_occurrences(
    session: Session,
    *,
    mention_id: int,
) -> None:
    """Soft-delete the system extraction occurrences of a mention that is retired or saved again."""
    rows = session.exec(
        select(SubstrateLocationMentionOccurrence).where(
            col(SubstrateLocationMentionOccurrence.location_mention_id) == mention_id,
            col(SubstrateLocationMentionOccurrence.suppressed).is_(False),
            col(SubstrateLocationMentionOccurrence.source_kind) == "system_extraction",
        )
    ).all()
    now = datetime.now(UTC)
    for row in rows:
        row.suppressed = True
        row.updated_at = now
        session.add(row)
    session.flush()


def retire_mention(session: Session, mention: SubstrateLocationMention) -> None:
    """Take a mention of the machine away from its story. The row stays, with ``deleted``."""
    suppress_system_occurrences(session, mention_id=int(mention.id or 0))
    clear_mention_sources(session, int(mention.id or 0))
    mention.deleted = True
    mention.updated_at = datetime.now(UTC)
    session.add(mention)
