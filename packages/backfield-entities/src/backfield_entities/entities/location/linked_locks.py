"""Lock the saved places linked to a canonical before the canonical is deleted or merged away.

Deleting a canonical sets the link on every saved place that points at it to NULL
(``ON DELETE SET NULL``). The database takes each place's row lock at that point, after it has
locked the canonical. The worker takes a place's lock first and the canonical's second. Locking
the linked places here first, with the same ``FOR NO KEY UPDATE`` statement the worker uses,
keeps both paths in the same order.
"""

from __future__ import annotations

from collections.abc import Iterable

from backfield_db import SubstrateLocation
from sqlmodel import Session, col, select


def lock_places_linked_to_canonicals(session: Session, canonical_ids: Iterable[str]) -> None:
    """Lock every saved place linked to these canonicals, in ascending id order."""
    ids = sorted({str(canonical_id) for canonical_id in canonical_ids})
    if not ids:
        return
    session.exec(
        select(col(SubstrateLocation.id))
        .where(col(SubstrateLocation.stylebook_location_canonical_id).in_(ids))
        .order_by(col(SubstrateLocation.id))
        .with_for_update(key_share=True)
    ).all()
