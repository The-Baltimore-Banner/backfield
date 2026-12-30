"""Remember which advisory locks the open transaction of a session holds.

A mark belongs to the transaction, or to the savepoint, in which it was made. A rollback to a
savepoint releases the locks that were taken after it, and the mark is then gone too. A savepoint
that ends well also drops its marks. The lock stays in that case, and taking it again is harmless.
"""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy.orm import SessionTransaction
from sqlmodel import Session

_INFO_KEY = "backfield_transaction_marks"


def _open_transactions(session: Session) -> Iterator[SessionTransaction]:
    """The innermost savepoint, those around it, and the transaction itself."""
    transaction = session.get_nested_transaction() or session.get_transaction()
    # Not ``is not None``: a mock session has a parent for each parent, and this would never end.
    while isinstance(transaction, SessionTransaction):
        yield transaction
        transaction = transaction.parent


def mark(session: Session, name: str) -> None:
    if session.get_transaction() is None:
        session.begin()
    marks: list[tuple[str, SessionTransaction]] = session.info.setdefault(_INFO_KEY, [])
    current = list(_open_transactions(session))
    # The marks of ended transactions are dropped here, so the list stays short.
    marks[:] = [entry for entry in marks if any(entry[1] is open_ for open_ in current)]
    marks.append((name, current[0]))


def is_marked(session: Session, name: str) -> bool:
    marks: list[tuple[str, SessionTransaction]] = session.info.get(_INFO_KEY, [])
    return any(
        marked_name == name and transaction is open_
        for marked_name, transaction in marks
        for open_ in _open_transactions(session)
    )
