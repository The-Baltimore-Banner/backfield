"""Stories whose location search entries must be built again.

A request is saved in the transaction that changes the places, so it is not lost when the job
cannot be started. The index job of a project works through all requests that wait in it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from backfield_db import SubstrateLocationSearchRebuild, SubstrateLocationSemanticDocument
from sqlmodel import Session, col, delete, select


@dataclass(frozen=True)
class RebuildRequest:
    id: int
    project_id: int
    article_id: int


def articles_with_search_entries(session: Session, article_ids: Iterable[int]) -> set[int]:
    document = SubstrateLocationSemanticDocument
    return {
        int(article_id)
        for article_id in session.exec(
            select(document.article_id)
            .where(col(document.article_id).in_(set(article_ids)))
            .distinct()
        ).all()
    }


def request_rebuild(session: Session, *, project_id: int, article_id: int) -> None:
    """Ask for new entries. The caller holds the place write lock."""
    row = SubstrateLocationSearchRebuild
    session.exec(delete(row).where(col(row.article_id) == article_id))
    session.add(row(project_id=project_id, article_id=article_id))


def next_waiting_rebuild(
    session: Session, project_id: int, *, after_id: int
) -> RebuildRequest | None:
    """The oldest request of the project with a higher id. So a job tries each of them once."""
    row = SubstrateLocationSearchRebuild
    found = session.exec(
        select(row.id, row.article_id)
        .where(col(row.project_id) == project_id, col(row.id) > after_id)
        .order_by(col(row.id))
        .limit(1)
    ).first()
    return None if found is None else RebuildRequest(int(found[0] or 0), project_id, found[1])


def finish_rebuild(session: Session, request: RebuildRequest) -> None:
    """Forget the request. A newer one for the same story has another id and stays."""
    row = SubstrateLocationSearchRebuild
    session.exec(delete(row).where(col(row.id) == request.id))
