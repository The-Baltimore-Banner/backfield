"""Learned spellings of place names, answers for one story, and unresolved places, with undo.

The answers belong to the organization and not to one Stylebook. So an editor of any Stylebook of
the organization sees all of them and can undo each one. Every route checks this.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from backfield_db import BackfieldOrganization, BackfieldProject, SubstrateLocationSearchRebuild
from backfield_entities.entities.location.notice_settings import notice_settings
from backfield_entities.entities.location.place_name_answers import why_fallback_is_off
from backfield_entities.entities.location.place_name_list import (
    AnswerInfo,
    UseInfo,
    get_answer,
    get_use,
    list_answers,
    list_unresolved,
)
from backfield_entities.entities.location.place_name_notices import send_again
from backfield_entities.entities.location.place_name_undo import (
    AnswerAlreadyUndoneError,
    AnswerNotFoundError,
    UndoResult,
    undo_answer,
)
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlmodel import Session, col, select

from stylebook_api.deps import get_auth, get_session
from stylebook_api.semantic_reindex import enqueue_notice_sender, enqueue_semantic_reindex
from stylebook_api.stylebook_permissions import require_edit_access_to_any_stylebook
from stylebook_api.stylebook_scope import require_stylebook_by_slug_in_auth_org

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/stylebooks", tags=["stylebook-place-names"])

#: A page view starts index jobs only for requests that are older. The undo started one itself.
_REBUILD_IS_LATE = timedelta(minutes=5)


class AnswerListOut(BaseModel):
    items: list[AnswerInfo]
    total: int
    #: False while no story of the organization asks the model about a name.
    learning: bool
    off_reason: str | None = None


class AnswerOut(BaseModel):
    item: AnswerInfo
    learning: bool
    off_reason: str | None = None


class UseListOut(BaseModel):
    items: list[UseInfo]
    total: int
    learning: bool
    off_reason: str | None = None


class UseOut(BaseModel):
    item: UseInfo
    learning: bool
    off_reason: str | None = None


def _organization(session: Session, auth: dict[str, Any], stylebook_slug: str) -> int:
    """The organization of the caller, who must be allowed to edit one of its Stylebooks.

    A link works for each of them, whatever Stylebook it names.
    """
    book = require_stylebook_by_slug_in_auth_org(
        session, auth=auth, stylebook_slug=stylebook_slug
    )
    organization_id = int(book.organization_id)
    require_edit_access_to_any_stylebook(session, auth=auth, organization_id=organization_id)
    return organization_id


def _start_waiting_rebuilds(
    session: Session, organization_id: int, *, older_than: timedelta | None = None
) -> None:
    """Start one index job for each project with stories that wait. It builds all of them.

    The requests are saved, so a queue that does not answer loses nothing.
    """
    row = SubstrateLocationSearchRebuild
    statement = (
        select(row.project_id, row.article_id)
        .join(BackfieldProject, col(BackfieldProject.id) == col(row.project_id))
        .where(col(BackfieldProject.organization_id) == organization_id)
        .distinct(col(row.project_id))
        .order_by(col(row.project_id), col(row.id))
    )
    if older_than is not None:
        statement = statement.where(col(row.created_at) < datetime.now(UTC) - older_than)
    try:
        for project_id, article_id in session.exec(statement).all():
            enqueue_semantic_reindex(
                project_id=int(project_id), article_id=int(article_id), entity_type="location"
            )
    except Exception:
        logger.warning("Search rebuild was not started; it stays saved", exc_info=True)


@router.get("/{stylebook_slug}/place-names/answers", response_model=AnswerListOut)
def list_place_name_answers(
    stylebook_slug: str,
    kind: Literal["spelling", "story"] = Query("spelling"),
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_session),
    auth: dict[str, Any] = Depends(get_auth),
) -> AnswerListOut:
    organization_id = _organization(session, auth, stylebook_slug)
    page = list_answers(
        session, organization_id=organization_id, kind=kind, limit=limit, offset=offset
    )
    off = why_fallback_is_off(session, organization_id)
    _start_waiting_rebuilds(session, organization_id, older_than=_REBUILD_IS_LATE)
    return AnswerListOut(items=page.items, total=page.total, learning=off is None, off_reason=off)


@router.get("/{stylebook_slug}/place-names/answers/{answer_id}", response_model=AnswerOut)
def get_place_name_answer(
    stylebook_slug: str,
    answer_id: int,
    session: Session = Depends(get_session),
    auth: dict[str, Any] = Depends(get_auth),
) -> AnswerOut:
    organization_id = _organization(session, auth, stylebook_slug)
    found = get_answer(session, organization_id=organization_id, answer_id=answer_id)
    if found is None:
        raise HTTPException(status_code=404, detail="This answer does not exist.")
    off = why_fallback_is_off(session, organization_id)
    return AnswerOut(item=found, learning=off is None, off_reason=off)


@router.get("/{stylebook_slug}/place-names/unresolved", response_model=UseListOut)
def list_unresolved_place_names(
    stylebook_slug: str,
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_session),
    auth: dict[str, Any] = Depends(get_auth),
) -> UseListOut:
    organization_id = _organization(session, auth, stylebook_slug)
    page = list_unresolved(session, organization_id=organization_id, limit=limit, offset=offset)
    off = why_fallback_is_off(session, organization_id)
    return UseListOut(items=page.items, total=page.total, learning=off is None, off_reason=off)


@router.get("/{stylebook_slug}/place-names/uses/{use_id}", response_model=UseOut)
def get_place_name_use(
    stylebook_slug: str,
    use_id: int,
    session: Session = Depends(get_session),
    auth: dict[str, Any] = Depends(get_auth),
) -> UseOut:
    """What one story did with one name. Its id never changes, so a message can link to it."""
    organization_id = _organization(session, auth, stylebook_slug)
    found = get_use(session, organization_id=organization_id, use_id=use_id)
    if found is None:
        raise HTTPException(status_code=404, detail="This place does not exist.")
    off = why_fallback_is_off(session, organization_id)
    return UseOut(item=found, learning=off is None, off_reason=off)


def _undo(
    session: Session, auth: dict[str, Any], stylebook_slug: str, answer_id: int
) -> tuple[int, UndoResult]:
    organization_id = _organization(session, auth, stylebook_slug)
    user = auth["user"]  # a signed-in person: ``_organization`` lets nobody else through
    try:
        result = undo_answer(
            session,
            organization_id=organization_id,
            answer_id=answer_id,
            user_id=int(user.id),
            user_name=str(user.display_name or user.email or ""),
        )
    except AnswerNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AnswerAlreadyUndoneError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return organization_id, result


@router.post(
    "/{stylebook_slug}/place-names/answers/{answer_id}/undo-preview", response_model=UndoResult
)
def preview_place_name_undo(
    stylebook_slug: str,
    answer_id: int,
    session: Session = Depends(get_session),
    auth: dict[str, Any] = Depends(get_auth),
) -> UndoResult:
    """What an undo would do now. It is the undo itself, and nothing of it is saved."""
    try:
        return _undo(session, auth, stylebook_slug, answer_id)[1]
    finally:
        session.rollback()


@router.post("/{stylebook_slug}/place-names/answers/{answer_id}/undo", response_model=UndoResult)
def undo_place_name(
    stylebook_slug: str,
    answer_id: int,
    session: Session = Depends(get_session),
    auth: dict[str, Any] = Depends(get_auth),
) -> UndoResult:
    organization_id, result = _undo(session, auth, stylebook_slug, answer_id)
    session.commit()
    _start_waiting_rebuilds(session, organization_id)
    return result


@router.post("/{stylebook_slug}/place-names/notices/{notice_id}/send-again", status_code=202)
def send_place_name_notice_again(
    stylebook_slug: str,
    notice_id: int,
    session: Session = Depends(get_session),
    auth: dict[str, Any] = Depends(get_auth),
) -> dict[str, str]:
    """Try a failed message again now. What was sent already is not sent a second time."""
    organization_id = _organization(session, auth, stylebook_slug)
    if not send_again(
        session, organization_id=organization_id, notice_id=notice_id, now=datetime.now(UTC)
    ):
        raise HTTPException(status_code=404, detail="This message does not exist.")
    organization = session.get(BackfieldOrganization, organization_id)
    if organization is None or organization.slug != notice_settings().organization:
        session.rollback()
        raise HTTPException(
            status_code=409, detail="Messages are not set up for this organization."
        )
    session.commit()
    try:
        enqueue_notice_sender()
    except Exception:
        logger.warning("The sender was not started; its next start sends the message")
    return {"message": "ok"}
