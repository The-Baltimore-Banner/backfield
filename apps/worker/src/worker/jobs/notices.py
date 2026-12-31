"""Send the notices about new place names, and start search rebuilds that wait."""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime, timedelta

from backfield_db import (
    BackfieldOrganization,
    BackfieldProject,
    SubstrateLocationSearchRebuild,
)
from backfield_db.session import get_engine
from backfield_entities.entities.location.notice_settings import NoticeSettings, notice_settings
from backfield_entities.entities.location.place_name_notices import (
    SEND_NOTICES_TASK,
    last_daily_time,
)
from sqlalchemy.engine import Engine
from sqlmodel import Session, col, func, select

from worker.celery_app import celery_app
from worker.notices import schedule
from worker.notices.sender import send_due_notices

logger = logging.getLogger(__name__)

schedule.install()


@celery_app.task(name=SEND_NOTICES_TASK)
def send_place_name_notices() -> dict[str, int]:
    """Send what is due. A second task at the same time finds the turn taken and does nothing."""
    engine, settings = get_engine(), notice_settings()
    try:
        _start_waiting_rebuilds(engine, settings, datetime.now(UTC))
    except Exception:
        logger.warning("Search rebuilds were not started; they stay saved", exc_info=True)
    return send_due_notices(engine, settings)


def _start_waiting_rebuilds(engine: Engine, settings: NoticeSettings, now: datetime) -> None:
    """One index job for each project with stories that wait, about once a day.

    Not more often: a project without an embedding model cannot finish them.
    """
    if now - last_daily_time(now, settings.daily_at) >= timedelta(seconds=schedule.INTERVAL_S):
        return
    row = SubstrateLocationSearchRebuild
    with Session(engine) as session:
        waiting = session.exec(
            select(row.project_id, func.min(row.article_id))
            .join(BackfieldProject, col(BackfieldProject.id) == col(row.project_id))
            .join(
                BackfieldOrganization,
                col(BackfieldOrganization.id) == col(BackfieldProject.organization_id),
            )
            .where(col(BackfieldOrganization.slug) == settings.organization)
            .group_by(col(row.project_id))
        ).all()
    for project_id, article_id in waiting:
        celery_app.send_task(
            "worker.tasks.reindex_semantic_documents",
            args=[int(project_id), int(article_id), "location"],
            queue=os.environ.get("CELERY_QUEUE", "agate"),
        )
