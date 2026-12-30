"""Start the sender every few minutes from the worker itself.

It is a step of the Celery consumer and no ``celery beat``: beat needs one more process and a file
for its times. The step only puts a small task on the queue of the worker. It runs in the event
loop of the consumer, starts again after a lost connection to Redis, and needs no thread. With
more than one worker, each of them starts the task, and only one sender gets the turn.

What is due comes from the database (``place_name_notices.due_notices``), so a missed start loses
nothing.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from backfield_entities.entities.location.notice_settings import notice_settings
from backfield_entities.entities.location.place_name_notices import SEND_NOTICES_TASK
from celery import bootsteps

from worker.celery_app import celery_app

logger = logging.getLogger(__name__)

INTERVAL_S = 180.0
#: Long enough for a queue that is full for hours. Extra tasks find nothing to send.
EXPIRES_S = 6 * 3600
_SHORT_WAITS = {"socket_timeout": 5, "socket_connect_timeout": 5, "max_retries": 0}


def start_sender() -> None:
    try:
        # A connection of its own, because this runs in the event loop of the consumer. It must not
        # wait for a Redis that does not answer.
        with celery_app.connection_for_write(transport_options=_SHORT_WAITS) as connection:
            celery_app.send_task(
                SEND_NOTICES_TASK,
                queue=os.environ.get("CELERY_QUEUE", "agate"),
                expires=EXPIRES_S,
                retry=False,
                ignore_result=True,  # or Celery also waits for the Redis of the results
                connection=connection,
            )
    except Exception:
        logger.warning("The sender of notices was not started; the next start is soon")


class SendNoticesStep(bootsteps.StartStopStep):
    requires = {"celery.worker.consumer.tasks:Tasks"}

    def __init__(self, consumer: Any, **_options: Any) -> None:
        self.timer_entry: Any = None

    def include_if(self, consumer: Any) -> bool:
        return bool(notice_settings().organization)

    def start(self, consumer: Any) -> None:
        start_sender()
        self.timer_entry = consumer.timer.call_repeatedly(INTERVAL_S, start_sender)

    def stop(self, consumer: Any) -> None:
        if self.timer_entry is not None:
            self.timer_entry.cancel()
            self.timer_entry = None


def install() -> None:
    celery_app.steps["consumer"].add(SendNoticesStep)
