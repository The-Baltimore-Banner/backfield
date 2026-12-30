"""Send one test message to the email topic and one to Slack::

    python -m worker.send_test_notice

It uses the same settings and the same code as the notices about new place names. It also works
while the AI is off and while the messages are paused, and it changes nothing in the database.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from datetime import UTC, datetime

from backfield_db.place_answer_models import NOTICE_EMAIL, NOTICE_SLACK
from backfield_entities.entities.location.notice_settings import (
    ORGANIZATION_ENV,
    SLACK_WEBHOOK_ENV,
    SNS_TOPIC_ENV,
    notice_settings,
)

from worker.notices.sender import SENDERS, STYLES, Send

_DESTINATIONS = (
    (NOTICE_EMAIL, "email", "Amazon SNS", SNS_TOPIC_ENV),
    (NOTICE_SLACK, "Slack", "Slack", SLACK_WEBHOOK_ENV),
)


def main(senders: Mapping[str, Send] = SENDERS) -> int:
    settings = notice_settings()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    ok = True
    for key, name, service, variable in _DESTINATIONS:
        if key not in settings.destinations:
            print(f"FAIL {name}: {variable} is not set, or its value is not valid")
            ok = False
            continue
        style = STYLES[key]
        lines = [
            f"This is a test message from Backfield, sent {stamp}. You do not have to do anything.",
            f"Messages about new place names will link to this address: "
            f"{style.link(settings.link_base)}",
        ]
        if settings.link_help:
            lines.append(style.text(settings.link_help))
        result = senders[key](settings, "\n".join(lines))
        if result.accepted:
            print(f"PASS {name}: {service} accepted the message")
        else:
            print(f"FAIL {name}: {service} did not accept the message ({result.error})")
            ok = False
    if not settings.organization:
        print(f"NOTE {ORGANIZATION_ENV} is empty, so no other messages are sent")
    if settings.paused:
        print("NOTE the messages about new place names are paused")
    print("Make sure that each message arrived." if ok else "A message was not accepted.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
