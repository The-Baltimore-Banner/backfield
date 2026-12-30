"""Where the notices about new place names go. All of it comes from environment settings.

Nothing of this is set by default, so another newsroom sends nothing and needs nothing here. The
Slack webhook is a secret: who has it can post to the channel. It is in no ``repr``, no log, and no
saved error.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import time
from urllib.parse import urlsplit

from backfield_db.place_answer_models import NOTICE_EMAIL, NOTICE_SLACK

ORGANIZATION_ENV = "BACKFIELD_NOTICE_ORGANIZATION"
SNS_TOPIC_ENV = "BACKFIELD_NOTICE_SNS_TOPIC_ARN"
SLACK_WEBHOOK_ENV = "BACKFIELD_NOTICE_SLACK_WEBHOOK_URL"
LINK_BASE_ENV = "BACKFIELD_NOTICE_LINK_BASE_URL"
LINK_HELP_ENV = "BACKFIELD_NOTICE_LINK_HELP"
PAUSED_ENV = "BACKFIELD_NOTICE_PAUSED"
DAILY_AT_ENV = "BACKFIELD_NOTICE_DAILY_AT_UTC"

DEFAULT_LINK_BASE = "http://localhost:5175"
#: 8 or 9 in the morning on the east coast of the United States.
DEFAULT_DAILY_AT = time(13, 0)

_TOPIC = re.compile(r"arn:aws[a-z-]*:sns:([a-z0-9-]+):\d{12}:[A-Za-z0-9_-]{1,256}")
#: Only this host, with a path and nothing else, so the secret cannot go to another server.
_WEBHOOK = re.compile(r"https://hooks\.slack\.com(/[A-Za-z0-9/_-]+)")


@dataclass(frozen=True)
class NoticeSettings:
    organization: str
    #: The ARN, or None when it is not set or is not the ARN of a topic.
    sns_topic: str | None
    slack_webhook: str | None = field(repr=False)
    link_base: str = DEFAULT_LINK_BASE
    link_help: str = ""
    paused: bool = False
    daily_at: time = DEFAULT_DAILY_AT

    @property
    def destinations(self) -> tuple[str, ...]:
        found = {NOTICE_EMAIL: self.sns_topic, NOTICE_SLACK: self.slack_webhook}
        return tuple(name for name, value in found.items() if value)

    @property
    def sns_region(self) -> str:
        """A topic is published to in its own region."""
        found = _TOPIC.fullmatch(self.sns_topic or "")
        return found.group(1) if found else ""

    @property
    def slack_path(self) -> str:
        found = _WEBHOOK.fullmatch(self.slack_webhook or "")
        return found.group(1) if found else ""


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def _daily_at(value: str) -> time:
    try:
        return time.fromisoformat(value).replace(tzinfo=None) if value else DEFAULT_DAILY_AT
    except ValueError:
        return DEFAULT_DAILY_AT


def _link_base(value: str) -> str:
    """A web address with an optional path. The path of a page is added at its end."""
    try:
        parts = urlsplit(value)
    except ValueError:
        return DEFAULT_LINK_BASE
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return DEFAULT_LINK_BASE
    if len(value) > 300 or re.search(r"[\s<>|?#]", value):
        return DEFAULT_LINK_BASE
    return value.rstrip("/")


def notice_settings() -> NoticeSettings:
    topic, webhook = _env(SNS_TOPIC_ENV), _env(SLACK_WEBHOOK_ENV)
    return NoticeSettings(
        organization=_env(ORGANIZATION_ENV),
        sns_topic=topic if _TOPIC.fullmatch(topic) else None,
        slack_webhook=webhook if _WEBHOOK.fullmatch(webhook) else None,
        link_base=_link_base(_env(LINK_BASE_ENV)),
        link_help=" ".join(_env(LINK_HELP_ENV).split()),
        # Anything that is not a clear "no" pauses, so that a typing error sends nothing.
        paused=_env(PAUSED_ENV).lower() not in ("", "0", "false", "no", "off"),
        daily_at=_daily_at(_env(DAILY_AT_ENV)),
    )
