"""Hand one text to Amazon SNS or to a Slack incoming webhook.

The Slack webhook is a secret. ``httpx`` logs the whole address of a request, so this uses
``http.client``, which logs nothing and follows no redirect. An error is a short code. It has no
text of the service or of an exception, because such a text can contain the address.
"""

from __future__ import annotations

import http.client
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from backfield_entities.entities.location.notice_settings import NoticeSettings

SLACK_HOST = "hooks.slack.com"
TIMEOUT_S = 15.0
MAX_WAIT_S = 30.0
EMAIL_SUBJECT = "Backfield: new readings of place names"


@dataclass(frozen=True)
class SendResult:
    accepted: bool
    error: str | None = None
    #: The service does not take this content. Other messages can still be fine.
    refused: bool = False


def _connect() -> http.client.HTTPConnection:
    return http.client.HTTPSConnection(SLACK_HOST, timeout=TIMEOUT_S)


def send_to_slack(
    settings: NoticeSettings,
    text: str,
    *,
    connect: Callable[[], http.client.HTTPConnection] = _connect,
    sleep: Callable[[float], None] = time.sleep,
) -> SendResult:
    """Post one text. When Slack says that we are too fast, wait once and post again."""
    if not settings.slack_path:
        return SendResult(False, "no valid webhook")
    body = json.dumps(
        {"text": text, "link_names": False, "unfurl_links": False, "unfurl_media": False}
    ).encode()
    status, wait = 0, 0.0
    for attempt in range(2):
        connection = connect()
        try:
            connection.request(
                "POST", settings.slack_path, body, {"Content-Type": "application/json"}
            )
            # The status is enough. The body can hold the address, and it can fail to arrive.
            response = connection.getresponse()
            status = response.status
            wait = _seconds(response.getheader("Retry-After"))
        except (OSError, http.client.HTTPException) as exc:
            return SendResult(False, type(exc).__name__)
        finally:
            connection.close()
        if status != 429 or attempt or wait > MAX_WAIT_S:
            break
        sleep(max(wait, 1.0))
    if status == 200:
        return SendResult(True)
    return SendResult(False, f"HTTP {status}", refused=status == 400)


def _seconds(value: str | None) -> float:
    try:
        return max(0.0, float(value or 0))
    except ValueError:
        return 0.0


def _sns_client(region: str) -> Any:
    import boto3
    from botocore.config import Config

    return boto3.client(
        "sns",
        region_name=region,
        config=Config(
            connect_timeout=5, read_timeout=TIMEOUT_S, retries={"total_max_attempts": 2}
        ),
    )


def send_email(
    settings: NoticeSettings,
    text: str,
    *,
    subject: str = EMAIL_SUBJECT,
    client: Callable[[str], Any] = _sns_client,
) -> SendResult:
    """Publish one text to the topic. SNS does not say later if a mail server refused it."""
    from botocore.exceptions import BotoCoreError, ClientError

    if not settings.sns_region:
        return SendResult(False, "no valid topic")
    try:
        client(settings.sns_region).publish(
            TopicArn=settings.sns_topic, Subject=subject, Message=text
        )
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code") or "ClientError")[:80]
        refused = code in ("InvalidParameter", "InvalidParameterValue", "ParameterValueInvalid")
        return SendResult(False, code, refused=refused)
    except (BotoCoreError, OSError) as exc:
        return SendResult(False, type(exc).__name__)
    return SendResult(True)
