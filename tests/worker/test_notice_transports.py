"""The settings, the two services, the test command, and the schedule of the notices.

Nothing here reaches Amazon or Slack: a local server stands in for Slack, and a fake for SNS.
"""

from __future__ import annotations

import http.client
import json
import logging
import threading
from collections.abc import Iterator
from datetime import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any

import pytest
from backfield_entities.entities.location import notice_settings as conf
from botocore.exceptions import ClientError, EndpointConnectionError
from worker import send_test_notice
from worker.celery_app import celery_app
from worker.jobs import notices as notices_job
from worker.notices import schedule, transports
from worker.notices.transports import SendResult, send_email, send_to_slack

_SECRET = "/services/T0TEST/B0TEST/notARealWebhook"
_TOPIC = "arn:aws:sns:eu-west-1:123456789012:notices"


@pytest.fixture
def configured(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setenv(conf.ORGANIZATION_ENV, "news")
    monkeypatch.setenv(conf.SNS_TOPIC_ENV, _TOPIC)
    monkeypatch.setenv(conf.SLACK_WEBHOOK_ENV, f"https://hooks.slack.com{_SECRET}")
    monkeypatch.delenv(conf.LINK_BASE_ENV, raising=False)
    monkeypatch.delenv(conf.PAUSED_ENV, raising=False)
    monkeypatch.delenv(conf.DAILY_AT_ENV, raising=False)
    return monkeypatch


class _Slack:
    """A server on this computer. Each request gets the next answer, and the last one stays."""

    def __init__(self) -> None:
        self.answers: list[tuple[int, dict[str, str]]] = [(200, {})]
        self.requests: list[tuple[str, dict[str, Any]]] = []
        slack = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                slack.requests.append((self.path, json.loads(body)))
                more = len(slack.answers) > 1
                status, headers = slack.answers.pop(0) if more else slack.answers[0]
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(f"error for {self.path}".encode())

            def log_message(self, *_args: object) -> None:
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def connect(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)


@pytest.fixture
def slack() -> Iterator[_Slack]:
    server = _Slack()
    yield server
    server.server.shutdown()
    server.server.server_close()


def _post(slack: _Slack, waits: list[float] | None = None) -> SendResult:
    waits = [] if waits is None else waits
    return send_to_slack(conf.notice_settings(), "hello", connect=slack.connect, sleep=waits.append)


def test_slack_gets_the_text_and_opens_no_links(configured: Any, slack: _Slack) -> None:
    assert _post(slack) == SendResult(True)
    [(path, body)] = slack.requests
    assert path == _SECRET
    assert body == {
        "text": "hello",
        "link_names": False,
        "unfurl_links": False,
        "unfurl_media": False,
    }


def test_slack_that_wants_a_pause_gets_one(configured: Any, slack: _Slack) -> None:
    waits: list[float] = []
    slack.answers = [(429, {"Retry-After": "7"}), (200, {})]
    assert _post(slack, waits) == SendResult(True)
    assert waits == [7.0]

    slack.answers = [(429, {"Retry-After": "900"})]
    assert _post(slack, waits) == SendResult(False, "HTTP 429")
    assert waits == [7.0], "a long pause is left to the next run"


def test_a_redirect_is_not_followed(configured: Any, slack: _Slack) -> None:
    slack.answers = [(302, {"Location": f"http://127.0.0.1:{slack.server.server_port}/other"})]
    assert _post(slack) == SendResult(False, "HTTP 302")
    assert len(slack.requests) == 1


@pytest.mark.parametrize(
    ("status", "refused"), [(400, True), (403, False), (404, False), (500, False)]
)
def test_only_a_bad_message_is_refused(
    configured: Any, slack: _Slack, status: int, refused: bool
) -> None:
    slack.answers = [(status, {})]
    assert _post(slack) == SendResult(False, f"HTTP {status}", refused=refused)


def test_the_webhook_is_in_no_log_and_no_result(
    configured: Any, slack: _Slack, caplog: pytest.LogCaptureFixture, capsys: Any
) -> None:
    caplog.set_level(logging.DEBUG)
    results = [_post(slack)]
    slack.answers = [(404, {})]
    results.append(_post(slack))

    def broken() -> http.client.HTTPConnection:
        raise ConnectionRefusedError(f"cannot reach https://hooks.slack.com{_SECRET}")

    settings = conf.notice_settings()

    class Broken(http.client.HTTPConnection):
        def request(self, *_a: Any, **_k: Any) -> None:
            broken()

    results.append(send_to_slack(settings, "x", connect=lambda: Broken("127.0.0.1")))
    assert results[-1] == SendResult(False, "ConnectionRefusedError")
    shown = caplog.text + repr(results) + repr(settings) + str(capsys.readouterr())
    assert "notARealWebhook" not in shown


def test_an_answer_without_its_body_is_an_answer(configured: Any) -> None:
    class Cut(http.client.HTTPConnection):
        def request(self, *_a: Any, **_k: Any) -> None:
            pass

        def getresponse(self) -> Any:
            def read(*_a: Any) -> bytes:
                raise TimeoutError

            return SimpleNamespace(status=200, getheader=lambda _name: None, read=read)

    result = send_to_slack(conf.notice_settings(), "x", connect=lambda: Cut("127.0.0.1"))
    assert result == SendResult(True)


def test_the_real_connection_goes_to_slack_only() -> None:
    connection = transports._connect()
    assert isinstance(connection, http.client.HTTPSConnection)
    assert connection.host == "hooks.slack.com"


class _Sns:
    def __init__(self, error: Exception | None = None) -> None:
        self.error, self.calls, self.regions = error, [], []

    def __call__(self, region: str) -> _Sns:
        self.regions.append(region)
        return self

    def publish(self, **values: str) -> None:
        self.calls.append(values)
        if self.error:
            raise self.error


def _client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": f"{_TOPIC} says no"}}, "Publish")


def test_sns_gets_the_text_in_the_region_of_the_topic(configured: Any) -> None:
    sns = _Sns()
    assert send_email(conf.notice_settings(), "hello “you”", client=sns) == SendResult(True)
    [call] = sns.calls
    assert (call["TopicArn"], call["Message"], sns.regions) == (
        _TOPIC,
        "hello “you”",
        ["eu-west-1"],
    )
    assert call["Subject"].isascii() and len(call["Subject"]) < 100


@pytest.mark.parametrize(
    ("error", "result"),
    [
        (_client_error("AuthorizationError"), SendResult(False, "AuthorizationError")),
        (_client_error("InvalidParameter"), SendResult(False, "InvalidParameter", refused=True)),
        (
            EndpointConnectionError(endpoint_url="https://x"),
            SendResult(False, "EndpointConnectionError"),
        ),
    ],
)
def test_an_sns_error_is_a_short_code(configured: Any, error: Exception, result: Any) -> None:
    assert send_email(conf.notice_settings(), "x", client=_Sns(error)) == result


@pytest.mark.parametrize(
    "webhook",
    [
        "",
        "http://hooks.slack.com/services/T0/B0/x",
        "https://hooks.slack.com.evil.test/services/T0/B0/x",
        "https://user@hooks.slack.com/services/T0/B0/x",
        "https://evil.test/services/T0/B0/x",
        "https://hooks.slack.com/services/T0/B0/x\nHost: evil.test",
        "https://hooks.slack.com/services/x?y=1",
    ],
)
def test_another_address_is_no_webhook(configured: pytest.MonkeyPatch, webhook: str) -> None:
    configured.setenv(conf.SLACK_WEBHOOK_ENV, webhook)
    assert conf.notice_settings().destinations == ("email",)


@pytest.mark.parametrize("topic", ["", "news", "arn:aws:s3:::bucket", f"{_TOPIC}:sub"])
def test_another_name_is_no_topic(configured: pytest.MonkeyPatch, topic: str) -> None:
    configured.setenv(conf.SNS_TOPIC_ENV, topic)
    assert conf.notice_settings().destinations == ("slack",)


def test_the_other_settings(configured: pytest.MonkeyPatch) -> None:
    settings = conf.notice_settings()
    assert (settings.link_base, settings.paused, settings.daily_at) == (
        "http://localhost:5175",
        False,
        time(13, 0),
    )
    for value, paused in {"0": False, "false": False, "1": True, "yes": True, "o": True}.items():
        configured.setenv(conf.PAUSED_ENV, value)
        assert conf.notice_settings().paused is paused, value
    configured.setenv(conf.DAILY_AT_ENV, "07:30")
    configured.setenv(conf.LINK_BASE_ENV, "https://news.test/")
    assert conf.notice_settings().daily_at == time(7, 30)
    assert conf.notice_settings().link_base == "https://news.test"
    configured.setenv(conf.DAILY_AT_ENV, "soon")
    assert conf.notice_settings().daily_at == time(13, 0)
    for base in (
        "javascript:alert(1)",
        "http://[::1:5175",
        "https://news.test/?view=home",
        "https://news.test/#top",
        "https://news.test/" + "a" * 400,
    ):
        configured.setenv(conf.LINK_BASE_ENV, base)
        assert conf.notice_settings().link_base == "http://localhost:5175", base


def _command(*results: SendResult) -> tuple[int, list[str]]:
    texts: list[str] = []

    def service(result: SendResult) -> Any:
        return lambda _settings, text: texts.append(text) or result

    code = send_test_notice.main({"email": service(results[0]), "slack": service(results[1])})
    return code, texts


def test_the_test_command_works_while_the_ai_is_off_and_paused(
    configured: pytest.MonkeyPatch, capsys: Any
) -> None:
    configured.setenv("BACKFIELD_PLACE_NAME_FALLBACK_ORGANIZATION", "")
    configured.setenv(conf.PAUSED_ENV, "1")
    configured.setenv(conf.LINK_HELP_ENV, "Open the tunnel first.")

    code, texts = _command(SendResult(True), SendResult(True))

    assert code == 0
    assert len(texts) == 2
    assert all("test message" in t and "Open the tunnel first." in t for t in texts)
    shown = capsys.readouterr().out
    assert "PASS email" in shown and "PASS Slack" in shown and "paused" in shown


def test_the_test_command_says_what_failed(configured: pytest.MonkeyPatch, capsys: Any) -> None:
    code, _texts = _command(SendResult(True), SendResult(False, "HTTP 404"))
    assert code == 1
    assert "FAIL Slack: Slack did not accept the message (HTTP 404)" in capsys.readouterr().out

    configured.delenv(conf.SNS_TOPIC_ENV)
    code, texts = _command(SendResult(True), SendResult(True))
    assert (code, len(texts)) == (1, 1), "the other destination is still tested"
    assert f"FAIL email: {conf.SNS_TOPIC_ENV} is not set" in capsys.readouterr().out


def test_the_worker_starts_the_sender_on_its_own_queue(
    configured: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CELERY_QUEUE", "own-queue")
    started: list[tuple[str, str]] = []
    monkeypatch.setattr(
        celery_app, "send_task", lambda name, **k: started.append((name, k["queue"]))
    )
    # No Redis here. The connection opens at its first use.
    entries: list[Any] = []

    def call_repeatedly(seconds: float, function: Any) -> Any:
        entry = SimpleNamespace(seconds=seconds, function=function, cancelled=False)
        entry.cancel = lambda: setattr(entry, "cancelled", True)
        entries.append(entry)
        return entry

    consumer = SimpleNamespace(timer=SimpleNamespace(call_repeatedly=call_repeatedly))
    step = schedule.SendNoticesStep(consumer)

    assert schedule.SendNoticesStep in celery_app.steps["consumer"]
    assert step.include_if(consumer)
    step.start(consumer)
    entries[0].function()
    assert started == [(notices_job.send_place_name_notices.name, "own-queue")] * 2
    assert entries[0].seconds <= 300
    step.stop(consumer)
    assert entries[0].cancelled

    configured.setenv(conf.ORGANIZATION_ENV, "")
    assert not step.include_if(consumer), "another newsroom gets no extra task"
