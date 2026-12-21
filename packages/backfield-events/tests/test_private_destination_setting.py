"""BACKFIELD_WEBHOOK_ALLOW_PRIVATE_DESTINATIONS: off by default, development-only on request."""

from __future__ import annotations

import pytest
from backfield_events.config import allow_private_webhook_destinations
from backfield_events.destinations import WebhookDestinationError, validate_webhook_url

PRIVATE_URL = "http://127.0.0.1:9999/hooks"


def _set(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize(
    ("setting", "environment", "allowed"),
    [
        # Unset: refused everywhere, as before.
        (None, None, False),
        (None, "production", False),
        # The local Compose value: allowed only in development mode.
        ("development", None, True),
        ("development", "", True),
        ("development", "development", True),
        ("Development", "DEVELOPMENT", True),
        ("development", "production", False),
        ("development", "staging", False),
        # An explicit opt-in works in any environment.
        ("1", "production", True),
        ("true", "staging", True),
        # An explicit opt-out wins in development too.
        ("0", None, False),
        ("0", "development", False),
    ],
)
def test_allow_private_webhook_destinations(
    monkeypatch: pytest.MonkeyPatch,
    setting: str | None,
    environment: str | None,
    allowed: bool,
) -> None:
    _set(monkeypatch, "BACKFIELD_WEBHOOK_ALLOW_PRIVATE_DESTINATIONS", setting)
    _set(monkeypatch, "BACKFIELD_ENV", environment)

    assert allow_private_webhook_destinations() is allowed


def test_destination_check_uses_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BACKFIELD_WEBHOOK_ALLOW_PRIVATE_DESTINATIONS", "development")

    monkeypatch.delenv("BACKFIELD_ENV", raising=False)
    assert validate_webhook_url(PRIVATE_URL, resolve_dns=False).host == "127.0.0.1"

    monkeypatch.setenv("BACKFIELD_ENV", "production")
    with pytest.raises(WebhookDestinationError):
        validate_webhook_url(PRIVATE_URL, resolve_dns=False)
