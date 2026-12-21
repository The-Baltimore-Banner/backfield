"""Feature gate and shared configuration for events and webhooks."""

from __future__ import annotations

import os

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_DEVELOPMENT_ONLY = "development"


def webhooks_enabled() -> bool:
    """Whether event recording and webhook delivery are enabled for this deployment.

    Disabled by default until the production recovery schedule and delivery
    metrics/alerts are deployed (see docs/development/webhooks.md).
    """
    return os.environ.get("BACKFIELD_WEBHOOKS_ENABLED", "").strip().lower() in _TRUE_VALUES


def public_api_base_url() -> str:
    """Optional absolute base for public API links embedded in event payloads."""
    return os.environ.get("BACKFIELD_PUBLIC_API_BASE_URL", "").strip().rstrip("/")


def allow_private_webhook_destinations() -> bool:
    """Local-development escape hatch for SSRF destination checks.

    ``BACKFIELD_WEBHOOK_ALLOW_PRIVATE_DESTINATIONS``:

    - ``1`` / ``true`` / ``yes`` / ``on``: allow private destinations in any environment.
    - ``development``: allow them only in development mode. Local Compose sets this value
      (``infra/development.env``), so a deployment that reuses the Compose file stays safe.
    - unset or anything else: refuse them.
    """
    raw = os.environ.get("BACKFIELD_WEBHOOK_ALLOW_PRIVATE_DESTINATIONS", "").strip().lower()
    if raw == _DEVELOPMENT_ONLY:
        return is_development_environment()
    return raw in _TRUE_VALUES


def is_development_environment() -> bool:
    """``BACKFIELD_ENV`` unset, blank, or ``development``.

    Same rule as ``backfield_observability.identity.is_development_environment``; this
    package does not depend on backfield-observability, and a test keeps the two in step.
    """
    return os.environ.get("BACKFIELD_ENV", "").strip().lower() in {"", _DEVELOPMENT_ONLY}
