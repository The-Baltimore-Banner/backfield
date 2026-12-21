"""Startup check for the shared deployment secrets.

Outside local development, a service must not start without its secrets, and must not start
with a public development value. Local Compose ships public development values in
``infra/development.env`` so that a fresh checkout starts with no setup. Those values are in
the repository, so anyone can read them: a deployment that runs with one of them has no secret
at all.

Development mode is ``BACKFIELD_ENV`` unset, blank, or ``development``
(see ``backfield_observability.identity.is_development_environment``). In development mode
this check does nothing.

Run it as ``python -m backfield_auth.deployment_secrets <service>`` before a server starts, or
call :func:`require_deployment_secrets` when the service process starts.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable, Mapping

from backfield_observability.identity import is_development_environment, read_environment

MASTER_ENCRYPTION_KEY = "MASTER_ENCRYPTION_KEY"
SESSION_SECRET = "SESSION_SECRET"
SERVICE_API_TOKEN = "SERVICE_API_TOKEN"

DEPLOYMENT_SECRET_KEYS: tuple[str, ...] = (
    MASTER_ENCRYPTION_KEY,
    SESSION_SECRET,
    SERVICE_API_TOKEN,
)

# The keys each service needs. The worker does not verify browser sessions, so it does not
# need SESSION_SECRET; when it has one, the check still refuses a public development value.
REQUIRED_KEYS_BY_SERVICE: Mapping[str, tuple[str, ...]] = {
    "agate-api": DEPLOYMENT_SECRET_KEYS,
    "core-api": DEPLOYMENT_SECRET_KEYS,
    "stylebook-api": DEPLOYMENT_SECRET_KEYS,
    "worker": (MASTER_ENCRYPTION_KEY, SERVICE_API_TOKEN),
}

# Public values from infra/development.env. A test keeps this table and that file in step.
KNOWN_DEVELOPMENT_VALUES: Mapping[str, frozenset[str]] = {
    MASTER_ENCRYPTION_KEY: frozenset({"qhgUjRZ2WpPE9rP3viewNrKOmKQDvXbXzHCPxgrrZyI="}),
    SESSION_SECRET: frozenset({"dev-session-secret"}),
    SERVICE_API_TOKEN: frozenset({"backfield-dev"}),
}


class DeploymentSecretsError(RuntimeError):
    """A service outside development mode has a missing or public secret."""


def _configured_values(key: str, raw: str) -> list[str]:
    """Return the non-blank values of ``key``; SERVICE_API_TOKEN is a comma-separated list."""
    if key == SERVICE_API_TOKEN:
        return [token.strip() for token in raw.split(",") if token.strip()]
    value = raw.strip()
    return [value] if value else []


def find_deployment_secret_problems(
    required_keys: Iterable[str],
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """Describe each missing required key and each key that has a public development value.

    The descriptions name keys only, never values. This function does not look at
    ``BACKFIELD_ENV``; :func:`require_deployment_secrets` decides when it applies.
    """
    env = os.environ if environ is None else environ
    required = set(required_keys)
    problems: list[str] = []
    for key in DEPLOYMENT_SECRET_KEYS:
        values = _configured_values(key, env.get(key) or "")
        if not values:
            if key in required:
                problems.append(f"{key} is not set")
            continue
        if any(value in KNOWN_DEVELOPMENT_VALUES[key] for value in values):
            problems.append(
                f"{key} has the public development value (local Compose uses it when "
                f"{key} is not set in the root .env file)"
            )
    return problems


def require_deployment_secrets(service: str) -> None:
    """Raise :class:`DeploymentSecretsError` when ``service`` must not start.

    Does nothing in development mode.
    """
    if is_development_environment():
        return
    required = REQUIRED_KEYS_BY_SERVICE.get(service, DEPLOYMENT_SECRET_KEYS)
    problems = find_deployment_secret_problems(required)
    if not problems:
        return
    raise DeploymentSecretsError(
        f"{service} will not start: BACKFIELD_ENV is {read_environment()!r}, which is not "
        f"development, and " + "; ".join(problems) + ". Set each key to a private value "
        "(in local Compose, in the root .env file). For local development, leave BACKFIELD_ENV "
        "unset or set it to development."
    )


def main(argv: list[str] | None = None) -> int:
    """Command-line entry: ``python -m backfield_auth.deployment_secrets <service>``."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m backfield_auth.deployment_secrets <service>", file=sys.stderr)
        return 2
    try:
        require_deployment_secrets(args[0])
    except DeploymentSecretsError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
