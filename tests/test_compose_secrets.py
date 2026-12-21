"""Local Compose takes the shared secrets from env files only, and the guard knows its values."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from backfield_auth.deployment_secrets import (
    DEPLOYMENT_SECRET_KEYS,
    KNOWN_DEVELOPMENT_VALUES,
    REQUIRED_KEYS_BY_SERVICE,
)
from backfield_events import config as events_config
from backfield_observability import identity

_INFRA = Path(__file__).resolve().parents[1] / "infra"
_PRIVATE_DESTINATIONS = "BACKFIELD_WEBHOOK_ALLOW_PRIVATE_DESTINATIONS"
_ENV_FILE_KEYS = (*DEPLOYMENT_SECRET_KEYS, _PRIVATE_DESTINATIONS)


def _development_env() -> dict[str, str]:
    values: dict[str, str] = {}
    for line in (_INFRA / "development.env").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, _, value = stripped.partition("=")
        values[key] = value
    return values


def _compose_services() -> dict[str, dict]:
    compose = yaml.safe_load((_INFRA / "docker-compose.yml").read_text(encoding="utf-8"))
    return compose["services"]


def test_development_env_values_are_the_ones_the_guard_refuses() -> None:
    values = _development_env()
    for key in DEPLOYMENT_SECRET_KEYS:
        assert values[key], key
        assert KNOWN_DEVELOPMENT_VALUES[key] == frozenset({values[key]}), key
    assert values[_PRIVATE_DESTINATIONS] == "development"


def test_keyed_services_layer_development_env_under_the_root_env() -> None:
    services = _compose_services()
    for name in REQUIRED_KEYS_BY_SERVICE:
        env_files = services[name]["env_file"]
        paths = [entry["path"] for entry in env_files]
        assert paths == ["development.env", "../.env"], name
        assert env_files[1].get("required") is False, name


@pytest.mark.parametrize("key", _ENV_FILE_KEYS)
def test_no_service_sets_env_file_keys_under_environment(key: str) -> None:
    # An `environment:` entry beats every env file, so a root `.env` value would be lost.
    for name, service in _compose_services().items():
        environment = service.get("environment") or {}
        if isinstance(environment, list):
            names = {item.split("=", 1)[0] for item in environment}
        else:
            names = set(environment)
        assert key not in names, f"{name} sets {key} under environment:"


@pytest.mark.parametrize(
    "label", [None, "", "  ", "development", "DEVELOPMENT", "production", "test", "dev"]
)
def test_development_mode_rule_matches_across_packages(
    monkeypatch: pytest.MonkeyPatch, label: str | None
) -> None:
    if label is None:
        monkeypatch.delenv("BACKFIELD_ENV", raising=False)
    else:
        monkeypatch.setenv("BACKFIELD_ENV", label)

    assert events_config.is_development_environment() == identity.is_development_environment()


_REPO = _INFRA.parent


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("apps/agate-api/src/api/main.py", 'require_deployment_secrets("agate-api")'),
        ("apps/core-api/src/core_api/main.py", 'require_deployment_secrets("core-api")'),
        (
            "apps/stylebook-api/src/stylebook_api/main.py",
            'require_deployment_secrets("stylebook-api")',
        ),
        # uvicorn --reload keeps the container up when the app fails to import, so the dev
        # entrypoints run the check as a separate step first.
        ("apps/agate-api/scripts/entrypoint.sh", "-m backfield_auth.deployment_secrets agate-api"),
        ("apps/stylebook-api/Dockerfile", "-m backfield_auth.deployment_secrets stylebook-api"),
        ("apps/worker/scripts/entrypoint.sh", "-m backfield_auth.deployment_secrets worker"),
    ],
)
def test_each_service_runs_the_secrets_check_at_startup(path: str, expected: str) -> None:
    assert expected in (_REPO / path).read_text(encoding="utf-8")
