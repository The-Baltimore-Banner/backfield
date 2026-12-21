"""Startup check: no missing or public development secrets outside development mode."""

from __future__ import annotations

import pytest
from backfield_auth import deployment_secrets
from backfield_auth.deployment_secrets import (
    DEPLOYMENT_SECRET_KEYS,
    KNOWN_DEVELOPMENT_VALUES,
    DeploymentSecretsError,
    require_deployment_secrets,
)

PRIVATE_VALUES = {
    "MASTER_ENCRYPTION_KEY": "private-master-key-for-tests",
    "SESSION_SECRET": "private-session-secret-for-tests",
    "SERVICE_API_TOKEN": "private-service-token-for-tests",
}


def _development_value(key: str) -> str:
    return next(iter(KNOWN_DEVELOPMENT_VALUES[key]))


@pytest.fixture
def deployed(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """A non-development environment with private values for every key."""
    monkeypatch.setenv("BACKFIELD_ENV", "production")
    for key, value in PRIVATE_VALUES.items():
        monkeypatch.setenv(key, value)
    return monkeypatch


def test_private_values_pass(deployed: pytest.MonkeyPatch) -> None:
    for service in ("agate-api", "core-api", "stylebook-api", "worker"):
        require_deployment_secrets(service)


@pytest.mark.parametrize("key", DEPLOYMENT_SECRET_KEYS)
@pytest.mark.parametrize("blank", [None, "", "   "])
def test_missing_or_blank_key_fails_and_names_the_key(
    deployed: pytest.MonkeyPatch, key: str, blank: str | None
) -> None:
    if blank is None:
        deployed.delenv(key)
    else:
        deployed.setenv(key, blank)

    with pytest.raises(DeploymentSecretsError) as raised:
        require_deployment_secrets("core-api")

    message = str(raised.value)
    assert f"{key} is not set" in message
    assert "'production'" in message
    for other in set(DEPLOYMENT_SECRET_KEYS) - {key}:
        assert other not in message


@pytest.mark.parametrize("key", DEPLOYMENT_SECRET_KEYS)
def test_development_value_fails_without_printing_it(
    deployed: pytest.MonkeyPatch, key: str
) -> None:
    deployed.setenv(key, _development_value(key))

    with pytest.raises(DeploymentSecretsError) as raised:
        require_deployment_secrets("agate-api")

    message = str(raised.value)
    assert f"{key} has the public development value" in message
    assert _development_value(key) not in message


def test_development_service_token_inside_a_token_list_fails(
    deployed: pytest.MonkeyPatch,
) -> None:
    deployed.setenv("SERVICE_API_TOKEN", "private-service-token-for-tests, backfield-dev")

    with pytest.raises(DeploymentSecretsError, match="SERVICE_API_TOKEN has the public"):
        require_deployment_secrets("stylebook-api")


def test_all_problems_are_reported_together(deployed: pytest.MonkeyPatch) -> None:
    deployed.delenv("MASTER_ENCRYPTION_KEY")
    deployed.setenv("SESSION_SECRET", _development_value("SESSION_SECRET"))

    with pytest.raises(DeploymentSecretsError) as raised:
        require_deployment_secrets("agate-api")

    message = str(raised.value)
    assert "MASTER_ENCRYPTION_KEY is not set" in message
    assert "SESSION_SECRET has the public development value" in message


def test_worker_does_not_need_a_session_secret(deployed: pytest.MonkeyPatch) -> None:
    deployed.delenv("SESSION_SECRET")
    require_deployment_secrets("worker")


def test_worker_still_refuses_a_development_session_secret(
    deployed: pytest.MonkeyPatch,
) -> None:
    deployed.setenv("SESSION_SECRET", _development_value("SESSION_SECRET"))
    with pytest.raises(DeploymentSecretsError, match="SESSION_SECRET has the public"):
        require_deployment_secrets("worker")


@pytest.mark.parametrize("label", [None, "", "development", "Development"])
def test_development_mode_allows_missing_and_development_values(
    monkeypatch: pytest.MonkeyPatch, label: str | None
) -> None:
    if label is None:
        monkeypatch.delenv("BACKFIELD_ENV", raising=False)
    else:
        monkeypatch.setenv("BACKFIELD_ENV", label)
    monkeypatch.delenv("MASTER_ENCRYPTION_KEY", raising=False)
    monkeypatch.setenv("SESSION_SECRET", _development_value("SESSION_SECRET"))
    monkeypatch.setenv("SERVICE_API_TOKEN", _development_value("SERVICE_API_TOKEN"))

    require_deployment_secrets("agate-api")


@pytest.mark.parametrize("label", ["production", "staging", "test", "local", "dev"])
def test_every_other_label_is_checked(deployed: pytest.MonkeyPatch, label: str) -> None:
    deployed.setenv("BACKFIELD_ENV", label)
    deployed.delenv("SESSION_SECRET")
    with pytest.raises(DeploymentSecretsError, match="SESSION_SECRET is not set"):
        require_deployment_secrets("core-api")


def test_command_line_exit_codes(
    deployed: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert deployment_secrets.main(["core-api"]) == 0

    deployed.delenv("SERVICE_API_TOKEN")
    assert deployment_secrets.main(["core-api"]) == 1
    assert "SERVICE_API_TOKEN is not set" in capsys.readouterr().err

    assert deployment_secrets.main([]) == 2
