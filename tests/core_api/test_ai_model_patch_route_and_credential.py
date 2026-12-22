"""PATCH of an organization AI model: remove a saved credential, and change the route and the
credential together. The API checks the merged result (the stored model plus the PATCH body)."""

from __future__ import annotations

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from httpx import Response

from tests.core_api.auth_helpers import seed_first_admin
from tests.core_api.test_core_api import client  # noqa: F401 (fixture)

BEDROCK_ROUTE = "bedrock/us.anthropic.claude-haiku-5-5"
OTHER_BEDROCK_ROUTE = "bedrock/us.anthropic.claude-sonnet-5-5"
OPENAI_ROUTE = "openai/gpt-4o-mini"
NEEDS_CREDENTIAL = "needs a saved API credential"


@pytest.fixture
def org_id(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> int:  # noqa: F811
    monkeypatch.setenv("MASTER_ENCRYPTION_KEY", Fernet.generate_key().decode())
    seed_first_admin(client, "patchadmin@example.com", "patchadmin-secret-9")
    client.post(
        "/v1/auth/login",
        json={"email": "patchadmin@example.com", "password": "patchadmin-secret-9"},
    )
    return int(client.get("/v1/auth/me").json()["organization_id"])


def _saved_credential(client: TestClient, org_id: int, name: str) -> int:  # noqa: F811
    created = client.post(
        f"/v1/organizations/{org_id}/integration-secrets",
        json={"value": "dummy-api-key-for-tests", "display_name": name},
    )
    assert created.status_code == 200, created.text
    return int(created.json()["integration_secret_id"])


def _custom_model(
    client: TestClient,  # noqa: F811
    org_id: int,
    *,
    route: str,
    integration_secret_id: int | None,
) -> dict[str, object]:
    body: dict[str, object] = {
        "name": f"Model on {route}",
        "litellm_model": route,
        "capabilities": ["text"],
    }
    if integration_secret_id is not None:
        body["integration_secret_id"] = integration_secret_id
    created = client.post(f"/v1/organizations/{org_id}/ai-models", json=body)
    assert created.status_code == 200, created.text
    return created.json()


def _patch(
    client: TestClient,  # noqa: F811
    org_id: int,
    config_id: object,
    body: dict[str, object],
) -> Response:
    return client.patch(f"/v1/organizations/{org_id}/ai-models/{config_id}", json=body)


def _stored(client: TestClient, org_id: int, config_id: object) -> dict[str, object]:  # noqa: F811
    listed = client.get(f"/v1/organizations/{org_id}/ai-models")
    assert listed.status_code == 200, listed.text
    return next(m for m in listed.json() if m["id"] == config_id)


def test_null_removes_the_saved_credential_of_a_bedrock_model(
    client: TestClient,  # noqa: F811
    org_id: int,
) -> None:
    sid = _saved_credential(client, org_id, "Bedrock key")
    model = _custom_model(client, org_id, route=BEDROCK_ROUTE, integration_secret_id=sid)

    patched = _patch(client, org_id, model["id"], {"integration_secret_id": None})

    assert patched.status_code == 200, patched.text
    assert patched.json()["integration_secret_id"] is None
    assert patched.json()["litellm_model"] == BEDROCK_ROUTE
    assert _stored(client, org_id, model["id"])["integration_secret_id"] is None


def test_null_is_refused_for_a_route_that_needs_a_credential(
    client: TestClient,  # noqa: F811
    org_id: int,
) -> None:
    sid = _saved_credential(client, org_id, "OpenAI key")
    model = _custom_model(client, org_id, route=OPENAI_ROUTE, integration_secret_id=sid)

    patched = _patch(client, org_id, model["id"], {"integration_secret_id": None})

    assert patched.status_code == 400
    assert NEEDS_CREDENTIAL in patched.json()["detail"]
    assert OPENAI_ROUTE in patched.json()["detail"]
    assert _stored(client, org_id, model["id"])["integration_secret_id"] == sid


def test_null_is_refused_for_a_preset_that_is_not_bedrock(
    client: TestClient,  # noqa: F811
    org_id: int,
) -> None:
    sid = _saved_credential(client, org_id, "OpenAI preset key")
    created = client.post(
        f"/v1/organizations/{org_id}/ai-models",
        json={"curated_id": "openai:gpt-5-nano", "integration_secret_id": sid},
    )
    assert created.status_code == 200, created.text

    patched = _patch(client, org_id, created.json()["id"], {"integration_secret_id": None})

    assert patched.status_code == 400
    assert NEEDS_CREDENTIAL in patched.json()["detail"]
    assert _stored(client, org_id, created.json()["id"])["integration_secret_id"] == sid


def test_null_is_refused_for_a_non_bedrock_preset_that_has_no_credential(
    client: TestClient,  # noqa: F811
    org_id: int,
) -> None:
    created = client.post(
        f"/v1/organizations/{org_id}/ai-models",
        json={"curated_id": "openai:gpt-5-nano"},
    )
    assert created.status_code == 200, created.text
    assert created.json()["integration_secret_id"] is None

    patched = _patch(client, org_id, created.json()["id"], {"integration_secret_id": None})
    assert patched.status_code == 400
    assert NEEDS_CREDENTIAL in patched.json()["detail"]

    # A body without the field still edits the preset.
    renamed = _patch(client, org_id, created.json()["id"], {"name": "Preset renamed"})
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["integration_secret_id"] is None


def test_a_missing_credential_field_changes_nothing(
    client: TestClient,  # noqa: F811
    org_id: int,
) -> None:
    sid = _saved_credential(client, org_id, "Bedrock key")
    with_credential = _custom_model(client, org_id, route=BEDROCK_ROUTE, integration_secret_id=sid)
    without_credential = _custom_model(
        client, org_id, route=OTHER_BEDROCK_ROUTE, integration_secret_id=None
    )

    for model, expected_sid in ((with_credential, sid), (without_credential, None)):
        patched = _patch(client, org_id, model["id"], {"name": f"Renamed {model['id']}"})
        assert patched.status_code == 200, patched.text
        assert patched.json()["integration_secret_id"] == expected_sid
        assert patched.json()["litellm_model"] == model["litellm_model"]
        assert _stored(client, org_id, model["id"])["integration_secret_id"] == expected_sid


def test_credential_and_route_change_together_when_the_result_is_valid(
    client: TestClient,  # noqa: F811
    org_id: int,
) -> None:
    sid = _saved_credential(client, org_id, "OpenAI key")
    model = _custom_model(client, org_id, route=BEDROCK_ROUTE, integration_secret_id=None)

    patched = _patch(
        client,
        org_id,
        model["id"],
        {"litellm_model": OPENAI_ROUTE, "integration_secret_id": sid},
    )

    assert patched.status_code == 200, patched.text
    body = patched.json()
    assert body["litellm_model"] == OPENAI_ROUTE
    assert body["provider"] == "openai"
    assert body["provider_model_id"] == "gpt-4o-mini"
    assert body["integration_secret_id"] == sid


def test_a_model_moves_to_bedrock_and_drops_its_credential_in_one_request(
    client: TestClient,  # noqa: F811
    org_id: int,
) -> None:
    sid = _saved_credential(client, org_id, "OpenAI key")
    model = _custom_model(client, org_id, route=OPENAI_ROUTE, integration_secret_id=sid)

    patched = _patch(
        client,
        org_id,
        model["id"],
        {"litellm_model": BEDROCK_ROUTE, "integration_secret_id": None},
    )

    assert patched.status_code == 200, patched.text
    assert patched.json()["litellm_model"] == BEDROCK_ROUTE
    assert patched.json()["provider"] == "bedrock"
    assert patched.json()["integration_secret_id"] is None


def test_a_bedrock_model_with_no_credential_changes_its_route_to_another_bedrock_route(
    client: TestClient,  # noqa: F811
    org_id: int,
) -> None:
    model = _custom_model(client, org_id, route=BEDROCK_ROUTE, integration_secret_id=None)

    patched = _patch(client, org_id, model["id"], {"litellm_model": OTHER_BEDROCK_ROUTE})

    assert patched.status_code == 200, patched.text
    assert patched.json()["litellm_model"] == OTHER_BEDROCK_ROUTE
    assert patched.json()["integration_secret_id"] is None


@pytest.mark.parametrize(
    "body",
    [
        # Remove the credential and move to a route that needs one.
        {"litellm_model": OPENAI_ROUTE, "integration_secret_id": None},
        # Move a model with no saved credential to a route that needs one.
        {"litellm_model": OPENAI_ROUTE},
    ],
)
def test_credential_and_route_change_is_refused_when_the_result_is_not_valid(
    body: dict[str, object],
    client: TestClient,  # noqa: F811
    org_id: int,
) -> None:
    model = _custom_model(client, org_id, route=BEDROCK_ROUTE, integration_secret_id=None)

    patched = _patch(client, org_id, model["id"], {**body, "name": "Should not be saved"})

    assert patched.status_code == 400
    assert NEEDS_CREDENTIAL in patched.json()["detail"]
    stored = _stored(client, org_id, model["id"])
    assert stored["litellm_model"] == BEDROCK_ROUTE
    assert stored["provider"] == "bedrock"
    assert stored["integration_secret_id"] is None
    assert stored["name"] == model["name"]


def test_a_null_route_is_refused(
    client: TestClient,  # noqa: F811
    org_id: int,
) -> None:
    model = _custom_model(client, org_id, route=BEDROCK_ROUTE, integration_secret_id=None)

    patched = _patch(client, org_id, model["id"], {"litellm_model": None})

    assert patched.status_code == 400
    assert patched.json()["detail"] == "litellm_model must not be empty"
    assert _stored(client, org_id, model["id"])["litellm_model"] == BEDROCK_ROUTE


def test_a_name_clash_with_a_credential_change_is_a_conflict(
    client: TestClient,  # noqa: F811
    org_id: int,
) -> None:
    sid = _saved_credential(client, org_id, "Bedrock key")
    first = _custom_model(client, org_id, route=BEDROCK_ROUTE, integration_secret_id=None)
    second = _custom_model(client, org_id, route=OTHER_BEDROCK_ROUTE, integration_secret_id=None)

    patched = _patch(
        client,
        org_id,
        second["id"],
        {"name": first["name"], "integration_secret_id": sid},
    )

    assert patched.status_code == 409, patched.text
    stored = _stored(client, org_id, second["id"])
    assert stored["name"] == second["name"]
    assert stored["integration_secret_id"] is None
