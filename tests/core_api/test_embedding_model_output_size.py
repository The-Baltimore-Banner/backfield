"""A Bedrock embedding model created through the Core API with no saved credential."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from backfield_ai.model_resolve import resolve_semantic_embedding_model_config_id
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlmodel import Session

from tests.core_api.auth_helpers import seed_first_admin
from tests.core_api.test_core_api import client  # noqa: F401 (fixture)

NOVA_ROUTE = "bedrock/amazon.nova-2-multimodal-embeddings-v1:0"


def _login_admin(client: TestClient) -> int:  # noqa: F811
    seed_first_admin(client, "embadmin@example.com", "embadmin-secret-9")
    client.post(
        "/v1/auth/login",
        json={"email": "embadmin@example.com", "password": "embadmin-secret-9"},
    )
    return int(client.get("/v1/auth/me").json()["organization_id"])


def _nova_body(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "name": "Nova embeddings",
        "litellm_model": NOVA_ROUTE,
        "model_kind": "embedding",
        "capabilities": ["embedding"],
        "config_json": {"embedding_dimensions": 1024},
    }
    body.update(overrides)
    return body


def test_nova_embedding_model_without_credential_resolves_for_semantic_indexing(
    client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MASTER_ENCRYPTION_KEY", Fernet.generate_key().decode())
    org_id = _login_admin(client)

    created = client.post(f"/v1/organizations/{org_id}/ai-models", json=_nova_body())

    assert created.status_code == 200, created.text
    body = created.json()
    assert body["integration_secret_id"] is None
    assert body["model_kind"] == "embedding"
    assert body["provider"] == "bedrock"
    assert body["config_json"] == {"embedding_dimensions": 1024}
    with Session(client.test_engine) as session:  # type: ignore[attr-defined]
        # It is the organization's only embedding model, so it is the semantic default.
        assert resolve_semantic_embedding_model_config_id(session, 1) == body["id"]


@patch("backfield_ai.embeddings.litellm.embedding")
def test_connection_test_sends_the_output_size_and_no_key(
    mock_embedding: MagicMock,
    client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MASTER_ENCRYPTION_KEY", Fernet.generate_key().decode())
    mock_embedding.return_value = {
        "data": [{"index": 0, "embedding": [0.1] * 1024}],
        "usage": {"prompt_tokens": 3, "total_tokens": 3},
    }
    org_id = _login_admin(client)
    config_id = client.post(f"/v1/organizations/{org_id}/ai-models", json=_nova_body()).json()[
        "id"
    ]

    tested = client.post(f"/v1/organizations/{org_id}/ai-models/{config_id}/test-connection")

    assert tested.status_code == 200, tested.text
    assert tested.json()["latest_test_status"] == "succeeded"
    kwargs = mock_embedding.call_args.kwargs
    assert kwargs["model"] == NOVA_ROUTE
    assert kwargs["dimensions"] == 1024
    assert "api_key" not in kwargs


@pytest.mark.parametrize("bad", [0, -1, "1024", 2.5])
def test_output_size_must_be_a_positive_integer(
    bad: object,
    client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MASTER_ENCRYPTION_KEY", Fernet.generate_key().decode())
    org_id = _login_admin(client)

    created = client.post(
        f"/v1/organizations/{org_id}/ai-models",
        json=_nova_body(config_json={"embedding_dimensions": bad}),
    )
    assert created.status_code == 400
    assert "embedding_dimensions" in created.json()["detail"]

    valid = client.post(f"/v1/organizations/{org_id}/ai-models", json=_nova_body())
    patched = client.patch(
        f"/v1/organizations/{org_id}/ai-models/{valid.json()['id']}",
        json={"config_json": {"embedding_dimensions": bad}},
    )
    assert patched.status_code == 400
