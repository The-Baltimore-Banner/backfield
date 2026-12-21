"""Embedding calls: Bedrock auth, the configured output size, and the semantic route.

Each test resolves a real catalog row in SQLite and records the keyword arguments that reach
``litellm.embedding``, so it checks the request LiteLLM would send, not an internal helper.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from backfield_ai.constants import (
    AI_DEFAULT_ROLE_SEMANTIC_EMBEDDING,
    AI_MODEL_KIND_EMBEDDING,
    INTEGRATION_KEY_AI_CREDENTIAL_PREFIX,
    INTEGRATION_KEY_AI_PROVIDER_OPENAI,
)
from backfield_ai.embeddings import (
    EmbeddingConfigurationError,
    embed_texts_for_model_config,
)
from backfield_ai.litellm_model import embedding_dimensions_from_config
from backfield_ai.query_embedding import (
    embed_semantic_search_query,
    resolve_semantic_embedding_route,
)
from backfield_db import (
    BackfieldAiDefaultModelRole,
    BackfieldAiModelConfig,
    BackfieldOrganization,
    BackfieldOrganizationIntegrationSecret,
    BackfieldProject,
)
from backfield_db.crypto import encrypt_secret
from cryptography.fernet import Fernet
from sqlmodel import Session, SQLModel, create_engine

from tests.project_helpers import project_ownership_fields

NOVA_ROUTE = "bedrock/amazon.nova-2-multimodal-embeddings-v1:0"
OPENAI_ROUTE = "text-embedding-3-small"


@dataclass
class _Org:
    session: Session
    organization_id: int
    project_id: int


@pytest.fixture
def org(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Org]:
    monkeypatch.setenv("MASTER_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    engine = create_engine(
        f"sqlite:///{tmp_path}/emb.db", connect_args={"check_same_thread": False}
    )
    SQLModel.metadata.create_all(engine)
    now = datetime.now(UTC)
    with Session(engine) as session:
        organization = BackfieldOrganization(name="O", slug="o-emb-auth")
        session.add(organization)
        session.commit()
        session.refresh(organization)
        oid = int(organization.id)  # type: ignore[arg-type]
        project = BackfieldProject(
            **project_ownership_fields(session, oid), organization_id=oid, name="P", slug="p"
        )
        session.add(project)
        # An organization OpenAI key exists, so a test can prove Bedrock never borrows it.
        session.add(
            BackfieldOrganizationIntegrationSecret(
                organization_id=oid,
                integration_key=INTEGRATION_KEY_AI_PROVIDER_OPENAI,
                value_encrypted=encrypt_secret("sk-openai-org"),
                created_at=now,
                updated_at=now,
            )
        )
        session.commit()
        session.refresh(project)
        yield _Org(session=session, organization_id=oid, project_id=int(project.id))  # type: ignore[arg-type]


def _add_model(
    org: _Org,
    *,
    config_id: str,
    route: str,
    config_json: dict[str, Any] | None = None,
    saved_key: str | None = None,
) -> str:
    secret_id: int | None = None
    if saved_key is not None:
        now = datetime.now(UTC)
        secret = BackfieldOrganizationIntegrationSecret(
            organization_id=org.organization_id,
            integration_key=f"{INTEGRATION_KEY_AI_CREDENTIAL_PREFIX}{config_id}",
            value_encrypted=encrypt_secret(saved_key),
            created_at=now,
            updated_at=now,
        )
        org.session.add(secret)
        org.session.commit()
        org.session.refresh(secret)
        secret_id = int(secret.id)  # type: ignore[arg-type]
    provider, _, model_id = route.partition("/") if "/" in route else ("openai", "", route)
    org.session.add(
        BackfieldAiModelConfig(
            id=config_id,
            organization_id=org.organization_id,
            name=config_id,
            provider=provider,
            provider_model_id=model_id,
            litellm_model=route,
            integration_secret_id=secret_id,
            model_kind=AI_MODEL_KIND_EMBEDDING,
            capabilities_json=["embedding"],
            config_json=config_json,
        )
    )
    org.session.commit()
    return config_id


def _fake_response(length: int, count: int = 1) -> dict[str, Any]:
    return {
        "data": [{"index": i, "embedding": [0.01 * (i + 1)] * length} for i in range(count)],
        "usage": {"prompt_tokens": 3, "total_tokens": 3},
    }


def _embed(org: _Org, config_id: str, texts: list[str]) -> Any:
    return embed_texts_for_model_config(
        org.session, project_id=org.project_id, model_config_id=config_id, texts=texts
    )


# --- Bedrock auth: the three cases -------------------------------------------------------


@patch("backfield_ai.embeddings.litellm.embedding")
def test_bedrock_with_no_saved_credential_sends_no_key(
    mock_embedding: MagicMock, org: _Org
) -> None:
    mock_embedding.return_value = _fake_response(1024)
    cid = _add_model(org, config_id="nova", route=NOVA_ROUTE)

    result = _embed(org, cid, ["hello"])

    assert result.batch_error is None
    kwargs = mock_embedding.call_args.kwargs
    assert kwargs["model"] == NOVA_ROUTE
    # No key at all: LiteLLM uses the AWS credential chain and reads the region from
    # AWS_REGION_NAME or AWS_REGION. The organization's OpenAI key is never sent.
    assert "api_key" not in kwargs
    assert "sk-openai-org" not in repr(kwargs)
    assert "aws_region_name" not in kwargs


@patch("backfield_ai.embeddings.litellm.embedding")
def test_bedrock_with_saved_credential_sends_it_as_the_api_key(
    mock_embedding: MagicMock, org: _Org
) -> None:
    mock_embedding.return_value = _fake_response(1024)
    cid = _add_model(org, config_id="nova-key", route=NOVA_ROUTE, saved_key="bedrock-api-key")

    _embed(org, cid, ["hello"])

    kwargs = mock_embedding.call_args.kwargs
    assert kwargs["model"] == NOVA_ROUTE
    assert kwargs["api_key"] == "bedrock-api-key"


@patch("backfield_ai.embeddings.litellm.embedding")
def test_other_providers_still_use_their_own_key(mock_embedding: MagicMock, org: _Org) -> None:
    mock_embedding.return_value = _fake_response(1536)
    cid = _add_model(org, config_id="openai", route=OPENAI_ROUTE)

    _embed(org, cid, ["hello"])

    kwargs = mock_embedding.call_args.kwargs
    assert kwargs["model"] == OPENAI_ROUTE
    assert kwargs["api_key"] == "sk-openai-org"


def test_non_bedrock_route_with_no_key_still_fails(
    org: _Org, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without the encryption key no organization key can be read.
    monkeypatch.delenv("MASTER_ENCRYPTION_KEY")
    cid = _add_model(org, config_id="mistral", route="mistral/mistral-embed")
    with patch("backfield_ai.embeddings.litellm.embedding") as mock_embedding:
        with pytest.raises(EmbeddingConfigurationError, match="No provider credentials"):
            _embed(org, cid, ["hello"])
        mock_embedding.assert_not_called()


# --- Output size ------------------------------------------------------------------------


@patch("backfield_ai.embeddings.litellm.embedding")
def test_configured_output_size_is_sent_for_documents_and_queries(
    mock_embedding: MagicMock, org: _Org
) -> None:
    mock_embedding.return_value = _fake_response(1024, count=2)
    cid = _add_model(
        org, config_id="nova", route=NOVA_ROUTE, config_json={"embedding_dimensions": 1024}
    )

    documents = _embed(org, cid, ["first", "second"])
    assert mock_embedding.call_args.kwargs["dimensions"] == 1024
    assert [len(item.vector) for item in documents.items] == [1024, 1024]

    org.session.add(
        BackfieldAiDefaultModelRole(
            project_id=org.project_id,
            organization_id=None,
            role=AI_DEFAULT_ROLE_SEMANTIC_EMBEDDING,
            model_config_id=cid,
        )
    )
    org.session.commit()
    mock_embedding.return_value = _fake_response(1024)
    query = embed_semantic_search_query(org.session, project_id=org.project_id, query="bridge")

    assert mock_embedding.call_args.kwargs["dimensions"] == 1024
    assert query.embedding_model == NOVA_ROUTE
    assert query.embedding_dimensions == 1024
    assert query.provider_model_id == "amazon.nova-2-multimodal-embeddings-v1:0"


@patch("backfield_ai.embeddings.litellm.embedding")
def test_no_output_size_sends_no_dimensions_argument(mock_embedding: MagicMock, org: _Org) -> None:
    mock_embedding.return_value = _fake_response(1536)
    cid = _add_model(org, config_id="openai", route=OPENAI_ROUTE)

    result = _embed(org, cid, ["hello"])

    assert "dimensions" not in mock_embedding.call_args.kwargs
    assert len(result.items[0].vector) == 1536


@pytest.mark.parametrize("bad", [0, -5, "1024", 1.5, True])
def test_output_size_must_be_a_positive_integer(bad: Any) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        embedding_dimensions_from_config({"embedding_dimensions": bad})


def test_output_size_is_optional() -> None:
    assert embedding_dimensions_from_config(None) is None
    assert embedding_dimensions_from_config({}) is None
    assert embedding_dimensions_from_config({"embedding_dimensions": 256}) == 256


# --- Semantic route ---------------------------------------------------------------------


@patch("backfield_ai.embeddings.litellm.embedding")
def test_semantic_route_matches_what_the_embed_path_reports(
    mock_embedding: MagicMock, org: _Org
) -> None:
    mock_embedding.return_value = _fake_response(1024)
    cid = _add_model(org, config_id="nova", route=NOVA_ROUTE)

    # The indexer stores ``litellm_model`` from the batch; matching compares it with this route.
    batch = _embed(org, cid, ["hello"])
    assert resolve_semantic_embedding_route(org.session, org.project_id) == batch.litellm_model
