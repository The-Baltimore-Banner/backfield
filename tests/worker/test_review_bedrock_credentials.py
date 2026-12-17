"""Stylebook reviews with an Amazon Bedrock model.

A Bedrock review calls the ``bedrock/`` route, may run with no saved key (LiteLLM then uses
the AWS credential chain), sends a saved key as the Bedrock API key, and never sends another
provider's key. Each Bedrock case is paired with the default path, so a pass also shows that
every other provider behaves as before.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import MagicMock

import pytest
from backfield_ai.agate_llm_bridge import _pick_litellm_auth
from backfield_ai.completion import LiteLLMCompletionResult
from backfield_ai.constants import (
    INTEGRATION_KEY_AI_PROVIDER_ANTHROPIC,
    INTEGRATION_KEY_AI_PROVIDER_OPENAI,
)
from backfield_ai.review_model import ReviewModelUnavailableError, resolve_review_model
from backfield_db import (
    BackfieldAiModelConfig,
    BackfieldOrganization,
    BackfieldOrganizationIntegrationSecret,
    StylebookLocationAlias,
    StylebookLocationCanonical,
    StylebookReviewRun,
    SubstrateLocation,
)
from backfield_db.crypto import encrypt_secret
from backfield_entities.canonical.link import CANONICAL_LINK_PENDING
from backfield_entities.review.recommendation import candidate_recommendation_from_reasons
from backfield_entities.review.runs import create_review_run
from cryptography.fernet import Fernet
from sqlmodel import Session, SQLModel, create_engine
from worker.substrate.review import batched_adjudication
from worker.substrate.review.cluster_partition import run_cluster_partition_llm
from worker.substrate.review.llm_auth import (
    ReviewLlmContext,
    ReviewSetupError,
    call_llm_kwargs_from_overlay,
    resolve_review_llm_context,
)
from worker.substrate.review.run import execute_review_run

from tests.worker.test_review_run import _bootstrap, _link_answer

BEDROCK_MODEL_ID = "us.anthropic.claude-haiku-5-5"
BEDROCK_ROUTE = f"bedrock/{BEDROCK_MODEL_ID}"
ORG_OPENAI_KEY = "sk-org-openai"
ORG_ANTHROPIC_KEY = "sk-org-anthropic"


@pytest.fixture()
def engine(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MASTER_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.delenv("BACKFIELD_RUN_ID", raising=False)
    # Outside a flow run, call_llm falls back to these; a Bedrock call must ignore them.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env-anthropic")
    engine = create_engine("sqlite://", echo=False)
    SQLModel.metadata.create_all(engine)
    return engine


@pytest.fixture()
def completion(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The LiteLLM completion the review call reaches; records what it was sent."""
    mock = MagicMock(return_value=_completion_result(json.dumps({"ok": True})))
    monkeypatch.setattr("backfield_ai.agate_llm_bridge.completion_text_sync", mock)
    monkeypatch.setattr("backfield_ai.agate_llm_bridge.persist_llm_attempt", MagicMock())
    return mock


def _completion_result(text: str) -> LiteLLMCompletionResult:
    return LiteLLMCompletionResult(
        text=text,
        provider="bedrock",
        provider_model_id=BEDROCK_MODEL_ID,
        prompt_tokens=5,
        completion_tokens=1,
        total_tokens=6,
        estimated_cost=Decimal("0"),
        currency="USD",
        cost_estimate_incomplete=False,
        cost_estimate_source="litellm",
        latency_ms=10,
    )


def _organization(session: Session) -> int:
    organization = BackfieldOrganization(name="Bedrock Review", slug="bedrock-review")
    session.add(organization)
    session.commit()
    session.refresh(organization)
    return int(organization.id)  # type: ignore[arg-type]


def _secret(session: Session, organization_id: int, integration_key: str, plain: str) -> int:
    now = datetime.now(UTC)
    row = BackfieldOrganizationIntegrationSecret(
        organization_id=organization_id,
        integration_key=integration_key,
        value_encrypted=encrypt_secret(plain),
        created_at=now,
        updated_at=now,
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return int(row.id)  # type: ignore[arg-type]


def _organization_keys(session: Session, organization_id: int) -> None:
    _secret(session, organization_id, INTEGRATION_KEY_AI_PROVIDER_OPENAI, ORG_OPENAI_KEY)
    _secret(session, organization_id, INTEGRATION_KEY_AI_PROVIDER_ANTHROPIC, ORG_ANTHROPIC_KEY)


def _model(
    session: Session,
    organization_id: int,
    *,
    provider: str,
    provider_model_id: str,
    litellm_model: str | None = None,
    secret_id: int | None = None,
) -> str:
    cfg = BackfieldAiModelConfig(
        organization_id=organization_id,
        name=f"{provider} {provider_model_id}",
        provider=provider,
        provider_model_id=provider_model_id,
        litellm_model=litellm_model,
        integration_secret_id=secret_id,
    )
    session.add(cfg)
    session.commit()
    session.refresh(cfg)
    return str(cfg.id)


def _bedrock_model(session: Session, organization_id: int, *, secret_id: int | None = None) -> str:
    # The shape Settings → AI models stores for a custom ``bedrock/`` route.
    return _model(
        session,
        organization_id,
        provider="bedrock",
        provider_model_id=BEDROCK_MODEL_ID,
        litellm_model=BEDROCK_ROUTE,
        secret_id=secret_id,
    )


def _review_context(engine: Any, organization_id: int, model_config_id: str) -> ReviewLlmContext:
    with Session(engine) as session:
        return resolve_review_llm_context(
            session, organization_id=organization_id, model_config_id=model_config_id
        )


def _ask(ctx: ReviewLlmContext) -> dict[str, Any] | None:
    """The call a review makes for one candidate question."""
    return batched_adjudication._call_json(
        "Which canonical matches?",
        model=ctx.model,
        model_config_id=ctx.model_config_id,
        key_kwargs=call_llm_kwargs_from_overlay(ctx.api_key_overlay),
    )


def test_bedrock_review_without_a_saved_key_uses_the_aws_credential_chain(
    engine: Any, completion: MagicMock
) -> None:
    with Session(engine) as session:
        organization_id = _organization(session)
        _organization_keys(session, organization_id)
        model_config_id = _bedrock_model(session, organization_id)

    ctx = _review_context(engine, organization_id, model_config_id)

    assert ctx.model == BEDROCK_ROUTE
    # No other provider's key travels with a Bedrock review.
    assert call_llm_kwargs_from_overlay(ctx.api_key_overlay) == {}
    assert _ask(ctx) == {"ok": True}
    sent = completion.call_args.kwargs
    assert sent["litellm_model"] == BEDROCK_ROUTE
    # No key is sent, so LiteLLM falls back to the AWS credential chain.
    assert sent["api_key"] is None


def test_default_review_without_any_key_still_refuses_to_start(engine: Any) -> None:
    with Session(engine) as session:
        organization_id = _organization(session)
        model_config_id = _model(
            session, organization_id, provider="openai", provider_model_id="gpt-4o-mini"
        )

    with pytest.raises(ReviewSetupError, match="No provider credentials"):
        _review_context(engine, organization_id, model_config_id)


def test_bedrock_review_sends_its_saved_key_as_the_bedrock_api_key(
    engine: Any, completion: MagicMock
) -> None:
    with Session(engine) as session:
        organization_id = _organization(session)
        _organization_keys(session, organization_id)
        secret_id = _secret(session, organization_id, "ai.credential.bedrock", "bedrock-saved")
        model_config_id = _bedrock_model(session, organization_id, secret_id=secret_id)

    ctx = _review_context(engine, organization_id, model_config_id)

    assert call_llm_kwargs_from_overlay(ctx.api_key_overlay) == {"bedrock_api_key": "bedrock-saved"}
    assert _ask(ctx) == {"ok": True}
    sent = completion.call_args.kwargs
    assert sent["litellm_model"] == BEDROCK_ROUTE
    assert sent["api_key"] == "bedrock-saved"


def test_default_review_sends_its_saved_key_as_before(engine: Any, completion: MagicMock) -> None:
    with Session(engine) as session:
        organization_id = _organization(session)
        _organization_keys(session, organization_id)
        secret_id = _secret(session, organization_id, "ai.credential.openai", "sk-saved-openai")
        model_config_id = _model(
            session,
            organization_id,
            provider="openai",
            provider_model_id="gpt-4o-mini",
            secret_id=secret_id,
        )

    ctx = _review_context(engine, organization_id, model_config_id)

    assert ctx.model == "gpt-4o-mini"
    assert call_llm_kwargs_from_overlay(ctx.api_key_overlay) == {
        "openai_api_key": "sk-saved-openai",
        "anthropic_api_key": ORG_ANTHROPIC_KEY,
    }
    assert _ask(ctx) == {"ok": True}
    sent = completion.call_args.kwargs
    assert sent["litellm_model"] == "gpt-4o-mini"
    assert sent["api_key"] == "sk-saved-openai"


def test_default_review_model_stays_the_provider_model_id(
    engine: Any, completion: MagicMock
) -> None:
    with Session(engine) as session:
        organization_id = _organization(session)
        _organization_keys(session, organization_id)
        model_config_id = _model(
            session, organization_id, provider="anthropic", provider_model_id="claude-haiku-4-5"
        )

    ctx = _review_context(engine, organization_id, model_config_id)

    # Recorded and cached under the provider's own id, as before; never a ``bedrock/`` route.
    assert ctx.model == "claude-haiku-4-5"
    assert call_llm_kwargs_from_overlay(ctx.api_key_overlay) == {
        "openai_api_key": ORG_OPENAI_KEY,
        "anthropic_api_key": ORG_ANTHROPIC_KEY,
    }
    assert _ask(ctx) == {"ok": True}
    sent = completion.call_args.kwargs
    assert sent["litellm_model"] == "anthropic/claude-haiku-4-5"
    assert sent["api_key"] == ORG_ANTHROPIC_KEY


def test_bedrock_partition_call_runs_with_no_key(completion: MagicMock) -> None:
    answer = run_cluster_partition_llm(
        prompt="Group these.", model=BEDROCK_ROUTE, model_config_id=None, api_key_overlay={}
    )

    assert answer == {"ok": True}
    assert completion.call_args.kwargs["api_key"] is None


def test_default_partition_call_still_needs_a_key(completion: MagicMock) -> None:
    with pytest.raises(ValueError, match="No provider credentials"):
        run_cluster_partition_llm(
            prompt="Group these.", model="gpt-4o-mini", model_config_id=None, api_key_overlay={}
        )
    completion.assert_not_called()


def test_bedrock_review_can_start_with_no_key(engine: Any) -> None:
    with Session(engine) as session:
        organization_id = _organization(session)
        model_config_id = _bedrock_model(session, organization_id)
        model = resolve_review_model(session, organization_id, model_config_id=model_config_id)

    assert model.litellm_model == BEDROCK_ROUTE


def test_default_review_cannot_start_with_no_key(engine: Any) -> None:
    with Session(engine) as session:
        organization_id = _organization(session)
        model_config_id = _model(
            session, organization_id, provider="openai", provider_model_id="gpt-4o-mini"
        )
        with pytest.raises(ReviewModelUnavailableError, match="No AI credentials"):
            resolve_review_model(session, organization_id, model_config_id=model_config_id)


def test_a_bedrock_key_never_reaches_another_provider() -> None:
    keys = ("sk-openai", "sk-anthropic", None, None, None, None)
    assert _pick_litellm_auth(BEDROCK_ROUTE, *keys, bedrock_key="bedrock-saved") == (
        "bedrock-saved",
        None,
    )
    assert _pick_litellm_auth("gpt-4o-mini", *keys, bedrock_key="bedrock-saved") == (
        "sk-openai",
        None,
    )
    assert _pick_litellm_auth("claude-haiku-4-5", *keys, bedrock_key="bedrock-saved") == (
        "sk-anthropic",
        None,
    )


def test_bedrock_review_run_writes_a_recommendation_with_no_saved_key(
    engine: Any, completion: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    with Session(engine) as session:
        organization_id, stylebook_id, project_id = _bootstrap(session)
        model_config_id = _bedrock_model(session, organization_id)
        canonical = StylebookLocationCanonical(
            stylebook_id=stylebook_id,
            label="Robie House, Hyde Park, Chicago, IL",
            slug="robie-house-hyde-park-chicago-il",
            location_type="place",
            status="active",
        )
        session.add(canonical)
        session.commit()
        session.refresh(canonical)
        canonical_id = str(canonical.id)
        session.add(
            StylebookLocationAlias(
                location_canonical_id=canonical_id,
                alias_text=str(canonical.label),
                normalized_alias="robie house, hyde park, chicago, il",
                provenance="stylebook_ui_manual",
                suppressed=False,
            )
        )
        candidate = SubstrateLocation(
            project_id=project_id,
            name="Robie House, Chicago, IL",
            normalized_name="robie house, chicago, il",
            location_type="place",
            status="needs_review",
            canonical_link_status=CANONICAL_LINK_PENDING,
            identity_fingerprint="bedrock-review-robie-house",
        )
        session.add(candidate)
        session.commit()
        session.refresh(candidate)
        candidate_id = int(candidate.id)  # type: ignore[arg-type]
        run = create_review_run(
            session,
            stylebook_id=stylebook_id,
            organization_id=organization_id,
            model_config_id=model_config_id,
            provider_model_id=BEDROCK_MODEL_ID,
            estimate=None,
            created_by_user_id=None,
        )
        run_id = str(run.id)

    completion.return_value = _completion_result(json.dumps(_link_answer(canonical_id, 0.97)))
    monkeypatch.setattr(
        "worker.substrate.review.run.canonical_adjudication_max_concurrent", lambda: 1
    )

    execute_review_run(engine, run_id)

    with Session(engine) as session:
        finished = session.get(StylebookReviewRun, run_id)
        assert finished is not None
        assert finished.status == "succeeded", finished.error_message
        location = session.get(SubstrateLocation, candidate_id)
        assert location is not None
        recommendation = candidate_recommendation_from_reasons(
            location.canonical_review_reasons_json
        )
        assert recommendation is not None
        assert recommendation.action == "link"
    assert completion.called
    for call in completion.call_args_list:
        assert call.kwargs["litellm_model"] == BEDROCK_ROUTE
        assert call.kwargs["api_key"] is None
