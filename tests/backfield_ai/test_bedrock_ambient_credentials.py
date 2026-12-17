"""Amazon Bedrock as an opt-in provider that may run with no stored API key.

With no key, LiteLLM authenticates Bedrock through the AWS credential chain. Each
test pairs the Bedrock case with the default path, so a pass shows both that
Bedrock gets the exception and that every other provider still needs a key.
"""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from backfield_ai.agate_llm_bridge import _pick_litellm_auth, call_llm_tracked_sync
from backfield_ai.completion import LiteLLMCompletionResult
from backfield_ai.completions import _api_key_for_catalog_provider
from backfield_ai.litellm_model import litellm_model_id, uses_ambient_aws_credentials

BEDROCK_ROUTE = "bedrock/us.anthropic.claude-haiku-5-5"


def _ok_result() -> LiteLLMCompletionResult:
    return LiteLLMCompletionResult(
        text="ok",
        provider="bedrock",
        provider_model_id="us.anthropic.claude-haiku-5-5",
        prompt_tokens=5,
        completion_tokens=1,
        total_tokens=6,
        estimated_cost=Decimal("0"),
        currency="USD",
        cost_estimate_incomplete=False,
        cost_estimate_source="litellm",
        latency_ms=10,
    )


def _call(model: str, *, openai_api_key: str | None = None) -> str:
    return call_llm_tracked_sync(
        prompt="say ok",
        model=model,
        system_message=None,
        force_json=False,
        max_retries=1,
        temperature=0.0,
        openai_api_key=openai_api_key,
        anthropic_api_key=None,
        gemini_api_key=None,
        openrouter_api_key=None,
        azure_api_key=None,
        azure_api_base=None,
        project_system_prompt=None,
        timeout=30.0,
    )


def test_bedrock_provider_routes_under_bedrock_prefix() -> None:
    assert litellm_model_id("bedrock", "us.anthropic.claude-haiku-5-5") == BEDROCK_ROUTE
    assert litellm_model_id("Bedrock", " us.anthropic.claude-haiku-5-5 ") == BEDROCK_ROUTE


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (BEDROCK_ROUTE, True),
        ("  Bedrock/us.anthropic.claude-sonnet-5-5", True),
        ("gpt-4o-mini", False),
        ("anthropic/claude-haiku-5-5", False),
        ("openrouter/qwen/qwen3", False),
        ("azure/my-deployment", False),
    ],
)
def test_only_bedrock_routes_use_ambient_aws_credentials(model: str, expected: bool) -> None:
    assert uses_ambient_aws_credentials(model) is expected


def test_bedrock_never_borrows_the_openai_key() -> None:
    args = ("sk-openai", None, None, None, None, None)
    assert _pick_litellm_auth(BEDROCK_ROUTE, *args) == (None, None)
    # Default path unchanged: an unprefixed model still gets the OpenAI key.
    assert _pick_litellm_auth("gpt-4o-mini", *args) == ("sk-openai", None)


@patch("backfield_ai.agate_llm_bridge.persist_llm_attempt")
@patch("backfield_ai.agate_llm_bridge.completion_text_sync")
def test_bedrock_call_runs_with_no_key(
    mock_completion: MagicMock,
    mock_persist: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BACKFIELD_RUN_ID", raising=False)
    mock_completion.return_value = _ok_result()

    assert _call(BEDROCK_ROUTE, openai_api_key="sk-openai") == "ok"

    kwargs = mock_completion.call_args.kwargs
    assert kwargs["litellm_model"] == BEDROCK_ROUTE
    # No key is sent, so LiteLLM falls back to the AWS credential chain.
    assert kwargs["api_key"] is None


@patch("backfield_ai.agate_llm_bridge.persist_llm_attempt")
@patch("backfield_ai.agate_llm_bridge.completion_text_sync")
def test_default_provider_still_requires_a_key(
    mock_completion: MagicMock,
    mock_persist: MagicMock,
) -> None:
    with pytest.raises(ValueError, match="No API key available"):
        _call("gpt-4o-mini", openai_api_key=None)
    mock_completion.assert_not_called()


def test_catalog_provider_key_lookup_gives_bedrock_no_key() -> None:
    keys = {"OPENAI_API_KEY": "sk-openai", "ANTHROPIC_API_KEY": "sk-ant"}
    with patch("backfield_ai.completions.organization_llm_api_keys", return_value=keys):
        assert (
            _api_key_for_catalog_provider(MagicMock(), organization_id=1, provider="bedrock")
            is None
        )
        # Default path unchanged: an unknown provider still falls back to the first key.
        assert (
            _api_key_for_catalog_provider(MagicMock(), organization_id=1, provider="mistral")
            == "sk-openai"
        )
