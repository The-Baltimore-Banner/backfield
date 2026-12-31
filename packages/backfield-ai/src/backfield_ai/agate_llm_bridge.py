"""Tracked LiteLLM completion path behind ``agate_utils.llm.call_llm``."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import litellm

from backfield_ai.catalog_runtime import resolve_llm_auth_for_model_config
from backfield_ai.completion import (
    AnswerCutOffError,
    LiteLLMCompletionRejectedError,
    LiteLLMCompletionResult,
    ReplacedAnswer,
    completion_text_sync,
    larger_request_timeout,
)
from backfield_ai.constants import (
    COST_ESTIMATE_SOURCE_NO_RESPONSE,
    COST_ESTIMATE_SOURCE_UNAVAILABLE,
    DEFAULT_AI_CURRENCY,
    DEFAULT_LLM_MODEL,
)
from backfield_ai.image_input import ModelImage
from backfield_ai.json_clean import clean_json_response_text
from backfield_ai.litellm_model import uses_ambient_aws_credentials
from backfield_ai.system_messages import merge_system_messages
from backfield_ai.tracking_context import current_llm_tracking_context, persist_llm_attempt

logger = logging.getLogger(__name__)


def _legacy_to_litellm_model(model: str) -> str:
    m = model.strip()
    low = m.lower()
    if m.startswith("claude"):
        return f"anthropic/{m}"
    if low.startswith("gemini") and "/" not in m:
        return f"gemini/{m}"
    if low.startswith("azure/"):
        return m
    if low.startswith("openrouter/"):
        return m
    return m


def _pick_litellm_auth(
    litellm_model: str,
    openai_key: str | None,
    anthropic_key: str | None,
    gemini_key: str | None,
    openrouter_key: str | None,
    azure_key: str | None,
    azure_api_base: str | None,
    bedrock_key: str | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(api_key, api_base)`` for LiteLLM; ``api_base`` is set for Azure OpenAI only."""
    m = litellm_model.strip().lower()
    if m.startswith("anthropic/") or m.startswith("claude"):
        return anthropic_key, None
    if m.startswith("gemini/") or m.startswith("gemini-"):
        return gemini_key, None
    if m.startswith("openrouter/"):
        return openrouter_key, None
    if m.startswith("azure/"):
        base = (azure_api_base or "").strip() or None
        return azure_key, base
    if uses_ambient_aws_credentials(m):
        # Bedrock has no organization default key. A caller-supplied Bedrock API key is sent
        # as such; with none, LiteLLM uses the AWS credential chain.
        return bedrock_key or None, None
    return openai_key, None


def build_user_content(
    prompt: str, images: Sequence[ModelImage] | None
) -> str | list[dict[str, Any]]:
    """Return the user message content: the prompt alone, or the prompt then one part per image.

    Images go as inline base64 ``image_url`` parts. LiteLLM maps that shape to every provider it
    routes to, including the Bedrock Converse ``image`` block, which takes bytes and not a URL.
    """
    if not images:
        return prompt
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for image in images:
        parts.append({"type": "image_url", "image_url": {"url": image.data_url()}})
    return parts


def _persist_answered_attempt(
    result: LiteLLMCompletionResult,
    *,
    attempt_number: int,
    model_config_id: str | None,
    error_type: str | None = None,
    error_message: str | None = None,
) -> None:
    """Record one provider request that has a result: its tokens, its cost, and its outcome."""
    persist_llm_attempt(
        provider=result.provider,
        provider_model_id=result.provider_model_id,
        status="succeeded" if error_type is None else "failed",
        attempt_number=attempt_number,
        model_config_id=model_config_id,
        model_config_snapshot_json={
            "provider": result.provider,
            "provider_model_id": result.provider_model_id,
        },
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
        estimated_cost=result.estimated_cost,
        currency=result.currency,
        cost_estimate_incomplete=result.cost_estimate_incomplete,
        latency_ms=result.latency_ms,
        provider_request_id=None,
        error_type=error_type,
        error_message=error_message,
        cost_estimate_source=result.cost_estimate_source,
    )


def call_llm_tracked_sync(
    prompt: str,
    model: str | None,
    system_message: str | None,
    force_json: bool,
    max_retries: int,
    temperature: float,
    openai_api_key: str | None,
    anthropic_api_key: str | None,
    gemini_api_key: str | None,
    openrouter_api_key: str | None,
    azure_api_key: str | None,
    azure_api_base: str | None,
    project_system_prompt: str | None,
    timeout: float,
    max_tokens: int | None = None,
    model_config_id: str | None = None,
    allow_max_tokens_bump: bool = True,
    reasoning_effort: str | None = None,
    bedrock_api_key: str | None = None,
    images: Sequence[ModelImage] | None = None,
    deadline: float | None = None,
) -> str:
    if not prompt:
        raise ValueError("Prompt cannot be empty")

    import os

    mc_norm = (model_config_id or "").strip() or None

    raw_model = model or os.getenv("DEFAULT_MODEL", DEFAULT_LLM_MODEL)
    lm_model = _legacy_to_litellm_model(raw_model.strip())

    track_ctx = current_llm_tracking_context()
    catalog_api_key: str | None = None
    catalog_api_base: str | None = None
    # Catalog pins are per project; Stylebook review runs resolve their model and keys upstream.
    if track_ctx and track_ctx.project_id is not None and mc_norm:
        from backfield_db.session import get_engine
        from sqlmodel import Session

        with Session(get_engine()) as session:
            lm_model, catalog_api_key, catalog_api_base = resolve_llm_auth_for_model_config(
                session,
                project_id=track_ctx.project_id,
                model_config_id=mc_norm,
                fallback_litellm_model=lm_model,
            )

    system_message = merge_system_messages(
        system_message, project_system_prompt, force_json=force_json
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": build_user_content(prompt, images)},
    ]

    if catalog_api_key:
        api_key, api_base = catalog_api_key, catalog_api_base
    else:
        api_key, api_base = _pick_litellm_auth(
            lm_model,
            openai_api_key,
            anthropic_api_key,
            gemini_api_key,
            openrouter_api_key,
            azure_api_key,
            azure_api_base,
            bedrock_key=bedrock_api_key,
        )
    if not api_key and not uses_ambient_aws_credentials(lm_model):
        raise ValueError("No API key available for the selected model.")
    if lm_model.strip().lower().startswith("azure/") and not (api_base or "").strip():
        raise ValueError(
            "Azure OpenAI needs a resource endpoint URL in organization AI integrations."
        )

    sys_chars = len(system_message or "")
    prompt_chars = len(prompt)

    # One record per provider request: a replaced answer and its second request are two.
    request_number = 1
    larger_request = False
    # Added to the error of a later request, which by itself would not mention the cut-off.
    cut_off_note = ""

    def record_replaced_answer(replaced: ReplacedAnswer) -> None:
        nonlocal request_number, larger_request, cut_off_note, max_tokens, allow_max_tokens_bump
        _persist_answered_attempt(
            replaced.result,
            attempt_number=request_number,
            model_config_id=mc_norm,
            error_type=(AnswerCutOffError if replaced.cut_off else LiteLLMCompletionRejectedError)
            .__name__,
            error_message=replaced.reason[:2000],
        )
        request_number += 1
        if replaced.cut_off:
            # A later attempt starts with the larger limit. It must not pay for the short
            # answer again, and it must not grow a second time.
            larger_request = True
            cut_off_note = (
                f" This was a new request with a limit of {replaced.next_max_tokens} tokens. "
                f"{replaced.reason}"
            )
            max_tokens = replaced.next_max_tokens
            allow_max_tokens_bump = False

    last_err: Exception | None = None
    for attempt_idx in range(max_retries):
        attempt_timeout = float(timeout)
        if larger_request:
            time_left = larger_request_timeout(attempt_timeout, deadline)
            if time_left is None:
                # The caller has stopped waiting; another request would only cost money.
                raise Exception(
                    f"LLM call failed after {attempt_idx} attempts: {last_err}{cut_off_note}"
                ) from last_err
            attempt_timeout = time_left
        try:
            logger.info(
                "LiteLLM attempt %s/%s model=%s prompt_chars=%d system_chars=%d images=%d "
                "max_tokens=%s force_json=%s timeout_s=%s model_config_id=%s",
                attempt_idx + 1,
                max_retries,
                lm_model,
                prompt_chars,
                sys_chars,
                len(images or ()),
                max_tokens,
                force_json,
                attempt_timeout,
                mc_norm or "none",
            )
            result = completion_text_sync(
                litellm_model=lm_model,
                messages=messages,
                api_key=api_key,
                api_base=api_base,
                max_tokens=max_tokens,
                temperature=float(temperature),
                timeout=attempt_timeout,
                force_json_response=bool(force_json),
                allow_max_tokens_bump=allow_max_tokens_bump,
                reasoning_effort=reasoning_effort,
                second_request_deadline=deadline,
                on_replaced_answer=record_replaced_answer,
            )
            _persist_answered_attempt(
                result, attempt_number=request_number, model_config_id=mc_norm
            )
            logger.info(
                "LiteLLM ok model=%s latency_ms=%s prompt_tokens=%s completion_tokens=%s "
                "total_tokens=%s est_cost=%s cost_incomplete=%s provider=%s",
                lm_model,
                result.latency_ms,
                result.prompt_tokens,
                result.completion_tokens,
                result.total_tokens,
                result.estimated_cost,
                result.cost_estimate_incomplete,
                result.provider,
            )
            text = result.text
            return clean_json_response_text(text) if force_json else text
        except LiteLLMCompletionRejectedError as exc:
            last_err = exc
            err_type = type(exc).__name__
            err_msg = str(exc)[:2000]
            logger.warning(
                "LiteLLM attempt failed model=%s attempt=%s/%s err_type=%s err_msg=%s",
                lm_model,
                attempt_idx + 1,
                max_retries,
                err_type,
                err_msg[:500],
            )
            _persist_answered_attempt(
                exc.result,
                attempt_number=request_number,
                model_config_id=mc_norm,
                error_type=err_type,
                error_message=err_msg,
            )
            # Deterministic reject (empty JSON, refusal, cut-off answer): identical input fails
            # again; do not retry.
            raise Exception(f"LLM call failed: {exc}") from exc
        except Exception as exc:
            last_err = exc
            err_type = type(exc).__name__
            err_msg = str(exc)[:2000]
            logger.warning(
                "LiteLLM attempt failed model=%s attempt=%s/%s err_type=%s err_msg=%s",
                lm_model,
                attempt_idx + 1,
                max_retries,
                err_type,
                err_msg[:500],
            )
            snap = {"litellm_model": lm_model}
            larger_request_timed_out = larger_request and isinstance(
                exc, (litellm.Timeout, TimeoutError)
            )
            persist_llm_attempt(
                provider="unknown",
                provider_model_id=lm_model,
                status="failed",
                attempt_number=request_number,
                model_config_id=mc_norm,
                model_config_snapshot_json=snap,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                # No response came back, so there was nothing to bill or price. A long answer
                # that timed out is the exception: the provider may bill what nobody read.
                estimated_cost=None if larger_request_timed_out else Decimal(0),
                currency=DEFAULT_AI_CURRENCY,
                cost_estimate_incomplete=larger_request_timed_out,
                latency_ms=None,
                provider_request_id=None,
                error_type=err_type,
                error_message=err_msg,
                cost_estimate_source=(
                    COST_ESTIMATE_SOURCE_UNAVAILABLE
                    if larger_request_timed_out
                    else COST_ESTIMATE_SOURCE_NO_RESPONSE
                ),
            )
            request_number += 1
            if larger_request_timed_out:
                # Another try would bill the same long answer again and time out again.
                raise Exception(
                    f"LLM call failed after {attempt_idx + 1} attempts: {exc}{cut_off_note}"
                ) from exc
            if attempt_idx < max_retries - 1:
                wait_time = 2**attempt_idx
                time.sleep(wait_time)
            else:
                raise Exception(
                    f"LLM call failed after {max_retries} attempts: {exc}{cut_off_note}"
                ) from exc

    raise Exception(f"LLM call failed after {max_retries} attempts: {last_err}")
