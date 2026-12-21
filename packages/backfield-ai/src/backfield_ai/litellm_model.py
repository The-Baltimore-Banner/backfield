"""Build LiteLLM model identifiers from Backfield provider rows."""

from __future__ import annotations

from typing import Any

# ``config_json`` key on an embedding model row: the output size sent to LiteLLM as
# ``dimensions`` (OpenAI ``text-embedding-3-*``, Amazon Nova and others accept it). Leave it
# unset to use the model's default size.
EMBEDDING_DIMENSIONS_CONFIG_KEY = "embedding_dimensions"


def litellm_model_id(provider: str, provider_model_id: str) -> str:
    p = provider.strip().lower()
    mid = provider_model_id.strip()
    if p == "openai":
        return mid
    if p == "anthropic":
        return f"anthropic/{mid}"
    if p == "gemini":
        return f"gemini/{mid}"
    if p == "google":
        # LiteLLM routes Gemini / Gemma API models under the ``gemini/`` prefix and lists prices
        # there (see BerriAI/litellm ``model_prices_and_context_window.json``).
        low = mid.lower()
        if low.startswith("gemini") or low.startswith("gemma"):
            return f"gemini/{mid}"
        return f"google/{mid}"
    if p == "azure":
        return f"azure/{mid}"
    if p == "openrouter":
        return f"openrouter/{mid}"
    if p == "bedrock":
        # Claude on Bedrock needs an inference-profile id such as
        # ``us.anthropic.claude-haiku-5-5``; the bare model id is refused on-demand.
        return f"bedrock/{mid}"
    return f"{p}/{mid}"


def uses_ambient_aws_credentials(litellm_model: str) -> bool:
    """True when a call may run with no stored API key.

    Amazon Bedrock is the only such route. With no key, LiteLLM authenticates
    through the standard AWS credential chain (environment variables, a shared
    profile, or an instance or task role), and the region comes from
    ``AWS_REGION_NAME`` or ``AWS_REGION``. A stored key, when present, is sent as
    a Bedrock API key instead.

    Every other provider still needs a key, and a Bedrock route must never borrow
    another provider's key.
    """
    return litellm_model.strip().lower().startswith("bedrock/")


def embedding_dimensions_from_config(config_json: Any) -> int | None:
    """Return the configured embedding output size, or ``None`` when the model default applies.

    Raises ``ValueError`` when the value is set but is not a positive integer.
    """
    if not isinstance(config_json, dict):
        return None
    raw = config_json.get(EMBEDDING_DIMENSIONS_CONFIG_KEY)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(
            f"{EMBEDDING_DIMENSIONS_CONFIG_KEY} must be a positive integer, got {raw!r}.",
        )
    return raw


def litellm_model_cost_lookup_keys(provider: str, provider_model_id: str) -> list[str]:
    """Ordered candidate keys for ``litellm.model_cost`` lookups.

    LiteLLM mixes bare IDs (OpenAI-style), ``provider/model`` routes, and provider-specific
    shapes for the same logical endpoint. Try multiple aliases so curated defaults surface pricing
    when available.
    """

    def uniq(keys: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for k in keys:
            k = k.strip()
            if not k or k in seen:
                continue
            seen.add(k)
            out.append(k)
        return out

    p = provider.strip().lower()
    mid = provider_model_id.strip()
    keys: list[str] = []

    keys.append(litellm_model_id(p, mid))
    keys.append(mid)
    keys.append(f"{p}/{mid}")

    if p == "google":
        low = mid.lower()
        if low.startswith("gemini") or low.startswith("gemma"):
            keys.append(f"gemini/{mid}")

    if p == "cohere":
        keys.append(mid.replace("_", "-"))

    if p == "xai" and mid == "grok-4":
        keys.append("openrouter/x-ai/grok-4")

    if p == "mistral":
        if mid == "codestral":
            keys.append("mistral/codestral-latest")
        if mid in {"magistral-medium", "magistral-medium-latest"}:
            keys.append("mistral/magistral-medium-latest")

    if p == "meta-llama":
        if mid == "llama-4-maverick":
            keys.append("groq/meta-llama/llama-4-maverick-17b-128e-instruct")
        if mid == "llama-4-scout":
            keys.append("groq/meta-llama/llama-4-scout-17b-16e-instruct")
        if mid in {"llama-3.3-70b", "llama-3.3-70b-instruct"}:
            keys.append("groq/llama-3.3-70b-versatile")

    if p == "openrouter":
        q_lower = mid.lower()
        if q_lower.startswith("qwen/") and q_lower.endswith("qwq-32b"):
            keys.append("deepinfra/Qwen/QwQ-32B")

    if p == "google" and mid == "gemini-2.5-flash-thinking":
        keys.append("gemini-2.5-flash")
        keys.append("gemini/gemini-2.5-flash")

    return uniq(keys)


def effective_litellm_model_row(
    *,
    litellm_model: str | None,
    provider: str,
    provider_model_id: str,
) -> str:
    """Prefer explicit routing string on the catalog row; else derive from provider + model id."""
    lm = (litellm_model or "").strip()
    if lm:
        return lm
    return litellm_model_id(provider, provider_model_id)
