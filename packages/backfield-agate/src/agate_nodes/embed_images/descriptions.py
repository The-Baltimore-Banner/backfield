"""Compose the image description prompt from the image's text fields and article context."""

from __future__ import annotations

from typing import Any

DEFAULT_PROMPT = (
    "Write a clear, detailed description of the attached image. Describe what is visible: "
    "people, setting, objects, actions, and any text in the image. Use the caption and article "
    "context to name people, places, and events, but do not state as visible anything that you "
    "cannot see in the image."
)

# Used when the image could not be attached (it could not be fetched or decoded), so the model
# has only the text. Also the default prompt of earlier versions, which saved flows may still hold.
TEXT_ONLY_PROMPT = (
    "Write a clear, detailed description of the image using only the caption and article "
    "context provided. Do not invent visual details that are not supported by the context."
)


def resolve_prompt(raw_prompt: Any, *, image_attached: bool) -> str:
    """Return the instruction for one image.

    A custom prompt is used as written. The default prompt depends on whether the image itself
    is attached. A saved flow that still holds the earlier text-only default gets the image
    prompt when the image is attached, because that default tells the model to ignore the image.
    """
    prompt = str(raw_prompt or "").strip()
    if prompt and prompt not in (DEFAULT_PROMPT, TEXT_ONLY_PROMPT):
        return prompt
    return DEFAULT_PROMPT if image_attached else TEXT_ONLY_PROMPT


MAX_ARTICLE_CONTEXT_CHARS = 2000


def _clean_text(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return None


def image_text_fields(image_obj: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    """Return caption, alt, and description from an upstream image object."""
    caption = _clean_text(image_obj.get("caption"))
    alt = _clean_text(image_obj.get("alt"))
    description = _clean_text(image_obj.get("description"))
    return caption, alt, description


def build_description_prompt(
    prompt: str,
    *,
    caption: str | None,
    alt: str | None,
    description: str | None,
    article_text: str | None,
) -> str:
    """Build the text part of the description request from image metadata and article context."""
    instruction = prompt.strip() or DEFAULT_PROMPT
    context_parts: list[str] = []
    if description:
        context_parts.append(f"Existing description: {description}")
    if caption:
        context_parts.append(f"Caption: {caption}")
    if alt and alt != caption:
        context_parts.append(f"Alt text: {alt}")
    if article_text:
        truncated = article_text[:MAX_ARTICLE_CONTEXT_CHARS]
        if len(article_text) > MAX_ARTICLE_CONTEXT_CHARS:
            truncated += "..."
        context_parts.append(f"Article text: {truncated}")

    if not context_parts:
        return instruction

    return instruction + "\n\nContext:\n" + "\n".join(context_parts)
