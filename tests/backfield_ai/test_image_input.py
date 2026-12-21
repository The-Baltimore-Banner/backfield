"""Images sent to a vision model stay within provider size limits.

The Bedrock Converse API accepts at most 3.75 MB and 8,000 x 8,000 pixels per image. Backfield
scales each image so its longest side is at most ``MAX_IMAGE_EDGE_PIXELS`` and its encoded size
is at most ``MAX_IMAGE_BYTES``. Small images in a supported format go through unchanged.
"""

from __future__ import annotations

import base64
import io
import random
from decimal import Decimal
from unittest.mock import MagicMock, patch

import litellm
import pytest
from backfield_ai import image_input
from backfield_ai.agate_llm_bridge import build_user_content, call_llm_tracked_sync
from backfield_ai.completion import LiteLLMCompletionResult
from backfield_ai.image_input import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_EDGE_PIXELS,
    PROVIDER_MAX_IMAGE_BYTES,
    PROVIDER_MAX_IMAGE_EDGE_PIXELS,
    ImageInputError,
    ModelImage,
    fit_image_for_model,
    load_model_image,
)
from PIL import Image


def _jpeg(width: int, height: int, *, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _noisy_rgb(width: int, height: int, *, seed: int = 7) -> Image.Image:
    """An image that compresses badly, so its encoded size is large."""
    rng = random.Random(seed)
    return Image.frombytes("RGB", (width, height), rng.randbytes(width * height * 3))


def _decoded_size(image: ModelImage) -> tuple[int, int]:
    with Image.open(io.BytesIO(image.data)) as decoded:
        return decoded.size


def test_targets_are_inside_the_bedrock_limits() -> None:
    assert MAX_IMAGE_EDGE_PIXELS <= PROVIDER_MAX_IMAGE_EDGE_PIXELS
    assert MAX_IMAGE_BYTES <= PROVIDER_MAX_IMAGE_BYTES


def test_large_photo_is_scaled_to_the_edge_target() -> None:
    # The size of a full-size news photo seen in practice (5374 x 3583).
    raw = _jpeg(5374, 3583)
    image = fit_image_for_model(raw)

    assert image.media_type == "image/jpeg"
    assert max(image.width, image.height) == MAX_IMAGE_EDGE_PIXELS
    assert _decoded_size(image) == (image.width, image.height)
    # The aspect ratio is kept.
    assert abs(image.width / image.height - 5374 / 3583) < 0.01
    assert image.byte_size <= MAX_IMAGE_BYTES


def test_image_larger_than_the_provider_pixel_limit_is_brought_within_it() -> None:
    raw = _jpeg(9000, 600)
    image = fit_image_for_model(raw)
    assert max(_decoded_size(image)) <= MAX_IMAGE_EDGE_PIXELS


def test_small_supported_image_is_sent_unchanged() -> None:
    raw = _jpeg(1024, 678)
    image = fit_image_for_model(raw)
    assert image.data == raw
    assert image.media_type == "image/jpeg"
    assert (image.width, image.height) == (1024, 678)


def test_transparent_image_keeps_its_alpha_as_png() -> None:
    buffer = io.BytesIO()
    Image.new("RGBA", (3000, 2000), (0, 0, 255, 128)).save(buffer, format="PNG")
    image = fit_image_for_model(buffer.getvalue())
    assert image.media_type == "image/png"
    assert max(image.width, image.height) == MAX_IMAGE_EDGE_PIXELS
    with Image.open(io.BytesIO(image.data)) as decoded:
        assert decoded.mode == "RGBA"


def test_unsupported_format_is_re_encoded() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (200, 100), (10, 200, 10)).save(buffer, format="BMP")
    image = fit_image_for_model(buffer.getvalue())
    assert image.media_type == "image/jpeg"
    assert (image.width, image.height) == (200, 100)


def test_image_over_the_byte_budget_is_compressed_until_it_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = io.BytesIO()
    _noisy_rgb(1200, 800).save(buffer, format="PNG")
    raw = buffer.getvalue()
    budget = 150_000
    assert len(raw) > budget
    monkeypatch.setattr(image_input, "MAX_IMAGE_BYTES", budget)

    image = fit_image_for_model(raw)

    assert image.byte_size <= budget
    assert image.media_type == "image/jpeg"


def test_data_that_is_not_an_image_is_rejected() -> None:
    with pytest.raises(ImageInputError, match="not an image"):
        fit_image_for_model(b"<html><body>An article page</body></html>")


def test_base64_input_accepts_raw_and_data_url_forms() -> None:
    raw = _jpeg(64, 32)
    encoded = base64.b64encode(raw).decode("ascii")

    from_raw = load_model_image(base64_data=encoded)
    from_data_url = load_model_image(base64_data=f"data:image/jpeg;base64,{encoded}")

    assert from_raw.data == raw
    assert from_data_url.data == raw


def test_invalid_base64_is_rejected() -> None:
    with pytest.raises(ImageInputError, match="base64"):
        load_model_image(base64_data="not base64 !!")


def test_url_must_be_http_or_https() -> None:
    with pytest.raises(ImageInputError, match="https://"):
        load_model_image(url="file:///etc/passwd")


def test_url_is_fetched_with_a_byte_cap_and_then_scaled() -> None:
    raw = _jpeg(4000, 3000)
    data_url = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
    with patch.object(image_input, "convert_url_to_base64", return_value=data_url) as fetch:
        image = load_model_image(url="https://images.example.com/photo.jpg")

    fetch.assert_called_once()
    assert fetch.call_args.args == ("https://images.example.com/photo.jpg",)
    assert fetch.call_args.kwargs["max_bytes"] == image_input.MAX_SOURCE_IMAGE_BYTES
    assert max(image.width, image.height) == MAX_IMAGE_EDGE_PIXELS


def test_fetch_failure_becomes_an_image_input_error() -> None:
    with (
        patch.object(
            image_input,
            "convert_url_to_base64",
            side_effect=litellm.ImageFetchError("blocked"),
        ),
        pytest.raises(ImageInputError, match="could not be fetched"),
    ):
        load_model_image(url="http://169.254.169.254/latest/meta-data/")


def test_user_content_is_the_prompt_alone_without_images() -> None:
    assert build_user_content("Describe it.", None) == "Describe it."
    assert build_user_content("Describe it.", []) == "Describe it."


def test_user_content_carries_one_inline_image_part_per_image() -> None:
    image = ModelImage(media_type="image/jpeg", data=b"\xff\xd8abc", width=2, height=1)
    content = build_user_content("Describe it.", [image])
    assert content == [
        {"type": "text", "text": "Describe it."},
        {"type": "image_url", "image_url": {"url": image.data_url()}},
    ]
    assert image.data_url() == "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8abc").decode()


@patch("backfield_ai.agate_llm_bridge.persist_llm_attempt")
@patch("backfield_ai.agate_llm_bridge.completion_text_sync")
def test_tracked_call_sends_the_image_in_the_user_message(
    mock_completion: MagicMock, _mock_persist: MagicMock
) -> None:
    mock_completion.return_value = LiteLLMCompletionResult(
        text="A red square.",
        provider="bedrock",
        provider_model_id="us.anthropic.claude-haiku-5-5",
        prompt_tokens=5,
        completion_tokens=3,
        total_tokens=8,
        estimated_cost=Decimal("0"),
        currency="USD",
        cost_estimate_incomplete=False,
        cost_estimate_source="litellm",
        latency_ms=10,
    )
    image = fit_image_for_model(_jpeg(32, 32))

    text = call_llm_tracked_sync(
        prompt="Describe it.",
        model="bedrock/us.anthropic.claude-haiku-5-5",
        system_message=None,
        force_json=False,
        max_retries=1,
        temperature=0.0,
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        openrouter_api_key=None,
        azure_api_key=None,
        azure_api_base=None,
        project_system_prompt=None,
        timeout=30.0,
        images=[image],
    )

    assert text == "A red square."
    messages = mock_completion.call_args.kwargs["messages"]
    assert messages[0]["role"] == "system"
    user_content = messages[1]["content"]
    assert user_content[0] == {"type": "text", "text": "Describe it."}
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_litellm_turns_the_inline_image_into_a_bedrock_converse_image_block() -> None:
    """Bedrock Claude takes image bytes, not a URL; the inline part reaches it as bytes."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    model = "us.anthropic.claude-haiku-5-5"
    assert BedrockModelInfo.get_bedrock_route(f"bedrock/{model}") == "converse"
    image = fit_image_for_model(_jpeg(16, 16))
    messages = [{"role": "user", "content": build_user_content("Describe it.", [image])}]

    converse = _bedrock_converse_messages_pt(messages, model=model, llm_provider="bedrock")

    image_block = converse[0]["content"][1]["image"]
    assert image_block["format"] == "jpeg"
    assert base64.b64decode(image_block["source"]["bytes"]) == image.data


def test_truncated_image_is_rejected_before_it_reaches_the_model() -> None:
    raw = _jpeg(400, 300)
    with pytest.raises(ImageInputError, match="could not be decoded"):
        fit_image_for_model(raw[: len(raw) // 2])


def test_image_with_too_many_pixels_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _jpeg(800, 800)
    monkeypatch.setattr(image_input, "MAX_SOURCE_IMAGE_PIXELS", 500_000)
    with pytest.raises(ImageInputError, match="pixels"):
        fit_image_for_model(raw)


def test_decompression_bomb_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    # Pillow raises at open time above twice MAX_IMAGE_PIXELS.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10_000)
    with pytest.raises(ImageInputError, match="too many pixels"):
        fit_image_for_model(_jpeg(400, 300))


def test_oversized_base64_is_rejected_before_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(image_input, "MAX_SOURCE_IMAGE_BYTES", 1_000)
    payload = base64.b64encode(b"\x00" * 2_000).decode("ascii")
    with (
        patch.object(image_input.base64, "b64decode", side_effect=AssertionError("decoded")),
        pytest.raises(ImageInputError, match="larger than"),
    ):
        load_model_image(base64_data=payload)


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:1/image.jpg",
        "http://10.0.0.1/image.jpg",
    ],
)
def test_real_fetcher_refuses_private_and_internal_addresses(url: str) -> None:
    """No fake: LiteLLM's fetcher rejects these IP literals before any request goes out."""
    with pytest.raises(ImageInputError, match="could not be fetched"):
        load_model_image(url=url)
