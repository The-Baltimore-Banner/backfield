"""Prepare an image for a vision-capable model: fetch it, keep it within size limits, encode it.

The description model receives the image as an inline base64 ``image_url`` part. Inline bytes work
for every provider LiteLLM routes to, including Amazon Bedrock, whose Converse API takes image bytes
and not a remote URL.

Size limits. The Bedrock Converse API accepts images of at most 3.75 MB and 8,000 x 8,000 pixels
(``Message.content`` in the Bedrock Runtime API reference:
https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Message.html). Other providers
allow at least as much. Backfield also scales every image so that its longest side is at most
``MAX_IMAGE_EDGE_PIXELS``: a description does not need more detail than that, and smaller images
make requests faster and cheaper.
"""

from __future__ import annotations

import base64
import binascii
import io
from dataclasses import dataclass
from typing import Final

import litellm
from litellm.litellm_core_utils.prompt_templates.image_handling import convert_url_to_base64
from PIL import Image, UnidentifiedImageError

# Hard limits of the Bedrock Converse API (see the module docstring). 3.75 MB is read as
# 3,750,000 bytes, the smaller of the decimal and binary readings.
PROVIDER_MAX_IMAGE_BYTES: Final = 3_750_000
PROVIDER_MAX_IMAGE_EDGE_PIXELS: Final = 8_000

# Backfield's own targets, well inside the provider limits.
MAX_IMAGE_EDGE_PIXELS: Final = 1_568
MAX_IMAGE_BYTES: Final = 3_000_000

# Largest source file Backfield downloads or decodes before it scales the image down.
MAX_SOURCE_IMAGE_BYTES: Final = 25 * 1024 * 1024
# Largest source image, in pixels, that Backfield decodes. It bounds worker memory and guards
# against decompression bombs; 8,000 x 6,250 is larger than common camera output.
MAX_SOURCE_IMAGE_PIXELS: Final = 50_000_000

IMAGE_FETCH_TIMEOUT_SECONDS: Final = 30.0

# Formats every supported provider accepts as they are (Bedrock: png, jpeg, gif, webp).
_PASS_THROUGH_FORMATS: Final[dict[str, str]] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "GIF": "image/gif",
    "WEBP": "image/webp",
}
_JPEG_QUALITY_STEPS: Final = (85, 75, 65, 50)
_SHRINK_FACTOR: Final = 0.75


class ImageInputError(ValueError):
    """The image could not be fetched, decoded, or brought within the size limits."""


@dataclass(frozen=True)
class ModelImage:
    """An image ready to send to a model as one inline content part."""

    media_type: str
    data: bytes
    width: int
    height: int

    @property
    def byte_size(self) -> int:
        return len(self.data)

    def data_url(self) -> str:
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.media_type};base64,{encoded}"


def load_model_image(
    *,
    url: str | None = None,
    base64_data: str | None = None,
    timeout: float = IMAGE_FETCH_TIMEOUT_SECONDS,
) -> ModelImage:
    """Return a size-bounded image from a URL or from base64 data (raw or a ``data:`` URL).

    Raises:
        ImageInputError: When the image cannot be fetched or decoded, or cannot be made small
            enough.
    """
    if base64_data and base64_data.strip():
        raw = _decode_base64_image(base64_data.strip())
    elif url and url.strip():
        raw = _fetch_image_bytes(url.strip(), timeout=timeout)
    else:
        raise ImageInputError("The image has no url or base64 data.")
    return fit_image_for_model(raw)


def fit_image_for_model(raw: bytes) -> ModelImage:
    """Return the image as it is when it fits the limits, else a scaled and re-encoded copy."""
    if len(raw) > MAX_SOURCE_IMAGE_BYTES:
        raise ImageInputError(
            f"The image is {len(raw)} bytes; the largest accepted source is "
            f"{MAX_SOURCE_IMAGE_BYTES} bytes."
        )
    try:
        image = Image.open(io.BytesIO(raw))
    except Image.DecompressionBombError as exc:
        raise ImageInputError("The image has too many pixels to decode safely.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageInputError("The data is not an image in a supported format.") from exc

    with image:
        width, height = image.size
        if width * height > MAX_SOURCE_IMAGE_PIXELS:
            raise ImageInputError(
                f"The image is {width} x {height} pixels; the largest accepted source is "
                f"{MAX_SOURCE_IMAGE_PIXELS} pixels."
            )
        media_type = _PASS_THROUGH_FORMATS.get(image.format or "")
        fits = max(width, height) <= MAX_IMAGE_EDGE_PIXELS and len(raw) <= MAX_IMAGE_BYTES
        if media_type is not None and fits:
            # Decode it once, so that truncated or corrupt data fails here and not at the model.
            _decode(image)
            return ModelImage(media_type=media_type, data=raw, width=width, height=height)
        return _scale_and_encode(image)


def _decode(image: Image.Image) -> None:
    try:
        image.load()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageInputError("The image data could not be decoded.") from exc


def _scale_and_encode(image: Image.Image) -> ModelImage:
    """Scale the image to the edge target, then encode it, shrinking until it fits the bytes."""
    has_alpha = image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )
    edge = min(MAX_IMAGE_EDGE_PIXELS, max(image.size))
    if image.format == "JPEG":
        # Decode at a reduced scale when the source is much larger than the target.
        image.draft("RGB", (edge, edge))
    _decode(image)

    # Scale in place before converting, so that no full-size copy is made.
    image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    scaled = image.convert("RGBA" if has_alpha else "RGB")
    while edge >= 64:
        encoded = _encode_within_budget(scaled, has_alpha=has_alpha)
        if encoded is not None:
            return encoded
        edge = int(edge * _SHRINK_FACTOR)
        scaled.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    raise ImageInputError("The image could not be made small enough for the model.")


def _encode_within_budget(image: Image.Image, *, has_alpha: bool) -> ModelImage | None:
    width, height = image.size
    if has_alpha:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        data = buffer.getvalue()
        if len(data) <= MAX_IMAGE_BYTES:
            return ModelImage(media_type="image/png", data=data, width=width, height=height)
        return None
    for quality in _JPEG_QUALITY_STEPS:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
        data = buffer.getvalue()
        if len(data) <= MAX_IMAGE_BYTES:
            return ModelImage(media_type="image/jpeg", data=data, width=width, height=height)
    return None


def _decode_base64_image(value: str) -> bytes:
    payload = value
    if value.startswith("data:"):
        header, separator, payload = value.partition(",")
        if not separator or ";base64" not in header:
            raise ImageInputError("The data URL is not base64 encoded.")
    # Check the size before decoding, so that an oversized payload is not decoded at all.
    if len(payload) * 3 // 4 > MAX_SOURCE_IMAGE_BYTES:
        raise ImageInputError(
            f"The base64 image is larger than the largest accepted source of "
            f"{MAX_SOURCE_IMAGE_BYTES} bytes."
        )
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageInputError("The base64 image data is not valid.") from exc


def _fetch_image_bytes(url: str, *, timeout: float) -> bytes:
    """Download an image through LiteLLM's fetcher, which blocks private and internal addresses.

    ``convert_url_to_base64`` checks the URL and each redirect against private, loopback, and
    link-local networks, stops reading at ``max_bytes``, and is what LiteLLM itself uses when a
    message holds an image URL.
    """
    if not url.lower().startswith(("https://", "http://")):
        raise ImageInputError("The image url must start with https:// or http://.")
    try:
        data_url = convert_url_to_base64(url, timeout=timeout, max_bytes=MAX_SOURCE_IMAGE_BYTES)
    except litellm.ImageFetchError as exc:
        raise ImageInputError(f"The image could not be fetched: {exc}") from exc
    return _decode_base64_image(data_url)
