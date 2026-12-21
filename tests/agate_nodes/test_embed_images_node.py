"""Tests for EmbedImages description helpers and model resolution."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from agate_nodes.embed_images import node as node_module
from agate_nodes.embed_images.descriptions import (
    DEFAULT_PROMPT,
    TEXT_ONLY_PROMPT,
    build_description_prompt,
    image_text_fields,
    resolve_prompt,
)
from agate_nodes.embed_images.node import (
    _resolve_description_model,
    _resolve_embedding_model_config_id,
    run_embed_images,
)
from backfield_ai.embeddings import EmbeddingConfigurationError
from backfield_ai.image_input import ImageInputError, ModelImage
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from tests.integration_helpers import patch_test_engine


def test_image_text_fields_reads_caption_alt_and_description() -> None:
    caption, alt, description = image_text_fields(
        {
            "caption": " Hero ",
            "alt": "Hero image",
            "description": "A storefront",
        }
    )
    assert caption == "Hero"
    assert alt == "Hero image"
    assert description == "A storefront"


def test_build_description_prompt_includes_context() -> None:
    prompt = build_description_prompt(
        "Summarize the image.",
        caption="Red barn",
        alt=None,
        description=None,
        article_text="Farm story",
    )
    assert "Summarize the image." in prompt
    assert "Caption: Red barn" in prompt
    assert "Article text: Farm story" in prompt


def test_resolve_description_model_requires_explicit_choice() -> None:
    with pytest.raises(EmbeddingConfigurationError, match="description model"):
        _resolve_description_model({}, project_id=1)


def test_resolve_description_model_honors_legacy_model_string() -> None:
    model, config_id = _resolve_description_model({"visionModel": "gpt-4o"}, project_id=1)
    assert model == "gpt-4o"
    assert config_id is None


def test_resolve_embedding_model_config_id_requires_explicit_or_project_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_engine("sqlite://", poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    patch_test_engine(monkeypatch, engine)

    with pytest.raises(EmbeddingConfigurationError):
        _resolve_embedding_model_config_id({}, project_id=999_999)


class _RecordingLLM:
    """Stands in for ``call_llm`` and records what each call sent."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return "A player in a gray uniform kneels on the infield grass."


def _patch_node_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    *,
    load_image: Any,
) -> _RecordingLLM:
    recorder = _RecordingLLM()
    monkeypatch.setattr(node_module, "call_llm", recorder)
    monkeypatch.setattr(node_module, "load_model_image", load_image)
    monkeypatch.setattr(
        node_module,
        "_resolve_description_model",
        lambda params, project_id: ("bedrock/us.anthropic.claude-haiku-5-5", None),
    )
    monkeypatch.setattr(
        node_module, "_resolve_embedding_model_config_id", lambda params, project_id: "emb-1"
    )

    def _embed(_session: Any, *, project_id: int, model_config_id: str, texts: list[str]) -> Any:
        return SimpleNamespace(
            batch_error=None,
            provider_model_id="embed-model",
            items=[SimpleNamespace(vector=[0.1, 0.2, 0.3], error_message=None) for _ in texts],
        )

    monkeypatch.setattr(node_module, "embed_texts_for_model_config", _embed)
    monkeypatch.setattr("agate_runtime.run_execution.current_project_id", lambda: 7)
    return recorder


_IMAGE_INPUT = {
    "text": "The ball was ruled foul after a review.",
    "images": [
        {
            "id": "lead",
            "url": "https://images.example.com/lead.jpg",
            "caption": "A player reacts during the review.",
            "credit": "Jane Doe / Example Wire",
        }
    ],
}


def test_node_sends_the_image_to_the_description_model(monkeypatch: pytest.MonkeyPatch) -> None:
    sent_image = ModelImage(media_type="image/jpeg", data=b"\xff\xd8jpeg", width=1024, height=678)
    loaded: list[dict[str, Any]] = []

    def _load(**kwargs: Any) -> ModelImage:
        loaded.append(kwargs)
        return sent_image

    recorder = _patch_node_dependencies(monkeypatch, load_image=_load)

    output = run_embed_images({}, {"node-2": dict(_IMAGE_INPUT)})

    assert loaded == [{"url": "https://images.example.com/lead.jpg", "base64_data": None}]
    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert call["images"] == [sent_image]
    assert call["prompt"].startswith(DEFAULT_PROMPT)
    assert "Caption: A player reacts during the review." in call["prompt"]

    row = output["image_embeddings"][0]
    assert row["vision_input"] is True
    assert row["credit"] == "Jane Doe / Example Wire"
    assert output["images"] == [
        {
            "id": "lead",
            "url": "https://images.example.com/lead.jpg",
            "caption": "A player reacts during the review.",
            "credit": "Jane Doe / Example Wire",
        }
    ]
    assert "warnings" not in output


def test_node_falls_back_to_text_with_a_warning_when_the_image_cannot_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _load(**_kwargs: Any) -> ModelImage:
        raise ImageInputError("The data is not an image in a supported format.")

    recorder = _patch_node_dependencies(monkeypatch, load_image=_load)

    output = run_embed_images({}, {"node-2": dict(_IMAGE_INPUT)})

    call = recorder.calls[0]
    assert call["images"] is None
    assert call["prompt"].startswith(TEXT_ONLY_PROMPT)
    assert output["image_embeddings"][0]["vision_input"] is False
    assert output["warnings"] == [
        "Image at index 0 was described from its text only: "
        "The data is not an image in a supported format."
    ]


def test_saved_text_only_default_prompt_is_replaced_when_the_image_is_attached() -> None:
    assert resolve_prompt(TEXT_ONLY_PROMPT, image_attached=True) == DEFAULT_PROMPT
    assert resolve_prompt("", image_attached=True) == DEFAULT_PROMPT
    assert resolve_prompt(None, image_attached=False) == TEXT_ONLY_PROMPT
    assert resolve_prompt("Describe the mood.", image_attached=True) == "Describe the mood."
    assert resolve_prompt("Describe the mood.", image_attached=False) == "Describe the mood."


def test_node_metadata_default_prompt_matches_the_code() -> None:
    metadata_path = Path(node_module.__file__).with_name("metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["defaultParams"]["prompt"] == DEFAULT_PROMPT


def test_node_warns_when_the_description_call_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    sent_image = ModelImage(media_type="image/jpeg", data=b"\xff\xd8jpeg", width=10, height=10)
    _patch_node_dependencies(monkeypatch, load_image=lambda **_kwargs: sent_image)

    def _failing_llm(**_kwargs: Any) -> str:
        raise RuntimeError("model does not accept image input")

    monkeypatch.setattr(node_module, "call_llm", _failing_llm)

    output = run_embed_images({}, {"node-2": dict(_IMAGE_INPUT)})

    assert output["warnings"] == [
        "Image at index 0: the description model call failed: model does not accept image input"
    ]
