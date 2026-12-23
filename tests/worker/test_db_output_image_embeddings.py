"""Embed Images output through DBOutput when one image got no description."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from backfield_ai.image_input import ModelImage
from backfield_db import AgateRun, SubstrateImage, SubstrateImageEmbedding
from sqlmodel import Session, SQLModel, create_engine, select
from worker.nodes.db_output import run_db_output

from tests.worker.test_substrate_persistence import _bootstrap_project

_MARKER = "SECRET-MARKER-xyz"
_DESCRIPTION = "A crowd stands in the rain outside the stadium."


class ProviderError(Exception):
    """Stands in for a provider error class."""


def _engine():
    engine = create_engine("sqlite://", echo=False)
    SQLModel.metadata.create_all(engine)
    return engine


def _embed_images_output(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run Embed Images with fakes: the first image's description calls all fail."""
    # Imported here: importing the node module before agate_runtime is a circular import.
    from agate_nodes.embed_images import node as node_module

    def _llm(**kwargs: Any) -> str:
        if "Caption: A broken frame." in kwargs["prompt"]:
            raise ProviderError(f"request refused for account {_MARKER}")
        return _DESCRIPTION

    def _embed(_session: Any, *, project_id: int, model_config_id: str, texts: list[str]) -> Any:
        return SimpleNamespace(
            batch_error=None,
            provider_model_id="embed-model",
            items=[SimpleNamespace(vector=[0.1, 0.2, 0.3], error_message=None) for _ in texts],
        )

    image = ModelImage(media_type="image/jpeg", data=b"\xff\xd8jpeg", width=10, height=10)
    monkeypatch.setattr(node_module, "call_llm", _llm)
    monkeypatch.setattr(node_module, "load_model_image", lambda **_kwargs: image)
    monkeypatch.setattr(
        node_module, "_resolve_description_model", lambda params, project_id: ("vision", None)
    )
    monkeypatch.setattr(
        node_module, "_resolve_embedding_model_config_id", lambda params, project_id: "emb-1"
    )
    monkeypatch.setattr(node_module, "embed_texts_for_model_config", _embed)
    monkeypatch.setattr("agate_runtime.run_execution.current_project_id", lambda: 1)

    return node_module.run_embed_images(
        {},
        {
            "node-2": {
                "text": "Fans waited outside the stadium.",
                "images": [
                    {
                        "id": "broken",
                        "url": "https://images.example.com/a.jpg",
                        "caption": "A broken frame.",
                    },
                    {
                        "id": "crowd",
                        "url": "https://images.example.com/b.jpg",
                        "caption": "The crowd.",
                    },
                ],
            }
        },
    )


def test_db_output_keeps_the_failed_image_and_stores_only_the_described_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node_output = _embed_images_output(monkeypatch)
    assert node_output["image_embeddings"][0]["description_error"] == "ProviderError"

    engine = _engine()
    with Session(engine) as session:
        project_id = _bootstrap_project(
            session,
            org_slug="org-image-db",
            project_slug="proj-image-db",
        )
        session.add(AgateRun(id="run-image-db", graph_id="graph-image-db", status="pending"))
        session.commit()

    consolidated = {
        "text": "Fans waited outside the stadium.",
        "headline": "Headline",
        "url": "https://example.com/image-db",
        "image_embeddings": node_output["image_embeddings"],
        "images": node_output["images"],
    }
    env = {
        "BACKFIELD_PROJECT_ID": str(project_id),
        "BACKFIELD_GRAPH_ID": "graph-image-db",
        "BACKFIELD_RUN_ID": "run-image-db",
    }
    with patch.dict(os.environ, env, clear=False):
        with patch("backfield_db.session.get_engine", return_value=engine):
            out = run_db_output(
                {"semantic_indexing_enabled": False},
                {"data": consolidated},
            )

    assert out["success"] is True
    summary = out["image_embeddings_persist"]
    assert summary["status"] == "succeeded"
    assert summary["count"] == 1
    assert summary["failed"] == 1
    assert summary["warnings"] == [
        "image_embeddings[broken] has no description; nothing was stored"
    ]
    assert _MARKER not in json.dumps(out, default=str)

    with Session(engine) as session:
        images = session.exec(
            select(SubstrateImage).where(SubstrateImage.article_id == out["article_id"])
        ).all()
        assert sorted(image.image_id for image in images) == ["broken", "crowd"]
        embeddings = session.exec(select(SubstrateImageEmbedding)).all()
        assert [row.generated_text for row in embeddings] == [_DESCRIPTION]
