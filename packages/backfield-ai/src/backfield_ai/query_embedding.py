"""Embed natural-language queries for semantic mention search (Issue 9)."""

from __future__ import annotations

from dataclasses import dataclass

from backfield_db import BackfieldProject
from sqlmodel import Session

from backfield_ai.embeddings import (
    EmbeddingConfigurationError,
    _provider_fields,
    embed_texts_for_model_config,
)
from backfield_ai.hyde import generate_hypothetical_document
from backfield_ai.litellm_model import effective_litellm_model_row
from backfield_ai.model_resolve import (
    _load_enabled_org_config,
    resolve_semantic_embedding_model_config_id,
)


@dataclass(frozen=True)
class SemanticQueryEmbedding:
    """One query vector plus model metadata for search ranking.

    ``embedding_model`` is the LiteLLM route (what semantic documents store) and
    ``provider_model_id`` is the provider model id (what article and image rows store). Readers
    compare the stored field with the matching value here, plus the vector length.
    """

    vector: list[float]
    model_config_id: str
    embedding_model: str
    embedding_dimensions: int | None
    hyde_used: bool = False
    hypothetical_document: str | None = None
    hyde_model_config_id: str | None = None
    hyde_model: str | None = None

    @property
    def provider_model_id(self) -> str:
        """Provider model id derived from the route, as the embed path derives it for writers."""
        return _provider_fields(self.embedding_model)[1]


def embed_semantic_search_query(
    session: Session,
    *,
    project_id: int,
    query: str,
    use_hyde: bool = False,
) -> SemanticQueryEmbedding:
    """Embed one search query using the project/org default semantic.embedding model."""
    text = query.strip()
    if not text:
        raise EmbeddingConfigurationError("Search query text is required.")

    hyde_model_config_id: str | None = None
    hyde_model: str | None = None
    hypothetical_document: str | None = None
    embed_text = text
    if use_hyde:
        hypothetical_document, hyde_model_config_id, hyde_model = generate_hypothetical_document(
            session,
            project_id=project_id,
            query=text,
        )
        embed_text = hypothetical_document

    model_config_id = resolve_semantic_embedding_model_config_id(session, project_id)
    result = embed_texts_for_model_config(
        session,
        project_id=project_id,
        model_config_id=model_config_id,
        texts=[embed_text],
    )
    if result.batch_error or not result.items or result.items[0].vector is None:
        message = result.batch_error or result.items[0].error_message or "Query embedding failed."
        raise EmbeddingConfigurationError(message)

    return SemanticQueryEmbedding(
        vector=list(result.items[0].vector),
        model_config_id=model_config_id,
        embedding_model=result.litellm_model,
        embedding_dimensions=len(result.items[0].vector),
        hyde_used=use_hyde,
        hypothetical_document=hypothetical_document,
        hyde_model_config_id=hyde_model_config_id,
        hyde_model=hyde_model,
    )


def resolve_semantic_embedding_route(session: Session, project_id: int) -> str:
    """LiteLLM route of the project's current semantic embedding model.

    This is the value the semantic indexer stores in ``embedding_model`` on semantic documents,
    so semantic matching can compare only vectors from the current model.
    """
    model_config_id = resolve_semantic_embedding_model_config_id(session, project_id)
    project = session.get(BackfieldProject, project_id)
    if project is None:
        raise EmbeddingConfigurationError("Project not found.")
    cfg = _load_enabled_org_config(
        session,
        organization_id=int(project.organization_id),
        project_id=project_id,
        config_id=model_config_id,
    )
    return effective_litellm_model_row(
        litellm_model=cfg.litellm_model,
        provider=str(cfg.provider),
        provider_model_id=str(cfg.provider_model_id),
    )
