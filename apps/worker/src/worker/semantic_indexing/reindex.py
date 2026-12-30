"""Run focused semantic re-index jobs after manual edits (Issue 8)."""

from __future__ import annotations

from typing import Any

from backfield_entities.ingest.semantic_indexing.builders import (
    SUPPORTED_SEMANTIC_BUILDER_ENTITY_TYPES,
)
from backfield_entities.ingest.semantic_indexing.contracts import SemanticBuilderEntityType
from backfield_entities.ingest.semantic_indexing.rebuild import (
    finish_rebuild,
    next_waiting_rebuild,
)
from backfield_entities.ingest.semantic_indexing.reindex_contract import SemanticReindexScope
from backfield_entities.ingest.semantic_indexing.sync import sync_semantic_documents_for_article
from sqlmodel import Session

from worker.semantic_indexing.embed import embed_pending_semantic_documents


def run_waiting_rebuilds(session: Session, project_id: int) -> int:
    """Build the entries of the stories that an undo changed. Returns how many are ready.

    A request stays when its entries could not all be embedded, and the next job tries it again.
    """
    ready = last_id = 0
    while (request := next_waiting_rebuild(session, project_id, after_id=last_id)) is not None:
        last_id = request.id
        result = run_semantic_reindex_for_scope(
            session,
            SemanticReindexScope(
                project_id=request.project_id,
                article_id=request.article_id,
                entity_type="location",
            ),
        )
        if result["embedding"]["status"] in ("failed", "partial", "not_configured"):
            continue
        finish_rebuild(session, request)
        session.commit()
        ready += 1
    return ready


def run_semantic_reindex_for_scope(
    session: Session,
    scope: SemanticReindexScope,
) -> dict[str, Any]:
    """Sync and embed pending semantic documents for one article scope."""
    entity_types: tuple[SemanticBuilderEntityType, ...]
    if scope.entity_type is None:
        entity_types = SUPPORTED_SEMANTIC_BUILDER_ENTITY_TYPES
    else:
        entity_types = (scope.entity_type,)

    sync_result = sync_semantic_documents_for_article(
        session,
        project_id=scope.project_id,
        article_id=scope.article_id,
        entity_types=entity_types,
    )
    session.commit()

    embedding_summary = embed_pending_semantic_documents(
        session,
        project_id=scope.project_id,
        article_id=scope.article_id,
        entity_types=entity_types,
        may_commit=True,
    )
    session.commit()

    return {
        "project_id": scope.project_id,
        "article_id": scope.article_id,
        "entity_type": scope.entity_type,
        "sync": [summary.as_dict() for summary in sync_result.summaries],
        "embedding": embedding_summary.as_dict(),
    }
