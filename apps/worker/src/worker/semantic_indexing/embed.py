"""Embed pending semantic documents during Backfield Output (worker-local)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from backfield_ai.embeddings import EmbeddingConfigurationError, embed_texts_for_model_config
from backfield_ai.model_resolve import resolve_semantic_embedding_model_config_id
from backfield_entities.geo.place_write_lock import hold_place_writes_for_project
from backfield_entities.ingest.semantic_indexing.db_output import (
    semantic_entity_types_for_consolidated_domains,
)
from backfield_entities.ingest.semantic_indexing.embedding import (
    apply_embedding_batch_outcomes,
    collect_pending_semantic_documents,
    plan_embedding_batches,
)
from backfield_entities.ingest.semantic_indexing.embedding_contract import (
    EmbeddingBatchPlan,
    EmbeddingRunSummary,
    EmbeddingVectorOutcome,
)
from sqlmodel import Session

logger = logging.getLogger(__name__)

#: How often a job starts again for documents whose text changed while the provider answered.
_MAX_ROUNDS = 3
_DOCUMENTS_FAILED = "One or more semantic documents failed to embed."


@dataclass(frozen=True)
class _AnsweredBatch:
    outcomes: list[EmbeddingVectorOutcome]
    embedding_model: str
    #: Why the whole batch failed, or None.
    error: str | None


def embed_pending_semantic_documents(
    session: Session,
    *,
    project_id: int,
    article_id: int,
    entity_types: tuple[str, ...],
    may_commit: bool = False,
) -> EmbeddingRunSummary:
    """Batch-embed pending semantic documents for one article scope.

    A document whose text changed while the provider answered stays pending. With ``may_commit``
    the job starts again for it. That commits the caller's transaction, so set it only when
    nothing else is in the transaction.
    """
    pending = collect_pending_semantic_documents(
        session,
        project_id=project_id,
        article_id=article_id,
        entity_types=entity_types,
    )
    if not pending:
        return EmbeddingRunSummary(status="skipped", pending=0)

    try:
        model_config_id = resolve_semantic_embedding_model_config_id(session, project_id)
    except EmbeddingConfigurationError as exc:
        logger.warning(
            "Semantic embedding skipped for project_id=%s article_id=%s: %s",
            project_id,
            article_id,
            exc,
        )
        return EmbeddingRunSummary(
            status="not_configured",
            pending=len(pending),
            error=str(exc),
        )

    batches = plan_embedding_batches(pending)
    summary = EmbeddingRunSummary(
        status="succeeded",
        model_config_id=model_config_id,
        pending=len(pending),
        batches=len(batches),
    )

    still_changing = False
    done: set[tuple[str, int]] = set()
    for round_number in range(1, _MAX_ROUNDS + 1):
        skipped = _embed_batches(
            session, batches, summary, project_id=project_id, article_id=article_id
        )
        if not skipped or not may_commit:
            break
        # The text of a document changed while the provider worked, or an undo deleted the document
        # and another job wrote a new one. Everything that waits now is taken, but not the ones
        # that failed in this job.
        done |= {
            (d.entity_type, d.document_id) for batch in batches for d in batch.documents
        } - skipped
        waiting = [
            document
            for document in collect_pending_semantic_documents(
                session, project_id=project_id, article_id=article_id, entity_types=entity_types
            )
            if (document.entity_type, document.document_id) not in done
        ]
        if not waiting:
            break
        if round_number == _MAX_ROUNDS:
            still_changing = True
            break
        # The next round calls the provider again, so it must not hold the place write lock.
        session.commit()
        batches = plan_embedding_batches(waiting)
        summary.batches += len(batches)

    if summary.failed and summary.indexed:
        summary.status = "partial"
    elif summary.failed and not summary.indexed:
        summary.status = "failed"
    elif summary.indexed:
        summary.status = "succeeded"
    else:
        summary.status = "skipped"
    if still_changing and summary.status != "failed":
        summary.status, summary.error = "partial", "The text of a document changed again."

    return summary


def _embed_batches(
    session: Session,
    batches: list[EmbeddingBatchPlan],
    summary: EmbeddingRunSummary,
    *,
    project_id: int,
    article_id: int,
) -> set[tuple[str, int]]:
    """Ask the provider for every batch, and then save the answers in one short step.

    Returns the documents whose answer was not saved.

    The writes hold the place write lock, and no other story can be saved while it is held.
    """
    model_config_id = str(summary.model_config_id)
    answered: list[_AnsweredBatch] = []
    for batch in batches:
        try:
            # Pass the caller's session so auth does not open a nested QueuePool
            # checkout while this Session still holds the worker's pooled connection.
            result = embed_texts_for_model_config(
                session,
                project_id=project_id,
                model_config_id=model_config_id,
                texts=batch.texts(),
            )
        except EmbeddingConfigurationError as exc:
            logger.warning(
                "Semantic embedding batch failed for project_id=%s article_id=%s: %s",
                project_id,
                article_id,
                exc,
                exc_info=True,
            )
            outcomes = [
                EmbeddingVectorOutcome(
                    document=doc, vector=None, error_class=type(exc).__name__
                )
                for doc in batch.documents
            ]
            answered.append(_AnsweredBatch(outcomes, model_config_id, error=str(exc)))
            continue

        if summary.embedding_model is None:
            summary.embedding_model = result.litellm_model
        if summary.embedding_dimensions is None and result.dimensions is not None:
            summary.embedding_dimensions = result.dimensions

        # Rows and the run summary are stored, so they get the error class, not provider text.
        batch_error_class = result.batch_error_class
        outcomes = [
            EmbeddingVectorOutcome(
                document=batch.documents[i],
                vector=item.vector,
                error_class=item.error_class or batch_error_class,
            )
            for i, item in enumerate(result.items)
        ]
        error = None
        if result.batch_error:
            error = (
                f"The embedding call failed ({batch_error_class})."
                if batch_error_class
                else _DOCUMENTS_FAILED
            )
        answered.append(_AnsweredBatch(outcomes, result.litellm_model, error=error))

    if any(d.entity_type == "location" for batch in batches for d in batch.documents):
        hold_place_writes_for_project(session, project_id)
    skipped: set[tuple[str, int]] = set()
    for batch_answer in answered:
        apply_summary = apply_embedding_batch_outcomes(
            session,
            outcomes=batch_answer.outcomes,
            embedding_model=batch_answer.embedding_model,
        )
        summary.indexed += apply_summary.indexed
        summary.failed += apply_summary.failed
        summary.skipped += apply_summary.skipped
        if batch_answer.error or apply_summary.failed:
            summary.status = "partial" if summary.indexed else "failed"
            summary.error = batch_answer.error or _DOCUMENTS_FAILED
        skipped |= {(d.entity_type, d.document_id) for d in apply_summary.skipped_documents}
    return skipped


def embed_pending_semantic_documents_for_db_output(
    session: Session,
    *,
    project_id: int,
    article_id: int,
    consolidated_domain_keys: tuple[str, ...],
    may_commit: bool = False,
) -> EmbeddingRunSummary:
    """Batch-embed pending semantic documents after Backfield Output."""
    entity_types = semantic_entity_types_for_consolidated_domains(consolidated_domain_keys)
    return embed_pending_semantic_documents(
        session,
        project_id=project_id,
        article_id=article_id,
        entity_types=entity_types,
        may_commit=may_commit,
    )
