"""Re-embed a project's stored text with the project's current embedding model."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from backfield_ai.embeddings import (
    EMBEDDING_CONNECTION_TEST_TEXT,
    EmbeddingConfigurationError,
    EmbeddingModelAuth,
    _provider_fields,
    embed_texts_sync,
    resolve_embedding_auth_for_model_config,
)
from backfield_ai.model_resolve import resolve_semantic_embedding_model_config_id
from backfield_ai.tracking_context import (
    LlmAttemptTrackingContext,
    attach_llm_tracking_context,
    reset_llm_tracking_context,
)
from backfield_db import BackfieldProject
from backfield_db.session import get_engine
from backfield_entities.ingest.reembed import (
    REEMBED_BATCH_SIZE_ENV,
    REEMBED_MAX_TEXTS_PER_MINUTE_ENV,
    EmbedBatchOutcome,
    ReembedTableReport,
    ReembedTarget,
    dry_run_reembed,
    reembed_limits_from_env,
    run_reembed,
)
from sqlmodel import Session


def register_subcommand(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "reembed",
        help="Re-embed a project's stored text with its current embedding model",
        description=(
            "Re-embed the article embeddings, image embeddings, and semantic documents of one "
            "project whose embedding model or length differs from the project's current "
            "embedding model. Rows that already match are skipped, so a stopped run can be "
            "started again."
        ),
    )
    parser.add_argument("--project-id", type=int, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write nothing; report rows by embedding identity and the estimated input tokens",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Texts per embed call (default: {REEMBED_BATCH_SIZE_ENV} or 16)",
    )
    parser.add_argument(
        "--max-texts-per-minute",
        type=int,
        default=None,
        help=f"Average texts sent per minute (default: {REEMBED_MAX_TEXTS_PER_MINUTE_ENV} or 500)",
    )
    parser.set_defaults(handler=run)


def _resolve_auth(session: Session, project_id: int) -> tuple[EmbeddingModelAuth, int]:
    project = session.get(BackfieldProject, project_id)
    if project is None:
        raise ValueError(f"project {project_id} not found")
    model_config_id = resolve_semantic_embedding_model_config_id(session, project_id)
    auth = resolve_embedding_auth_for_model_config(
        session, project_id=project_id, model_config_id=model_config_id
    )
    return auth, int(project.organization_id)


def _embed_with(auth: EmbeddingModelAuth, texts: list[str]) -> EmbedBatchOutcome:
    call_kwargs: dict[str, Any] = {
        "litellm_model": auth.litellm_model,
        "texts": texts,
        "api_key": auth.api_key,
        "api_base": auth.api_base,
        "model_config_id": auth.model_config_id,
    }
    if auth.dimensions is not None:
        call_kwargs["dimensions"] = auth.dimensions
    result = embed_texts_sync(**call_kwargs)
    return EmbedBatchOutcome(
        vectors=[item.vector for item in result.items],
        error=result.batch_error,
        item_errors=[item.error_message for item in result.items],
        prompt_tokens=result.prompt_tokens,
    )


def _target_length(auth: EmbeddingModelAuth) -> int:
    """The configured output size, or the model default learned from one short call."""
    if auth.dimensions is not None:
        return int(auth.dimensions)
    probe = _embed_with(auth, [EMBEDDING_CONNECTION_TEST_TEXT])
    vector = probe.vectors[0] if probe.vectors else None
    if probe.error or vector is None:
        raise EmbeddingConfigurationError(
            f"Could not learn the model's vector length: {probe.error or 'no vector returned'}"
        )
    return len(vector)


def _print_progress(table: ReembedTableReport) -> None:
    print(
        f"{table.table}: {table.reembedded + table.failed + table.changed_during_run}"
        f"/{table.to_reembed} done ({table.failed} failed)",
        file=sys.stderr,
        flush=True,
    )


def run(args: argparse.Namespace) -> int:
    project_id = int(args.project_id)
    try:
        limits = reembed_limits_from_env(
            batch_size=args.batch_size, max_texts_per_minute=args.max_texts_per_minute
        )
        with Session(get_engine()) as session:
            auth, organization_id = _resolve_auth(session, project_id)
    except (ValueError, EmbeddingConfigurationError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}))
        return 2

    token = attach_llm_tracking_context(
        LlmAttemptTrackingContext(
            project_id=project_id, run_id=None, organization_id=organization_id
        )
    )
    try:
        target = ReembedTarget(
            route=auth.litellm_model,
            provider_model_id=_provider_fields(auth.litellm_model)[1],
            model_config_id=auth.model_config_id,
            dimensions=auth.dimensions,
        )
        if args.dry_run:
            with Session(get_engine()) as session:
                dry_report = dry_run_reembed(
                    session, project_id=project_id, target=target, limits=limits
                )
            print(json.dumps(dry_report.to_dict(), indent=2, sort_keys=True))
            return 0

        try:
            target = ReembedTarget(
                route=target.route,
                provider_model_id=target.provider_model_id,
                model_config_id=target.model_config_id,
                dimensions=_target_length(auth),
            )
        except EmbeddingConfigurationError as exc:
            print(json.dumps({"status": "failed", "error": str(exc)}))
            return 2
        report = run_reembed(
            lambda: Session(get_engine()),
            project_id=project_id,
            target=target,
            embed=lambda texts: _embed_with(auth, texts),
            limits=limits,
            on_progress=_print_progress,
        )
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 0 if report.failed == 0 else 1
    finally:
        reset_llm_tracking_context(token)
