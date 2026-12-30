"""Re-embed a project's stored text with the project's current embedding model.

Three kinds of rows hold vectors: article embeddings, image embeddings, and the person,
location, and organization semantic documents. Each row records the identity of its vector
(``embedding_model`` plus the real length of the stored vector), and readers compare only
vectors with the query's identity. After a project changes its embedding model or output size,
its old rows drop out of search until they are re-embedded.

This module finds the rows whose identity is not current, embeds the text that is stored on
each row (the same text the pipeline embedded), and replaces the vector and its identity. It
does not depend on the AI package: the caller passes the target identity and an embed callable.

Identity, per kind, matches what each reader compares:

- Semantic documents store the LiteLLM route in ``embedding_model``.
- Article and image rows store the provider model id, and article search also requires the
  model configuration id to be empty or equal to the current one.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from backfield_db import (
    SubstrateArticle,
    SubstrateArticleEmbedding,
    SubstrateImage,
    SubstrateImageEmbedding,
    SubstrateLocationSemanticDocument,
    SubstrateOrganizationSemanticDocument,
    SubstratePersonSemanticDocument,
)
from backfield_db.semantic_indexing import (
    SEMANTIC_EMBEDDING_STATUS_FAILED,
    SEMANTIC_EMBEDDING_STATUS_READY,
)
from sqlalchemy import and_, func, not_, or_, update
from sqlmodel import Session, col, select

from backfield_entities.geo.place_write_lock import hold_place_writes_for_project

REEMBED_BATCH_SIZE_ENV = "BACKFIELD_REEMBED_BATCH_SIZE"
REEMBED_MAX_TEXTS_PER_MINUTE_ENV = "BACKFIELD_REEMBED_MAX_TEXTS_PER_MINUTE"
DEFAULT_REEMBED_BATCH_SIZE = 16
# Amazon Nova Multimodal Embeddings allows 2,000 on-demand requests per minute per account and
# region, and LiteLLM sends one request per text to Bedrock. The worker shares that quota, so
# the default leaves it most of the headroom.
DEFAULT_REEMBED_MAX_TEXTS_PER_MINUTE = 500
# Semantic documents with these statuses hold a vector the command may replace. A failed row
# keeps its last vector; re-embedding it makes it ready, as a worker retry would. Pending rows
# are in flight in the worker and are left to it.
_REEMBED_SEMANTIC_STATUSES = (SEMANTIC_EMBEDDING_STATUS_READY, SEMANTIC_EMBEDDING_STATUS_FAILED)
# Rough input-token estimate for the dry run: about four characters per token.
CHARS_PER_ESTIMATED_TOKEN = 4
_MAX_REPORTED_ERROR_CHARS = 500

ReembedKind = Literal["article", "image", "semantic"]


@dataclass(frozen=True)
class ReembedTarget:
    """The project's current embedding identity."""

    # LiteLLM route, as semantic documents store it (for example ``bedrock/amazon.nova-...``).
    route: str
    # Provider model id, as article and image rows store it (the route without its provider).
    provider_model_id: str
    model_config_id: str
    # Length of the vectors the model returns now. ``None`` means the model default, not yet
    # known: a dry run can still report, but a write run needs the length.
    dimensions: int | None


@dataclass(frozen=True)
class ReembedLimits:
    batch_size: int = DEFAULT_REEMBED_BATCH_SIZE
    max_texts_per_minute: int = DEFAULT_REEMBED_MAX_TEXTS_PER_MINUTE

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch size must be positive")
        if self.max_texts_per_minute <= 0:
            raise ValueError("max texts per minute must be positive")
        # Calls are spaced by their size, so any minute sees at most the rate plus one batch.
        # A batch larger than the rate would let one call burst past it.
        if self.batch_size > self.max_texts_per_minute:
            raise ValueError("batch size must not exceed max texts per minute")


@dataclass(frozen=True)
class EmbedBatchOutcome:
    """What one embed call returned, in input order.

    ``error`` is set when the whole call failed. ``vectors[i]`` is ``None`` when text ``i`` got
    no vector; ``item_errors[i]`` then says why, when the provider said.
    """

    vectors: list[list[float] | None]
    error: str | None = None
    item_errors: list[str | None] | None = None
    prompt_tokens: int | None = None


EmbedBatch = Callable[[list[str]], EmbedBatchOutcome]


@dataclass(frozen=True)
class _TableSpec:
    name: str
    kind: ReembedKind
    model: Any
    text_attr: str


TABLE_SPECS: tuple[_TableSpec, ...] = (
    _TableSpec("article_embeddings", "article", SubstrateArticleEmbedding, "embedded_text"),
    _TableSpec("image_embeddings", "image", SubstrateImageEmbedding, "generated_text"),
    _TableSpec(
        "person_semantic_documents", "semantic", SubstratePersonSemanticDocument, "search_text"
    ),
    _TableSpec(
        "location_semantic_documents",
        "semantic",
        SubstrateLocationSemanticDocument,
        "search_text",
    ),
    _TableSpec(
        "organization_semantic_documents",
        "semantic",
        SubstrateOrganizationSemanticDocument,
        "search_text",
    ),
)


@dataclass
class ReembedFailure:
    table: str
    row_id: int
    error: str


@dataclass
class ReembedTableReport:
    table: str
    rows: int = 0
    already_current: int = 0
    to_reembed: int = 0
    reembedded: int = 0
    failed: int = 0
    # Rows whose text or state changed between the read and the write (left for the pipeline).
    changed_during_run: int = 0
    input_tokens: int | None = None


@dataclass
class ReembedReport:
    project_id: int
    target: ReembedTarget
    limits: ReembedLimits
    tables: list[ReembedTableReport] = field(default_factory=list)
    failures: list[ReembedFailure] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    @property
    def reembedded(self) -> int:
        return sum(table.reembedded for table in self.tables)

    @property
    def failed(self) -> int:
        return sum(table.failed for table in self.tables)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "apply",
            "project_id": self.project_id,
            "target": _target_dict(self.target),
            "limits": _limits_dict(self.limits),
            "tables": [vars(table) for table in self.tables],
            "reembedded": self.reembedded,
            "failed": self.failed,
            "failures": [vars(failure) for failure in self.failures],
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


@dataclass
class IdentityCount:
    embedding_model: str | None
    dimensions: int | None
    model_config_id: str | None
    rows: int
    # ``None`` when the target length is not known yet and the model matches.
    current: bool | None


@dataclass
class DryRunTableReport:
    table: str
    rows: int
    by_identity: list[IdentityCount]
    to_reembed: int
    estimated_input_tokens: int
    # Rows of the current model whose length cannot be checked until the target length is known.
    length_unverified: int = 0


@dataclass
class DryRunReport:
    project_id: int
    target: ReembedTarget
    limits: ReembedLimits
    tables: list[DryRunTableReport]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "dry_run",
            "project_id": self.project_id,
            "target": _target_dict(self.target),
            "limits": _limits_dict(self.limits),
            "token_estimate": (
                f"about {CHARS_PER_ESTIMATED_TOKEN} characters per token, "
                "over the stored text of each row to re-embed"
            ),
            "tables": [
                {
                    "table": table.table,
                    "rows": table.rows,
                    "by_identity": [vars(group) for group in table.by_identity],
                    "to_reembed": table.to_reembed,
                    "estimated_input_tokens": table.estimated_input_tokens,
                    "length_unverified": table.length_unverified,
                }
                for table in self.tables
            ],
            "to_reembed": sum(table.to_reembed for table in self.tables),
            "estimated_input_tokens": sum(table.estimated_input_tokens for table in self.tables),
        }


def _target_dict(target: ReembedTarget) -> dict[str, Any]:
    return {
        "route": target.route,
        "provider_model_id": target.provider_model_id,
        "model_config_id": target.model_config_id,
        "dimensions": target.dimensions,
    }


def _limits_dict(limits: ReembedLimits) -> dict[str, int]:
    return {
        "batch_size": limits.batch_size,
        "max_texts_per_minute": limits.max_texts_per_minute,
    }


def _positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def reembed_limits_from_env(
    *,
    batch_size: int | None = None,
    max_texts_per_minute: int | None = None,
) -> ReembedLimits:
    """Limits from the environment; an explicit argument wins over its variable."""
    return ReembedLimits(
        batch_size=(
            batch_size
            if batch_size is not None
            else _positive_int_env(REEMBED_BATCH_SIZE_ENV, DEFAULT_REEMBED_BATCH_SIZE)
        ),
        max_texts_per_minute=(
            max_texts_per_minute
            if max_texts_per_minute is not None
            else _positive_int_env(
                REEMBED_MAX_TEXTS_PER_MINUTE_ENV, DEFAULT_REEMBED_MAX_TEXTS_PER_MINUTE
            )
        ),
    )


# --- Queries ------------------------------------------------------------------------------


def _is_postgres(session: Session) -> bool:
    return session.get_bind().dialect.name == "postgresql"


def _stored_length(session: Session, spec: _TableSpec) -> Any:
    """SQL expression for the real length of the stored vector."""
    if _is_postgres(session):
        return func.vector_dims(spec.model.embedding)
    # Elsewhere (SQLite in tests) the vector is stored as JSON text.
    return func.json_array_length(spec.model.embedding)


def _scoped(stmt: Any, spec: _TableSpec, project_id: int) -> Any:
    """Limit ``stmt`` to the project's rows that hold a vector the readers can return."""
    model = spec.model
    stmt = stmt.where(col(model.embedding).isnot(None))
    if spec.kind == "article":
        return stmt.join(SubstrateArticle, col(SubstrateArticle.id) == col(model.article_id)).where(
            SubstrateArticle.project_id == project_id
        )
    if spec.kind == "image":
        return (
            stmt.join(SubstrateImage, col(SubstrateImage.id) == col(model.substrate_image_id))
            .join(SubstrateArticle, col(SubstrateArticle.id) == col(SubstrateImage.article_id))
            .where(SubstrateArticle.project_id == project_id)
        )
    # Semantic documents: active rows that are ready, or failed with a kept vector. Inactive
    # rows are superseded and never read; pending rows are in flight in the worker.
    return stmt.where(
        model.project_id == project_id,
        col(model.active).is_(True),
        col(model.embedding_status).in_(_REEMBED_SEMANTIC_STATUSES),
    )


def _stored_model_value(spec: _TableSpec, target: ReembedTarget) -> str:
    return target.route if spec.kind == "semantic" else target.provider_model_id


def _model_matches(spec: _TableSpec, target: ReembedTarget) -> Any:
    clauses = [func.coalesce(spec.model.embedding_model, "") == _stored_model_value(spec, target)]
    if spec.kind != "semantic":
        config_col = col(spec.model.embedding_ai_model_config_id)
        clauses.append(or_(config_col.is_(None), config_col == target.model_config_id))
    return and_(*clauses)


def _current_identity(session: Session, spec: _TableSpec, target: ReembedTarget) -> Any:
    if target.dimensions is None:
        raise ValueError("the target vector length must be known to compare identities")
    return and_(
        _model_matches(spec, target),
        _stored_length(session, spec) == int(target.dimensions),
    )


def _count(session: Session, spec: _TableSpec, project_id: int, *where: Any) -> int:
    stmt = _scoped(select(func.count()).select_from(spec.model), spec, project_id)
    if where:
        stmt = stmt.where(*where)
    return int(session.exec(stmt).one())


def _estimated_tokens(session: Session, spec: _TableSpec, project_id: int, *where: Any) -> int:
    text_col = getattr(spec.model, spec.text_attr)
    per_row = (func.length(text_col) + (CHARS_PER_ESTIMATED_TOKEN - 1)) // CHARS_PER_ESTIMATED_TOKEN
    stmt = _scoped(
        select(func.coalesce(func.sum(per_row), 0)).select_from(spec.model), spec, project_id
    )
    if where:
        stmt = stmt.where(*where)
    return int(session.exec(stmt).one())


# --- Dry run ------------------------------------------------------------------------------


def _identity_groups(
    session: Session, spec: _TableSpec, project_id: int, target: ReembedTarget
) -> list[IdentityCount]:
    model = spec.model
    length = _stored_length(session, spec)
    config_col = col(model.embedding_ai_model_config_id) if spec.kind != "semantic" else None
    columns: list[Any] = [model.embedding_model, length]
    if config_col is not None:
        columns.append(config_col)
    stmt = _scoped(select(*columns, func.count()).select_from(model), spec, project_id)
    stmt = stmt.group_by(*columns).order_by(*columns)
    groups: list[IdentityCount] = []
    for row in session.exec(stmt).all():
        stored_model = row[0]
        dimensions = int(row[1]) if row[1] is not None else None
        config_id = row[2] if config_col is not None else None
        model_ok = (stored_model or "") == _stored_model_value(spec, target) and (
            config_id is None or config_id == target.model_config_id
        )
        current: bool | None
        if not model_ok:
            current = False
        elif target.dimensions is None:
            current = None
        else:
            current = dimensions == int(target.dimensions)
        groups.append(
            IdentityCount(
                embedding_model=stored_model,
                dimensions=dimensions,
                model_config_id=config_id,
                rows=int(row[-1]),
                current=current,
            )
        )
    return groups


def dry_run_reembed(
    session: Session,
    *,
    project_id: int,
    target: ReembedTarget,
    limits: ReembedLimits,
) -> DryRunReport:
    """Report, per table, the rows by embedding identity and the work a run would do.

    Reads only. With an unknown target length, rows of the current model are reported as
    ``length_unverified``: they are re-embedded only when their length differs from the model
    default, which a write run learns with one short call.
    """
    tables: list[DryRunTableReport] = []
    for spec in TABLE_SPECS:
        groups = _identity_groups(session, spec, project_id, target)
        if target.dimensions is None:
            needs = not_(_model_matches(spec, target))
        else:
            needs = not_(_current_identity(session, spec, target))
        tables.append(
            DryRunTableReport(
                table=spec.name,
                rows=sum(group.rows for group in groups),
                by_identity=groups,
                to_reembed=sum(group.rows for group in groups if group.current is False),
                estimated_input_tokens=_estimated_tokens(session, spec, project_id, needs),
                length_unverified=sum(group.rows for group in groups if group.current is None),
            )
        )
    return DryRunReport(project_id=project_id, target=target, limits=limits, tables=tables)


# --- Write run ----------------------------------------------------------------------------


class _TextRatePacer:
    """Space embed calls so the run sends at most ``max_texts_per_minute`` texts on average."""

    def __init__(
        self,
        max_texts_per_minute: int,
        *,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> None:
        self._seconds_per_text = 60.0 / float(max_texts_per_minute)
        self._clock = clock
        self._sleep = sleep
        self._next_start: float | None = None

    def wait_for(self, text_count: int) -> None:
        now = self._clock()
        if self._next_start is not None and now < self._next_start:
            self._sleep(self._next_start - now)
            now = self._next_start
        self._next_start = now + text_count * self._seconds_per_text


@dataclass(frozen=True)
class _PendingRow:
    row_id: int
    text: str
    # The identity read with the row. The write applies only while the row still has it.
    observed_model: str
    observed_length: int | None
    # Article and image rows only: the model configuration id read with the row.
    observed_config_id: str | None = None


@dataclass(frozen=True)
class _RowResult:
    row: _PendingRow
    vector: list[float] | None
    error: str | None


def _short_error(message: str | None) -> str:
    text = (message or "Embedding failed.").strip() or "Embedding failed."
    return text[:_MAX_REPORTED_ERROR_CHARS]


def _call_embed(
    embed: EmbedBatch, texts: list[str], pacer: _TextRatePacer
) -> tuple[EmbedBatchOutcome, int | None]:
    pacer.wait_for(len(texts))
    try:
        outcome = embed(texts)
    except Exception as exc:  # One failed call must not stop the run.
        return EmbedBatchOutcome(vectors=[None] * len(texts), error=_short_error(str(exc))), None
    if len(outcome.vectors) != len(texts) and outcome.error is None:
        outcome = EmbedBatchOutcome(
            vectors=[None] * len(texts),
            error=f"The model returned {len(outcome.vectors)} vectors for {len(texts)} texts.",
            prompt_tokens=outcome.prompt_tokens,
        )
    return outcome, outcome.prompt_tokens


def _results_from_outcome(
    rows: list[_PendingRow], outcome: EmbedBatchOutcome, expected_length: int
) -> list[_RowResult]:
    results: list[_RowResult] = []
    for index, row in enumerate(rows):
        vector = outcome.vectors[index] if index < len(outcome.vectors) else None
        if outcome.error is not None or vector is None:
            item_error = None
            if outcome.item_errors is not None and index < len(outcome.item_errors):
                item_error = outcome.item_errors[index]
            results.append(_RowResult(row, None, _short_error(outcome.error or item_error)))
        elif len(vector) != expected_length:
            # Writing it would leave the row at another identity, and every run would redo it.
            message = f"The model returned {len(vector)} values; expected {expected_length}."
            results.append(_RowResult(row, None, message))
        else:
            results.append(_RowResult(row, list(vector), None))
    return results


def _embed_rows(
    rows: list[_PendingRow],
    *,
    embed: EmbedBatch,
    pacer: _TextRatePacer,
    expected_length: int,
) -> tuple[list[_RowResult], int | None]:
    """Embed ``rows``. When a whole batch fails, retry its rows one at a time.

    Some providers (Bedrock through LiteLLM) fail the whole call for one bad text, so the retry
    keeps one bad row from failing its neighbors.
    """
    outcome, tokens = _call_embed(embed, [row.text for row in rows], pacer)
    if outcome.error is None or len(rows) == 1:
        return _results_from_outcome(rows, outcome, expected_length), tokens
    results: list[_RowResult] = []
    for row in rows:
        single, single_tokens = _call_embed(embed, [row.text], pacer)
        results.extend(_results_from_outcome([row], single, expected_length))
        if single_tokens is not None:
            tokens = (tokens or 0) + single_tokens
    return results, tokens


def _read_batch(
    session: Session,
    spec: _TableSpec,
    *,
    project_id: int,
    target: ReembedTarget,
    after_id: int,
    limit: int,
) -> list[_PendingRow]:
    model = spec.model
    text_col = getattr(model, spec.text_attr)
    length = _stored_length(session, spec)
    columns: list[Any] = [model.id, text_col, func.coalesce(model.embedding_model, ""), length]
    if spec.kind != "semantic":
        columns.append(model.embedding_ai_model_config_id)
    stmt = _scoped(select(*columns).select_from(model), spec, project_id).where(
        not_(_current_identity(session, spec, target)),
        col(model.id) > after_id,
    )
    stmt = stmt.order_by(col(model.id)).limit(limit)
    return [
        _PendingRow(
            row_id=int(row[0]),
            text=str(row[1] or ""),
            observed_model=str(row[2]),
            observed_length=int(row[3]) if row[3] is not None else None,
            observed_config_id=row[4] if spec.kind != "semantic" else None,
        )
        for row in session.exec(stmt).all()
    ]


def _vector_value(session: Session, vector: list[float]) -> object:
    if _is_postgres(session):
        return vector
    return json.dumps(vector)


def _write_vector(
    session: Session,
    spec: _TableSpec,
    pending: _PendingRow,
    vector: list[float],
    target: ReembedTarget,
) -> bool:
    """Replace the vector and its identity, with the fields the pipeline's writer sets.

    The update applies only while the row still holds the text that was embedded and the
    identity it was read with (and, for a semantic document, is still active, and ready or
    failed). A row the pipeline changed during the call keeps the pipeline's state, even if the
    project's model changed meanwhile. Returns whether the row was updated.
    """
    model = spec.model
    now = datetime.now(UTC)
    values: dict[str, Any] = {
        "embedding": _vector_value(session, vector),
        "embedding_model": _stored_model_value(spec, target),
        # The stored length is the vector's own length.
        "embedding_dimensions": len(vector),
        "updated_at": now,
    }
    conditions: list[Any] = [
        model.id == pending.row_id,
        getattr(model, spec.text_attr) == pending.text,
        func.coalesce(model.embedding_model, "") == pending.observed_model,
        _stored_length(session, spec) == pending.observed_length,
    ]
    if spec.kind == "semantic":
        values["embedding_status"] = SEMANTIC_EMBEDDING_STATUS_READY
        values["embedding_error"] = None
        values["embedded_at"] = now
        conditions.append(col(model.active).is_(True))
        conditions.append(col(model.embedding_status).in_(_REEMBED_SEMANTIC_STATUSES))
    else:
        values["embedding_ai_model_config_id"] = target.model_config_id
        config_col = col(model.embedding_ai_model_config_id)
        conditions.append(
            config_col.is_(None)
            if pending.observed_config_id is None
            else config_col == pending.observed_config_id
        )
    result = session.exec(update(model).where(*conditions).values(**values))  # type: ignore[call-overload]
    return int(result.rowcount or 0) == 1


def _apply_results(
    session: Session,
    spec: _TableSpec,
    results: list[_RowResult],
    target: ReembedTarget,
    table_report: ReembedTableReport,
    failures: list[ReembedFailure],
) -> None:
    for result in results:
        if result.vector is None:
            # A failed embed leaves its row exactly as it was.
            table_report.failed += 1
            failures.append(
                ReembedFailure(
                    table=spec.name,
                    row_id=result.row.row_id,
                    error=result.error or "Embedding failed.",
                )
            )
        elif _write_vector(session, spec, result.row, result.vector, target):
            table_report.reembedded += 1
        else:
            table_report.changed_during_run += 1


ProgressCallback = Callable[[ReembedTableReport], None]


def run_reembed(
    session_factory: Callable[[], Session],
    *,
    project_id: int,
    target: ReembedTarget,
    embed: EmbedBatch,
    limits: ReembedLimits,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    on_progress: ProgressCallback | None = None,
) -> ReembedReport:
    """Re-embed every row of the project whose identity is not ``target``.

    Each batch is read, embedded with no database session open, written, and committed, so a
    run that stops part way keeps every finished batch, and the next run starts from the rows
    that still have another identity. A row whose embed call fails is left unchanged and
    reported; the run goes on.
    """
    if target.dimensions is None:
        raise ValueError("the target vector length must be known before a write run")
    expected_length = int(target.dimensions)
    started = clock()
    pacer = _TextRatePacer(limits.max_texts_per_minute, clock=clock, sleep=sleep)
    report = ReembedReport(project_id=project_id, target=target, limits=limits)

    for spec in TABLE_SPECS:
        table_report = ReembedTableReport(table=spec.name)
        report.tables.append(table_report)
        with session_factory() as session:
            table_report.rows = _count(session, spec, project_id)
            table_report.to_reembed = _count(
                session, spec, project_id, not_(_current_identity(session, spec, target))
            )
        table_report.already_current = table_report.rows - table_report.to_reembed

        after_id = 0
        while True:
            with session_factory() as session:
                rows = _read_batch(
                    session,
                    spec,
                    project_id=project_id,
                    target=target,
                    after_id=after_id,
                    limit=limits.batch_size,
                )
            if not rows:
                break
            # Move past failed rows too, so one bad row is tried once per run.
            after_id = rows[-1].row_id
            results, tokens = _embed_rows(
                rows, embed=embed, pacer=pacer, expected_length=expected_length
            )
            if tokens is not None:
                table_report.input_tokens = (table_report.input_tokens or 0) + tokens
            with session_factory() as session:
                if spec.model is SubstrateLocationSemanticDocument:
                    hold_place_writes_for_project(session, project_id)
                _apply_results(session, spec, results, target, table_report, report.failures)
                session.commit()
            if on_progress is not None:
                on_progress(table_report)

    report.elapsed_seconds = clock() - started
    return report
