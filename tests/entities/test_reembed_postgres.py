"""PostgreSQL coverage for the re-embed command's queries and writes.

On PostgreSQL the real vector length comes from ``vector_dims`` and the vector is written as a
pgvector value, so these paths need a real database. Each test runs inside one outer
transaction that is rolled back; the run's own commits become savepoints.

These tests need ``BACKFIELD_DATABASE_URL_DIRECT`` pointing at a migrated PostgreSQL with
pgvector.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from uuid import uuid4

import pytest
from backfield_db import (
    BackfieldOrganization,
    BackfieldProject,
    SubstrateArticle,
    SubstrateArticleEmbedding,
    SubstrateImage,
    SubstrateImageEmbedding,
)
from backfield_entities.ingest.reembed import (
    EmbedBatchOutcome,
    ReembedLimits,
    ReembedTarget,
    dry_run_reembed,
    run_reembed,
)
from sqlalchemy import func
from sqlalchemy.engine import Connection
from sqlmodel import Session, col, select

from tests.project_helpers import (
    dispose_test_engines,  # noqa: F401 (autouse fixture)
    make_test_engine,
    project_ownership_fields,
)

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

pytestmark = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

MODEL_ID = "amazon.nova-2-multimodal-embeddings-v1:0"
TARGET = ReembedTarget(
    route=f"bedrock/{MODEL_ID}",
    provider_model_id=MODEL_ID,
    model_config_id="cfg-reembed-test",
    dimensions=3,
)


@pytest.fixture
def connection() -> Iterator[Connection]:
    engine = make_test_engine(_DATABASE_URL)
    with engine.connect() as conn:
        outer = conn.begin()
        try:
            yield conn
        finally:
            outer.rollback()


def _session(connection: Connection) -> Session:
    return Session(bind=connection, join_transaction_mode="create_savepoint")


def _seed(session: Session) -> int:
    suffix = uuid4().hex[:8]
    org = BackfieldOrganization(name="Reembed", slug=f"org-reembed-{suffix}")
    session.add(org)
    session.flush()
    project = BackfieldProject(
        **project_ownership_fields(session, int(org.id)),
        organization_id=int(org.id),
        name="Reembed",
        slug=f"proj-reembed-{suffix}",
    )
    session.add(project)
    session.flush()
    for text, vector in (("Old text", [0.6, 0.8]), ("Current text", [1.0, 0.0, 0.0])):
        article = SubstrateArticle(project_id=int(project.id), headline=text, text=text)
        session.add(article)
        session.flush()
        session.add(
            SubstrateArticleEmbedding(
                article_id=int(article.id),
                embedded_text=text,
                embedding_model=MODEL_ID,
                embedding_dimensions=len(vector),
                embedding_ai_model_config_id=TARGET.model_config_id,
                embedding=vector,
            )
        )
        image = SubstrateImage(
            article_id=int(article.id), image_id=f"img-{text}", url="https://example.org/a.jpg"
        )
        session.add(image)
        session.flush()
        session.add(
            SubstrateImageEmbedding(
                substrate_image_id=int(image.id),
                generated_text=f"Image of {text}",
                embedding_model=MODEL_ID,
                embedding_dimensions=len(vector),
                embedding_ai_model_config_id=TARGET.model_config_id,
                embedding=vector,
            )
        )
    session.commit()
    return int(project.id)


def test_reembed_on_postgres_compares_real_lengths_and_writes_vectors(
    connection: Connection,
) -> None:
    with _session(connection) as session:
        project_id = _seed(session)
        dry = dry_run_reembed(session, project_id=project_id, target=TARGET, limits=ReembedLimits())
    articles = next(t for t in dry.tables if t.table == "article_embeddings")
    assert {(g.dimensions, g.rows, g.current) for g in articles.by_identity} == {
        (2, 1, False),
        (3, 1, True),
    }
    assert articles.estimated_input_tokens == 2  # "Old text": 8 characters

    sent: list[str] = []

    def embed(texts: list[str]) -> EmbedBatchOutcome:
        sent.extend(texts)
        return EmbedBatchOutcome(vectors=[[0.0, 0.6, 0.8] for _ in texts])

    report = run_reembed(
        lambda: _session(connection),
        project_id=project_id,
        target=TARGET,
        embed=embed,
        limits=ReembedLimits(),
        sleep=lambda _seconds: None,
    )

    assert sent == ["Old text", "Image of Old text"]
    assert report.reembedded == 2
    with _session(connection) as session:
        lengths = session.exec(
            select(func.vector_dims(SubstrateArticleEmbedding.embedding))
            .join(
                SubstrateArticle,
                col(SubstrateArticle.id) == col(SubstrateArticleEmbedding.article_id),
            )
            .where(SubstrateArticle.project_id == project_id)
        ).all()
    assert sorted(lengths) == [3, 3]

    again: list[str] = []
    second = run_reembed(
        lambda: _session(connection),
        project_id=project_id,
        target=TARGET,
        embed=lambda texts: again.extend(texts) or EmbedBatchOutcome(vectors=[]),
        limits=ReembedLimits(),
        sleep=lambda _seconds: None,
    )
    assert again == []
    assert second.reembedded == 0
