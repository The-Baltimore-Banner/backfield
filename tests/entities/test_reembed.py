"""Re-embedding a project's stored text with its current embedding model.

The project here holds rows of two identities: Nova at an old length (2) and Nova at the
current length (3). Rows of another project, a pending document, and an inactive document hold
the old identity too, and must not be touched.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from backfield_db import (
    BackfieldOrganization,
    BackfieldProject,
    SubstrateArticle,
)
from backfield_db.semantic_indexing import SEMANTIC_EMBEDDING_STATUS_READY
from backfield_entities.ingest.article_embedding.persist import (
    persist_article_embedding_after_db_output,
)
from backfield_entities.ingest.image_embedding.persist import (
    persist_image_embeddings_after_db_output,
)
from backfield_entities.ingest.reembed import (
    DEFAULT_REEMBED_BATCH_SIZE,
    DEFAULT_REEMBED_MAX_TEXTS_PER_MINUTE,
    REEMBED_BATCH_SIZE_ENV,
    REEMBED_MAX_TEXTS_PER_MINUTE_ENV,
    EmbedBatchOutcome,
    ReembedLimits,
    ReembedTarget,
    dry_run_reembed,
    reembed_limits_from_env,
    run_reembed,
)
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from tests.entities.test_semantic_mention_search_fixtures import (
    seed_person_semantic_search_rows,
    set_person_semantic_doc_embedding,
)
from tests.project_helpers import project_ownership_fields

NOVA_ROUTE = "bedrock/amazon.nova-2-multimodal-embeddings-v1:0"
NOVA_MODEL_ID = "amazon.nova-2-multimodal-embeddings-v1:0"
CONFIG_ID = "cfg-nova"
OLD_VECTOR = [0.6, 0.8]
TARGET = ReembedTarget(
    route=NOVA_ROUTE,
    provider_model_id=NOVA_MODEL_ID,
    model_config_id=CONFIG_ID,
    dimensions=3,
)
TABLES = (
    "substrate_article_embedding",
    "substrate_image_embedding",
    "substrate_person_semantic_document",
)


class StopRun(BaseException):
    """Stands in for a run that is stopped part way (for example Ctrl-C)."""


class FakeEmbed:
    """Return a 3-value vector per text; record every call."""

    def __init__(
        self,
        *,
        length: int = 3,
        failing_texts: frozenset[str] = frozenset(),
        stop_on_call: int | None = None,
    ) -> None:
        self.length = length
        self.failing_texts = failing_texts
        self.stop_on_call = stop_on_call
        self.calls: list[list[str]] = []

    def __call__(self, texts: list[str]) -> EmbedBatchOutcome:
        self.calls.append(list(texts))
        if self.stop_on_call is not None and len(self.calls) == self.stop_on_call:
            raise StopRun
        if self.failing_texts & set(texts):
            # Bedrock through LiteLLM fails the whole call for one bad text.
            return EmbedBatchOutcome(vectors=[None] * len(texts), error="ValidationException")
        return EmbedBatchOutcome(
            vectors=[
                [float(len(t)), 1.0, 0.5][: self.length] + [0.0] * (self.length - 3) for t in texts
            ],
            prompt_tokens=len(texts),
        )

    @property
    def texts(self) -> list[str]:
        return [t for call in self.calls for t in call]


def _no_sleep(_seconds: float) -> None:
    return None


@pytest.fixture
def engine() -> Iterator[Engine]:
    eng = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    SQLModel.metadata.create_all(eng)
    yield eng
    eng.dispose()


def _second_project(session: Session) -> int:
    org = BackfieldOrganization(name="Other", slug="org-other-reembed")
    session.add(org)
    session.commit()
    session.refresh(org)
    project = BackfieldProject(
        **project_ownership_fields(session, int(org.id)),
        organization_id=int(org.id),
        name="Other",
        slug="proj-other-reembed",
    )
    session.add(project)
    session.commit()
    session.refresh(project)
    return int(project.id)


def _add_article_embedding(
    session: Session, *, project_id: int, embedded_text: str, vector: list[float]
) -> int:
    article = SubstrateArticle(project_id=project_id, headline=embedded_text, text=embedded_text)
    session.add(article)
    session.commit()
    session.refresh(article)
    result = persist_article_embedding_after_db_output(
        session,
        article_id=int(article.id),
        consolidated={
            "article_embedding": {
                "embedded_text": embedded_text,
                "embedding": vector,
                "embedding_model": NOVA_MODEL_ID,
                "embedding_ai_model_config_id": CONFIG_ID,
            }
        },
        policy="replace",
    )
    assert result["status"] == "succeeded"
    session.commit()
    return int(article.id)


def _add_image_embedding(
    session: Session, *, article_id: int, generated_text: str, vector: list[float]
) -> None:
    result = persist_image_embeddings_after_db_output(
        session,
        article_id=article_id,
        consolidated={
            "image_embeddings": [
                {
                    "id": f"img-{generated_text}",
                    "url": f"https://example.org/{article_id}.jpg",
                    "generated_text": generated_text,
                    "embedding": vector,
                    "embedding_model": NOVA_MODEL_ID,
                    "embedding_ai_model_config_id": CONFIG_ID,
                    "description_model": "vision-model",
                }
            ]
        },
        policy="replace",
    )
    assert result["status"] == "succeeded"
    session.commit()


@pytest.fixture
def seeded(engine: Engine) -> dict[str, Any]:
    """One project with rows of two identities, plus rows the run must leave alone."""
    with Session(engine) as session:
        ids = seed_person_semantic_search_rows(session)
        project_id = ids["project_id"]
        old_article = _add_article_embedding(
            session, project_id=project_id, embedded_text="Old article text", vector=OLD_VECTOR
        )
        _add_article_embedding(
            session,
            project_id=project_id,
            embedded_text="Current article text",
            vector=[1.0, 0.0, 0.0],
        )
        _add_image_embedding(
            session, article_id=old_article, generated_text="Old image text", vector=OLD_VECTOR
        )
        set_person_semantic_doc_embedding(
            session, document_id=ids["ready_doc_id"], vector=OLD_VECTOR, embedding_model=NOVA_ROUTE
        )
        set_person_semantic_doc_embedding(
            session,
            document_id=ids["other_ready_doc_id"],
            vector=[0.0, 1.0, 0.0],
            embedding_model=NOVA_ROUTE,
        )
        # Not ready, or not active: the worker owns these, and readers skip them.
        set_person_semantic_doc_embedding(
            session,
            document_id=ids["inactive_doc_id"],
            vector=OLD_VECTOR,
            embedding_model=NOVA_ROUTE,
        )
        session.commit()
        other_project = _second_project(session)
        _add_article_embedding(
            session,
            project_id=other_project,
            embedded_text="Other project text",
            vector=OLD_VECTOR,
        )
    return {**ids, "other_project_id": other_project}


def _snapshot(engine: Engine) -> dict[str, list[tuple[Any, ...]]]:
    with engine.connect() as conn:
        return {
            table: [tuple(row) for row in conn.execute(text(f"SELECT * FROM {table} ORDER BY id"))]
            for table in TABLES
        }


def _rows(engine: Engine, table: str) -> list[dict[str, Any]]:
    with engine.connect() as conn:
        return [
            dict(row._mapping) for row in conn.execute(text(f"SELECT * FROM {table} ORDER BY id"))
        ]


def _run(engine: Engine, project_id: int, embed: FakeEmbed, *, batch_size: int = 16):
    return run_reembed(
        lambda: Session(engine),
        project_id=project_id,
        target=TARGET,
        embed=embed,
        limits=ReembedLimits(batch_size=batch_size, max_texts_per_minute=6000),
        sleep=_no_sleep,
    )


def _project_article_ids(engine: Engine, project_id: int) -> set[int]:
    with Session(engine) as session:
        return {
            int(article_id)
            for article_id in session.exec(
                select(SubstrateArticle.id).where(SubstrateArticle.project_id == project_id)
            ).all()
        }


def test_full_run_gives_every_row_the_current_identity(
    engine: Engine, seeded: dict[str, Any]
) -> None:
    embed = FakeEmbed()
    report = _run(engine, seeded["project_id"], embed)

    # Only the rows of the old identity reach the model, each with its stored text.
    assert sorted(embed.texts) == ["Mayor quote about crime", "Old article text", "Old image text"]
    assert report.reembedded == 3
    assert report.failed == 0

    project_articles = _project_article_ids(engine, seeded["project_id"])
    for row in _rows(engine, "substrate_article_embedding"):
        if row["article_id"] not in project_articles:
            assert json.loads(row["embedding"]) == OLD_VECTOR  # another project
            continue
        assert row["embedding_model"] == NOVA_MODEL_ID
        assert row["embedding_dimensions"] == 3
        assert len(json.loads(row["embedding"])) == 3
        assert row["embedding_ai_model_config_id"] == CONFIG_ID
    (image,) = _rows(engine, "substrate_image_embedding")
    assert image["embedding_model"] == NOVA_MODEL_ID
    assert len(json.loads(image["embedding"])) == 3
    assert image["embedding_dimensions"] == 3
    assert image["vision_model"] == "vision-model"

    docs = {row["id"]: row for row in _rows(engine, "substrate_person_semantic_document")}
    for doc_id in (seeded["ready_doc_id"], seeded["other_ready_doc_id"]):
        assert docs[doc_id]["embedding_model"] == NOVA_ROUTE
        assert docs[doc_id]["embedding_dimensions"] == 3
        assert len(json.loads(docs[doc_id]["embedding"])) == 3
        assert docs[doc_id]["embedding_status"] == SEMANTIC_EMBEDDING_STATUS_READY
    assert json.loads(docs[seeded["inactive_doc_id"]]["embedding"]) == OLD_VECTOR
    assert docs[seeded["pending_doc_id"]]["embedding"] is None


def test_second_run_after_a_full_run_changes_no_row(engine: Engine, seeded: dict[str, Any]) -> None:
    _run(engine, seeded["project_id"], FakeEmbed())
    before = _snapshot(engine)

    embed = FakeEmbed()
    report = _run(engine, seeded["project_id"], embed)

    assert embed.calls == []
    assert report.reembedded == 0
    assert all(table.to_reembed == 0 for table in report.tables)
    assert _snapshot(engine) == before


def test_a_stopped_run_resumes_without_redoing_finished_rows(
    engine: Engine, seeded: dict[str, Any]
) -> None:
    # One text per call; the second call stops the run after the first batch committed.
    stopped = FakeEmbed(stop_on_call=2)
    with pytest.raises(StopRun):
        _run(engine, seeded["project_id"], stopped, batch_size=1)
    # The stop came during the second call, so only the first row was written.
    assert stopped.calls == [["Old article text"], ["Old image text"]]

    resumed = FakeEmbed()
    report = _run(engine, seeded["project_id"], resumed, batch_size=1)

    assert sorted(resumed.texts) == ["Mayor quote about crime", "Old image text"]
    assert report.reembedded == 2
    final = FakeEmbed()
    _run(engine, seeded["project_id"], final)
    assert final.calls == []


def test_dry_run_writes_nothing_and_reports_identities_and_tokens(
    engine: Engine, seeded: dict[str, Any]
) -> None:
    before = _snapshot(engine)

    with Session(engine) as session:
        report = dry_run_reembed(
            session,
            project_id=seeded["project_id"],
            target=TARGET,
            limits=ReembedLimits(),
        )

    assert _snapshot(engine) == before
    tables = {table.table: table for table in report.tables}
    articles = tables["article_embeddings"]
    assert articles.rows == 2
    assert {(g.dimensions, g.rows, g.current) for g in articles.by_identity} == {
        (2, 1, False),
        (3, 1, True),
    }
    assert articles.to_reembed == 1
    # "Old article text" has 16 characters: 4 tokens at about 4 characters per token.
    assert articles.estimated_input_tokens == 4
    people = tables["person_semantic_documents"]
    assert people.rows == 2  # ready and active only
    assert people.to_reembed == 1
    # "Mayor quote about crime" has 23 characters: 6 tokens, rounded up.
    assert people.estimated_input_tokens == 6
    assert tables["image_embeddings"].to_reembed == 1
    assert tables["location_semantic_documents"].rows == 0
    payload = report.to_dict()
    assert payload["mode"] == "dry_run"
    assert payload["to_reembed"] == 3


def test_dry_run_with_an_unknown_target_length_reports_same_model_rows_as_unverified(
    engine: Engine, seeded: dict[str, Any]
) -> None:
    target = ReembedTarget(
        route=NOVA_ROUTE,
        provider_model_id=NOVA_MODEL_ID,
        model_config_id=CONFIG_ID,
        dimensions=None,
    )
    with Session(engine) as session:
        report = dry_run_reembed(
            session, project_id=seeded["project_id"], target=target, limits=ReembedLimits()
        )

    articles = next(t for t in report.tables if t.table == "article_embeddings")
    assert articles.to_reembed == 0
    assert articles.length_unverified == 2
    with Session(engine) as session, pytest.raises(ValueError):
        run_reembed(
            lambda: session,
            project_id=seeded["project_id"],
            target=target,
            embed=FakeEmbed(),
            limits=ReembedLimits(),
        )


def test_one_failed_embed_call_leaves_its_row_unchanged_and_is_reported(
    engine: Engine, seeded: dict[str, Any]
) -> None:
    before = {row["id"]: row for row in _rows(engine, "substrate_person_semantic_document")}
    embed = FakeEmbed(failing_texts=frozenset({"Mayor quote about crime"}))

    report = _run(engine, seeded["project_id"], embed)

    after = {row["id"]: row for row in _rows(engine, "substrate_person_semantic_document")}
    # Vector, identity, status, error, and timestamps: all as they were.
    assert after[seeded["ready_doc_id"]] == before[seeded["ready_doc_id"]]
    assert report.failed == 1
    (failure,) = report.failures
    assert failure.table == "person_semantic_documents"
    assert failure.row_id == seeded["ready_doc_id"]
    assert "ValidationException" in failure.error
    # The run went on: the article and the image were re-embedded.
    assert report.reembedded == 2


def test_one_bad_text_does_not_fail_its_batch_neighbors(engine: Engine) -> None:
    with Session(engine) as session:
        ids = seed_person_semantic_search_rows(session)
        project_id = ids["project_id"]
        for name in ("first", "bad", "third"):
            _add_article_embedding(
                session, project_id=project_id, embedded_text=name, vector=OLD_VECTOR
            )
    embed = FakeEmbed(failing_texts=frozenset({"bad"}))

    report = _run(engine, project_id, embed)

    articles = next(t for t in report.tables if t.table == "article_embeddings")
    assert articles.reembedded == 2
    assert articles.failed == 1
    # The whole batch failed once, then each row was tried alone.
    assert embed.calls[:4] == [["first", "bad", "third"], ["first"], ["bad"], ["third"]]


def test_a_vector_of_another_length_is_a_failure(engine: Engine, seeded: dict[str, Any]) -> None:
    before = _snapshot(engine)

    report = _run(engine, seeded["project_id"], FakeEmbed(length=2))

    assert report.reembedded == 0
    assert report.failed == 3
    assert "expected 3" in report.failures[0].error
    assert _snapshot(engine) == before


def test_a_row_whose_text_changed_during_the_call_is_left_for_the_pipeline(
    engine: Engine, seeded: dict[str, Any]
) -> None:
    def embed_then_edit(texts: list[str]) -> EmbedBatchOutcome:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE substrate_article_embedding SET embedded_text = 'Edited' "
                    "WHERE embedded_text = 'Old article text'"
                )
            )
        return FakeEmbed()(texts)

    report = run_reembed(
        lambda: Session(engine),
        project_id=seeded["project_id"],
        target=TARGET,
        embed=embed_then_edit,
        limits=ReembedLimits(),
        sleep=_no_sleep,
    )

    articles = next(t for t in report.tables if t.table == "article_embeddings")
    assert articles.changed_during_run == 1
    assert articles.reembedded == 0
    edited = next(
        row
        for row in _rows(engine, "substrate_article_embedding")
        if row["embedded_text"] == "Edited"
    )
    assert json.loads(edited["embedding"]) == OLD_VECTOR


def test_calls_are_spaced_to_the_texts_per_minute_limit(
    engine: Engine, seeded: dict[str, Any]
) -> None:
    now = [0.0]
    sleeps: list[float] = []

    def clock() -> float:
        return now[0]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    run_reembed(
        lambda: Session(engine),
        project_id=seeded["project_id"],
        target=TARGET,
        embed=FakeEmbed(),
        limits=ReembedLimits(batch_size=1, max_texts_per_minute=30),
        clock=clock,
        sleep=sleep,
    )

    # Three one-text calls at 30 texts a minute: the second and third wait 2 s each.
    assert sleeps == [2.0, 2.0]


def test_limits_come_from_settings_and_an_explicit_value_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(REEMBED_BATCH_SIZE_ENV, raising=False)
    monkeypatch.delenv(REEMBED_MAX_TEXTS_PER_MINUTE_ENV, raising=False)
    assert reembed_limits_from_env() == ReembedLimits(
        batch_size=DEFAULT_REEMBED_BATCH_SIZE,
        max_texts_per_minute=DEFAULT_REEMBED_MAX_TEXTS_PER_MINUTE,
    )

    monkeypatch.setenv(REEMBED_BATCH_SIZE_ENV, "8")
    monkeypatch.setenv(REEMBED_MAX_TEXTS_PER_MINUTE_ENV, "120")
    assert reembed_limits_from_env() == ReembedLimits(batch_size=8, max_texts_per_minute=120)
    assert reembed_limits_from_env(batch_size=4).batch_size == 4

    monkeypatch.setenv(REEMBED_BATCH_SIZE_ENV, "0")
    with pytest.raises(ValueError, match=REEMBED_BATCH_SIZE_ENV):
        reembed_limits_from_env()


def test_a_failed_document_with_a_kept_vector_is_reembedded_and_made_ready(
    engine: Engine, seeded: dict[str, Any]
) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE substrate_person_semantic_document "
                "SET embedding_status = 'failed', embedding_error = 'old failure' WHERE id = :id"
            ),
            {"id": seeded["ready_doc_id"]},
        )

    report = _run(engine, seeded["project_id"], FakeEmbed())

    assert report.failed == 0
    doc = next(
        row
        for row in _rows(engine, "substrate_person_semantic_document")
        if row["id"] == seeded["ready_doc_id"]
    )
    assert doc["embedding_status"] == SEMANTIC_EMBEDDING_STATUS_READY
    assert doc["embedding_error"] is None
    assert len(json.loads(doc["embedding"])) == 3


def test_an_article_row_of_another_model_configuration_is_reembedded(
    engine: Engine, seeded: dict[str, Any]
) -> None:
    # Same model and length, but another configuration: article search does not return it.
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE substrate_article_embedding SET embedding_ai_model_config_id = 'cfg-old' "
                "WHERE embedded_text = 'Current article text'"
            )
        )
    embed = FakeEmbed()

    _run(engine, seeded["project_id"], embed)

    assert "Current article text" in embed.texts
    row = next(
        row
        for row in _rows(engine, "substrate_article_embedding")
        if row["embedded_text"] == "Current article text"
    )
    assert row["embedding_ai_model_config_id"] == CONFIG_ID


def test_a_row_whose_identity_changed_during_the_call_keeps_the_new_vector(
    engine: Engine, seeded: dict[str, Any]
) -> None:
    def embed_while_the_worker_writes(texts: list[str]) -> EmbedBatchOutcome:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE substrate_article_embedding "
                    "SET embedding_model = 'newer-model', embedding = '[0.1, 0.2, 0.3, 0.4]' "
                    "WHERE embedded_text = 'Old article text'"
                )
            )
        return FakeEmbed()(texts)

    report = run_reembed(
        lambda: Session(engine),
        project_id=seeded["project_id"],
        target=TARGET,
        embed=embed_while_the_worker_writes,
        limits=ReembedLimits(),
        sleep=_no_sleep,
    )

    articles = next(t for t in report.tables if t.table == "article_embeddings")
    assert articles.changed_during_run == 1
    row = next(
        row
        for row in _rows(engine, "substrate_article_embedding")
        if row["embedded_text"] == "Old article text"
    )
    assert row["embedding_model"] == "newer-model"
    assert json.loads(row["embedding"]) == [0.1, 0.2, 0.3, 0.4]


def test_a_batch_larger_than_the_rate_is_refused() -> None:
    with pytest.raises(ValueError, match="must not exceed"):
        ReembedLimits(batch_size=600, max_texts_per_minute=500)


def test_a_row_whose_configuration_changed_during_the_call_keeps_it(
    engine: Engine, seeded: dict[str, Any]
) -> None:
    def embed_while_the_worker_writes(texts: list[str]) -> EmbedBatchOutcome:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE substrate_article_embedding "
                    "SET embedding_ai_model_config_id = 'cfg-newer' "
                    "WHERE embedded_text = 'Old article text'"
                )
            )
        return FakeEmbed()(texts)

    report = run_reembed(
        lambda: Session(engine),
        project_id=seeded["project_id"],
        target=TARGET,
        embed=embed_while_the_worker_writes,
        limits=ReembedLimits(),
        sleep=_no_sleep,
    )

    articles = next(t for t in report.tables if t.table == "article_embeddings")
    assert articles.changed_during_run == 1
    row = next(
        row
        for row in _rows(engine, "substrate_article_embedding")
        if row["embedded_text"] == "Old article text"
    )
    assert row["embedding_ai_model_config_id"] == "cfg-newer"
    assert json.loads(row["embedding"]) == OLD_VECTOR
