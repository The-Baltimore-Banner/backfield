"""Readers compare only vectors with the same embedding identity: model plus length.

Two models can return vectors of the same length (for example 1,024), and one model can
return several lengths (an output-size setting). A score across either boundary has no
meaning, so each reader must leave such rows out: not score them 0, not count them.

Each test seeds one row that shares the query's identity and one that does not, gives both
the same vector values where the lengths allow, and checks that only the first is returned.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from backfield_db import (
    SubstrateArticle,
    SubstrateImage,
    SubstrateImageEmbedding,
    SubstratePerson,
    SubstratePersonMention,
    SubstratePersonMentionOccurrence,
    SubstratePersonSemanticDocument,
)
from backfield_db.article_embedding_models import SubstrateArticleEmbedding
from backfield_db.semantic_indexing import SEMANTIC_EMBEDDING_STATUS_READY
from backfield_entities.ingest.article_embedding.persist import (
    persist_article_embedding_after_db_output,
)
from backfield_entities.ingest.image_embedding.persist import (
    persist_image_embeddings_after_db_output,
)
from backfield_entities.ingest.semantic_indexing.search import search_person_semantic_mentions
from backfield_entities.ingest.semantic_indexing.search_contract import PersonSemanticSearchFilters
from backfield_entities.matching.semantic import semantic_similarity_by_canonical
from backfield_entities.public.article_semantic_search import (
    PublicArticleSemanticSearchParams,
    search_public_articles_semantic,
)
from sqlalchemy import text
from sqlmodel import Session, SQLModel, create_engine, select

from tests.entities.test_semantic_mention_search_fixtures import (
    seed_person_semantic_search_rows,
    set_person_semantic_doc_embedding,
)
from tests.worker.test_substrate_persistence import _bootstrap_project

TITAN = "bedrock/amazon.titan-embed-text-v2:0"
NOVA = "bedrock/amazon.nova-2-multimodal-embeddings-v1:0"


def _session() -> Session:
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    return Session(engine)


# --- Semantic mention search ------------------------------------------------------------


def _search(session: Session, project_id: int, *, vector: list[float], model: str):
    return search_person_semantic_mentions(
        session,
        project_id=project_id,
        query_vector=vector,
        query_embedding_model=model,
        filters=PersonSemanticSearchFilters(),
        limit=10,
        offset=0,
    )


def test_mention_search_skips_another_model_of_the_same_length() -> None:
    with _session() as session:
        ids = seed_person_semantic_search_rows(session)
        vector = [0.6, 0.8]
        set_person_semantic_doc_embedding(
            session, document_id=ids["ready_doc_id"], vector=vector, embedding_model=NOVA
        )
        set_person_semantic_doc_embedding(
            session, document_id=ids["other_ready_doc_id"], vector=vector, embedding_model=TITAN
        )
        session.commit()

        result = _search(session, ids["project_id"], vector=vector, model=NOVA)

    assert result.total == 1
    assert [hit.semantic_document_id for hit in result.hits] == [ids["ready_doc_id"]]


def test_mention_search_skips_the_same_model_at_another_length() -> None:
    with _session() as session:
        ids = seed_person_semantic_search_rows(session)
        set_person_semantic_doc_embedding(
            session, document_id=ids["ready_doc_id"], vector=[0.6, 0.8], embedding_model=NOVA
        )
        set_person_semantic_doc_embedding(
            session,
            document_id=ids["other_ready_doc_id"],
            vector=[0.6, 0.8, 0.0],
            embedding_model=NOVA,
        )
        session.commit()

        result = _search(session, ids["project_id"], vector=[0.6, 0.8], model=NOVA)

    assert result.total == 1
    assert [hit.semantic_document_id for hit in result.hits] == [ids["ready_doc_id"]]


# --- Semantic matching ------------------------------------------------------------------


def _person_doc(
    session: Session,
    *,
    project_id: int,
    article_id: int,
    canonical_id: str | None,
    model: str,
    vector: list[float],
    person_id: int | None = None,
) -> int:
    """One substrate person (or an extra document for ``person_id``) with one ready document."""
    if person_id is None:
        person = SubstratePerson(
            project_id=project_id,
            name="Jane Smith",
            normalized_name="jane smith",
            status="active",
            stylebook_person_canonical_id=canonical_id,
        )
        session.add(person)
        session.commit()
        session.refresh(person)
        person_id = int(person.id)  # type: ignore[arg-type]
    else:
        # One mention per (article, person): an extra document needs its own article.
        extra = SubstrateArticle(project_id=project_id, headline="More", text="More.")
        session.add(extra)
        session.commit()
        session.refresh(extra)
        article_id = int(extra.id)  # type: ignore[arg-type]
    mention = SubstratePersonMention(article_id=article_id, person_id=person_id)
    session.add(mention)
    session.commit()
    session.refresh(mention)
    occurrence = SubstratePersonMentionOccurrence(
        person_mention_id=int(mention.id),  # type: ignore[arg-type]
        mention_text="Jane Smith",
    )
    session.add(occurrence)
    session.commit()
    session.refresh(occurrence)
    doc = SubstratePersonSemanticDocument(
        project_id=project_id,
        article_id=article_id,
        person_id=person_id,
        person_mention_id=int(mention.id),  # type: ignore[arg-type]
        person_mention_occurrence_id=int(occurrence.id),  # type: ignore[arg-type]
        search_text="Jane Smith",
        source_hash=f"hash-{occurrence.id}",
        embedding_status=SEMANTIC_EMBEDDING_STATUS_READY,
        active=True,
    )
    session.add(doc)
    session.commit()
    session.refresh(doc)
    set_person_semantic_doc_embedding(
        session, document_id=int(doc.id), vector=vector, embedding_model=model  # type: ignore[arg-type]
    )
    session.commit()
    return person_id


def _matching_setup(session: Session) -> tuple[int, int]:
    ids = seed_person_semantic_search_rows(session)
    article = session.exec(select(SubstrateArticle)).first()
    assert article is not None and article.id is not None
    return ids["project_id"], int(article.id)


def _match(session: Session, probe_id: int, *, model: str) -> dict[str, float]:
    return semantic_similarity_by_canonical(
        session,
        entity_type="person",
        substrate_id=probe_id,
        canonical_ids=["c-same", "c-other"],
        embedding_model=model,
    )


def test_matching_skips_a_candidate_from_another_model_of_the_same_length() -> None:
    with _session() as session:
        project_id, article_id = _matching_setup(session)
        probe = _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id=None,
            model=NOVA,
            vector=[1.0, 0.0],
        )
        # Identical values, other model: a cross-model score would be a perfect 1.0.
        _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id="c-other",
            model=TITAN,
            vector=[1.0, 0.0],
        )
        _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id="c-same",
            model=NOVA,
            vector=[0.6, 0.8],
        )

        scores = _match(session, probe, model=NOVA)

    assert set(scores) == {"c-same"}
    assert abs(scores["c-same"] - 0.6) < 1e-9


def test_matching_skips_a_candidate_of_the_same_model_at_another_length() -> None:
    with _session() as session:
        project_id, article_id = _matching_setup(session)
        probe = _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id=None,
            model=NOVA,
            vector=[1.0, 0.0],
        )
        _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id="c-other",
            model=NOVA,
            vector=[1.0, 0.0, 0.0],
        )
        _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id="c-same",
            model=NOVA,
            vector=[0.6, 0.8],
        )

        scores = _match(session, probe, model=NOVA)

    assert set(scores) == {"c-same"}


def test_matching_uses_only_the_projects_current_model() -> None:
    with _session() as session:
        project_id, article_id = _matching_setup(session)
        # The mention was embedded only with an older model: no probe for the current one.
        probe = _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id=None,
            model=TITAN,
            vector=[1.0, 0.0],
        )
        _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id="c-same",
            model=TITAN,
            vector=[1.0, 0.0],
        )

        assert _match(session, probe, model=NOVA) == {}
        # The same rows do score when their model is the current one.
        assert set(_match(session, probe, model=TITAN)) == {"c-same"}


def test_matching_reads_current_model_rows_behind_newer_rows_of_an_old_model() -> None:
    with _session() as session:
        project_id, article_id = _matching_setup(session)
        probe = _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id=None,
            model=NOVA,
            vector=[1.0, 0.0],
        )
        candidate = _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id="c-same",
            model=NOVA,
            vector=[0.6, 0.8],
        )
        # Three newer documents from another model fill the per-entity limit by id order.
        for _ in range(3):
            _person_doc(
                session,
                project_id=project_id,
                article_id=article_id,
                canonical_id="c-same",
                model=TITAN,
                vector=[1.0, 0.0],
                person_id=candidate,
            )

        scores = _match(session, probe, model=NOVA)

    assert set(scores) == {"c-same"}
    assert abs(scores["c-same"] - 0.6) < 1e-9


def test_matching_reads_comparable_rows_behind_newer_rows_at_another_length() -> None:
    # The same model after an output-size change: newer rows at another length must not
    # take the per-entity slots of the rows the probe can be compared with.
    with _session() as session:
        project_id, article_id = _matching_setup(session)
        probe = _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id=None,
            model=NOVA,
            vector=[1.0, 0.0],
        )
        candidate = _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id="c-same",
            model=NOVA,
            vector=[0.6, 0.8],
        )
        for _ in range(4):
            _person_doc(
                session,
                project_id=project_id,
                article_id=article_id,
                canonical_id="c-same",
                model=NOVA,
                vector=[1.0, 0.0, 0.0],
                person_id=candidate,
            )

        scores = _match(session, probe, model=NOVA)

    assert set(scores) == {"c-same"}
    assert abs(scores["c-same"] - 0.6) < 1e-9


def test_matching_keeps_comparable_rows_for_each_probe_length() -> None:
    # During an output-size change the mention's own documents can mix lengths. Newer rows at
    # one probe length must not take the slots of comparable rows at the other.
    with _session() as session:
        project_id, article_id = _matching_setup(session)
        probe = _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id=None,
            model=NOVA,
            vector=[1.0, 0.0],
        )
        _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id=None,
            model=NOVA,
            vector=[1.0, 0.0, 0.0],
            person_id=probe,
        )
        candidate = _person_doc(
            session,
            project_id=project_id,
            article_id=article_id,
            canonical_id="c-same",
            model=NOVA,
            vector=[0.6, 0.8],
        )
        for _ in range(3):
            _person_doc(
                session,
                project_id=project_id,
                article_id=article_id,
                canonical_id="c-same",
                model=NOVA,
                vector=[0.0, 1.0, 0.0],
                person_id=candidate,
            )

        scores = _match(session, probe, model=NOVA)

    assert abs(scores["c-same"] - 0.6) < 1e-9


# --- Article semantic search ------------------------------------------------------------


def _article_rows(session: Session, rows: list[tuple[str, str | None, list[float]]]) -> int:
    """Seed one article per ``(embedding_model, config_id, vector)``; return the project id."""
    project_id = _bootstrap_project(session, org_slug="org-art-id", project_slug="proj-art-id")
    for index, (model, config_id, vector) in enumerate(rows):
        article = SubstrateArticle(
            project_id=project_id, headline=f"Article {index}", text=f"Body {index}"
        )
        session.add(article)
        session.commit()
        session.refresh(article)
        session.add(
            SubstrateArticleEmbedding(
                article_id=int(article.id),  # type: ignore[arg-type]
                embedded_text=f"Body {index}",
                embedding_model=model,
                embedding_dimensions=len(vector),
                embedding_ai_model_config_id=config_id,
                embedding=json.dumps(vector),
            )
        )
    session.commit()
    return project_id


def _article_search(
    session: Session, project_id: int, *, vector: list[float], model: str, config_id: str
) -> list[str]:
    items, total = search_public_articles_semantic(
        session,
        project_id=project_id,
        query_vector=vector,
        embedding_model_config_id=config_id,
        embedding_provider_model_id=model,
        params=PublicArticleSemanticSearchParams(),
    )
    assert total == len(items)
    return [item.headline for item in items]


def test_article_search_skips_another_model_of_the_same_length() -> None:
    nova_id = "amazon.nova-2-multimodal-embeddings-v1:0"
    titan_id = "amazon.titan-embed-text-v2:0"
    with _session() as session:
        project_id = _article_rows(
            session,
            [(nova_id, "cfg-nova", [0.6, 0.8]), (titan_id, None, [0.6, 0.8])],
        )
        headlines = _article_search(
            session, project_id, vector=[0.6, 0.8], model=nova_id, config_id="cfg-nova"
        )

    assert headlines == ["Article 0"]


def test_article_search_skips_the_same_model_at_another_length() -> None:
    nova_id = "amazon.nova-2-multimodal-embeddings-v1:0"
    with _session() as session:
        project_id = _article_rows(
            session,
            [(nova_id, "cfg-nova", [0.6, 0.8]), (nova_id, "cfg-nova", [0.6, 0.8, 0.0])],
        )
        headlines = _article_search(
            session, project_id, vector=[0.6, 0.8], model=nova_id, config_id="cfg-nova"
        )

    assert headlines == ["Article 0"]


def test_article_search_skips_rows_from_before_a_route_change_in_place() -> None:
    # A custom model config changed its route in place: the old rows keep the config id but
    # carry the old provider model id. Both models return vectors of the same length.
    with _session() as session:
        project_id = _article_rows(
            session,
            [("new-model", "cfg-custom", [0.6, 0.8]), ("old-model", "cfg-custom", [0.6, 0.8])],
        )
        headlines = _article_search(
            session, project_id, vector=[0.6, 0.8], model="new-model", config_id="cfg-custom"
        )

    assert headlines == ["Article 0"]


# --- Writers record the stored vector's own length --------------------------------------


def test_article_writer_ignores_a_provider_length_that_disagrees() -> None:
    with _session() as session:
        project_id = _bootstrap_project(session, org_slug="org-art-w", project_slug="proj-art-w")
        article = SubstrateArticle(project_id=project_id, headline="H", text="B")
        session.add(article)
        session.commit()
        session.refresh(article)
        summary = persist_article_embedding_after_db_output(
            session,
            article_id=int(article.id),  # type: ignore[arg-type]
            consolidated={
                "article_embedding": {
                    "embedded_text": "H\n\nB",
                    "embedding": [0.1, 0.2, 0.3],
                    "embedding_model": "text-embedding-3-small",
                    "embedding_dimensions": 1536,
                    "embedding_ai_model_config_id": "cfg-1",
                }
            },
            policy="smart_merge",
        )
        row = session.exec(select(SubstrateArticleEmbedding)).one()

    assert row.embedding_dimensions == 3
    assert summary["embedding_dimensions"] == 3


def test_article_writer_replaces_a_row_when_only_the_length_changed() -> None:
    with _session() as session:
        project_id = _bootstrap_project(session, org_slug="org-art-l", project_slug="proj-art-l")
        article = SubstrateArticle(project_id=project_id, headline="H", text="B")
        session.add(article)
        session.commit()
        session.refresh(article)
        block = {
            "embedded_text": "H\n\nB",
            "embedding": [0.1, 0.2, 0.3],
            "embedding_model": "m",
            "embedding_ai_model_config_id": "cfg-1",
        }
        for vector in ([0.1, 0.2, 0.3], [0.1, 0.2]):
            summary = persist_article_embedding_after_db_output(
                session,
                article_id=int(article.id),  # type: ignore[arg-type]
                consolidated={"article_embedding": {**block, "embedding": vector}},
                policy="smart_merge",
            )
        row = session.exec(select(SubstrateArticleEmbedding)).one()

    assert summary["status"] == "succeeded"
    assert row.embedding_dimensions == 2


def test_image_writer_ignores_a_provider_length_that_disagrees() -> None:
    with _session() as session:
        project_id = _bootstrap_project(session, org_slug="org-img-w", project_slug="proj-img-w")
        article = SubstrateArticle(project_id=project_id, headline="H", text="B")
        session.add(article)
        session.commit()
        session.refresh(article)
        persist_image_embeddings_after_db_output(
            session,
            article_id=int(article.id),  # type: ignore[arg-type]
            consolidated={
                "image_embeddings": [
                    {
                        "id": "hero",
                        "url": "https://example.com/hero.jpg",
                        "generated_text": "A storefront.",
                        "embedding": [0.1, 0.2, 0.3],
                        "embedding_model": "text-embedding-3-small",
                        "embedding_dimensions": 1536,
                    }
                ]
            },
            policy="smart_merge",
        )
        session.commit()
        image = session.exec(select(SubstrateImage)).one()
        row = session.exec(
            select(SubstrateImageEmbedding).where(
                SubstrateImageEmbedding.substrate_image_id == image.id
            )
        ).one()

    assert row.embedding_dimensions == 3


def test_semantic_document_writer_records_each_vectors_own_length() -> None:
    from backfield_entities.ingest.semantic_indexing.embedding import (
        apply_embedding_batch_outcomes,
    )
    from backfield_entities.ingest.semantic_indexing.embedding_contract import (
        EmbeddingVectorOutcome,
        PendingSemanticDocument,
    )

    row = SubstratePersonSemanticDocument(
        id=1,
        project_id=1,
        article_id=1,
        person_id=1,
        person_mention_id=1,
        person_mention_occurrence_id=1,
        search_text="Jane",
        source_hash="h",
        active=True,
    )

    class _FakeSession:
        def get(self, *_args: object, **_options: bool) -> SubstratePersonSemanticDocument:
            return row

        def add(self, _row: object) -> None:
            return None

    apply_embedding_batch_outcomes(
        _FakeSession(),  # type: ignore[arg-type]
        outcomes=[
            EmbeddingVectorOutcome(
                document=PendingSemanticDocument(
                    entity_type="person", document_id=1, search_text="Jane"
                ),
                vector=[0.1] * 1024,
            )
        ],
        embedding_model=NOVA,
    )

    assert row.embedding_dimensions == 1024
    assert row.embedding_model == NOVA
    assert row.embedded_at is not None and row.embedded_at <= datetime.now(UTC)


def test_fixture_writes_the_model_and_length_with_the_vector() -> None:
    # The search tests rely on this helper behaving like the indexer.
    with _session() as session:
        ids = seed_person_semantic_search_rows(session)
        set_person_semantic_doc_embedding(
            session, document_id=ids["ready_doc_id"], vector=[0.1] * 5, embedding_model=NOVA
        )
        model, dims = session.connection().execute(
            text(
                "SELECT embedding_model, embedding_dimensions "
                "FROM substrate_person_semantic_document WHERE id = :id"
            ),
            {"id": ids["ready_doc_id"]},
        ).one()

    assert (model, dims) == (NOVA, 5)


def test_article_writer_replaces_a_row_whose_recorded_length_is_wrong() -> None:
    # The skip check uses the stored vector's real length, not the recorded number.
    with _session() as session:
        project_id = _bootstrap_project(session, org_slug="org-art-r", project_slug="proj-art-r")
        article = SubstrateArticle(project_id=project_id, headline="H", text="B")
        session.add(article)
        session.commit()
        session.refresh(article)
        session.add(
            SubstrateArticleEmbedding(
                article_id=int(article.id),  # type: ignore[arg-type]
                embedded_text="H\n\nB",
                embedding_model="m",
                embedding_dimensions=2,  # wrong: the stored vector has 3 values
                embedding_ai_model_config_id="cfg-1",
                embedding=json.dumps([0.1, 0.2, 0.3]),
            )
        )
        session.commit()
        summary = persist_article_embedding_after_db_output(
            session,
            article_id=int(article.id),  # type: ignore[arg-type]
            consolidated={
                "article_embedding": {
                    "embedded_text": "H\n\nB",
                    "embedding": [0.5, 0.5],
                    "embedding_model": "m",
                    "embedding_ai_model_config_id": "cfg-1",
                }
            },
            policy="smart_merge",
        )
        row = session.exec(select(SubstrateArticleEmbedding)).one()

    assert summary["status"] == "succeeded"
    assert json.loads(str(row.embedding)) == [0.5, 0.5]
    assert row.embedding_dimensions == 2
