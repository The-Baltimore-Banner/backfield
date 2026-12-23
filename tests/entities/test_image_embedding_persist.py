"""Tests for image embedding DBOutput persistence."""

from __future__ import annotations

from backfield_db import SubstrateImage, SubstrateImageEmbedding
from backfield_entities.ingest.image_embedding.persist import (
    persist_image_embeddings_after_db_output,
)
from sqlmodel import Session, SQLModel, create_engine, select

from tests.worker.test_substrate_persistence import _bootstrap_project


def _engine():
    engine = create_engine("sqlite://", echo=False)
    SQLModel.metadata.create_all(engine)
    return engine


def _sample_image_embedding_block() -> dict:
    return {
        "id": "hero",
        "url": "https://example.com/hero.jpg",
        "caption": "Hero image",
        "generated_text": "A storefront with a red awning.",
        "embedding": [0.1, 0.2, 0.3],
        "embedding_model": "text-embedding-3-small",
        "embedding_dimensions": 3,
        "description_model": "gpt-4o-mini",
    }


def test_persist_image_embeddings_creates_substrate_rows() -> None:
    engine = _engine()
    with Session(engine) as session:
        project_id = _bootstrap_project(
            session,
            org_slug="org-img-embed",
            project_slug="proj-img-embed",
        )
        from backfield_db import SubstrateArticle

        article = SubstrateArticle(
            project_id=project_id,
            text="Story body.",
            headline="Headline",
            url="https://example.com/story",
        )
        session.add(article)
        session.commit()
        session.refresh(article)
        assert article.id is not None

        summary = persist_image_embeddings_after_db_output(
            session,
            article_id=article.id,
            consolidated={"image_embeddings": [_sample_image_embedding_block()]},
            policy="smart_merge",
        )
        session.commit()

        assert summary["status"] == "succeeded"
        assert summary["persisted"] is True
        assert summary["count"] == 1

        image_row = session.exec(
            select(SubstrateImage).where(SubstrateImage.article_id == article.id)
        ).one()
        assert image_row.image_id == "hero"

        embedding_row = session.exec(
            select(SubstrateImageEmbedding).where(
                SubstrateImageEmbedding.substrate_image_id == image_row.id
            )
        ).one()
        assert embedding_row.generated_text == "A storefront with a red awning."
        assert embedding_row.embedding_model == "text-embedding-3-small"


def test_persist_image_embeddings_stores_the_image_credit() -> None:
    engine = _engine()
    with Session(engine) as session:
        project_id = _bootstrap_project(
            session,
            org_slug="org-img-credit",
            project_slug="proj-img-credit",
        )
        from backfield_db import SubstrateArticle

        article = SubstrateArticle(
            project_id=project_id,
            text="Story body.",
            headline="Headline",
            url="https://example.com/story-credit",
        )
        session.add(article)
        session.commit()
        session.refresh(article)
        assert article.id is not None

        credited = {**_sample_image_embedding_block(), "credit": " Jane Doe / Example Wire "}
        uncredited = {
            **_sample_image_embedding_block(),
            "id": "inline",
            "url": "https://example.com/inline.jpg",
        }
        summary = persist_image_embeddings_after_db_output(
            session,
            article_id=article.id,
            consolidated={"image_embeddings": [credited, uncredited]},
            policy="smart_merge",
        )
        session.commit()

        assert summary["count"] == 2
        rows = {
            row.image_id: row
            for row in session.exec(
                select(SubstrateImage).where(SubstrateImage.article_id == article.id)
            ).all()
        }
        assert rows["hero"].credit == "Jane Doe / Example Wire"
        assert rows["inline"].credit is None


def _article_id(session: Session, slug: str) -> int:
    project_id = _bootstrap_project(session, org_slug=f"org-{slug}", project_slug=f"proj-{slug}")
    from backfield_db import SubstrateArticle

    article = SubstrateArticle(
        project_id=project_id,
        text="Story body.",
        headline="Headline",
        url=f"https://example.com/{slug}",
    )
    session.add(article)
    session.commit()
    session.refresh(article)
    assert article.id is not None
    return article.id


def _failed_description_block() -> dict:
    """The row Embed Images writes when every description call failed."""
    return {
        "id": "hero",
        "url": "https://example.com/hero.jpg",
        "caption": "Hero image",
        "generated_text": "",
        "description_error": "RuntimeError",
        "embedding": [],
        "embedding_model": None,
        "embedding_dimensions": 0,
        "description_model": "gpt-4o-mini",
    }


def _embedding_rows(session: Session, article_id: int) -> list[SubstrateImageEmbedding]:
    return list(
        session.exec(
            select(SubstrateImageEmbedding)
            .join(SubstrateImage, SubstrateImage.id == SubstrateImageEmbedding.substrate_image_id)
            .where(SubstrateImage.article_id == article_id)
        ).all()
    )


def test_failed_description_keeps_the_image_and_stores_no_embedding() -> None:
    engine = _engine()
    with Session(engine) as session:
        article_id = _article_id(session, "img-failed")

        summary = persist_image_embeddings_after_db_output(
            session,
            article_id=article_id,
            consolidated={"image_embeddings": [_failed_description_block()]},
            policy="smart_merge",
        )
        session.commit()

        assert summary["status"] == "failed"
        assert summary["count"] == 0
        assert summary["failed"] == 1
        assert summary["error"] == "image_embeddings[hero] has no description; nothing was stored"
        image_row = session.exec(
            select(SubstrateImage).where(SubstrateImage.article_id == article_id)
        ).one()
        assert image_row.image_id == "hero"
        assert _embedding_rows(session, article_id) == []


def test_failed_description_is_counted_next_to_a_stored_image() -> None:
    engine = _engine()
    with Session(engine) as session:
        article_id = _article_id(session, "img-mixed")
        stored = {
            **_sample_image_embedding_block(),
            "id": "inline",
            "url": "https://example.com/i.jpg",
        }

        summary = persist_image_embeddings_after_db_output(
            session,
            article_id=article_id,
            consolidated={"image_embeddings": [_failed_description_block(), stored]},
            policy="smart_merge",
        )
        session.commit()

        assert summary["status"] == "succeeded"
        assert summary["count"] == 1
        assert summary["failed"] == 1
        assert summary["warnings"] == [
            "image_embeddings[hero] has no description; nothing was stored"
        ]
        rows = _embedding_rows(session, article_id)
        assert [row.generated_text for row in rows] == ["A storefront with a red awning."]


def test_failed_description_keeps_an_earlier_stored_description() -> None:
    engine = _engine()
    with Session(engine) as session:
        article_id = _article_id(session, "img-earlier")
        persist_image_embeddings_after_db_output(
            session,
            article_id=article_id,
            consolidated={"image_embeddings": [_sample_image_embedding_block()]},
            policy="replace",
        )
        session.commit()

        persist_image_embeddings_after_db_output(
            session,
            article_id=article_id,
            consolidated={"image_embeddings": [_failed_description_block()]},
            policy="replace",
        )
        session.commit()

        rows = _embedding_rows(session, article_id)
        assert [row.generated_text for row in rows] == ["A storefront with a red awning."]


def test_description_error_text_is_not_repeated_in_the_summary() -> None:
    engine = _engine()
    with Session(engine) as session:
        article_id = _article_id(session, "img-marker")
        stored = {
            **_sample_image_embedding_block(),
            "id": "inline",
            "url": "https://example.com/i.jpg",
        }
        for marker in ("SECRET_MARKER_xyz", "SECRET-MARKER-xyz refused"):
            block = {**_failed_description_block(), "description_error": marker}

            summary = persist_image_embeddings_after_db_output(
                session,
                article_id=article_id,
                consolidated={"image_embeddings": [block, stored]},
                policy="smart_merge",
            )

            assert summary["failed"] == 1
            assert "SECRET" not in str(summary)
