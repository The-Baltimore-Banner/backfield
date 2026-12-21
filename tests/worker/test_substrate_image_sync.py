"""The worker stores each image of a persisted article, with its caption and credit."""

from __future__ import annotations

from backfield_db import SubstrateArticle, SubstrateImage
from sqlmodel import Session, SQLModel, create_engine, select
from worker.substrate.content.article import _sync_images

from tests.worker.test_substrate_persistence import _bootstrap_project


def _article_id(session: Session) -> int:
    project_id = _bootstrap_project(session, org_slug="org-img-sync", project_slug="proj-img-sync")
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
    return int(article.id)


def _image_rows(session: Session, article_id: int) -> dict[str, SubstrateImage]:
    rows = session.exec(select(SubstrateImage).where(SubstrateImage.article_id == article_id))
    return {row.image_id: row for row in rows.all()}


def test_sync_images_stores_and_updates_the_credit() -> None:
    engine = create_engine("sqlite://", echo=False)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        article_id = _article_id(session)

        _sync_images(
            session,
            article_id=article_id,
            consolidated={
                "images": [
                    {
                        "id": "lead",
                        "url": "https://images.example.com/lead.jpg",
                        "caption": "Lead photo",
                        "credit": " Jane Doe / Example Wire ",
                    },
                    {"id": "inline", "url": "https://images.example.com/inline.jpg"},
                ]
            },
        )
        session.commit()

        rows = _image_rows(session, article_id)
        assert rows["lead"].credit == "Jane Doe / Example Wire"
        assert rows["lead"].caption == "Lead photo"
        assert rows["inline"].credit is None

        _sync_images(
            session,
            article_id=article_id,
            consolidated={
                "images": [
                    {
                        "id": "lead",
                        "url": "https://images.example.com/lead.jpg",
                        "credit": "John Roe",
                    }
                ]
            },
        )
        session.commit()

        assert _image_rows(session, article_id)["lead"].credit == "John Roe"
