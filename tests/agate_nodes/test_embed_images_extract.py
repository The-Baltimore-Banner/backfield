"""Tests for EmbedImages image extraction helpers."""

from __future__ import annotations

from agate_nodes.embed_images.images import (
    extract_images,
    flatten_input,
    image_credit,
    resolve_image_id,
)
from agate_nodes.embed_images.node import run_embed_images


def test_extract_images_from_top_level_array() -> None:
    payload = {
        "images": [
            {"id": "hero", "url": "https://example.com/hero.jpg", "caption": "Hero"},
            {"url": "https://example.com/inline.jpg"},
        ]
    }
    rows = extract_images(payload)
    assert len(rows) == 2
    assert rows[0]["id"] == "hero"


def test_extract_images_deduplicates_by_url() -> None:
    payload = {
        "images": [{"url": "https://example.com/a.jpg"}],
        "node-1": {"images": [{"url": "https://example.com/a.jpg"}]},
    }
    rows = extract_images(payload)
    assert len(rows) == 1


def test_resolve_image_id_prefers_explicit_id() -> None:
    assert resolve_image_id({"id": "photo-1", "url": "https://example.com/a.jpg"}) == "photo-1"


def test_resolve_image_id_hashes_url_when_missing_id() -> None:
    image_id = resolve_image_id({"url": "https://example.com/a.jpg"})
    assert len(image_id) == 32


# An article as an ANS-style adapter emits it: its ``url`` is the article page, not an image.
ADAPTED_ARTICLE = {
    "publication": "example-news",
    "entry_id": "ABC123",
    "url": "https://news.example.com/sports/a-long-fly-ball-ABC123/",
    "headline": "A long fly ball is ruled foul",
    "author": "A. Reporter",
    "pub_date": "2026-06-01T12:00:00Z",
    "text": "Photo caption: A player reacts during the review.\n\nThe ball was ruled foul.",
}


def test_article_object_is_not_taken_as_an_image() -> None:
    assert extract_images(flatten_input(dict(ADAPTED_ARTICLE))) == []
    # The same article under a node namespace, as the runtime passes it.
    assert extract_images(flatten_input({"node-3": dict(ADAPTED_ARTICLE)})) == []


def test_article_input_returns_the_no_images_warning() -> None:
    output = run_embed_images({}, {"node-3": dict(ADAPTED_ARTICLE)})
    assert output["image_embeddings"] == []
    assert output["warnings"][0].startswith("No images found in upstream input.")


def test_top_level_image_object_with_url_and_caption_is_found() -> None:
    payload = {
        "url": "https://images.example.com/photo.jpg",
        "caption": "A player reacts during the review.",
        "text": "Story body.",
    }
    rows = extract_images(flatten_input(payload))
    assert [row["url"] for row in rows] == ["https://images.example.com/photo.jpg"]


def test_top_level_base64_image_is_found() -> None:
    rows = extract_images({"base64": "aGVsbG8=", "caption": "Inline"})
    assert len(rows) == 1


def test_article_with_an_images_list_yields_only_its_images() -> None:
    payload = {
        **ADAPTED_ARTICLE,
        "images": [
            {
                "id": "lead",
                "url": "https://images.example.com/lead.jpg",
                "caption": "Lead photo",
                "credit": "Jane Doe",
            }
        ],
    }
    rows = extract_images(flatten_input(payload))
    assert [row["id"] for row in rows] == ["lead"]


def test_nested_article_is_not_taken_as_an_image_but_its_images_are() -> None:
    payload = {
        "article": {
            **ADAPTED_ARTICLE,
            "images": [{"url": "https://images.example.com/nested.jpg"}],
        }
    }
    rows = extract_images(payload)
    assert [row["url"] for row in rows] == ["https://images.example.com/nested.jpg"]


def test_image_credit_is_read_when_present() -> None:
    assert image_credit({"credit": " Jane Doe / Example Wire "}) == "Jane Doe / Example Wire"
    assert image_credit({"credit": "   "}) is None
    assert image_credit({"url": "https://images.example.com/a.jpg"}) is None


def test_article_shapes_without_a_headline_are_not_taken_as_images() -> None:
    shapes = [
        {
            "url": "https://news.example.com/story/",
            "title": "Council vote",
            "text": "Body.",
            "credit": "Staff",
        },
        {"url": "https://news.example.com/story/", "author": "A. Reporter", "credit": "Staff"},
        {"url": "https://news.example.com/story/", "byline": "A. Reporter", "text": "Body."},
        {"url": "https://news.example.com/story/", "pub_date": "2026-06-01", "alt": "Lead"},
        {"url": "https://news.example.com/story/", "entry_id": "ABC", "caption": "Lead"},
        {"url": "https://news.example.com/story/", "body": "Body.", "caption": "Lead"},
    ]
    for shape in shapes:
        assert extract_images(flatten_input(dict(shape))) == [], shape


def test_url_only_object_outside_an_images_list_is_not_an_image() -> None:
    assert extract_images({"node-1": {"url": "https://images.example.com/a.jpg"}}) == []


def test_top_level_image_with_title_or_author_and_a_caption_is_found() -> None:
    shapes = [
        {"url": "https://images.example.com/a.jpg", "caption": "Lead", "title": "Harbor"},
        {"url": "https://images.example.com/b.jpg", "alt": "Pier", "author": "Jane Doe"},
    ]
    for shape in shapes:
        rows = extract_images(flatten_input({**shape, "text": "Story body."}))
        assert [row["url"] for row in rows] == [shape["url"]], shape


def test_base64_image_with_a_title_or_author_and_no_caption_is_found() -> None:
    assert len(extract_images({"base64": "aGVsbG8=", "title": "Portrait"})) == 1
    assert len(extract_images({"base64": "aGVsbG8=", "author": "Jane Doe"})) == 1
