"""Article ``external_source`` / ``external_id`` helpers shared by persist and repair."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any
from urllib.parse import urlparse

from backfield_db import (
    AgateProcessedItem,
    BackfieldProject,
    SubstrateArticle,
    SubstratePlaceNameAnswerUse,
)
from sqlalchemy import and_
from sqlmodel import Session, col, select

# Legacy persist key for S3 ledger-backed articles. Do not write this going forward.
S3_INGESTION_EXTERNAL_SOURCE = "backfield_s3_ingestion"
ARTICLE_TEXT_FINGERPRINT_SOURCE = "backfield_text_fingerprint"
_TEXT_FINGERPRINT = re.compile(r"[0-9a-f]{64}")


def outlet_host_from_url(url: str | None) -> str | None:
    """Hostname used as a public outlet fallback (``www.`` stripped)."""
    if not url or not url.strip():
        return None
    hostname = urlparse(url.strip()).hostname or ""
    if not hostname:
        return None
    return hostname.removeprefix("www.") or None


def resolve_article_outlet_external_source(
    *,
    publication: str | None,
    url: str | None,
) -> str:
    """Outlet name for ``substrate_article.external_source``.

    Prefer stripped publication, then URL host, then the text-fingerprint source.
    """
    if isinstance(publication, str) and publication.strip():
        return publication.strip()
    host = outlet_host_from_url(url)
    if host:
        return host
    return ARTICLE_TEXT_FINGERPRINT_SOURCE


def _string_field(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def publication_and_url_from_payload(payload: object) -> tuple[str | None, str | None]:
    """Read top-level ``publication`` / ``url``, then one level of nested dicts."""
    if not isinstance(payload, dict):
        return None, None
    publication = _string_field(payload, "publication")
    url = _string_field(payload, "url")
    if publication or url:
        return publication, url
    for nested in payload.values():
        if not isinstance(nested, dict):
            continue
        publication = publication or _string_field(nested, "publication")
        url = url or _string_field(nested, "url")
        if publication and url:
            return publication, url
    return publication, url


def publication_and_url_from_json(raw: str | None) -> tuple[str | None, str | None]:
    if not raw or not raw.strip():
        return None, None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None, None
    return publication_and_url_from_payload(payload)


def publication_and_url_from_processed_item(
    item: AgateProcessedItem,
) -> tuple[str | None, str | None]:
    """Prefer reviewed export JSON, then graph result, then S3 input JSON."""
    for raw in (item.reviewed_output_json, item.result_json, item.input_json):
        publication, url = publication_and_url_from_json(raw)
        if publication or url:
            return publication, url
    return None, None


def article_external_identity_taken(
    session: Session,
    *,
    project_id: int,
    external_source: str,
    external_id: str,
    exclude_article_id: int | None,
) -> bool:
    stmt = select(SubstrateArticle.id).where(
        col(SubstrateArticle.project_id) == project_id,
        col(SubstrateArticle.external_source) == external_source,
        col(SubstrateArticle.external_id) == external_id,
    )
    if exclude_article_id is not None:
        stmt = stmt.where(col(SubstrateArticle.id) != exclude_article_id)
    return session.exec(stmt.limit(1)).first() is not None


def try_rewrite_article_external_identity(
    session: Session,
    article: SubstrateArticle,
    *,
    external_source: str,
    external_id: str,
) -> bool:
    """Set outlet identity when it changed and the unique key is free.

    Returns False when a colliding row already owns the target pair (caller should
    leave the existing source in place).
    """
    if article.external_source == external_source and article.external_id == external_id:
        return True
    project_id = int(article.project_id)
    article_id = int(article.id) if article.id is not None else None
    if article_external_identity_taken(
        session,
        project_id=project_id,
        external_source=external_source,
        external_id=external_id,
        exclude_article_id=article_id,
    ):
        return False
    article.external_source = external_source
    article.external_id = external_id
    return True


def _processed_item_for_article(
    session: Session,
    article: SubstrateArticle,
) -> AgateProcessedItem | None:
    if article.source_item_id is not None:
        item = session.get(AgateProcessedItem, article.source_item_id)
        if item is not None:
            return item
    ledger_id = (article.external_id or "").strip()
    if not ledger_id:
        return None
    return session.exec(
        select(AgateProcessedItem)
        .where(col(AgateProcessedItem.ingestion_ledger_id) == ledger_id)
        .order_by(col(AgateProcessedItem.id).desc())
    ).first()


@dataclass
class S3ArticleSourceRepairReport:
    scanned: int = 0
    updated: int = 0
    unchanged: int = 0
    collision_skipped: int = 0
    unresolved: int = 0
    collisions: list[dict[str, Any]] = field(default_factory=list)
    unresolved_ids: list[int] = field(default_factory=list)


def repair_s3_article_external_sources(
    session: Session,
    *,
    apply: bool = False,
    project_id: int | None = None,
    project_slug: str | None = None,
) -> S3ArticleSourceRepairReport:
    """Rewrite legacy ``backfield_s3_ingestion`` article sources to outlet names."""
    report = S3ArticleSourceRepairReport()
    stmt = select(SubstrateArticle).where(
        col(SubstrateArticle.external_source) == S3_INGESTION_EXTERNAL_SOURCE
    )
    slug = (project_slug or "").strip()
    if project_id is not None and slug:
        raise ValueError("Pass only one of project_id or project_slug.")
    if project_id is not None:
        stmt = stmt.where(col(SubstrateArticle.project_id) == project_id)
    elif slug:
        projects = list(session.exec(select(BackfieldProject).where(BackfieldProject.slug == slug)))
        if not projects:
            raise ValueError(f"No project found for slug {slug!r}.")
        if len(projects) > 1:
            raise ValueError(
                f"Slug {slug!r} matches {len(projects)} projects; pass --project-id instead."
            )
        stmt = stmt.where(col(SubstrateArticle.project_id) == int(projects[0].id))  # type: ignore[arg-type]
    stmt = stmt.order_by(col(SubstrateArticle.id).asc())
    articles = list(session.exec(stmt).all())
    report.scanned = len(articles)

    for article in articles:
        article_id = int(article.id)  # type: ignore[arg-type]
        item = _processed_item_for_article(session, article)
        publication = None
        url = article.url
        if item is not None:
            publication, item_url = publication_and_url_from_processed_item(item)
            url = item_url or url
        target_source = resolve_article_outlet_external_source(publication=publication, url=url)
        target_id = (article.external_id or "").strip()
        if not target_id:
            report.unresolved += 1
            report.unresolved_ids.append(article_id)
            continue
        if article.external_source == target_source:
            report.unchanged += 1
            continue
        if article_external_identity_taken(
            session,
            project_id=int(article.project_id),
            external_source=target_source,
            external_id=target_id,
            exclude_article_id=article_id,
        ):
            report.collision_skipped += 1
            report.collisions.append(
                {
                    "article_id": article_id,
                    "external_id": target_id,
                    "target_source": target_source,
                }
            )
            continue
        report.updated += 1
        if apply:
            article.external_source = target_source
            session.add(article)

    if apply:
        session.commit()
    return report


@dataclass(frozen=True)
class ArticleIdentity:
    """The names by which a payload finds the article that is saved already."""

    url: str | None
    #: What the search uses, and what a new article gets. The two differ when the payload has no
    #: id, or an id and no publication.
    lookup_source: str | None
    lookup_id: str | None
    legacy_source: str | None
    new_source: str
    new_id: str
    text_fingerprint: str
    from_ledger: bool


def article_text_fingerprint(*, project_id: int, text: str) -> str:
    payload = json.dumps({"project_id": project_id, "text": text}, sort_keys=True)
    return sha256(payload.encode("utf-8")).hexdigest()


def resolve_article_identity(
    session: Session,
    *,
    project_id: int,
    payload: Mapping[str, Any],
    text: str,
    processed_item_id: int | None,
) -> ArticleIdentity:
    url = _string_field(payload, "url")
    publication = _string_field(payload, "publication")
    entry_id = payload.get("entry_id")
    external_id = str(entry_id).strip() or None if entry_id is not None else None
    fingerprint = article_text_fingerprint(project_id=project_id, text=text)

    ledger_id = ""
    if processed_item_id is not None:
        item = session.get(AgateProcessedItem, processed_item_id)
        if item is not None and item.ingestion_ledger_id:
            ledger_id = str(item.ingestion_ledger_id).strip()
    if ledger_id:
        outlet = resolve_article_outlet_external_source(publication=publication, url=url)
        return ArticleIdentity(
            url=url,
            lookup_source=outlet,
            lookup_id=ledger_id,
            legacy_source=S3_INGESTION_EXTERNAL_SOURCE,
            new_source=outlet,
            new_id=ledger_id,
            text_fingerprint=fingerprint,
            from_ledger=True,
        )
    return ArticleIdentity(
        url=url,
        lookup_source=publication,
        lookup_id=external_id,
        legacy_source=None,
        new_source=publication or ARTICLE_TEXT_FINGERPRINT_SOURCE,
        new_id=external_id or fingerprint,
        text_fingerprint=fingerprint,
        from_ledger=False,
    )


def find_existing_article(
    session: Session, *, project_id: int, identity: ArticleIdentity
) -> SubstrateArticle | None:
    """The saved article of this story: by its id, then by its URL, then by its text."""

    def first(*conditions: Any) -> SubstrateArticle | None:
        return session.exec(
            select(SubstrateArticle).where(
                col(SubstrateArticle.project_id) == project_id, *conditions
            )
        ).first()

    def by_id(source: str, external_id: str) -> SubstrateArticle | None:
        return first(
            col(SubstrateArticle.external_source) == source,
            col(SubstrateArticle.external_id) == external_id,
        )

    if identity.lookup_id:
        for source in dict.fromkeys((identity.lookup_source, identity.legacy_source)):
            if source and (found := by_id(source, identity.lookup_id)) is not None:
                return found
    if identity.url:
        found = first(col(SubstrateArticle.url) == identity.url)
        if found is not None:
            return found
    return by_id(ARTICLE_TEXT_FINGERPRINT_SOURCE, identity.text_fingerprint)


def story_keys(
    session: Session, *, project_id: int, identity: ArticleIdentity
) -> tuple[str, ...]:
    """Every name that the story is known by, the most lasting one first.

    A story can get a place name answer before it has an article row, so an answer is saved under
    a name and not under a row id. A later run can know the story by another name. So the names of
    the saved article are in the list too. A story with no URL and no id is known by its text.
    """

    keys = _story_keys(project_id, identity.url, identity.new_source, identity.new_id)
    if identity.lookup_id:
        # An id of the source outlasts a URL. A fingerprint of the text does not.
        keys = keys[::-1]
    if identity.from_ledger:
        # The source is the outlet, and a corrected outlet name changes it.
        keys = (json.dumps([project_id, "ledger", identity.lookup_id]), *keys)
    article = find_existing_article(session, project_id=project_id, identity=identity)
    if article is not None:
        keys += keys_of_article(session, article)
    return tuple(dict.fromkeys(keys))


def same_story(left: Iterable[str], right: Iterable[str]) -> bool:
    """True when two lists of names (``story_keys``) are of one story.

    One common name is enough, but a payload can come with the URL of another story. So when both
    lists have ids of the source, they must have one in common. A fingerprint of the text is no
    such id, because it changes with the text.
    """
    left, right = set(left), set(right)

    def ids(keys: set[str]) -> set[str]:
        parts = {key: json.loads(key) for key in keys}
        return {
            key
            for key, part in parts.items()
            if part[1] != "url" and not _TEXT_FINGERPRINT.fullmatch(str(part[-1]))
        }

    if not left & right:
        return False
    return not ids(left) or not ids(right) or bool(ids(left) & ids(right))


def articles_of_keys(session: Session, keys: Iterable[str]) -> set[int]:
    """The saved articles that have one of these names now. See ``story_keys``."""
    article = SubstrateArticle
    found: set[int] = set()
    for key in keys:
        match json.loads(key):
            case [int(project_id), "url", str(url)]:
                same = col(article.url) == url
            case [int(project_id), "id", str(source), str(external_id)]:
                same = and_(
                    col(article.external_source) == source,
                    col(article.external_id) == external_id,
                )
            case _:
                continue
        rows = session.exec(
            select(article.id).where(col(article.project_id) == project_id, same)
        ).all()
        found.update(int(row) for row in rows if row is not None)
    return found


def keys_of_article(session: Session, article: SubstrateArticle) -> tuple[str, ...]:
    """The names of a saved article, with the ones that its earlier runs used for an answer."""
    use = SubstratePlaceNameAnswerUse
    earlier = session.exec(
        select(use.story_key)
        .where(col(use.project_id) == article.project_id, col(use.article_id) == article.id)
        .distinct()
        .order_by(col(use.story_key))
    ).all()
    return (
        *_story_keys(
            int(article.project_id), article.url, article.external_source, article.external_id
        ),
        *earlier,
    )


def _story_keys(
    project_id: int, url: str | None, source: str | None, external_id: str | None
) -> tuple[str, ...]:
    by_url = (json.dumps([project_id, "url", url]),) if url else ()
    by_id = (
        (json.dumps([project_id, "id", source, external_id]),) if source and external_id else ()
    )
    return (*by_url, *by_id)
