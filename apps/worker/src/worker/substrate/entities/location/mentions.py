"""Location mention aggregates, occurrences, and suppression for substrate persistence."""

from __future__ import annotations

from typing import Any

from agate_nodes.place_extract.mentions import mention_texts_for_persist
from backfield_db import (
    SubstrateLocation,
    SubstrateLocationMention,
    SubstrateLocationMentionOccurrence,
)
from backfield_db.text_sanitize import strip_nul_bytes
from backfield_entities.entities.linking.substrate_actions import (
    dispose_orphan_substrate_without_requeue,
)
from backfield_entities.entities.location.geometry_apply import (
    substrate_has_editorial_geometry_override,
)
from backfield_entities.entities.location.mention_rows import (
    ANSWERED_NAME_KEY,
    mention_is_from_an_editor,
    retire_mention,
    suppress_system_occurrences,
)
from backfield_entities.entities.location.place_name_answers import fallback_of_entry
from backfield_entities.entities.location.types import (
    PLACE_MENTION_EXTENT_COEXTENSIVE,
    PLACE_MENTION_EXTENT_VALUES,
    PLACE_MENTION_NATURE_VALUES,
)
from sqlalchemy import false, func
from sqlmodel import Session, col, select

from worker.substrate.common import _WS_RE, _utcnow
from worker.substrate.entities.location.span import _find_mention_span
from worker.substrate.entities.location.upsert import (
    _display_name_for_place_entry,
    _raw_entry_id_for_source_details,
)

# Primary editorial role (PlaceExtract `nature`). Extras: `nature_secondary_tags` in extraction JSON
# → `SubstrateLocationMention.nature_secondary_tags_json`.
_NATURE_PRIMARY_ALLOWED = frozenset(PLACE_MENTION_NATURE_VALUES)
_NATURE_PRIMARY_SYNONYMS: dict[str, str] = {
    "setting": "primary",
    "main": "primary",
    "scene": "primary",
    "dateline": "primary",
}

_USER_OCCURRENCE_SOURCE_KINDS = frozenset({"user_edit", "user_review"})

# Geometric extent (PlaceExtract `extent`) -> `SubstrateLocationMention.extent`.
_EXTENT_ALLOWED = frozenset(PLACE_MENTION_EXTENT_VALUES)

# GeoJSON type whose geometry already *is* the thing's location, so the extractor is
# never asked. A point has no interior for an event to sit inside, so "contained by
# this point" and "equal to this point" are the same claim to every predicate.
_POINT_GEOMETRY_TYPE = "point"


def _normalize_nature_primary(entry: dict[str, Any]) -> str | None:
    raw = entry.get("nature")
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower()
    if not s:
        return None
    if s in _NATURE_PRIMARY_ALLOWED:
        return s
    return _NATURE_PRIMARY_SYNONYMS.get(s, "unknown")


def _normalize_extent(entry: dict[str, Any]) -> str | None:
    """The extractor's extent, or ``None`` when it did not give a usable one.

    Unlike ``nature`` there is no ``unknown`` member to fall back on, so anything
    outside the enum becomes ``None``. ``None`` means nothing was recorded, which a
    containment predicate must read as "no claim", not as either answer.
    """
    raw = entry.get("extent")
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower()
    if s in _EXTENT_ALLOWED:
        return s
    return None


def _extent_for_mention(
    session: Session,
    *,
    location_id: int,
    entry: dict[str, Any],
) -> str | None:
    """Derive extent from a point geometry; otherwise take what the extractor said.

    The derivation wins over the extractor rather than deferring to it. A point that
    the model called ``within_place`` is still recorded ``coextensive``, because the
    geometry we actually stored admits no other reading.

    Reads the *stored* geometry rather than the entry's raw geocode result. A cache
    hit or an editorial override can make those two disagree, and the containment
    predicate will match on what the row holds.
    """
    location = session.get(SubstrateLocation, int(location_id))
    geometry_type = str(getattr(location, "geometry_type", "") or "").strip().lower()
    if geometry_type == _POINT_GEOMETRY_TYPE:
        return PLACE_MENTION_EXTENT_COEXTENSIVE
    return _normalize_extent(entry)


def _parse_nature_secondary_tags(entry: dict[str, Any]) -> list[str]:
    raw = entry.get("nature_secondary_tags")
    if raw is None:
        raw = entry.get("nature_secondary")
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for x in raw:
        if isinstance(x, str):
            t = _WS_RE.sub(" ", x.strip()).lower()
            if t:
                out.append(t)
    seen: set[str] = set()
    uniq: list[str] = []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def retire_stale_article_mentions_for_rerun(
    session: Session,
    *,
    article_id: int,
    touched_location_ids: set[int],
) -> tuple[int, set[int]]:
    """Soft-delete pipeline mentions for this article superseded by a newer ingest.

    Keeps mentions for ``touched_location_ids`` (current ingest) and user-edited rows.
    Returns ``(mentions_retired, location_ids_with_retired_mentions)``.
    """
    # Locked and read again: an editor can save one of these while the story runs.
    mentions = session.exec(
        select(SubstrateLocationMention)
        .where(
            col(SubstrateLocationMention.article_id) == article_id,
            col(SubstrateLocationMention.deleted).is_(False),
        )
        .order_by(col(SubstrateLocationMention.id))
        .with_for_update(key_share=True)
        .execution_options(populate_existing=True)
    ).all()
    retired = 0
    retired_location_ids: set[int] = set()
    for mention in mentions:
        lid = int(mention.location_id)
        if lid in touched_location_ids:
            continue
        if mention_is_from_an_editor(mention):
            continue
        retire_mention(session, mention)
        retired += 1
        retired_location_ids.add(lid)
    if retired:
        session.flush()
    return retired, retired_location_ids


def dispose_orphan_substrates_after_retired_mentions(
    session: Session,
    *,
    project_id: int,
    location_ids: set[int],
    provenance: str = "agate_superseded_ingest",
) -> int:
    """Unlink (without re-queue) and delete substrate rows with no active mentions left.

    Used after :func:`retire_stale_article_mentions_for_rerun` so superseded geocode
    identities do not remain linked on a canonical with an empty Mentions group.

    A row with a shape that an editor drew stays, with its link and no mention. The shape belongs
    to the place and not to the story, and the next story with the same identity finds it.
    """
    if not location_ids:
        return 0
    disposed = 0
    for lid in sorted(location_ids):
        remaining = int(
            session.scalar(
                select(func.count())
                .select_from(SubstrateLocationMention)
                .where(
                    SubstrateLocationMention.location_id == int(lid),
                    SubstrateLocationMention.deleted == false(),
                )
            )
            or 0
        )
        if remaining > 0:
            continue
        # Locked and read again: an editor can draw the shape while the story runs.
        loc = session.get(
            SubstrateLocation, int(lid), with_for_update=True, populate_existing=True
        )
        if loc is None or int(loc.project_id) != int(project_id):
            continue
        if substrate_has_editorial_geometry_override(loc):
            continue
        dispose_orphan_substrate_without_requeue(
            session,
            location=loc,
            provenance=provenance,
        )
        disposed += 1
    return disposed


def _spans_for_mention_texts(
    *,
    article_text: str,
    mention_texts: list[str],
) -> list[tuple[str, tuple[int, int] | None]]:
    """Map each mention text to a span, advancing search for repeated identical strings."""
    results: list[tuple[str, tuple[int, int] | None]] = []
    search_from = 0
    for mention_text in mention_texts:
        span = _find_mention_span(
            haystack=article_text,
            needle=mention_text,
            search_from=search_from,
        )
        results.append((mention_text, span))
        if span is not None:
            search_from = max(search_from, span[1])
    return results


def _upsert_mention_and_occurrence(
    session: Session,
    *,
    article_id: int,
    location_id: int,
    article_text: str,
    entry: dict[str, Any],
    run_id: str,
    graph_id: str,
    bucket: str,
    preserve_editor_changes: bool = False,
    keep_occurrences: bool = False,
) -> SubstrateLocationMention:
    """Save the mention of a place in a story, with its text.

    ``keep_occurrences`` adds the text to the one that this run saved already. Use it for the
    second name of a place in the same run.
    """
    mention_texts = mention_texts_for_persist(entry)
    if not mention_texts:
        fallback = _display_name_for_place_entry(entry)
        if fallback:
            mention_texts = [fallback]

    description = entry.get("description")
    description_str = str(description).strip() if isinstance(description, str) else None
    if description_str == "":
        description_str = None

    role = entry.get("role_in_story")
    role_str = str(role).strip() if isinstance(role, str) else None
    if role_str == "":
        role_str = None
    if role_str is None:
        role_str = description_str

    raw_entry_id = _raw_entry_id_for_source_details(
        entry,
        display_name=_display_name_for_place_entry(entry),
    )
    mention_source_details: dict[str, Any] = {"run_id": run_id, "graph_id": graph_id}
    if raw_entry_id is not None and str(raw_entry_id).strip():
        mention_source_details["raw_entry_id"] = str(raw_entry_id).strip()

    nature_str = _normalize_nature_primary(entry)
    secondary_tags = _parse_nature_secondary_tags(entry)
    extent_str = _extent_for_mention(session, location_id=location_id, entry=entry)

    # Locked and read again: an editor can save it while a model answers.
    mention = session.exec(
        select(SubstrateLocationMention)
        .where(
            col(SubstrateLocationMention.article_id) == article_id,
            col(SubstrateLocationMention.location_id) == location_id,
        )
        .with_for_update(key_share=True)
        .execution_options(populate_existing=True)
    ).first()

    needs_review = bucket == "needs_review" or entry.get("geocoded") is False
    review_data: dict[str, Any] | None = None
    if needs_review:
        review_data = {
            "bucket": bucket,
            "entry": entry,
        }

    now = _utcnow()
    if mention is None:
        mention = SubstrateLocationMention(
            article_id=article_id,
            location_id=location_id,
            role_in_story=role_str,
            nature=nature_str,
            nature_secondary_tags_json=secondary_tags,
            extent=extent_str,
            needs_review=bool(needs_review),
            review_data_json=review_data,
            source_kind="agate_geocode",
            source_details_json=mention_source_details,
            edited=False,
        )
        session.add(mention)
        session.flush()
    else:
        if preserve_editor_changes and not bool(mention.deleted) and (
            bool(mention.edited) or bool(mention.added)
        ):
            mention.source_details_json = mention_source_details
            mention.updated_at = now
            session.add(mention)
            session.flush()
            return mention
        if mention.deleted:
            # The old association is gone. This one is from the machine, and has only its values.
            mention.edited = mention.added = False
            mention.role_in_story = mention.nature = mention.review_data_json = None
        mention.deleted = False
        mention.role_in_story = role_str or mention.role_in_story
        mention.nature = nature_str or mention.nature
        mention.nature_secondary_tags_json = secondary_tags
        # Replaced, not merged with the old value. A stale ``coextensive`` left over
        # from a geometry that has since become a polygon is the dangerous state;
        # ``None`` is the safe one.
        mention.extent = extent_str
        mention.needs_review = bool(needs_review)
        mention.review_data_json = review_data or mention.review_data_json
        mention.source_kind = "agate_geocode"
        mention.source_details_json = mention_source_details
        mention.updated_at = now
        session.add(mention)
        session.flush()

    if not keep_occurrences:
        suppress_system_occurrences(
            session,
            mention_id=int(mention.id),
        )

    source_details = {"run_id": run_id, "graph_id": graph_id, "places_bucket": bucket}
    answered = fallback_of_entry(entry)
    if answered is not None:
        source_details[ANSWERED_NAME_KEY] = answered.original_name
    for order, (mention_text, span) in enumerate(_spans_for_mention_texts(
        article_text=article_text,
        mention_texts=mention_texts,
    )):
        occurrence = SubstrateLocationMentionOccurrence(
            location_mention_id=int(mention.id),
            source_kind="system_extraction",
            source_details_json=source_details,
            mention_text=strip_nul_bytes(mention_text),
            quote_text=None,
            start_char=span[0] if span else None,
            end_char=span[1] if span else None,
            occurrence_order=order,
            labels_json=[],
            suppressed=False,
        )
        session.add(occurrence)
    session.flush()
    return mention
