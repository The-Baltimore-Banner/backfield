"""Save the places whose state, country, or county came from an answer and not from the rules.

Such a place only adds rows, because other stories share the rows that exist. So an undo can
remove what it added and has nothing to put back. It uses an existing row when the row is the same
place in every part, and it does not change it. It does not read or write the location cache.

A place that stays unresolved is saved for review, with an identity of its own in the story.

The caller holds the lock of the organization. ``docs/architecture/place-name-fallback.md`` has
the rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backfield_db import (
    StylebookLocationCanonical,
    StylebookPlaceNameAnswer,
    SubstrateArticle,
    SubstrateLocation,
    SubstrateLocationMention,
    SubstratePlaceNameAnswerUse,
)
from backfield_db.place_answer_models import PLACE_ANSWER_ACTIVE
from backfield_db.text_sanitize import strip_nul_bytes
from backfield_entities.canonical.link import CANONICAL_LINK_PENDING, CANONICAL_LINK_UNLINKED
from backfield_entities.entities.location.answered_place_catalog import (
    CatalogConflict,
    find_catalog_record,
    jurisdictions_agree,
    link_or_create_record,
    same_components,
)
from backfield_entities.entities.location.place_name_answers import (
    REVIEW_MESSAGES,
    PlaceNameFallback,
    ReviewReason,
    fallback_of_entry,
    has_undone_answer,
    same_unit,
    spelling_key,
)
from backfield_entities.entities.location.place_name_reviews import (
    PLACE_NAME_REVIEW_SOURCE,
    mark_place_name_solved,
)
from backfield_entities.geo.area_disposition import DISPOSITION_KEY, UNRESOLVED_PLACE_NAME
from backfield_entities.geo.geometry_kind import same_geometry_shape
from backfield_entities.ingest.article_external_identity import keys_of_article
from sqlmodel import Session, col, select

from worker.substrate.common import _normalize_name, _sha256_hex
from worker.substrate.entities.location.mention_sources import MentionSource, SourcesOfRun
from worker.substrate.entities.location.mentions import (
    _upsert_mention_and_occurrence,
    mention_is_from_an_editor,
)
from worker.substrate.entities.location.upsert import (
    GEOCODER_ADMIN_KEY,
    _boundary_id_from_entry,
    _display_name_for_place_entry,
    _geocode_meta_from_entry,
    _geometry_json_from_entry,
    add_location_of_answered_name,
)
from worker.substrate.entities.registry import PersistContext


@dataclass
class AnsweredNamesResult:
    added: int = 0
    updated: int = 0
    skipped: int = 0


class _NeedsReview(Exception):
    def __init__(self, reason: ReviewReason, detail: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


class AnsweredNames:
    """Saves the answered and the unresolved names of one story, in one transaction."""

    def __init__(
        self,
        session: Session,
        ctx: PersistContext,
        *,
        organization_id: int,
        sources: SourcesOfRun,
        touched_location_ids: set[int],
        saved_mentions: set[int],
    ) -> None:
        self.session = session
        self.ctx = ctx
        self.organization_id = organization_id
        self.sources = sources
        #: The places that this run has named. The names here add to it.
        self.touched = touched_location_ids
        #: The places whose mention this run has written. The names here add to it too.
        self.saved_mentions = saved_mentions
        self.location_ids: set[int] = set()
        self.result = AnsweredNamesResult()
        article = session.get(SubstrateArticle, ctx.article_id)
        self.article_keys = keys_of_article(session, article) if article is not None else ()

    def save(self, bucket: str, entry: dict[str, Any]) -> None:
        fallback = fallback_of_entry(entry)
        if fallback is None:
            raise ValueError("the entry has no answer and no reason for review")
        keys = tuple(dict.fromkeys((*fallback.story_keys, *self.article_keys)))
        fallback = fallback.model_copy(update={"story_keys": keys})
        try:
            if fallback.review_reason is not None:
                raise _NeedsReview(fallback.review_reason, fallback.review_detail)
            if self._is_undone(fallback):
                raise _NeedsReview(ReviewReason.undone)
            if bucket == "needs_review" or entry.get("geocoded") is False:
                raise _NeedsReview(ReviewReason.geocoder, _geocoder_reason(entry))
            self._save_answered(bucket, entry, fallback)
        except _NeedsReview as review:
            self._save_for_review(entry, fallback.for_review(review.reason, review.detail))

    def _is_undone(self, fallback: PlaceNameFallback) -> bool:
        """An editor can undo an answer while the story is geocoded."""
        answer = self.session.get(
            StylebookPlaceNameAnswer, fallback.answer_id, populate_existing=True
        )
        if answer is None or answer.status != PLACE_ANSWER_ACTIVE:
            return True
        scope = fallback.scope(self.organization_id)
        return has_undone_answer(self.session, scope, term=fallback.term)

    def _save_answered(
        self, bucket: str, entry: dict[str, Any], fallback: PlaceNameFallback
    ) -> None:
        """Everything is read and checked before the first row is written."""
        session, ctx = self.session, self.ctx
        location = self._existing_place(entry, fallback)
        new_place = location is None
        self._check_point(entry, fallback, location)
        record: StylebookLocationCanonical | None = None
        if location is None and ctx.stylebook_id is not None:
            record = self._existing_record(entry, fallback)
        elif location is not None and location.stylebook_location_canonical_id is not None:
            linked = session.get(
                StylebookLocationCanonical, location.stylebook_location_canonical_id
            )
            if linked is not None:
                self._check_record_outline(entry, fallback, linked)
                self._check_record_point(entry, fallback, linked, location)

        added_record = False
        if location is None:
            location = add_location_of_answered_name(
                session,
                project_id=ctx.project_id,
                entry=entry,
                run_id=ctx.run_id,
                graph_id=ctx.graph_id,
            )
            if ctx.stylebook_id is None:
                location.canonical_link_status = CANONICAL_LINK_UNLINKED
                session.add(location)
            else:
                added_record = link_or_create_record(
                    session,
                    stylebook_id=ctx.stylebook_id,
                    location=location,
                    entry=entry,
                    bucket=bucket,
                    record=record,
                    auto_apply=ctx.settings.auto_apply_canonicalization,
                )
        self._save_mention(
            entry,
            fallback,
            location,
            bucket=bucket,
            added_location=new_place,
            added_canonical=added_record,
        )

    def _existing_place(
        self, entry: dict[str, Any], fallback: PlaceNameFallback
    ) -> SubstrateLocation | None:
        """The saved place with this name and type, when each part of it is the same."""
        boundary_id = _boundary_id_from_entry(entry)
        rows = self.session.exec(
            select(SubstrateLocation)
            .where(
                col(SubstrateLocation.project_id) == self.ctx.project_id,
                col(SubstrateLocation.normalized_name)
                == _normalize_name(_display_name_for_place_entry(entry)),
                col(SubstrateLocation.location_type) == fallback.location_type,
                col(SubstrateLocation.source_kind) != PLACE_NAME_REVIEW_SOURCE,
                col(SubstrateLocation.status).not_in(("needs_review", "failed")),
            )
            .order_by(col(SubstrateLocation.id))
            .execution_options(populate_existing=True)
        ).all()
        if fallback.location_type == "county" and boundary_id is not None:
            if any(row.boundary_id not in (None, boundary_id) for row in rows):
                raise _NeedsReview(ReviewReason.other_boundary)
            rows = [row for row in rows if row.boundary_id == boundary_id]
        same = [
            row
            for row in rows
            if same_components(
                (row.source_details_json or {}).get("place_extract_components"),
                entry.get("components"),
            )
            and self._record_is_in_the_same_state(row, entry)
        ]
        return same[0] if same else None

    def _record_is_in_the_same_state(self, row: SubstrateLocation, entry: dict[str, Any]) -> bool:
        """False when the row is linked to a record of another state or country."""
        if row.stylebook_location_canonical_id is None:
            return True
        record = self.session.get(StylebookLocationCanonical, row.stylebook_location_canonical_id)
        return record is None or jurisdictions_agree(record, entry.get("components"))

    def _existing_record(
        self, entry: dict[str, Any], fallback: PlaceNameFallback
    ) -> StylebookLocationCanonical | None:
        try:
            record = find_catalog_record(
                self.session,
                stylebook_id=int(self.ctx.stylebook_id or 0),
                name=_display_name_for_place_entry(entry),
                location_type=fallback.location_type,
                components=entry.get("components"),
                boundary_id=_boundary_id_from_entry(entry),
            )
        except CatalogConflict as exc:
            raise _NeedsReview(ReviewReason.other_boundary) from exc
        if record is not None:
            self._check_record_point(entry, fallback, record, None)
        return record

    def _check_point(
        self,
        entry: dict[str, Any],
        fallback: PlaceNameFallback,
        location: SubstrateLocation | None,
    ) -> None:
        """The point that the mention will use must be in the state or country of the answer."""
        if location is None:
            point = _geometry_json_from_entry(entry)
            known = [_admin_of_entry(entry)]
        else:
            point = location.geometry_json if location.boundary_id is None else None
            known = [_admin_of_place(location), _admin_of_entry(entry)]
        _check_admin(point, fallback, known)

    @staticmethod
    def _check_record_outline(
        entry: dict[str, Any], fallback: PlaceNameFallback, record: StylebookLocationCanonical
    ) -> None:
        boundary_id = _boundary_id_from_entry(entry)
        if fallback.location_type != "county" or boundary_id is None:
            return
        if record.boundary_id not in (None, boundary_id):
            raise _NeedsReview(ReviewReason.other_boundary)

    def _check_record_point(
        self,
        entry: dict[str, Any],
        fallback: PlaceNameFallback,
        record: StylebookLocationCanonical,
        location: SubstrateLocation | None,
    ) -> None:
        if record.boundary_id is not None or record.geometry_type != "Point":
            return
        places = self.session.exec(
            select(SubstrateLocation).where(
                col(SubstrateLocation.stylebook_location_canonical_id) == record.id
            )
        ).all()
        known = [_admin_of_entry(entry), *(_admin_of_place(place) for place in places)]
        if location is not None:
            known.append(_admin_of_place(location))
        _check_admin(record.geometry_json, fallback, known)

    def _save_for_review(self, entry: dict[str, Any], fallback: PlaceNameFallback) -> None:
        location, is_new = self._review_place(fallback)
        review_entry = {
            **entry,
            "location": fallback.original_name,
            "type": fallback.location_type,
            "components": {},
            "geocoded": False,
            "place_name_fallback": fallback.model_dump(mode="json"),
        }
        review_entry.pop("geocode", None)
        self._save_mention(
            review_entry,
            fallback,
            location,
            bucket="needs_review",
            added_location=is_new,
            added_canonical=False,
        )

    def _review_place(self, fallback: PlaceNameFallback) -> tuple[SubstrateLocation, bool]:
        """The place of this name in this story that still waits for a person, or a new one."""
        session, ctx = self.session, self.ctx
        reason = fallback.review_reason or ReviewReason.not_sure
        fingerprint = _sha256_hex(
            "|".join(
                (
                    PLACE_NAME_REVIEW_SOURCE,
                    str(ctx.project_id),
                    str(ctx.article_id),
                    spelling_key(fallback.original_name),
                    fallback.location_type,
                )
            )
        )
        found = session.exec(
            select(SubstrateLocation)
            .where(
                col(SubstrateLocation.project_id) == ctx.project_id,
                col(SubstrateLocation.identity_fingerprint) == fingerprint,
            )
            .execution_options(populate_existing=True)
        ).first()
        if found is not None:
            mention = self._mention(int(found.id or 0))
            edited = (
                mention is not None
                and not mention.deleted
                and mention_is_from_an_editor(mention)
            )
            if not edited:
                # The place belongs to this story alone, so it can say the reason of this run.
                self._set_review_reason(found, reason)
                return found, False
            # A person changed the mention, and this name needs a review again.
            mark_place_name_solved(session, found)
        location = SubstrateLocation(
            project_id=ctx.project_id,
            name=strip_nul_bytes(fallback.original_name),
            normalized_name=_normalize_name(strip_nul_bytes(fallback.original_name)),
            location_type=fallback.location_type,
            status="needs_review",
            identity_fingerprint=fingerprint,
            source_kind=PLACE_NAME_REVIEW_SOURCE,
            source_details_json={
                "graph_id": ctx.graph_id,
                "run_id": ctx.run_id,
                "places_bucket": "needs_review",
            },
            canonical_link_status=CANONICAL_LINK_PENDING
            if ctx.stylebook_id is not None
            else CANONICAL_LINK_UNLINKED,
        )
        self._set_review_reason(location, reason)
        session.add(location)
        session.flush()
        return location, True

    def _set_review_reason(self, location: SubstrateLocation, reason: ReviewReason) -> None:
        # A failed geocoder is no decision, so it must not explain a lost shape.
        decided = reason is not ReviewReason.geocoder
        location.source_details_json = {
            **(location.source_details_json or {}),
            DISPOSITION_KEY: UNRESOLVED_PLACE_NAME if decided else None,
        }
        location.canonical_review_reasons_json = [
            {
                "code": "place_name_unresolved",
                "reason": reason.value,
                "message": REVIEW_MESSAGES[reason],
            }
        ]
        self.session.add(location)

    def _mention(self, location_id: int) -> SubstrateLocationMention | None:
        return self.session.exec(
            select(SubstrateLocationMention)
            .where(
                col(SubstrateLocationMention.article_id) == self.ctx.article_id,
                col(SubstrateLocationMention.location_id) == location_id,
            )
            .execution_options(populate_existing=True)
        ).first()

    def _save_mention(
        self,
        entry: dict[str, Any],
        fallback: PlaceNameFallback,
        location: SubstrateLocation,
        *,
        bucket: str,
        added_location: bool,
        added_canonical: bool,
    ) -> None:
        session, ctx = self.session, self.ctx
        location_id = int(location.id or 0)
        mention = self._mention(location_id)
        is_new = mention is None
        already_there = mention is not None and not mention.deleted
        if (
            already_there
            and ctx.policy == "add_only"
            and location_id not in self.saved_mentions  # this run did not add it
        ):
            self.result.skipped += 1
        else:
            mention = _upsert_mention_and_occurrence(
                session,
                article_id=ctx.article_id,
                location_id=location_id,
                article_text=ctx.article_text,
                entry=entry,
                run_id=ctx.run_id,
                graph_id=ctx.graph_id,
                bucket=bucket,
                preserve_editor_changes=ctx.policy == "smart_merge",
                keep_occurrences=location_id in self.saved_mentions,
            )
            self.saved_mentions.add(location_id)
            self.result.added += int(is_new)
            self.result.updated += int(not is_new)
        if is_new and fallback.review_reason is None:
            mention.added_by_place_answer = True
            session.add(mention)
        self.touched.add(location_id)
        self.location_ids.add(location_id)
        use_id = self._record_use(
            fallback,
            location,
            mention_id=int(mention.id or 0),
            added_mention=is_new,
            added_location=added_location,
            added_canonical=added_canonical,
        )
        self.sources.add(
            location_id,
            MentionSource(fallback.original_name, fallback.location_type, use_id),
        )

    def _record_use(
        self,
        fallback: PlaceNameFallback,
        location: SubstrateLocation,
        *,
        mention_id: int,
        added_mention: bool,
        added_location: bool,
        added_canonical: bool,
    ) -> int:
        """One record for the same result, also when the story runs again."""
        use = SubstratePlaceNameAnswerUse
        same = {
            "project_id": self.ctx.project_id,
            "article_id": self.ctx.article_id,
            "original_name": strip_nul_bytes(fallback.original_name),
            "location_type": fallback.location_type,
            "answer_id": fallback.answer_id,
            "review_reason": fallback.review_reason.value if fallback.review_reason else None,
            "mention_id": mention_id,
            "location_id": int(location.id or 0),
            "canonical_id": location.stylebook_location_canonical_id,
            "sentence": strip_nul_bytes(fallback.sentence),
            "review_detail": strip_nul_bytes(fallback.review_detail or "") or None,
        }
        # A new run that asked again can get other codes, and that is another result. A run that
        # used a saved answer asked nothing.
        for name in ("story_code", "spelling_code"):
            if getattr(fallback, name) is not None:
                same[name] = getattr(fallback, name)
        if not (added_mention or added_location or added_canonical):
            found = self.session.exec(
                select(use)
                .where(*(getattr(use, name).is_not_distinct_from(v) for name, v in same.items()))
                .order_by(col(use.id))
            ).first()
            if found is not None:
                return int(found.id or 0)
        row = use(
            **same,
            story_key=fallback.story_keys[0],
            run_id=self.ctx.run_id,
            added_mention=added_mention,
            added_location=added_location,
            added_canonical=added_canonical,
        )
        self.session.add(row)
        self.session.flush()
        return int(row.id or 0)


def _geocoder_reason(entry: dict[str, Any]) -> str | None:
    for key in ("geocode_qa_code", "reason_code", "reason", "error"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:200]
    return None


def _admin_of_entry(entry: dict[str, Any]) -> object:
    _geocode_type, result = _geocode_meta_from_entry(entry)
    return result.get("admin") if result else None


def _admin_of_place(location: SubstrateLocation) -> object:
    return (location.source_details_json or {}).get(GEOCODER_ADMIN_KEY)


def _check_admin(
    shape: dict[str, Any] | None, fallback: PlaceNameFallback, known: list[object]
) -> None:
    """Compare the answer with the state and country that a geocoder gave for this very point."""
    if not isinstance(shape, dict) or shape.get("type") != "Point":
        return
    for admin in known:
        if not isinstance(admin, dict):
            continue
        if not same_geometry_shape(shape, {"type": "Point", "coordinates": admin.get("point")}):
            continue
        country = str(admin.get("country") or "")
        found = {country, f"{country}-{admin.get('state') or ''}"}
        wanted = fallback.county_state or fallback.code
        if any(same_unit(wanted, code) for code in found):
            return
        raise _NeedsReview(
            ReviewReason.point_elsewhere, f"the point is in {max(found, key=len)}, not {wanted}"
        )
    raise _NeedsReview(ReviewReason.point_unknown)
