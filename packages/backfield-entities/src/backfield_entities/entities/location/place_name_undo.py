"""Undo a saved place name answer, and take away what it wrote.

A place with an answer only added rows (``docs/architecture/place-name-fallback.md``), so an undo
removes rows and has no earlier values to put back. Everything is one transaction under the lock
of the organization. The caller commits it, or rolls it back: a preview is an undo that is rolled
back, so it cannot say anything else than the undo itself.

The steps:

1. The answer is undone. For an answer for one story, so are the other answers for that name in
   the story.
2. The sources that name the answer go. Each of them that belonged to a live mention becomes a
   place for review in its story.
3. A mention with no source left goes.
4. A place row or catalog record that an answer added goes, when nothing else needs it and no
   person changed it. A later undo looks at the rows that stay again.
5. The search entries of the changed rows go, and the stories are listed for new ones.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from backfield_db import (
    BackfieldProject,
    StylebookActivity,
    StylebookConnection,
    StylebookConnectionEvidence,
    StylebookLocationAlias,
    StylebookLocationCanonical,
    StylebookLocationMeta,
    StylebookPlaceNameAnswer,
    StylebookPlaceNameUndo,
    SubstrateArticle,
    SubstrateLocation,
    SubstrateLocationMention,
    SubstrateLocationMentionOccurrence,
    SubstrateLocationMentionSource,
    SubstrateLocationSemanticDocument,
    SubstratePlaceNameAnswerUse,
)
from backfield_db.place_answer_models import PLACE_ANSWER_UNDONE
from backfield_events import record_canonical_evidence_changed
from sqlalchemy import and_, or_
from sqlmodel import Session, col, delete, select

from backfield_entities.canonical.link import CANONICAL_LINK_UNLINKED
from backfield_entities.entities.linking.substrate_actions import (
    dispose_orphan_substrate_without_requeue,
)
from backfield_entities.entities.location.container_extent import decide_container_mentions_again
from backfield_entities.entities.location.geometry_apply import (
    substrate_has_editorial_geometry_override,
)
from backfield_entities.entities.location.mention_rows import (
    ANSWERED_NAME_KEY,
    retire_mention,
)
from backfield_entities.entities.location.persist import delete_unused_location_canonical
from backfield_entities.entities.location.place_name_answers import (
    PLACE_NAME_FALLBACK_KEY,
    PlaceNameFallback,
    ReviewReason,
    spelling_key,
    text_hash,
)
from backfield_entities.entities.location.place_name_reviews import review_place
from backfield_entities.geo.boundary_lock import hold_boundary_shapes
from backfield_entities.geo.place_write_lock import hold_place_writes
from backfield_entities.ingest.article_external_identity import (
    articles_of_keys,
    keys_of_article,
    same_story,
)
from backfield_entities.ingest.semantic_indexing.rebuild import (
    articles_with_search_entries,
    request_rebuild,
)
from backfield_entities.occurrence_spans import find_proven_occurrence_span

#: Text, quote, start, end, and labels of an occurrence.
_Text = tuple[str, str | None, int | None, int | None, list[str]]
_CHUNK = 1000
_MACHINE_ALIAS = "substrate_ingest"
_PROVENANCE = "place_name_answer_undone"


class AnswerNotFoundError(LookupError):
    """The organization has no such answer."""


class AnswerAlreadyUndoneError(ValueError):
    """Somebody undid the answer before."""


@dataclass(frozen=True)
class UndoItem:
    """One row that the undo removed, added, or kept. ``why`` is a sentence for the reader."""

    kind: str  # "mention", "place", or "record"
    id: str
    name: str
    article_id: int | None = None
    story: str | None = None
    story_url: str | None = None
    why: str | None = None


@dataclass
class UndoResult:
    answer_ids: list[int] = field(default_factory=list)
    stories: int = 0
    removed: list[UndoItem] = field(default_factory=list)
    for_review: list[UndoItem] = field(default_factory=list)
    kept: list[UndoItem] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _chunks(values: Iterable[Any]) -> Iterable[list[Any]]:
    ordered = sorted(set(values))
    for start in range(0, len(ordered), _CHUNK):
        yield ordered[start : start + _CHUNK]


def undo_answer(
    session: Session,
    *,
    organization_id: int,
    answer_id: int,
    user_id: int | None,
    user_name: str,
) -> UndoResult:
    """Undo the answer in the transaction of the caller, who commits it or rolls it back."""
    hold_place_writes(session, organization_id=organization_id)
    hold_boundary_shapes(session)  # before the first row is locked: see geo.boundary_lock
    answer = session.exec(
        select(StylebookPlaceNameAnswer)
        .where(
            col(StylebookPlaceNameAnswer.id) == answer_id,
            col(StylebookPlaceNameAnswer.organization_id) == organization_id,
        )
        .execution_options(populate_existing=True)
    ).first()
    if answer is None:
        raise AnswerNotFoundError("This answer does not exist.")
    if answer.status == PLACE_ANSWER_UNDONE:
        raise AnswerAlreadyUndoneError("This answer was undone already.")
    undo = _Undo(session, organization_id, answer)
    undo.run()
    record = StylebookPlaceNameUndo(
        organization_id=organization_id,
        answer_id=answer_id,
        user_id=user_id,
        user_name=user_name,
        result_json=undo.result.as_dict(),
    )
    session.add(record)
    session.flush()
    for row in undo.answers:
        row.undo_id = record.id
        session.add(row)
    session.flush()
    return undo.result


class _Undo:
    def __init__(
        self, session: Session, organization_id: int, answer: StylebookPlaceNameAnswer
    ) -> None:
        self.session = session
        self.organization_id = organization_id
        self.answer = answer
        self.answers: list[StylebookPlaceNameAnswer] = [answer]
        self.result = UndoResult()
        #: Everything that a story did with one of the undone answers, now or in an old run.
        self.uses: dict[int, SubstratePlaceNameAnswerUse] = {}
        self._articles: dict[int, SubstrateArticle | None] = {}
        self._changed_mentions: set[int] = set()
        self._changed_articles: set[int] = set()

    def run(self) -> None:
        session = self.session
        story_uses = self._uses_of_the_story() if self.answer.story_key else []
        for row in self.answers:
            row.status = PLACE_ANSWER_UNDONE
            session.add(row)
        session.flush()
        self.result.answer_ids = [int(row.id or 0) for row in self.answers]

        use = SubstratePlaceNameAnswerUse
        by_answer = session.exec(
            select(use).where(col(use.answer_id).in_(self.result.answer_ids)).order_by(col(use.id))
        ).all()
        self.uses = {int(row.id or 0): row for row in (*story_uses, *by_answer)}

        sources = self._sources(self.uses)
        had_entries = {
            article_id
            for chunk in _chunks(row.article_id for row in self.uses.values())
            for article_id in articles_with_search_entries(session, chunk)
        }
        self._take_away_sources(sources)
        self._list_mentions_of_editors()
        session.flush()
        for article_id in sorted(self._changed_articles):
            self._changed_mentions |= decide_container_mentions_again(
                session, article_id=article_id
            )
        self._remove_places()
        self._remove_records()
        self._renew_search_entries(had_entries)
        self.result.stories = len(self._changed_articles)

    # --- which answers, uses, and sources ---------------------------------------------------

    def _uses_of_the_story(self) -> list[SubstratePlaceNameAnswerUse]:
        """Every use of the name in the story, and add the other answers of the story to undo.

        A story is known by more than one key, and each run can save its answer under another one.
        """
        session, answer, use = self.session, self.answer, SubstratePlaceNameAnswerUse
        projects = select(BackfieldProject.id).where(
            col(BackfieldProject.organization_id) == self.organization_id
        )
        names = tuple(dict.fromkeys((answer.story_key, *(answer.story_keys or []))))
        article_ids = self._articles_of_answer(int(answer.id or 0)) or self._article_of_names(names)
        keys = set(names)
        for article_id in article_ids:
            article = self._article(article_id)
            if article is not None:
                keys.update(keys_of_article(session, article))
        saved = StylebookPlaceNameAnswer
        same_name = session.exec(
            select(saved)
            .where(
                col(saved.organization_id) == self.organization_id,
                col(saved.story_key) != "",
                col(saved.name_key) == answer.name_key,
                col(saved.status) != PLACE_ANSWER_UNDONE,
            )
            .order_by(col(saved.id))
        ).all()
        self.answers = [
            row
            for row in same_name
            if row.id == answer.id or self._is_of_the_story(row, article_ids, keys)
        ]
        uses = session.exec(
            select(use)
            .where(col(use.article_id).in_(article_ids), col(use.project_id).in_(projects))
            .order_by(col(use.id))
        ).all()
        # A use with no answer is a place that no model could solve. No answer wrote it.
        return [
            row
            for row in uses
            if row.answer_id is not None and spelling_key(row.original_name) == answer.name_key
        ]

    def _articles_of_answer(self, answer_id: int) -> set[int]:
        use = SubstratePlaceNameAnswerUse
        return set(
            self.session.exec(
                select(use.article_id).where(col(use.answer_id) == answer_id).distinct()
            ).all()
        )

    def _article_of_names(self, names: Sequence[str]) -> set[int]:
        """The story of an answer that no story used, or nothing.

        A run can stop before it saves a use. Then only the names of the story are known. The most
        lasting one is tried first, as in a save.
        """
        use = SubstratePlaceNameAnswerUse
        for name in names:
            found = articles_of_keys(self.session, [name]) | set(
                self.session.exec(
                    select(use.article_id)
                    .join(BackfieldProject, col(BackfieldProject.id) == col(use.project_id))
                    .where(
                        col(BackfieldProject.organization_id) == self.organization_id,
                        col(use.story_key) == name,
                    )
                    .distinct()
                ).all()
            )
            same = {
                article_id
                for article_id in found
                if (article := self._article(article_id)) is not None
                and same_story(names, keys_of_article(self.session, article))
            }
            if same:
                return same
        return set()

    def _is_of_the_story(
        self, row: StylebookPlaceNameAnswer, article_ids: set[int], keys: set[str]
    ) -> bool:
        """The story of an answer is the one that used it. Without a use, its names decide."""
        used_by = self._articles_of_answer(int(row.id or 0))
        if used_by:
            return bool(used_by & article_ids)
        return same_story((row.story_key, *(row.story_keys or [])), keys)

    def _sources(self, use_ids: Iterable[int]) -> list[SubstrateLocationMentionSource]:
        source = SubstrateLocationMentionSource
        return [
            row
            for chunk in _chunks(use_ids)
            for row in self.session.exec(
                select(source).where(col(source.use_id).in_(chunk)).order_by(col(source.id))
            ).all()
        ]

    # --- mentions ---------------------------------------------------------------------------

    def _take_away_sources(self, sources: Sequence[SubstrateLocationMentionSource]) -> None:
        session = self.session
        by_mention: dict[int, list[SubstrateLocationMentionSource]] = {}
        for source in sources:
            by_mention.setdefault(int(source.mention_id), []).append(source)
        for mention_id, removed in sorted(by_mention.items()):
            mention = session.get(SubstrateLocationMention, mention_id)
            # Taken out of the session first, so that a flush cannot meet a deleted row.
            names = [
                (s.original_name, s.location_type, self.uses[int(s.use_id or 0)]) for s in removed
            ]
            for source in removed:
                session.delete(source)
            session.flush()
            if mention is None or mention.deleted:
                continue
            self._changed_articles.add(int(mention.article_id))
            occurrences = self._occurrences(mention_id)
            for original_name, location_type, use in names:
                self._add_review(mention, occurrences, original_name, location_type, use)
            self._settle(mention, occurrences, {spelling_key(name) for name, _type, _use in names})

    def _occurrences(self, mention_id: int) -> list[SubstrateLocationMentionOccurrence]:
        row = SubstrateLocationMentionOccurrence
        return list(
            self.session.exec(
                select(row)
                .where(
                    col(row.location_mention_id) == mention_id,
                    col(row.suppressed).is_(False),
                )
                .order_by(col(row.occurrence_order), col(row.id))
            ).all()
        )

    def _settle(
        self,
        mention: SubstrateLocationMention,
        occurrences: Sequence[SubstrateLocationMentionOccurrence],
        names: set[str],
    ) -> None:
        """Retire the mention when it has no source left. Otherwise take away the old text."""
        session = self.session
        source = SubstrateLocationMentionSource
        left = session.exec(
            select(source.original_name)
            .where(col(source.mention_id) == mention.id)
            .order_by(col(source.id))
        ).first()
        if mention.edited or mention.added:
            return  # listed later, with the other mentions of editors
        location = session.get(SubstrateLocation, mention.location_id)
        name = location.name if location is not None else ""
        if left is None:
            retire_mention(session, mention)
            self._changed_mentions.add(int(mention.id or 0))
            self.result.removed.append(self._mention_item(mention, name))
            session.flush()
            return
        if location is not None and any(
            item.kind == "mention" and item.id == str(mention.id)
            for item in self.result.for_review
        ):
            return  # the same place waits for a review, and it keeps its text
        for occurrence in occurrences:
            if _answered_name(occurrence) in names:
                occurrence.suppressed = True
                occurrence.updated_at = datetime.now(UTC)
                session.add(occurrence)
                self._changed_mentions.add(int(mention.id or 0))
        session.flush()
        if not self._occurrences(int(mention.id or 0)):
            # A save that stopped in the middle had not written the text of the other name yet.
            self._write_text(mention, [(left, None, None, None, [])], {})
        self.result.kept.append(
            self._mention_item(mention, name, "The story also names this place in another way.")
        )
        session.flush()

    def _add_review(
        self,
        old: SubstrateLocationMention,
        old_occurrences: Sequence[SubstrateLocationMentionOccurrence],
        original_name: str,
        location_type: str,
        use: SubstratePlaceNameAnswerUse,
    ) -> None:
        """Let a person decide about the name in this story."""
        session = self.session
        article_id = int(old.article_id)
        project = session.get(BackfieldProject, use.project_id)
        location, is_new = review_place(
            session,
            project_id=int(use.project_id),
            article_id=article_id,
            original_name=original_name,
            location_type=location_type,
            reason=ReviewReason.undone,
            in_stylebook=project is not None and project.stylebook_id is not None,
            details={"run_id": use.run_id},
        )
        same_place = int(location.id or 0) == int(old.location_id)
        mention = old if same_place else self._mention_for_review(old, location)
        added_mention = not same_place and mention.id is None
        fallback = self._fallback(use, article_id)
        mention.needs_review = True
        mention.review_data_json = {
            "bucket": "needs_review",
            "entry": {
                "location": original_name,
                "type": location_type,
                "components": {},
                "geocoded": False,
                "original_text": use.sentence,
                PLACE_NAME_FALLBACK_KEY: fallback.model_dump(mode="json"),
            },
        }
        session.add(mention)
        session.flush()
        mention_id = int(mention.id or 0)
        if not same_place and not self._occurrences(mention_id):
            self._copy_text(mention, old_occurrences, original_name)
        record = SubstratePlaceNameAnswerUse(
            project_id=use.project_id,
            article_id=article_id,
            story_key=use.story_key,
            run_id=use.run_id,
            original_name=original_name,
            location_type=location_type,
            answer_id=use.answer_id,
            review_reason=ReviewReason.undone.value,
            story_code=use.story_code,
            spelling_code=use.spelling_code,
            sentence=use.sentence,
            mention_id=mention_id,
            location_id=location.id,
            added_mention=added_mention,
            added_location=is_new,
        )
        session.add(record)
        session.flush()
        session.add(
            SubstrateLocationMentionSource(
                mention_id=mention_id,
                use_id=record.id,
                original_name=original_name,
                location_type=location_type,
            )
        )
        session.flush()
        self._changed_mentions.add(mention_id)
        self.result.for_review.append(self._mention_item(mention, original_name))

    def _mention_for_review(
        self, old: SubstrateLocationMention, location: SubstrateLocation
    ) -> SubstrateLocationMention:
        row = SubstrateLocationMention
        mention = self.session.exec(
            select(row).where(
                col(row.article_id) == old.article_id, col(row.location_id) == location.id
            )
        ).first()
        if mention is None:
            mention = row(article_id=old.article_id, location_id=int(location.id or 0))
        elif not mention.deleted:
            return mention
        mention.deleted = mention.edited = mention.added = False
        mention.role_in_story, mention.nature = old.role_in_story, old.nature
        mention.nature_secondary_tags_json = list(old.nature_secondary_tags_json or [])
        mention.extent = None  # the place has no shape
        mention.source_kind = "agate_geocode"
        mention.source_details_json = {
            key: value
            for key, value in (old.source_details_json or {}).items()
            if key in ("run_id", "graph_id")
        }
        mention.updated_at = datetime.now(UTC)
        return mention

    def _copy_text(
        self,
        mention: SubstrateLocationMention,
        occurrences: Sequence[SubstrateLocationMentionOccurrence],
        original_name: str,
    ) -> None:
        """Give the place for review the words of the story that had this name."""
        key = spelling_key(original_name)
        texts: list[_Text] = [
            (row.mention_text, row.quote_text, row.start_char, row.end_char, list(row.labels_json))
            for row in occurrences
            if _answered_name(row) == key
        ] or [(original_name, None, None, None, [])]
        self._write_text(mention, texts, {ANSWERED_NAME_KEY: original_name})

    def _write_text(
        self, mention: SubstrateLocationMention, texts: list[_Text], details: dict[str, Any]
    ) -> None:
        article = self._article(int(mention.article_id))
        article_text = str(article.text or "") if article is not None else ""
        for order, (mention_text, quote, old_start, old_end, labels) in enumerate(texts):
            # The story can have a new text since the old mention was saved.
            old_span = None if old_start is None or old_end is None else (old_start, old_end)
            span = find_proven_occurrence_span(
                article_text=article_text,
                evidence_texts=(mention_text,),
                proposed_span=old_span,
            )
            start, end = span or (None, None)
            self.session.add(
                SubstrateLocationMentionOccurrence(
                    location_mention_id=int(mention.id or 0),
                    source_kind="system_extraction",
                    source_details_json=details,
                    mention_text=mention_text,
                    quote_text=quote,
                    start_char=start,
                    end_char=end,
                    occurrence_order=order,
                    labels_json=labels,
                )
            )

    def _fallback(self, use: SubstratePlaceNameAnswerUse, article_id: int) -> PlaceNameFallback:
        answer = self.session.get(StylebookPlaceNameAnswer, use.answer_id) or self.answer
        article = self._article(article_id)
        return PlaceNameFallback(
            original_name=use.original_name,
            location_type=use.location_type,
            kind=answer.kind,
            county_state=answer.county_state,
            term="" if answer.story_key else answer.name_text,
            code=answer.code,
            answer_id=use.answer_id,
            story_keys=(use.story_key,),
            text_hash=text_hash(str(article.text or "") if article is not None else ""),
            story_code=use.story_code,
            spelling_code=use.spelling_code,
            sentence=use.sentence,
            review_reason=ReviewReason.undone,
        )

    def _list_mentions_of_editors(self) -> None:
        ids = {
            int(mention_id)
            for use in self.uses.values()
            for mention_id in (use.mention_id, use.kept_mention_id)
            if mention_id is not None
        }
        row = SubstrateLocationMention
        for chunk in _chunks(ids):
            found = self.session.exec(
                select(row, SubstrateLocation.name)
                .join(SubstrateLocation, col(SubstrateLocation.id) == col(row.location_id))
                .where(
                    col(row.id).in_(chunk),
                    col(row.deleted).is_(False),
                    or_(col(row.edited).is_(True), col(row.added).is_(True)),
                )
                .order_by(col(row.id))
            ).all()
            for mention, name in found:
                self.result.kept.append(
                    self._mention_item(mention, name, "A person changed it in this story.")
                )

    # --- places and records -----------------------------------------------------------------

    def _remove_places(self) -> None:
        session, row = self.session, SubstrateLocation
        for chunk in _chunks(u.location_id for u in self.uses.values() if u.location_id):
            places = session.exec(
                select(row)
                .where(col(row.id).in_(chunk), col(row.added_by_place_answer).is_(True))
                .order_by(col(row.id))
                .with_for_update()
                .execution_options(populate_existing=True)
            ).all()
            for place in places:
                item = UndoItem("place", str(place.id), place.name)
                why = self._why_place_stays(place)
                if why is not None:
                    self.result.kept.append(UndoItem(item.kind, item.id, item.name, why=why))
                    continue
                self._unlink(place)
                dispose_orphan_substrate_without_requeue(
                    session, location=place, provenance=_PROVENANCE
                )
                self.result.removed.append(item)
        session.flush()

    def _why_place_stays(self, place: SubstrateLocation) -> str | None:
        if place.edited_by_person or substrate_has_editorial_geometry_override(place):
            return "A person changed it."
        row = SubstrateLocationMention
        articles = set(
            self.session.exec(
                select(row.article_id).where(
                    col(row.location_id) == place.id, col(row.deleted).is_(False)
                )
            ).all()
        )
        if articles - self._changed_articles:
            return "Another story uses it."
        if articles:
            return "The story still uses it."
        return None

    def _unlink(self, place: SubstrateLocation) -> None:
        """End the link. The record and its aliases do not change: other places can need them."""
        record_id = place.stylebook_location_canonical_id
        if record_id is None:
            return
        record = self.session.get(StylebookLocationCanonical, record_id)
        place.stylebook_location_canonical_id = None
        place.canonical_link_status = CANONICAL_LINK_UNLINKED
        self.session.add(place)
        if record is not None:
            record_canonical_evidence_changed(
                self.session,
                stylebook_id=int(record.stylebook_id),
                entity_type="location",
                canonical_id=str(record.id),
                label=str(record.label),
                change="substrate_unlinked",
            )
        self.session.flush()

    def _remove_records(self) -> None:
        session, row = self.session, StylebookLocationCanonical
        for chunk in _chunks(u.canonical_id for u in self.uses.values() if u.canonical_id):
            records = session.exec(
                select(row)
                .where(col(row.id).in_(chunk), col(row.added_by_place_answer).is_(True))
                .order_by(col(row.id))
                .execution_options(populate_existing=True)
            ).all()
            for record in records:
                item = UndoItem("record", str(record.id), record.label)
                why = self._why_record_stays(record)
                if why is not None:
                    self.result.kept.append(UndoItem(item.kind, item.id, item.name, why=why))
                    continue
                delete_unused_location_canonical(
                    session, stylebook_id=int(record.stylebook_id), canon=record
                )
                session.flush()
                self.result.removed.append(item)

    def _why_record_stays(self, record: StylebookLocationCanonical) -> str | None:
        record_id = str(record.id)

        def exists(statement: Any) -> bool:
            return self.session.exec(statement.limit(1)).first() is not None

        activity, alias = StylebookActivity, StylebookLocationAlias
        if (
            exists(
                select(activity.id).where(
                    col(activity.stylebook_id) == record.stylebook_id,
                    col(activity.actor_type) != "system",
                    or_(
                        and_(
                            col(activity.entity_type) == "location",
                            col(activity.entity_id) == record_id,
                        ),
                        and_(
                            col(activity.related_entity_type) == "location",
                            col(activity.related_entity_id) == record_id,
                        ),
                    ),
                )
            )
            or exists(
                select(alias.id).where(
                    col(alias.location_canonical_id) == record_id,
                    col(alias.provenance) != _MACHINE_ALIAS,
                )
            )
            or exists(
                select(StylebookLocationMeta.id).where(
                    col(StylebookLocationMeta.stylebook_location_canonical_id) == record_id
                )
            )
        ):
            return "A person changed it."
        if exists(
            select(SubstrateLocation.id).where(
                col(SubstrateLocation.stylebook_location_canonical_id) == record_id
            )
        ):
            return "Another saved place is linked to it."
        if self._has_connection_from_elsewhere(record_id):
            return "It has a connection that does not come from these stories."
        return None

    def _has_connection_from_elsewhere(self, record_id: str) -> bool:
        edge, evidence = StylebookConnection, StylebookConnectionEvidence
        edge_ids = self.session.exec(
            select(edge.id).where(
                col(edge.closed_at).is_(None),
                or_(
                    and_(
                        col(edge.from_entity_type) == "location",
                        col(edge.from_entity_id) == record_id,
                    ),
                    and_(
                        col(edge.to_entity_type) == "location",
                        col(edge.to_entity_id) == record_id,
                    ),
                ),
            )
        ).all()
        for edge_id in edge_ids:
            rows = self.session.exec(
                select(evidence.article_id, evidence.source).where(
                    col(evidence.connection_id) == edge_id
                )
            ).all()
            if not rows or any(
                source == "manual" or article_id not in self._used_articles()
                for article_id, source in rows
            ):
                return True
        return False

    def _used_articles(self) -> set[int]:
        return {int(use.article_id) for use in self.uses.values()}

    # --- search -----------------------------------------------------------------------------

    def _renew_search_entries(self, had_entries: set[int]) -> None:
        document = SubstrateLocationSemanticDocument
        for chunk in _chunks(self._changed_mentions):
            self.session.exec(
                delete(document).where(col(document.location_mention_id).in_(chunk))
            )
        for article_id in sorted(self._changed_articles & had_entries):
            article = self._article(article_id)
            if article is not None:
                request_rebuild(
                    self.session, project_id=int(article.project_id), article_id=article_id
                )
        self.session.flush()

    # --- small helpers ----------------------------------------------------------------------

    def _article(self, article_id: int) -> SubstrateArticle | None:
        if article_id not in self._articles:
            self._articles[article_id] = self.session.get(SubstrateArticle, article_id)
        return self._articles[article_id]

    def _mention_item(
        self, mention: SubstrateLocationMention, name: str, why: str | None = None
    ) -> UndoItem:
        article = self._article(int(mention.article_id))
        return UndoItem(
            "mention",
            str(mention.id),
            name,
            article_id=int(mention.article_id),
            story=(article.headline or None) if article is not None else None,
            story_url=article.url if article is not None else None,
            why=why,
        )


def _answered_name(occurrence: SubstrateLocationMentionOccurrence) -> str:
    return spelling_key(str((occurrence.source_details_json or {}).get(ANSWERED_NAME_KEY) or ""))


__all__ = [
    "AnswerAlreadyUndoneError",
    "AnswerNotFoundError",
    "UndoItem",
    "UndoResult",
    "undo_answer",
]
