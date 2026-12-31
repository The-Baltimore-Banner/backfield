"""What the Stylebook shows about saved place name answers and unresolved places.

Every function takes the organization and returns only its rows. Nothing here writes.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from backfield_db import (
    BackfieldProject,
    Stylebook,
    StylebookPlaceNameAnswer,
    StylebookPlaceNameNotice,
    StylebookPlaceNameNoticeDelivery,
    StylebookPlaceNameUndo,
    SubstrateArticle,
    SubstrateLocationMention,
    SubstratePlaceNameAnswerUse,
)
from backfield_db.boundary_models import BackfieldBoundary, BackfieldBoundaryLayer
from backfield_db.place_answer_models import (
    NOTICE_EMAIL,
    NOTICE_SLACK,
    PLACE_ANSWER_KIND_COUNTY,
    PLACE_ANSWER_UNDONE,
)
from sqlalchemy import func, or_
from sqlmodel import Session, col, select

from backfield_entities.entities.location.place_name_answers import (
    COUNTRIES_WITH_STATES,
    REVIEW_MESSAGES,
    ReviewReason,
    all_units,
    county_list,
    spelling_key,
    unit_in,
)
from backfield_entities.ingest.article_external_identity import articles_of_keys

AnswerKind = Literal["spelling", "story"]
UnresolvedState = Literal["waiting", "solved", "gone"]


@dataclass(frozen=True)
class StoryInfo:
    title: str | None
    url: str | None


@dataclass(frozen=True)
class NoticeInfo:
    """What happened to the message about an entry: "waiting", "sent", or "failed"."""

    id: int
    email: str
    slack: str


@dataclass(frozen=True)
class AnswerInfo:
    id: int
    kind: AnswerKind
    #: The spelling ("Calif."), or the name in the story ("Columbia").
    name: str
    full_name: str
    #: "state", "county", or "country": what the rules did not find.
    part: str
    meaning: str
    #: How the AI read the whole name: "Columbia, Maryland". For a spelling it is the meaning.
    read_as: str
    #: The spellings that the rules know for it: "CA" and "California".
    known_spellings: list[str]
    #: The state of a county, such as "Maryland".
    within: str | None
    story: StoryInfo
    sentence: str
    story_count: int
    created_at: datetime
    undone: bool
    undone_at: datetime | None
    undone_by: str | None
    notice: NoticeInfo | None


@dataclass(frozen=True)
class UseInfo:
    """One place of one story. ``state`` is empty when the place did not go to review."""

    id: int
    name: str
    story: StoryInfo
    sentence: str
    created_at: datetime
    reason: str | None
    state: UnresolvedState | None
    #: The answer that was used, and the two readings of the model when they did not agree.
    answer_id: int | None
    answer_meaning: str | None
    answer_undone: bool
    story_meaning: str | None
    spelling_meaning: str | None
    project_name: str
    project_slug: str
    stylebook_slug: str | None
    notice: NoticeInfo | None


@dataclass(frozen=True)
class AnswerPage:
    items: list[AnswerInfo]
    total: int


@dataclass(frozen=True)
class UsePage:
    items: list[UseInfo]
    total: int


class _Names:
    """Readable names for the codes of an answer."""

    def __init__(self, session: Session, organization_id: int) -> None:
        self.session = session
        self.organization_id = organization_id
        self._counties: dict[str, dict[str, str]] = {}

    def of(self, code: str, county_state: str = "") -> str:
        if county_state:
            if county_state not in self._counties:
                found = county_list(
                    self.session, organization_id=self.organization_id, state_code=county_state
                )
                self._counties[county_state] = {c.code: c.name for c in found}
            state = self.of(county_state)
            name = self._counties[county_state].get(code)
            return f"{name}, {state}" if name else f"a county in {state}"
        if code.isdigit():
            return self._county(code)
        unit = unit_in(all_units(), code)
        return unit.name if unit is not None else code

    def _county(self, code: str) -> str:
        """A use record has the code of a county and not its state."""
        name = self.session.exec(
            select(BackfieldBoundary.name)
            .join(
                BackfieldBoundaryLayer,
                col(BackfieldBoundaryLayer.id) == col(BackfieldBoundary.layer_id),
            )
            .where(
                col(BackfieldBoundary.unit_type) == "county",
                col(BackfieldBoundary.external_id) == code,
                or_(
                    col(BackfieldBoundaryLayer.organization_id).is_(None),
                    col(BackfieldBoundaryLayer.organization_id) == self.organization_id,
                ),
            )
            .limit(1)
        ).first()
        return name or "another county"

    def optional(self, code: str | None, county_state: str = "") -> str | None:
        return self.of(code, county_state) if code else None


def _story_of_key(key: str) -> StoryInfo:
    """A story without an article row. Its key can have the URL."""
    try:
        parts = json.loads(key)
    except ValueError:
        return StoryInfo(None, None)
    if isinstance(parts, list) and len(parts) == 3 and parts[1] == "url":
        return StoryInfo(None, str(parts[2]))
    return StoryInfo(None, None)


def list_answers(
    session: Session, *, organization_id: int, kind: AnswerKind, limit: int, offset: int
) -> AnswerPage:
    """The learned spellings, or the answers for one story. The newest is first."""
    row = StylebookPlaceNameAnswer
    of_kind = col(row.story_key) == "" if kind == "spelling" else col(row.story_key) != ""
    where = (col(row.organization_id) == organization_id, of_kind)
    rows = session.exec(
        select(row).where(*where).order_by(col(row.id).desc()).limit(limit).offset(offset)
    ).all()
    # After the rows, so that an answer that is saved in between is counted.
    total = int(session.exec(select(func.count()).select_from(row).where(*where)).one())
    return AnswerPage(_answers(session, organization_id, rows), total)


def get_answer(session: Session, *, organization_id: int, answer_id: int) -> AnswerInfo | None:
    found = get_answers(session, organization_id=organization_id, answer_ids=[answer_id])
    return found.get(answer_id)


def get_answers(
    session: Session, *, organization_id: int, answer_ids: Iterable[int]
) -> dict[int, AnswerInfo]:
    row = StylebookPlaceNameAnswer
    found = session.exec(
        select(row).where(
            col(row.id).in_(set(answer_ids)), col(row.organization_id) == organization_id
        )
    ).all()
    return {info.id: info for info in _answers(session, organization_id, found)}


def _notices(session: Session, column: Any, ids: Iterable[int]) -> dict[int, NoticeInfo]:
    """The status of the messages, by the id of the answer or of the use record."""
    notice, delivery = StylebookPlaceNameNotice, StylebookPlaceNameNoticeDelivery
    states: dict[int, dict[str, str]] = {}
    notice_ids: dict[int, int] = {}
    for about, notice_id, destination, status in session.exec(
        select(column, notice.id, delivery.destination, delivery.status)
        .join(delivery, col(delivery.notice_id) == col(notice.id))
        .where(column.in_(set(ids)))
    ).all():
        states.setdefault(int(about), {})[destination] = status
        notice_ids[int(about)] = int(notice_id)
    return {
        about: NoticeInfo(notice_ids[about], found[NOTICE_EMAIL], found[NOTICE_SLACK])
        for about, found in states.items()
    }


#: The last part of a name that says only the country. The exact reading does not repeat it.
_COUNTRY_ENDINGS = frozenset({"us", "usa", "united states", "united states of america", "canada"})


def _read_as(row: StylebookPlaceNameAnswer, meaning: str) -> str:
    if not row.story_key or row.kind == PLACE_ANSWER_KIND_COUNTY or row.location_type == "country":
        return meaning
    parts = [part.strip() for part in row.name_text.split(",")]
    if len(parts) > 1 and spelling_key(parts[-1]) in _COUNTRY_ENDINGS:
        parts.pop()
    return ", ".join((*parts, meaning))


def _answers(
    session: Session, organization_id: int, rows: Sequence[StylebookPlaceNameAnswer]
) -> list[AnswerInfo]:
    ids = [int(row.id or 0) for row in rows]
    use, article = SubstratePlaceNameAnswerUse, SubstrateArticle
    row_of = StylebookPlaceNameAnswer
    used = (
        select(
            use.answer_id,
            func.count(func.distinct(use.article_id)),
            # The story with the saved sentence. The first use can be of another one.
            func.min(use.id).filter(col(use.story_key) == col(row_of.first_story_key)),
        )
        .join(row_of, col(row_of.id) == col(use.answer_id))
        .where(
            col(use.answer_id).in_(ids),
            # The record of an undo names the answer too, and it is no use of it.
            or_(
                col(use.review_reason).is_(None),
                col(use.review_reason) != ReviewReason.undone.value,
            ),
        )
        .group_by(col(use.answer_id))
    )
    counts: dict[int, int] = {}
    first_use: dict[int, int] = {}
    for answer_id, stories, first in session.exec(used).all():
        counts[int(answer_id)] = int(stories)
        if first is not None:
            first_use[int(answer_id)] = int(first)
    stories = {
        int(use_id): StoryInfo(headline or None, url)
        for use_id, headline, url in session.exec(
            select(use.id, article.headline, article.url)
            .join(article, col(article.id) == col(use.article_id))
            .where(col(use.id).in_(first_use.values()))
        ).all()
    }
    undos = {
        int(undo.id or 0): undo
        for undo in session.exec(
            select(StylebookPlaceNameUndo).where(
                col(StylebookPlaceNameUndo.id).in_([r.undo_id for r in rows if r.undo_id])
            )
        ).all()
    }
    names = _Names(session, organization_id)
    notices = _notices(session, col(StylebookPlaceNameNotice.answer_id), ids)
    result = []
    for row in rows:
        answer_id = int(row.id or 0)
        story = stories.get(first_use.get(answer_id, 0)) or _saved_story(session, row)
        undo = undos.get(int(row.undo_id or 0))
        is_county = row.kind == PLACE_ANSWER_KIND_COUNTY
        meaning = names.of(row.code, row.county_state)
        result.append(
            AnswerInfo(
                id=answer_id,
                kind="story" if row.story_key else "spelling",
                name=row.name_text,
                full_name=row.first_full_name,
                part="county" if is_county else _part(row.code),
                meaning=meaning,
                read_as=_read_as(row, meaning),
                known_spellings=[] if is_county else _known_spellings(row.code),
                within=names.optional(row.county_state),
                story=story,
                sentence=row.first_sentence,
                story_count=counts.get(answer_id, 0),
                created_at=row.created_at,
                undone=row.status == PLACE_ANSWER_UNDONE,
                undone_at=undo.created_at if undo is not None else None,
                undone_by=(undo.user_name or None) if undo is not None else None,
                notice=notices.get(answer_id),
            )
        )
    return result


def _saved_story(session: Session, row: StylebookPlaceNameAnswer) -> StoryInfo:
    """The first story of an answer, when its run stopped before it saved a use."""
    keys = list(dict.fromkeys((row.first_story_key, *(row.story_keys or []))))
    for key in keys:
        found = articles_of_keys(session, [key])
        article = session.get(SubstrateArticle, min(found)) if found else None
        if article is not None:
            return StoryInfo(article.headline or None, article.url)
    known = (_story_of_key(key) for key in keys)
    return next((story for story in known if story.url), StoryInfo(None, None))


def _known_spellings(code: str) -> list[str]:
    unit = unit_in(all_units(), code)
    if unit is None:
        return []
    _country, dash, state = unit.code.partition("-")
    return [state, unit.name] if dash else [unit.name]


def _part(code: str) -> str:
    country, dash, _state = code.partition("-")
    if not dash:
        return "country"
    return "province" if country == COUNTRIES_WITH_STATES[1] else "state"


def list_unresolved(
    session: Session, *, organization_id: int, limit: int, offset: int
) -> UsePage:
    """The places that went to review, with their present state. The newest is first.

    A place that was sent to review again with another result has one entry, the last one.
    """
    use = SubstratePlaceNameAnswerUse
    last = (
        select(func.max(use.id))
        .join(BackfieldProject, col(BackfieldProject.id) == col(use.project_id))
        .where(
            col(BackfieldProject.organization_id) == organization_id,
            col(use.review_reason).is_not(None),
        )
        .group_by(func.coalesce(use.mention_id, -col(use.id)))
    )
    ids = session.exec(
        select(use.id)
        .where(col(use.id).in_(last))
        .order_by(col(use.id).desc())
        .limit(limit)
        .offset(offset)
    ).all()
    total = int(session.exec(select(func.count()).select_from(last.subquery())).one())
    return UsePage(_uses(session, organization_id, ids), total)


def get_use(session: Session, *, organization_id: int, use_id: int) -> UseInfo | None:
    return get_uses(session, organization_id=organization_id, use_ids=[use_id]).get(use_id)


def get_uses(
    session: Session, *, organization_id: int, use_ids: Iterable[int]
) -> dict[int, UseInfo]:
    return {info.id: info for info in _uses(session, organization_id, use_ids)}


def _uses(session: Session, organization_id: int, ids: Iterable[int | None]) -> list[UseInfo]:
    use, mention, answer = (
        SubstratePlaceNameAnswerUse,
        SubstrateLocationMention,
        StylebookPlaceNameAnswer,
    )
    rows: Sequence[Any] = session.exec(
        select(use, BackfieldProject, Stylebook.slug, SubstrateArticle, mention, answer)
        .join(BackfieldProject, col(BackfieldProject.id) == col(use.project_id))
        .join(Stylebook, col(Stylebook.id) == col(BackfieldProject.stylebook_id), isouter=True)
        .join(SubstrateArticle, col(SubstrateArticle.id) == col(use.article_id), isouter=True)
        .join(
            mention,
            col(mention.id) == func.coalesce(use.kept_mention_id, use.mention_id),
            isouter=True,
        )
        .join(answer, col(answer.id) == col(use.answer_id), isouter=True)
        .where(
            col(use.id).in_([i for i in ids if i is not None]),
            col(BackfieldProject.organization_id) == organization_id,
        )
        .order_by(col(use.id).desc())
    ).all()
    names = _Names(session, organization_id)
    notices = _notices(
        session, col(StylebookPlaceNameNotice.use_id), [int(row[0].id or 0) for row in rows]
    )
    result = []
    for row, project, stylebook_slug, article, live, used in rows:
        county_state = used.county_state if used is not None else ""
        reason = REVIEW_MESSAGES.get(row.review_reason) if row.review_reason else None
        disagreed = row.review_reason == ReviewReason.spelling_not_confirmed.value
        result.append(
            UseInfo(
                id=int(row.id),
                name=row.original_name,
                story=StoryInfo(article.headline or None, article.url)
                if article is not None
                else _story_of_key(row.story_key),
                sentence=row.sentence,
                created_at=row.created_at,
                reason=reason,
                state=_state(live) if row.review_reason else None,
                answer_id=row.answer_id,
                answer_meaning=names.of(used.code, county_state) if used is not None else None,
                answer_undone=used is not None and used.status == PLACE_ANSWER_UNDONE,
                story_meaning=names.optional(row.story_code) if disagreed else None,
                spelling_meaning=names.optional(row.spelling_code) if disagreed else None,
                project_name=project.name,
                project_slug=project.slug,
                stylebook_slug=stylebook_slug,
                notice=notices.get(int(row.id)),
            )
        )
    return result


def _state(mention: SubstrateLocationMention | None) -> UnresolvedState:
    if mention is None or mention.deleted:
        return "gone"
    return "waiting" if mention.needs_review else "solved"


__all__ = [
    "AnswerInfo",
    "AnswerPage",
    "NoticeInfo",
    "UseInfo",
    "UsePage",
    "get_answer",
    "get_answers",
    "get_use",
    "get_uses",
    "list_answers",
    "list_unresolved",
]
