"""Saved answers for the parts of a place name that the parser cannot read.

The parser reads "Los Angeles, CA" with rules. It cannot read "Los Angeles, Calif.", and it cannot
know which Columbia a story means. A model answers then, and this module saves the answer and
finds it again. It calls no model. ``docs/architecture/place-name-fallback.md`` has the steps.

A learned spelling is a term with one meaning in the organization ("Calif."). An answer for one
story is for a name with no such term ("Columbia").
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from hashlib import sha256

import pycountry
from backfield_db import BackfieldOrganization, BackfieldProject, StylebookPlaceNameAnswer
from backfield_db.place_answer_models import (
    NOTICE_EMAIL,
    NOTICE_SLACK,
    PLACE_ANSWER_ACTIVE,
    PLACE_ANSWER_KIND_COUNTY,
    PLACE_ANSWER_KIND_STATE_OR_COUNTRY,
    PLACE_ANSWER_UNDONE,
)
from backfield_db.text_sanitize import strip_nul_bytes
from pydantic import BaseModel
from sqlmodel import Session, col, select

from backfield_entities.entities.location.notice_settings import notice_settings
from backfield_entities.entities.location.place_name_notices import add_answer_notice
from backfield_entities.geo.boundary_lookup import CountyUnit, find_counties
from backfield_entities.geo.place_write_lock import hold_place_writes
from backfield_entities.ingest.article_external_identity import same_story

#: The slug of the one organization whose stories may ask a model. Empty means nobody.
FALLBACK_ORGANIZATION_ENV = "BACKFIELD_PLACE_NAME_FALLBACK_ORGANIZATION"

#: Only these countries have their states in the list.
COUNTRIES_WITH_STATES = ("US", "CA")


class ReviewReason(StrEnum):
    """Why a place that needed an answer went to review."""

    undone = "answer_undone"
    not_sure = "model_not_sure"
    bad_answer = "model_answer_not_in_list"
    call_failed = "model_call_failed"
    spelling_not_confirmed = "spelling_not_confirmed"
    spelling_check_failed = "spelling_check_failed"
    spelling_conflict = "spelling_has_another_meaning"
    still_missing = "part_still_missing"
    point_elsewhere = "point_in_another_state_or_country"
    point_unknown = "point_state_or_country_unknown"
    other_boundary = "same_name_with_another_boundary"
    geocoder = "geocoder_review"


#: What an editor reads. The codes are for the program.
REVIEW_MESSAGES: dict[ReviewReason, str] = {
    ReviewReason.undone: "An editor undid the answer for this name.",
    ReviewReason.not_sure: "The AI was not sure which place the story means.",
    ReviewReason.bad_answer: "The AI gave an answer that is not possible for this place.",
    ReviewReason.call_failed: "The AI did not answer.",
    ReviewReason.spelling_not_confirmed: "The AI read this spelling in two different ways.",
    ReviewReason.spelling_check_failed: "The AI did not answer a second question about it.",
    ReviewReason.spelling_conflict: "This spelling already has another meaning.",
    ReviewReason.still_missing: "The state or county is still missing.",
    ReviewReason.point_elsewhere: "The point on the map is in another state or country.",
    ReviewReason.point_unknown: "The state of the point on the map is not known.",
    ReviewReason.other_boundary: "A place with the same name has another outline.",
    ReviewReason.geocoder: "The map search found no good match.",
}


def spelling_key(value: str) -> str:
    """The form in which spellings and names are saved and compared.

    It has no periods, no extra spaces, and no upper case, so ``CALIF`` and ``Calif.`` are one.
    ``N. M.`` is ``nm``, like ``N.M.``.
    """
    initials = re.sub(r"\b(\w\.)\s+(?=\w(?:\.|$))", r"\1", strip_nul_bytes(value))
    spaced = re.sub(r"\s+", " ", initials.replace(".", "")).strip()
    return re.sub(r"\s*,\s*", ", ", spaced).strip(" ,").casefold()


@dataclass(frozen=True)
class Unit:
    """One entry of a list that a model chooses from."""

    code: str
    name: str


@lru_cache(maxsize=1)
def country_units() -> tuple[Unit, ...]:
    return tuple(
        sorted(
            (
                Unit(str(c.alpha_2), str(getattr(c, "common_name", "") or c.name))
                for c in pycountry.countries
            ),
            key=lambda unit: unit.code,
        )
    )


@lru_cache(maxsize=8)
def state_units(country: str) -> tuple[Unit, ...]:
    """The states, provinces, and territories of the United States or Canada, with DC."""
    if country not in COUNTRIES_WITH_STATES:
        return ()
    found = pycountry.subdivisions.get(country_code=country) or []
    return tuple(sorted((Unit(str(s.code), str(s.name)) for s in found), key=lambda u: u.code))


def all_units() -> tuple[Unit, ...]:
    """The fixed list for the check of a spelling."""
    return (*state_units("US"), *state_units("CA"), *country_units())


#: The parts of the United States that ISO also lists as countries.
_US_TERRITORIES = frozenset({"AS", "GU", "MP", "PR", "UM", "VI"})


def same_unit(left: str, right: str) -> bool:
    """True for one place with two codes: Puerto Rico is ``PR`` and also ``US-PR``."""

    def one_code(code: str) -> str:
        return f"US-{code}" if code in _US_TERRITORIES else code

    return one_code(left) == one_code(right)


def unit_in(units: Iterable[Unit], code: str) -> Unit | None:
    """The entry of the list that means the same place as the code."""
    return next((unit for unit in units if same_unit(unit.code, code)), None)


def text_hash(article_text: str) -> str:
    return sha256(strip_nul_bytes(article_text).encode()).hexdigest()


def fallback_organization_slug() -> str:
    return os.environ.get(FALLBACK_ORGANIZATION_ENV, "").strip()


def why_fallback_is_off(session: Session, organization_id: int) -> str | None:
    """A sentence for the reader, or None when the fallback is on.

    Nobody may learn a spelling that no editor hears about. So the fallback needs both
    destinations of the notices, and it is on only for the organization that they are for.
    """
    slug = fallback_organization_slug()
    organization = session.get(BackfieldOrganization, organization_id)
    if not slug or organization is None or organization.slug != slug:
        return "The AI is turned off."
    settings = notice_settings()
    if settings.organization != slug:
        return "The AI is off, because the messages about new answers are not set up."
    missing = [
        name
        for key, name in ((NOTICE_EMAIL, "email"), (NOTICE_SLACK, "Slack"))
        if key not in settings.destinations
    ]
    if missing:
        return (
            f"The AI is off, because the {' and '.join(missing)} "
            f"{'address' if len(missing) == 1 else 'addresses'} for the messages about new "
            f"answers {'is' if len(missing) == 1 else 'are'} missing or wrong."
        )
    return None


def fallback_is_on(session: Session, organization_id: int) -> bool:
    return why_fallback_is_off(session, organization_id) is None


def fallback_is_on_for_project(session: Session, project_id: int) -> bool:
    project = session.get(BackfieldProject, project_id)
    return project is not None and fallback_is_on(session, int(project.organization_id))


def county_list(
    session: Session, *, organization_id: int, state_code: str
) -> tuple[CountyUnit, ...]:
    """The counties of a state in the boundary data. Empty when there are none."""
    country, _, abbr = state_code.partition("-")
    if country != "US" or not abbr:
        return ()
    name = next((unit.name for unit in state_units("US") if unit.code == state_code), "")
    return find_counties(session, organization_id=organization_id, state_name=name)


@dataclass(frozen=True)
class AnswerScope:
    """Where to look for the answers of one place name in one story.

    ``story_keys`` are all the names that the story is known by. The first one is saved.
    """

    organization_id: int
    story_keys: tuple[str, ...]
    text_hash: str
    location_type: str
    original_name: str
    kind: str
    county_state: str = ""


#: The key of a ``PlaceNameFallback`` in a place entry, from the extraction to the save.
PLACE_NAME_FALLBACK_KEY = "place_name_fallback"


class PlaceNameFallback(BaseModel):
    """What the extraction found out about a name that the rules could not read.

    With ``review_reason`` the place is unresolved: it is not geocoded, and it is saved for review.
    """

    original_name: str
    location_type: str
    kind: str
    county_state: str = ""
    #: The part of the name that the rules could not read. An undone spelling is looked up by it.
    term: str = ""
    code: str = ""
    answer_id: int | None = None
    story_keys: tuple[str, ...]
    text_hash: str
    story_code: str | None = None
    spelling_code: str | None = None
    sentence: str = ""
    review_reason: ReviewReason | None = None
    review_detail: str | None = None

    def scope(self, organization_id: int) -> AnswerScope:
        return AnswerScope(
            organization_id=organization_id,
            story_keys=self.story_keys,
            text_hash=self.text_hash,
            location_type=self.location_type,
            original_name=self.original_name,
            kind=self.kind,
            county_state=self.county_state,
        )

    def for_review(self, reason: ReviewReason, detail: str | None = None) -> PlaceNameFallback:
        return self.model_copy(update={"review_reason": reason, "review_detail": detail})


def fallback_of_entry(entry: Mapping[str, object]) -> PlaceNameFallback | None:
    raw = entry.get(PLACE_NAME_FALLBACK_KEY)
    return PlaceNameFallback.model_validate(raw) if isinstance(raw, dict) else None


@dataclass(frozen=True)
class SavedAnswer:
    id: int
    code: str
    name_text: str
    is_spelling: bool


@dataclass(frozen=True)
class NewAnswer:
    """What the first story with an answer says about it."""

    code: str
    reason: str
    project_id: int
    sentence: str
    model: str


class SaveStatus(StrEnum):
    saved = "saved"
    #: Another run or story saved an answer first.
    found = "found"
    undone = "undone"


@dataclass(frozen=True)
class SaveResult:
    status: SaveStatus
    answer: SavedAnswer | None = None
    #: The code of a spelling that an editor undid.
    undone_code: str | None = None


def _saved(row: StylebookPlaceNameAnswer) -> SavedAnswer:
    return SavedAnswer(int(row.id or 0), row.code, row.name_text, is_spelling=not row.story_key)


def _story_rows(session: Session, scope: AnswerScope) -> Sequence[StylebookPlaceNameAnswer]:
    if not scope.story_keys:
        return []
    answer = StylebookPlaceNameAnswer
    return session.exec(
        select(answer)
        .where(
            col(answer.organization_id) == scope.organization_id,
            col(answer.story_key).in_(scope.story_keys),
            col(answer.name_key) == spelling_key(scope.original_name),
        )
        .order_by(col(answer.id))
    ).all()


def _spelling_row(
    session: Session, scope: AnswerScope, term: str
) -> StylebookPlaceNameAnswer | None:
    answer = StylebookPlaceNameAnswer
    if not spelling_key(term):
        return None
    return session.exec(
        select(answer).where(
            col(answer.organization_id) == scope.organization_id,
            col(answer.story_key) == "",
            col(answer.text_hash) == "",
            col(answer.location_type) == "",
            col(answer.kind) == scope.kind,
            col(answer.county_state) == scope.county_state,
            col(answer.name_key) == spelling_key(term),
        )
    ).first()


def has_undone_answer(session: Session, scope: AnswerScope, *, term: str = "") -> bool:
    """True when an editor undid the answer for this name in this story, or for the term.

    The undone answer of a story is for the name with any text and with any type.
    """
    if any(row.status == PLACE_ANSWER_UNDONE for row in _story_rows(session, scope)):
        return True
    # The story can be known by another name now, when no article was saved with the first one.
    answer = StylebookPlaceNameAnswer
    undone = session.exec(
        select(answer).where(
            col(answer.organization_id) == scope.organization_id,
            col(answer.story_key) != "",
            col(answer.name_key) == spelling_key(scope.original_name),
            col(answer.status) == PLACE_ANSWER_UNDONE,
        )
    ).all()
    if any(same_story((row.story_key, *row.story_keys), scope.story_keys) for row in undone):
        return True
    spelling = _spelling_row(session, scope, term)
    return spelling is not None and spelling.status == PLACE_ANSWER_UNDONE


def organization_has_undone_answers(session: Session, organization_id: int) -> bool:
    answer = StylebookPlaceNameAnswer
    return (
        session.exec(
            select(answer.id)
            .where(
                col(answer.organization_id) == organization_id,
                col(answer.status) == PLACE_ANSWER_UNDONE,
            )
            .limit(1)
        ).first()
        is not None
    )


def find_active_answers(
    session: Session, scope: AnswerScope, *, term: str = ""
) -> list[SavedAnswer]:
    """The answers that can be used, the one for this story and this text first."""
    found = [
        _saved(row)
        for row in _story_rows(session, scope)
        if row.status == PLACE_ANSWER_ACTIVE
        and row.text_hash == scope.text_hash
        and row.location_type == scope.location_type
        and row.kind == scope.kind
        and row.county_state == scope.county_state
    ]
    spelling = _spelling_row(session, scope, term)
    if spelling is not None and spelling.status == PLACE_ANSWER_ACTIVE:
        found.append(_saved(spelling))
    return found


def save_answer(
    session: Session, scope: AnswerScope, new: NewAnswer, *, unread_part: str, learn: bool
) -> SaveResult:
    """Save a learned spelling for the unread part, or an answer for this story.

    The transaction must be a new one, and the caller commits it. It takes the lock of the
    organization and looks for an undone answer first. The answer that was saved first stays.
    """
    hold_place_writes(session, organization_id=scope.organization_id)
    if has_undone_answer(session, scope, term=unread_part):
        spelling = _spelling_row(session, scope, unread_part)
        return SaveResult(SaveStatus.undone, undone_code=spelling.code if spelling else None)
    term = unread_part if learn else ""
    # Another run of this story can have saved an answer for the story, also when this run
    # learned a spelling.
    earlier = next(iter(find_active_answers(session, scope, term=term)), None)
    if earlier is not None:
        return SaveResult(SaveStatus.found, earlier)
    text = term or scope.original_name
    row = StylebookPlaceNameAnswer(
        organization_id=scope.organization_id,
        story_key="" if term else scope.story_keys[0],
        story_keys=[] if term else list(scope.story_keys),
        text_hash="" if term else scope.text_hash,
        location_type="" if term else scope.location_type,
        kind=scope.kind,
        county_state=scope.county_state,
        name_key=spelling_key(text),
        name_text=strip_nul_bytes(text),
        code=new.code,
        reason=strip_nul_bytes(new.reason),
        first_project_id=new.project_id,
        first_story_key=scope.story_keys[0],
        first_sentence=strip_nul_bytes(new.sentence),
        first_full_name=strip_nul_bytes(scope.original_name),
        model=new.model,
        status=PLACE_ANSWER_ACTIVE,
    )
    session.add(row)
    session.flush()
    add_answer_notice(session, row)
    return SaveResult(SaveStatus.saved, _saved(row))


__all__ = [
    "COUNTRIES_WITH_STATES",
    "FALLBACK_ORGANIZATION_ENV",
    "PLACE_ANSWER_KIND_COUNTY",
    "PLACE_ANSWER_KIND_STATE_OR_COUNTRY",
    "PLACE_NAME_FALLBACK_KEY",
    "PlaceNameFallback",
    "REVIEW_MESSAGES",
    "AnswerScope",
    "NewAnswer",
    "ReviewReason",
    "SaveResult",
    "SaveStatus",
    "SavedAnswer",
    "Unit",
    "all_units",
    "country_units",
    "county_list",
    "fallback_is_on",
    "fallback_is_on_for_project",
    "fallback_of_entry",
    "fallback_organization_slug",
    "find_active_answers",
    "has_undone_answer",
    "organization_has_undone_answers",
    "same_unit",
    "save_answer",
    "spelling_key",
    "state_units",
    "text_hash",
    "unit_in",
    "why_fallback_is_off",
]
