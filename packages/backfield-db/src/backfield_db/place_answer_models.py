"""Saved answers for place names that the parser cannot read, and what each story did with them.

The parser reads a place name with rules. When the rules find no state, country, or county, a
model can be asked, and its answer is saved here. ``docs/architecture/place-name-fallback.md``
describes the steps.

The rows that a story added because of an answer can be removed later. So a use record holds plain
ids and no foreign keys to those rows: it is history, and it must not stop or follow a removal.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlmodel import Field, SQLModel

PLACE_ANSWER_KIND_STATE_OR_COUNTRY = "state_or_country"
PLACE_ANSWER_KIND_COUNTY = "county"
PLACE_ANSWER_ACTIVE = "active"
PLACE_ANSWER_UNDONE = "undone"


def _created_at() -> Column:
    return Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


def _text_key() -> Column:
    # Empty and not NULL, because a unique constraint treats two NULLs as different.
    return Column(Text, nullable=False, server_default="")


class StylebookPlaceNameAnswer(SQLModel, table=True):
    """One answer of a model: a learned spelling, or an answer for one story.

    A learned spelling ("Calif." is California) is for all stories of the organization. Its
    ``story_key``, ``text_hash``, and ``location_type`` are empty. An answer for one story
    ("Columbia" is in Maryland) has all three.

    An answer never changes. It is active or undone. An undone answer stays, so that the same
    spelling is not learned again. ``undo_id`` says who undid it and when.
    """

    __tablename__ = "stylebook_place_name_answer"
    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "story_key",
            "text_hash",
            "location_type",
            "kind",
            "county_state",
            "name_key",
            name="uq_stylebook_place_name_answer",
        ),
        CheckConstraint(
            "status IN ('active', 'undone')", name="ck_stylebook_place_name_answer_status"
        ),
        CheckConstraint(
            "kind IN ('state_or_country', 'county')", name="ck_stylebook_place_name_answer_kind"
        ),
        CheckConstraint(
            "(kind = 'county') = (county_state <> '')",
            name="ck_stylebook_place_name_answer_county_state",
        ),
        CheckConstraint(
            "(story_key = '') = (text_hash = '') AND (story_key = '') = (location_type = '')",
            name="ck_stylebook_place_name_answer_story_fields",
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    organization_id: int = Field(foreign_key="backfield_organization.id", ondelete="CASCADE")
    story_key: str = Field(default="", sa_column=_text_key())
    #: Every name that the first story was known by when the answer was saved. For an answer for
    #: one story, ``story_key`` is the first of them.
    story_keys: list[str] = Field(
        default_factory=list, sa_column=Column(JSON, nullable=False, server_default="[]")
    )
    text_hash: str = Field(default="", sa_column=_text_key())
    location_type: str = Field(default="", sa_column=_text_key())
    kind: str = Field(sa_column=Column(Text, nullable=False))
    #: The state of a county answer, such as ``US-MD``. A spelling has one meaning in each state.
    county_state: str = Field(default="", sa_column=_text_key())
    #: The spelling or the place name without periods, extra spaces, and upper case.
    name_key: str = Field(sa_column=Column(Text, nullable=False))
    name_text: str = Field(sa_column=Column(Text, nullable=False))
    code: str = Field(sa_column=Column(Text, nullable=False))
    reason: str = Field(default="", sa_column=_text_key())
    first_project_id: int | None = Field(
        default=None, foreign_key="backfield_project.id", ondelete="SET NULL", index=True
    )
    first_story_key: str = Field(sa_column=Column(Text, nullable=False))
    first_sentence: str = Field(default="", sa_column=_text_key())
    first_full_name: str = Field(sa_column=Column(Text, nullable=False))
    model: str = Field(sa_column=Column(Text, nullable=False))
    status: str = Field(
        default=PLACE_ANSWER_ACTIVE,
        sa_column=Column(Text, nullable=False, server_default=PLACE_ANSWER_ACTIVE),
    )
    undo_id: int | None = Field(
        default=None,
        foreign_key="stylebook_place_name_undo.id",
        ondelete="SET NULL",
        index=True,
    )
    created_at: datetime = Field(sa_column=_created_at())


class StylebookPlaceNameUndo(SQLModel, table=True):
    """One undo of an answer: who did it, when, what it removed, and what it kept.

    The undo of an answer for one story also undoes the other answers for that name in the story.
    Each of them has this row in ``undo_id``.
    """

    __tablename__ = "stylebook_place_name_undo"

    id: int | None = Field(default=None, primary_key=True)
    organization_id: int = Field(
        foreign_key="backfield_organization.id", ondelete="CASCADE", index=True
    )
    #: The answer that the person chose.
    answer_id: int = Field(sa_column=Column(Integer, nullable=False, index=True))
    user_id: int | None = Field(
        default=None, foreign_key="backfield_user.id", ondelete="SET NULL", index=True
    )
    #: The name of the person at that time. It stays when the account is deleted.
    user_name: str = Field(default="", sa_column=_text_key())
    result_json: dict[str, Any] = Field(sa_column=Column(JSON, nullable=False))
    created_at: datetime = Field(sa_column=_created_at())


class SubstratePlaceNameAnswerUse(SQLModel, table=True):
    """What one story did with one place name that the rules could not read.

    A place that got its state, country, or county has ``answer_id``. A place that went to review
    has ``review_reason``. It can have both, when the answer was good and its point was not.
    """

    __tablename__ = "substrate_place_name_answer_use"
    __table_args__ = (
        Index("ix_substrate_place_name_answer_use_answer", "answer_id"),
        Index("ix_substrate_place_name_answer_use_article", "article_id"),
        Index("ix_substrate_place_name_answer_use_mention", "mention_id"),
        Index("ix_substrate_place_name_answer_use_kept_mention", "kept_mention_id"),
    )

    id: int | None = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="backfield_project.id", ondelete="CASCADE", index=True)
    article_id: int = Field(sa_column=Column(Integer, nullable=False))
    story_key: str = Field(sa_column=Column(Text, nullable=False))
    run_id: str = Field(sa_column=Column(Text, nullable=False))
    original_name: str = Field(sa_column=Column(Text, nullable=False))
    location_type: str = Field(sa_column=Column(Text, nullable=False))
    answer_id: int | None = Field(default=None, sa_column=Column(Integer, nullable=True))
    review_reason: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    review_detail: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    #: The code that the model gave for the story, and the code that it gave for the spelling.
    story_code: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    spelling_code: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    sentence: str = Field(default="", sa_column=_text_key())
    mention_id: int | None = Field(default=None, sa_column=Column(Integer, nullable=True))
    #: The mention that a person kept when the person solved the review.
    kept_mention_id: int | None = Field(default=None, sa_column=Column(Integer, nullable=True))
    location_id: int | None = Field(default=None, sa_column=Column(Integer, nullable=True))
    canonical_id: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    added_mention: bool = Field(
        default=False, sa_column=Column(Boolean, nullable=False, server_default=text("false"))
    )
    added_location: bool = Field(
        default=False, sa_column=Column(Boolean, nullable=False, server_default=text("false"))
    )
    added_canonical: bool = Field(
        default=False, sa_column=Column(Boolean, nullable=False, server_default=text("false"))
    )
    created_at: datetime = Field(sa_column=_created_at())


class SubstrateLocationMentionSource(SQLModel, table=True):
    """Why a story has a mention now. ``use_id`` is empty when the rules read the name.

    A story names a place in more than one way ("Los Angeles, CA" and "Los Angeles, Calif."), and
    it still has one mention. A mention from before this table has no source, and a mention that a
    person added has none either.
    """

    __tablename__ = "substrate_location_mention_source"

    id: int | None = Field(default=None, primary_key=True)
    mention_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("substrate_location_mention.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    use_id: int | None = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("substrate_place_name_answer_use.id", ondelete="CASCADE"),
            nullable=True,
            index=True,
        ),
    )
    original_name: str = Field(sa_column=Column(Text, nullable=False))
    location_type: str = Field(default="", sa_column=_text_key())
    created_at: datetime = Field(sa_column=_created_at())


NOTICE_SPELLING = "spelling"
NOTICE_STORY = "story"
NOTICE_REVIEW = "review"
NOTICE_EMAIL = "email"
NOTICE_SLACK = "slack"
NOTICE_DESTINATIONS = (NOTICE_EMAIL, NOTICE_SLACK)
NOTICE_WAITING = "waiting"
NOTICE_SENT = "sent"
NOTICE_FAILED = "failed"


class StylebookPlaceNameNotice(SQLModel, table=True):
    """Something that the editors must hear about: a new answer, or a place that needs a person.

    It is saved in the transaction of the answer or of the use record. The text is written when it
    is sent, so it says what is true then.
    """

    __tablename__ = "stylebook_place_name_notice"
    __table_args__ = (
        CheckConstraint(
            "(kind IN ('spelling', 'story') AND answer_id IS NOT NULL AND use_id IS NULL) "
            "OR (kind = 'review' AND use_id IS NOT NULL AND answer_id IS NULL)",
            name="ck_stylebook_place_name_notice_kind",
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    organization_id: int = Field(
        foreign_key="backfield_organization.id", ondelete="CASCADE", index=True
    )
    kind: str = Field(sa_column=Column(Text, nullable=False))
    answer_id: int | None = Field(
        default=None,
        foreign_key="stylebook_place_name_answer.id",
        ondelete="CASCADE",
        unique=True,
    )
    use_id: int | None = Field(
        default=None,
        foreign_key="substrate_place_name_answer_use.id",
        ondelete="CASCADE",
        unique=True,
    )
    created_at: datetime = Field(sa_column=_created_at())


class StylebookPlaceNameNoticeDelivery(SQLModel, table=True):
    """One notice at one destination: email or Slack. ``sent`` is final."""

    __tablename__ = "stylebook_place_name_notice_delivery"
    __table_args__ = (
        CheckConstraint(
            "destination IN ('email', 'slack')",
            name="ck_stylebook_place_name_notice_delivery_destination",
        ),
        CheckConstraint(
            "status IN ('waiting', 'sent', 'failed')",
            name="ck_stylebook_place_name_notice_delivery_status",
        ),
        Index(
            "ix_stylebook_place_name_notice_delivery_open",
            "destination",
            "next_try_at",
            postgresql_where=text("status <> 'sent'"),
        ),
    )

    notice_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("stylebook_place_name_notice.id", ondelete="CASCADE"),
            primary_key=True,
        )
    )
    destination: str = Field(sa_column=Column(Text, primary_key=True))
    status: str = Field(
        default=NOTICE_WAITING,
        sa_column=Column(Text, nullable=False, server_default=NOTICE_WAITING),
    )
    attempts: int = Field(
        default=0, sa_column=Column(Integer, nullable=False, server_default=text("0"))
    )
    next_try_at: datetime = Field(sa_column=_created_at())
    #: A short code, such as ``HTTP 404``. Never text of the service, and never an address.
    error: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    sent_at: datetime | None = Field(
        default=None, sa_column=Column(DateTime(timezone=True), nullable=True)
    )


class StylebookPlaceNameNoticeSender(SQLModel, table=True):
    """Who sends to a destination now. A sender that stopped loses its turn at ``until``."""

    __tablename__ = "stylebook_place_name_notice_sender"

    organization_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("backfield_organization.id", ondelete="CASCADE"),
            primary_key=True,
        )
    )
    destination: str = Field(sa_column=Column(Text, primary_key=True))
    token: str = Field(sa_column=Column(Text, nullable=False))
    until: datetime = Field(sa_column=Column(DateTime(timezone=True), nullable=False))
