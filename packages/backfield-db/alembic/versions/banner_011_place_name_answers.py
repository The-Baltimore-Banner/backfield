"""Save the answers for place names that the parser cannot read.

Three tables: ``stylebook_place_name_answer`` has one row for each answer,
``substrate_place_name_answer_use`` has one row for each place of a story that needed an answer,
and ``substrate_location_mention_source`` says why a story has a mention.

``added_by_place_answer`` marks a place, a mention, or a catalog record that was added because of
an answer. Nothing clears the mark. Existing rows get ``false``.

The downgrade drops the tables and the marks. The saved answers are lost.

Banner fork revision. Fork revisions are namespaced ``banner_NNN_`` so they can never
collide with an upstream ``0NN_`` id; an upstream merge that forks the chain is
resolved with an ``alembic merge`` revision, never by re-pointing a ``down_revision``.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "banner_011_place_name_answers"
down_revision: str | None = "banner_010_cache_boundary"
branch_labels: Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ANSWER = "stylebook_place_name_answer"
_USE = "substrate_place_name_answer_use"
_SOURCE = "substrate_location_mention_source"
_MARKED = ("substrate_location", "substrate_location_mention", "stylebook_location_canonical")


def _id() -> sa.Column:
    return sa.Column("id", sa.Integer(), primary_key=True)


def _key(name: str) -> sa.Column:
    return sa.Column(name, sa.Text(), nullable=False, server_default="")


def _flag(name: str) -> sa.Column:
    return sa.Column(name, sa.Boolean(), nullable=False, server_default=sa.text("false"))


def _created_at() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def upgrade() -> None:
    op.create_table(
        _ANSWER,
        _id(),
        sa.Column(
            "organization_id",
            sa.Integer(),
            sa.ForeignKey("backfield_organization.id", ondelete="CASCADE"),
            nullable=False,
        ),
        _key("story_key"),
        _key("text_hash"),
        _key("location_type"),
        sa.Column("kind", sa.Text(), nullable=False),
        _key("county_state"),
        sa.Column("name_key", sa.Text(), nullable=False),
        sa.Column("name_text", sa.Text(), nullable=False),
        sa.Column("code", sa.Text(), nullable=False),
        _key("reason"),
        sa.Column(
            "first_project_id",
            sa.Integer(),
            sa.ForeignKey("backfield_project.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("first_story_key", sa.Text(), nullable=False),
        _key("first_sentence"),
        sa.Column("first_full_name", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="active"),
        _created_at(),
        sa.UniqueConstraint(
            "organization_id",
            "story_key",
            "text_hash",
            "location_type",
            "kind",
            "county_state",
            "name_key",
            name="uq_stylebook_place_name_answer",
        ),
        sa.CheckConstraint("status IN ('active', 'undone')", name=f"ck_{_ANSWER}_status"),
        sa.CheckConstraint("kind IN ('state_or_country', 'county')", name=f"ck_{_ANSWER}_kind"),
        sa.CheckConstraint(
            "(kind = 'county') = (county_state <> '')", name=f"ck_{_ANSWER}_county_state"
        ),
        sa.CheckConstraint(
            "(story_key = '') = (text_hash = '') AND (story_key = '') = (location_type = '')",
            name=f"ck_{_ANSWER}_story_fields",
        ),
    )
    op.create_index(f"ix_{_ANSWER}_first_project_id", _ANSWER, ["first_project_id"])

    op.create_table(
        _USE,
        _id(),
        sa.Column(
            "project_id",
            sa.Integer(),
            sa.ForeignKey("backfield_project.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("article_id", sa.Integer(), nullable=False),
        sa.Column("story_key", sa.Text(), nullable=False),
        sa.Column("run_id", sa.Text(), nullable=False),
        sa.Column("original_name", sa.Text(), nullable=False),
        sa.Column("location_type", sa.Text(), nullable=False),
        sa.Column("answer_id", sa.Integer(), nullable=True),
        sa.Column("review_reason", sa.Text(), nullable=True),
        sa.Column("review_detail", sa.Text(), nullable=True),
        sa.Column("story_code", sa.Text(), nullable=True),
        sa.Column("spelling_code", sa.Text(), nullable=True),
        _key("sentence"),
        sa.Column("mention_id", sa.Integer(), nullable=True),
        sa.Column("kept_mention_id", sa.Integer(), nullable=True),
        sa.Column("location_id", sa.Integer(), nullable=True),
        sa.Column("canonical_id", sa.Text(), nullable=True),
        _flag("added_mention"),
        _flag("added_location"),
        _flag("added_canonical"),
        _created_at(),
    )
    op.create_index(f"ix_{_USE}_project_id", _USE, ["project_id"])
    op.create_index(f"ix_{_USE}_answer", _USE, ["answer_id"])
    op.create_index(f"ix_{_USE}_article", _USE, ["article_id"])
    op.create_index(f"ix_{_USE}_mention", _USE, ["mention_id"])
    op.create_index(f"ix_{_USE}_kept_mention", _USE, ["kept_mention_id"])

    op.create_table(
        _SOURCE,
        _id(),
        sa.Column(
            "mention_id",
            sa.Integer(),
            sa.ForeignKey("substrate_location_mention.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "use_id",
            sa.Integer(),
            sa.ForeignKey(f"{_USE}.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("original_name", sa.Text(), nullable=False),
        _key("location_type"),
        _created_at(),
    )
    op.create_index(f"ix_{_SOURCE}_mention_id", _SOURCE, ["mention_id"])
    op.create_index(f"ix_{_SOURCE}_use_id", _SOURCE, ["use_id"])

    for table in _MARKED:
        op.add_column(table, _flag("added_by_place_answer"))


def downgrade() -> None:
    for table in reversed(_MARKED):
        op.drop_column(table, "added_by_place_answer")
    op.drop_table(_SOURCE)
    op.drop_table(_USE)
    op.drop_table(_ANSWER)
