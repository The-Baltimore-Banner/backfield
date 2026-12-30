"""Undo a saved place name answer.

``stylebook_place_name_undo`` has one row for each undo, and ``undo_id`` of an answer names it.
``substrate_location_search_rebuild`` lists the stories whose location search entries must be
built again. ``story_keys`` of an answer has every name of its story, so that an undo finds the
story also when no use was saved. ``substrate_location.edited_by_person`` marks a place that a person changed. Existing
places get ``false``, because nothing says who changed them.

The downgrade drops the records of the undos. The undone answers stay undone.

Banner fork revision. Fork revisions are namespaced ``banner_NNN_`` so they can never
collide with an upstream ``0NN_`` id; an upstream merge that forks the chain is
resolved with an ``alembic merge`` revision, never by re-pointing a ``down_revision``.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "banner_012_place_name_undo"
down_revision: str | None = "banner_011_place_name_answers"
branch_labels: Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ANSWER = "stylebook_place_name_answer"
_UNDO = "stylebook_place_name_undo"
_REBUILD = "substrate_location_search_rebuild"


def _reference(name: str, target: str, *, on_delete: str, nullable: bool = False) -> sa.Column:
    return sa.Column(
        name, sa.Integer(), sa.ForeignKey(target, ondelete=on_delete), nullable=nullable
    )


def _created_at() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def upgrade() -> None:
    op.create_table(
        _UNDO,
        sa.Column("id", sa.Integer(), primary_key=True),
        _reference("organization_id", "backfield_organization.id", on_delete="CASCADE"),
        sa.Column("answer_id", sa.Integer(), nullable=False),
        _reference("user_id", "backfield_user.id", on_delete="SET NULL", nullable=True),
        sa.Column("user_name", sa.Text(), nullable=False, server_default=""),
        sa.Column("result_json", sa.JSON(), nullable=False),
        _created_at(),
    )
    for column in ("organization_id", "answer_id", "user_id"):
        op.create_index(f"ix_{_UNDO}_{column}", _UNDO, [column])
    op.add_column(_ANSWER, sa.Column("undo_id", sa.Integer(), nullable=True))
    op.create_foreign_key(
        f"fk_{_ANSWER}_undo_id", _ANSWER, _UNDO, ["undo_id"], ["id"], ondelete="SET NULL"
    )
    op.create_index(f"ix_{_ANSWER}_undo_id", _ANSWER, ["undo_id"])
    op.add_column(
        _ANSWER, sa.Column("story_keys", sa.JSON(), nullable=False, server_default="[]")
    )

    op.create_table(
        _REBUILD,
        sa.Column("id", sa.Integer(), primary_key=True),
        _reference("project_id", "backfield_project.id", on_delete="CASCADE"),
        _reference("article_id", "substrate_article.id", on_delete="CASCADE"),
        _created_at(),
        sa.UniqueConstraint("article_id", name=f"uq_{_REBUILD}_article_id"),
    )
    op.create_index(f"ix_{_REBUILD}_project_id", _REBUILD, ["project_id"])

    op.add_column(
        "substrate_location",
        sa.Column(
            "edited_by_person", sa.Boolean(), nullable=False, server_default=sa.text("false")
        ),
    )


def downgrade() -> None:
    op.drop_column("substrate_location", "edited_by_person")
    op.drop_table(_REBUILD)
    op.drop_column(_ANSWER, "story_keys")
    op.drop_index(f"ix_{_ANSWER}_undo_id", _ANSWER)
    op.drop_constraint(f"fk_{_ANSWER}_undo_id", _ANSWER, type_="foreignkey")
    op.drop_column(_ANSWER, "undo_id")
    op.drop_table(_UNDO)
