"""Tell the editors about new place name answers.

``stylebook_place_name_notice`` has one row for each new answer and for each place that the
fallback sent to review. ``stylebook_place_name_notice_delivery`` has its status for email and for
Slack. ``stylebook_place_name_notice_sender`` lets one sender at a time work on a destination.

Answers and reviews from before this revision get no notice.

The downgrade drops the tables. The notices that wait are lost.

Banner fork revision. Fork revisions are namespaced ``banner_NNN_`` so they can never
collide with an upstream ``0NN_`` id; an upstream merge that forks the chain is
resolved with an ``alembic merge`` revision, never by re-pointing a ``down_revision``.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "banner_013_place_name_notices"
down_revision: str | None = "banner_012_place_name_undo"
branch_labels: Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NOTICE = "stylebook_place_name_notice"
_DELIVERY = "stylebook_place_name_notice_delivery"
_SENDER = "stylebook_place_name_notice_sender"


def _reference(name: str, target: str, **options: bool) -> sa.Column:
    return sa.Column(name, sa.Integer(), sa.ForeignKey(target, ondelete="CASCADE"), **options)


def _time(name: str) -> sa.Column:
    return sa.Column(
        name, sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def upgrade() -> None:
    op.create_table(
        _NOTICE,
        sa.Column("id", sa.Integer(), primary_key=True),
        _reference("organization_id", "backfield_organization.id", nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        _reference("answer_id", "stylebook_place_name_answer.id", nullable=True),
        _reference("use_id", "substrate_place_name_answer_use.id", nullable=True),
        _time("created_at"),
        sa.UniqueConstraint("answer_id", name=f"uq_{_NOTICE}_answer_id"),
        sa.UniqueConstraint("use_id", name=f"uq_{_NOTICE}_use_id"),
        sa.CheckConstraint(
            "(kind IN ('spelling', 'story') AND answer_id IS NOT NULL AND use_id IS NULL) "
            "OR (kind = 'review' AND use_id IS NOT NULL AND answer_id IS NULL)",
            name=f"ck_{_NOTICE}_kind",
        ),
    )
    op.create_index(f"ix_{_NOTICE}_organization_id", _NOTICE, ["organization_id"])

    op.create_table(
        _DELIVERY,
        _reference("notice_id", f"{_NOTICE}.id", primary_key=True, nullable=False),
        sa.Column("destination", sa.Text(), primary_key=True, nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="waiting"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default=sa.text("0")),
        _time("next_try_at"),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "destination IN ('email', 'slack')", name=f"ck_{_DELIVERY}_destination"
        ),
        sa.CheckConstraint(
            "status IN ('waiting', 'sent', 'failed')", name=f"ck_{_DELIVERY}_status"
        ),
    )
    op.create_index(
        f"ix_{_DELIVERY}_open",
        _DELIVERY,
        ["destination", "next_try_at"],
        postgresql_where=sa.text("status <> 'sent'"),
    )

    op.create_table(
        _SENDER,
        _reference(
            "organization_id", "backfield_organization.id", primary_key=True, nullable=False
        ),
        sa.Column("destination", sa.Text(), primary_key=True, nullable=False),
        sa.Column("token", sa.Text(), nullable=False),
        sa.Column("until", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table(_SENDER)
    op.drop_table(_DELIVERY)
    op.drop_table(_NOTICE)
