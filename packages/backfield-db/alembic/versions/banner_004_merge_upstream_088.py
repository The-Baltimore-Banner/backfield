"""Join the Banner fork's revisions with upstream's 084-088 into one head.

Upstream 084-088 and the fork's banner_001-003 both descend from
``083_article_headline_url_fts``. The two chains touch different objects, so this
revision runs no DDL. It only joins the heads, so ``alembic upgrade head`` has one
target again.

A database stamped at ``banner_003_geometry_kind`` gets 084-088 applied, then this
revision. A database stamped at ``088_model_schema_alignment`` gets banner_001-003,
then this revision.

Banner fork revision. Fork revisions are namespaced ``banner_NNN_`` so they can never
collide with an upstream ``0NN_`` id; an upstream merge that forks the chain is
resolved with an ``alembic merge`` revision, never by re-pointing a ``down_revision``.
"""

from __future__ import annotations

from collections.abc import Sequence

revision: str = "banner_004_merge_upstream_088"
down_revision: str | tuple[str, ...] | None = (
    "088_model_schema_alignment",
    "banner_003_geometry_kind",
)
branch_labels: Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
