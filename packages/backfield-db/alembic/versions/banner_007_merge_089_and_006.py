"""Join ``089_embedding_any_dimension`` and ``banner_006_boundary_layer_owner`` into one head.

Both revisions descend from ``banner_005_boundary_store`` and landed in parallel, so
the chain had two heads and ``alembic upgrade head`` refused to run. The two touch
different objects (the embedding columns, and the boundary layer owner), so this
revision runs no DDL. It only joins the heads, so ``alembic upgrade head`` has one
target again.

Banner fork revision. Fork revisions are namespaced ``banner_NNN_`` so they can never
collide with an upstream ``0NN_`` id; a fork in the chain is resolved with an
``alembic merge`` revision, never by re-pointing a ``down_revision``.
"""

from __future__ import annotations

from collections.abc import Sequence

revision: str = "banner_007_merge_089_and_006"
down_revision: str | tuple[str, ...] | None = (
    "089_embedding_any_dimension",
    "banner_006_boundary_layer_owner",
)
branch_labels: Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
