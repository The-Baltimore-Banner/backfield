"""Store the credit of each article image.

``substrate_image.credit`` is nullable text: the photographer or source that the input names
for the image, for example "Jane Doe / Example Wire". Existing rows get ``NULL``, which is what
they had: no credit was stored before.

The downgrade drops the column and its values.

Banner fork revision. Fork revisions are namespaced ``banner_NNN_`` so they can never
collide with an upstream ``0NN_`` id; an upstream merge that forks the chain is
resolved with an ``alembic merge`` revision, never by re-pointing a ``down_revision``.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "banner_008_image_credit"
down_revision: str | None = "banner_007_merge_089_and_006"
branch_labels: Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("substrate_image", sa.Column("credit", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("substrate_image", "credit")
