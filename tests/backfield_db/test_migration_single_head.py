"""The migration chain has exactly one head.

Two revisions that share a ``down_revision`` and land separately leave two heads, and
``alembic upgrade head`` then refuses to run. This test reads the revision graph only and
needs no database.
"""

from __future__ import annotations

from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "packages" / "backfield-db" / "alembic"


def test_migration_chain_has_one_head() -> None:
    config = Config()
    config.set_main_option("script_location", str(_ALEMBIC_DIR))
    heads = ScriptDirectory.from_config(config).get_heads()
    assert len(heads) == 1, (
        f"expected one Alembic head, found {sorted(heads)}; "
        "add an `alembic merge` revision that joins them"
    )
