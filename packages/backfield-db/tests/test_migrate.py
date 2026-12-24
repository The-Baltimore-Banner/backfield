"""Tests for standalone database migrations."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import pytest
from alembic import command
from backfield_db.migrate import (
    alembic_root,
    build_alembic_config,
    is_transient_db_error,
    main,
    run_migrations,
)
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import OperationalError


def test_alembic_root_contains_ini() -> None:
    root = alembic_root()
    assert (root / "alembic.ini").is_file()
    assert (root / "alembic").is_dir()


def test_alembic_root_honors_env_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ini = tmp_path / "alembic.ini"
    ini.write_text("[alembic]\nscript_location = alembic\n", encoding="utf-8")
    (tmp_path / "alembic").mkdir()
    monkeypatch.setenv("BACKFIELD_ALEMBIC_ROOT", str(tmp_path))
    assert alembic_root() == tmp_path.resolve()


def test_alembic_root_rejects_invalid_env_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("BACKFIELD_ALEMBIC_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="does not contain alembic.ini"):
        alembic_root()


def test_build_alembic_config_points_at_repo_chain() -> None:
    cfg = build_alembic_config()
    script_location = Path(cfg.get_main_option("script_location") or "")
    if not script_location.is_absolute():
        script_location = alembic_root() / script_location
    assert script_location.is_dir()


def test_migrate_exits_nonzero_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("backfield_db.migrate.ensure_database_exists", lambda: None)

    def _boom(_cfg, _rev) -> None:
        raise RuntimeError("forced migration failure")

    monkeypatch.setattr("backfield_db.migrate.command.upgrade", _boom)
    assert main() == 1


def test_migrate_exits_zero_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("backfield_db.migrate.ensure_database_exists", lambda: None)
    monkeypatch.setattr("backfield_db.migrate.command.upgrade", lambda _cfg, _rev: None)
    assert main() == 0


PACKAGE_ROOT = Path(__file__).resolve().parents[1]

# Runs the real migrate main() in a fresh interpreter. Only ensure_database_exists (it always
# connects to Postgres) and the retry sleep are stubbed; Alembic, env.py, and its fileConfig
# logging are real.
_RUN_MIGRATE_MAIN = (
    "import sys\n"
    "import backfield_db.migrate as migrate\n"
    "migrate.ensure_database_exists = lambda: None\n"
    "migrate.time.sleep = lambda _seconds: None\n"
    "sys.exit(migrate.main())\n"
)

_CREATE_TABLE_MIGRATION = """
from alembic import op

revision = "t001_create_widget"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE TABLE migrate_test_widget (id INTEGER PRIMARY KEY)")
    op.execute("INSERT INTO migrate_test_widget (id) VALUES (1)")


def downgrade() -> None:
    op.execute("DROP TABLE migrate_test_widget")
"""

# Fails with a real database error that is not transient, so main() does not retry it.
_DUPLICATE_KEY_MIGRATION = """
from alembic import op

revision = "t002_duplicate_widget"
down_revision = "t001_create_widget"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("INSERT INTO migrate_test_widget (id) VALUES (1)")


def downgrade() -> None:
    pass
"""

# SQLite reports a duplicate column as OperationalError, which main() treats as transient and
# retries. The retry warning is logged after env.py has already configured logging.
_DUPLICATE_COLUMN_MIGRATION = """
import sqlalchemy as sa
from alembic import op

revision = "t002_duplicate_column"
down_revision = "t001_create_widget"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("migrate_test_widget", sa.Column("id", sa.Integer()))


def downgrade() -> None:
    pass
"""


def _alembic_root_with_migrations(tmp_path: Path, migrations: dict[str, str]) -> Path:
    """Copy the real alembic.ini and env.py next to the given throwaway migrations."""
    root = tmp_path / "alembic_root"
    versions = root / "alembic" / "versions"
    versions.mkdir(parents=True)
    shutil.copy(PACKAGE_ROOT / "alembic.ini", root / "alembic.ini")
    shutil.copy(PACKAGE_ROOT / "alembic" / "env.py", root / "alembic" / "env.py")
    shutil.copy(PACKAGE_ROOT / "alembic" / "script.py.mako", root / "alembic" / "script.py.mako")
    for filename, source in migrations.items():
        (versions / filename).write_text(textwrap.dedent(source), encoding="utf-8")
    return root


def _run_migrate_main_subprocess(root: Path, database_path: Path) -> subprocess.CompletedProcess:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"BACKFIELD_DATABASE_URL", "BACKFIELD_DATABASE_URL_DIRECT"}
    }
    env["BACKFIELD_ALEMBIC_ROOT"] = str(root)
    env["BACKFIELD_DATABASE_URL_DIRECT"] = f"sqlite:///{database_path}"
    return subprocess.run(
        [sys.executable, "-c", _RUN_MIGRATE_MAIN],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_migrate_prints_error_and_traceback_when_a_migration_fails(tmp_path: Path) -> None:
    root = _alembic_root_with_migrations(
        tmp_path,
        {
            "t001_create_widget.py": _CREATE_TABLE_MIGRATION,
            "t002_duplicate_widget.py": _DUPLICATE_KEY_MIGRATION,
        },
    )

    result = _run_migrate_main_subprocess(root, tmp_path / "migrate.db")

    assert result.returncode == 1, result.stderr
    # The real env.py logging setup ran: Alembic logged the upgrade that failed.
    assert "Running upgrade t001_create_widget -> t002_duplicate_widget" in result.stderr
    assert "Migration failed" in result.stderr
    assert "IntegrityError" in result.stderr
    assert "UNIQUE constraint failed: migrate_test_widget.id" in result.stderr
    assert "Traceback (most recent call last)" in result.stderr


def test_migrate_retry_warnings_survive_alembic_logging_config(tmp_path: Path) -> None:
    root = _alembic_root_with_migrations(
        tmp_path,
        {
            "t001_create_widget.py": _CREATE_TABLE_MIGRATION,
            "t002_duplicate_column.py": _DUPLICATE_COLUMN_MIGRATION,
        },
    )

    result = _run_migrate_main_subprocess(root, tmp_path / "migrate.db")

    assert result.returncode == 1, result.stderr
    assert "Database not ready for migrations (attempt 1/" in result.stderr
    assert "duplicate column name: id" in result.stderr
    assert "Migration failed: OperationalError" in result.stderr


def test_migrate_logs_upgrades_and_exits_zero_when_migrations_succeed(tmp_path: Path) -> None:
    root = _alembic_root_with_migrations(
        tmp_path, {"t001_create_widget.py": _CREATE_TABLE_MIGRATION}
    )

    result = _run_migrate_main_subprocess(root, tmp_path / "migrate.db")

    assert result.returncode == 0, result.stderr
    assert "Running upgrade  -> t001_create_widget" in result.stderr
    assert "Migration failed" not in result.stderr
    assert "Traceback" not in result.stderr


def test_is_transient_db_error_detects_connection_refused() -> None:
    assert is_transient_db_error(OperationalError("connection refused", None, None)) is True
    assert is_transient_db_error(RuntimeError("permission denied")) is False


def test_run_migrations_retries_transient_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = {"count": 0}

    def _ensure() -> None:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise OperationalError("connection refused", None, None)

    monkeypatch.setattr("backfield_db.migrate.ensure_database_exists", _ensure)
    monkeypatch.setattr("backfield_db.migrate.command.upgrade", lambda _cfg, _rev: None)
    monkeypatch.setattr("backfield_db.migrate.time.sleep", lambda _seconds: None)

    run_migrations(max_attempts=5, retry_delay_seconds=0.01)

    assert attempts["count"] == 3


def test_run_migrations_does_not_retry_non_transient_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = {"count": 0}

    def _ensure() -> None:
        attempts["count"] += 1
        raise RuntimeError("permission denied")

    monkeypatch.setattr("backfield_db.migrate.ensure_database_exists", _ensure)
    monkeypatch.setattr("backfield_db.migrate.time.sleep", lambda _seconds: None)

    with pytest.raises(RuntimeError, match="permission denied"):
        run_migrations(max_attempts=5, retry_delay_seconds=0.01)

    assert attempts["count"] == 1


def test_run_migrations_against_fresh_postgres_creates_extensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin_url = os.environ.get(
        "BACKFIELD_MIGRATE_TEST_ADMIN_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5433/postgres",
    )
    if not admin_url.startswith("postgresql"):
        pytest.skip("postgres-only migration integration test")

    try:
        admin_engine = create_engine(admin_url)
        with admin_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError:
        pytest.skip("postgres not available for migration integration test")

    db_name = f"backfield_migrate_test_{uuid.uuid4().hex[:10]}"
    with admin_engine.connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text(f'CREATE DATABASE "{db_name}"'))

    target_url = admin_url.rsplit("/", 1)[0] + f"/{db_name}"
    monkeypatch.setenv("BACKFIELD_DATABASE_URL_DIRECT", target_url)
    monkeypatch.delenv("BACKFIELD_DATABASE_URL", raising=False)

    try:
        run_migrations()
        with create_engine(target_url).connect() as conn:
            extensions = {
                row[0]
                for row in conn.execute(
                    text("SELECT extname FROM pg_extension ORDER BY extname")
                )
            }
        assert {"postgis", "vector", "h3"} <= extensions
    finally:
        with admin_engine.connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    f"WHERE datname = '{db_name}' AND pid <> pg_backend_pid()"
                )
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}"'))


def test_071_upgrade_and_downgrade_against_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin_url = os.environ.get(
        "BACKFIELD_MIGRATE_TEST_ADMIN_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5433/postgres",
    )
    try:
        admin_engine = create_engine(admin_url)
        with admin_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError:
        pytest.skip("postgres not available for migration integration test")

    db_name = f"backfield_migrate_071_{uuid.uuid4().hex[:10]}"
    with admin_engine.connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text(f'CREATE DATABASE "{db_name}"'))
    target_url = admin_url.rsplit("/", 1)[0] + f"/{db_name}"
    monkeypatch.setenv("BACKFIELD_DATABASE_URL_DIRECT", target_url)
    monkeypatch.delenv("BACKFIELD_DATABASE_URL", raising=False)
    config = build_alembic_config()

    try:
        command.upgrade(config, "070_project_stylebook_runtime")
        engine = create_engine(target_url)
        before = inspect(engine).get_unique_constraints("backfield_project")
        assert any(row["column_names"] == ["slug"] for row in before)

        command.upgrade(config, "071_project_org_slug_scope")
        upgraded = inspect(engine)
        constraints = upgraded.get_unique_constraints("backfield_project")
        assert any(
            row["name"] == "uq_backfield_project_org_slug"
            and row["column_names"] == ["organization_id", "slug"]
            for row in constraints
        )
        index_names = {row["name"] for row in upgraded.get_indexes("backfield_project")}
        assert {
            "ix_backfield_project_org_workspace",
            "ix_backfield_project_org_stylebook",
        } <= index_names

        command.upgrade(config, "072_user_password_change_flag")
        user_columns = {row["name"]: row for row in inspect(engine).get_columns("backfield_user")}
        assert user_columns["must_change_password"]["nullable"] is False
        command.upgrade(config, "073_org_settings_json")
        org_columns = {
            row["name"]: row for row in inspect(engine).get_columns("backfield_organization")
        }
        assert org_columns["settings_json"]["nullable"] is True
        command.downgrade(config, "072_user_password_change_flag")
        org_column_names = {
            row["name"] for row in inspect(engine).get_columns("backfield_organization")
        }
        assert "settings_json" not in org_column_names
        command.downgrade(config, "071_project_org_slug_scope")
        user_column_names = {
            row["name"] for row in inspect(engine).get_columns("backfield_user")
        }
        assert "must_change_password" not in user_column_names

        command.downgrade(config, "070_project_stylebook_runtime")
        downgraded = inspect(engine)
        constraints = downgraded.get_unique_constraints("backfield_project")
        assert any(row["column_names"] == ["slug"] for row in constraints)
        index_names = {row["name"] for row in downgraded.get_indexes("backfield_project")}
        assert "ix_backfield_project_org_workspace" not in index_names
        assert "ix_backfield_project_org_stylebook" not in index_names
    finally:
        with admin_engine.connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    f"WHERE datname = '{db_name}' AND pid <> pg_backend_pid()"
                )
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}"'))


def test_migrated_schema_matches_models_against_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A database at head matches the ORM models, so no model column lacks a migration.

    ``alembic check`` compares the migrated schema with the models. A model column that no
    migration creates, or a migrated column that no model declares, fails it. This catches a
    column lost when an upstream merge moves or splits the model modules.
    """
    admin_url = os.environ.get(
        "BACKFIELD_MIGRATE_TEST_ADMIN_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5433/postgres",
    )
    if not admin_url.startswith("postgresql"):
        pytest.skip("postgres-only migration integration test")
    try:
        admin_engine = create_engine(admin_url)
        with admin_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError:
        pytest.skip("postgres not available for migration integration test")

    db_name = f"backfield_migrate_check_{uuid.uuid4().hex[:10]}"
    with admin_engine.connect() as conn:
        conn.execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text(f'CREATE DATABASE "{db_name}"'))
    target_url = admin_url.rsplit("/", 1)[0] + f"/{db_name}"
    monkeypatch.setenv("BACKFIELD_DATABASE_URL_DIRECT", target_url)
    monkeypatch.delenv("BACKFIELD_DATABASE_URL", raising=False)

    try:
        run_migrations()
        command.check(build_alembic_config())
    finally:
        with admin_engine.connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    f"WHERE datname = '{db_name}' AND pid <> pg_backend_pid()"
                )
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}"'))
