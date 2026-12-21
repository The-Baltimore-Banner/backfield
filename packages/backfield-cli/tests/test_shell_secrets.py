"""`backfield up` warns when a shell export of a secret key does not reach the containers."""

from __future__ import annotations

from pathlib import Path

import pytest
from backfield_cli import stack_cmd
from backfield_cli.main import main
from backfield_cli.stack import ComposeContext, shell_secrets_ignored_by_compose


def _context(tmp_path: Path, root_env: str) -> ComposeContext:
    (tmp_path / "infra").mkdir()
    (tmp_path / "infra" / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    (tmp_path / "infra" / "development.env").write_text(
        "MASTER_ENCRYPTION_KEY=dev-master\nSESSION_SECRET=dev-session\nSERVICE_API_TOKEN=dev-token\n",
        encoding="utf-8",
    )
    (tmp_path / "Makefile").write_text("", encoding="utf-8")
    (tmp_path / ".env").write_text(root_env, encoding="utf-8")
    return ComposeContext(
        repo_root=tmp_path,
        compose_file=tmp_path / "infra" / "docker-compose.yml",
        env_file=tmp_path / ".env",
    )


def test_no_shell_values_means_no_warning(tmp_path: Path) -> None:
    context = _context(tmp_path, "SESSION_SECRET=root-session\n")
    assert shell_secrets_ignored_by_compose(context, environ={}) == []


def test_shell_value_equal_to_what_the_containers_get_is_fine(tmp_path: Path) -> None:
    context = _context(tmp_path, "SESSION_SECRET=root-session\n")
    environ = {"SESSION_SECRET": "root-session", "SERVICE_API_TOKEN": "dev-token"}
    assert shell_secrets_ignored_by_compose(context, environ=environ) == []


def test_shell_value_that_differs_is_reported(tmp_path: Path) -> None:
    context = _context(tmp_path, "SESSION_SECRET=root-session\n")
    environ = {
        "SESSION_SECRET": "shell-session",
        "SERVICE_API_TOKEN": "shell-token",
        "MASTER_ENCRYPTION_KEY": "dev-master",
        "UNRELATED": "x",
    }
    assert shell_secrets_ignored_by_compose(context, environ=environ) == [
        "SESSION_SECRET",
        "SERVICE_API_TOKEN",
    ]


def test_up_prints_the_warning_without_the_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    context = _context(tmp_path, "SESSION_SECRET=root-session\n")
    monkeypatch.chdir(context.repo_root)
    monkeypatch.setenv("SESSION_SECRET", "shell-session-value")
    monkeypatch.delenv("MASTER_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("SERVICE_API_TOKEN", raising=False)
    monkeypatch.setattr(
        stack_cmd.subprocess, "run", lambda *_a, **_k: type("Done", (), {"returncode": 0})()
    )
    monkeypatch.setattr(stack_cmd, "wait_for_api_readiness", lambda _root: None)
    monkeypatch.setattr(stack_cmd, "print_ready", lambda _email: None)

    assert main(["up"]) == 0

    output = capsys.readouterr().out
    assert "SESSION_SECRET is set in your shell" in output
    assert "shell-session-value" not in output
