"""Tests for the re-embed command contract."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from backfield_cli.main import main


def test_reembed_requires_a_project() -> None:
    with pytest.raises(SystemExit):
        main(["reembed"])


def test_reembed_writes_unless_dry_run_is_given() -> None:
    with patch("backfield_cli.reembed.run", return_value=0) as run:
        assert main(["reembed", "--project-id", "7"]) == 0

    args = run.call_args.args[0]
    assert args.project_id == 7
    assert args.dry_run is False
    assert args.batch_size is None
    assert args.max_texts_per_minute is None


def test_reembed_passes_dry_run_and_limits() -> None:
    with patch("backfield_cli.reembed.run", return_value=0) as run:
        assert (
            main(
                [
                    "reembed",
                    "--project-id",
                    "7",
                    "--dry-run",
                    "--batch-size",
                    "4",
                    "--max-texts-per-minute",
                    "120",
                ]
            )
            == 0
        )

    args = run.call_args.args[0]
    assert args.dry_run is True
    assert args.batch_size == 4
    assert args.max_texts_per_minute == 120


def test_reembed_rejects_a_non_positive_limit(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["reembed", "--project-id", "7", "--batch-size", "0"]) == 2
    assert "batch size must be positive" in capsys.readouterr().out
