"""Tests for CLI commands and argument handling."""

from __future__ import annotations

from click.testing import CliRunner

from app.main import cli


def test_cli_help_lists_all_required_commands() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    for cmd in ("discover", "status", "ingest", "retry-failed", "reindex", "search", "serve"):
        assert cmd in result.output


def test_cli_ingest_requires_limit_or_all() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["ingest"])
    assert result.exit_code != 0
    assert "Specify either --limit N or --all" in result.output
