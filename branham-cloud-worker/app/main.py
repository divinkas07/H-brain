"""CLI entrypoint for Branham Cloud Ingestion Worker."""

from __future__ import annotations

import asyncio
import json
from typing import Optional

import click

from app.config import get_settings
from app.database.paragraph_repository import ParagraphRepository
from app.database.sermon_repository import SermonRepository
from app.database.supabase_client import get_supabase_client
from app.fetcher.pdf_fetcher import PermissionDeniedError
from app.monitoring.logger import configure_logging
from app.orchestrator.ingestion_manager import IngestionManager


def _build_manager() -> tuple[IngestionManager, SermonRepository]:
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)
    client = get_supabase_client(settings)
    sermon_repo = SermonRepository(client)
    paragraph_repo = ParagraphRepository(client)
    manager = IngestionManager(
        settings=settings,
        sermon_repo=sermon_repo,
        paragraph_repo=paragraph_repo,
    )
    return manager, sermon_repo


@click.group()
def cli() -> None:
    """Branham Cloud Ingestion Worker CLI."""


@cli.command()
@click.option("--catalogue-url", default=None, help="Override catalogue URL.")
def discover(catalogue_url: Optional[str]) -> None:
    """Discover available sermons from the official catalogue."""
    manager, _ = _build_manager()
    summary = asyncio.run(manager.discover(catalogue_url=catalogue_url))
    click.echo(json.dumps(summary, indent=2))


@cli.command()
def status() -> None:
    """Display global ingestion pipeline status and metrics."""
    _, sermon_repo = _build_manager()
    summary = sermon_repo.get_status_summary()
    click.echo(json.dumps(summary, indent=2))


@cli.command()
@click.option("--limit", type=int, default=None, help="Max number of sermons to ingest.")
@click.option("--all", "ingest_all", is_flag=True, help="Ingest all pending authorized sermons.")
def ingest(limit: Optional[int], ingest_all: bool) -> None:
    """Ingest authorized pending sermons."""
    if not ingest_all and limit is None:
        raise click.UsageError("Specify either --limit N or --all.")
    manager, _ = _build_manager()
    effective_limit = None if ingest_all else limit
    try:
        metrics = asyncio.run(manager.ingest_pending(limit=effective_limit))
    except PermissionDeniedError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(metrics.to_dict(), indent=2))


@cli.command("retry-failed")
@click.option("--limit", type=int, default=None, help="Max number of failed sermons to retry.")
def retry_failed(limit: Optional[int]) -> None:
    """Retry failed sermons eligible under MAX_RETRIES."""
    manager, _ = _build_manager()
    try:
        metrics = asyncio.run(manager.retry_failed(limit=limit))
    except PermissionDeniedError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(metrics.to_dict(), indent=2))


@cli.command()
@click.option("--sermon-code", required=True, help="Sermon code to reindex (e.g. 63-0120M).")
def reindex(sermon_code: str) -> None:
    """Force re-indexing of a specific sermon."""
    manager, _ = _build_manager()
    try:
        metrics = asyncio.run(manager.reindex_sermon(sermon_code=sermon_code))
    except (PermissionDeniedError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(metrics.to_dict(), indent=2))


if __name__ == "__main__":
    cli()
