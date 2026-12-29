"""CLI entrypoint for Branham Cloud Ingestion Worker."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Optional

import click

from app.config import get_settings
from app.database.paragraph_repository import ParagraphRepository
from app.database.sermon_repository import SermonRepository
from app.database.supabase_client import get_supabase_client
from app.fetcher.pdf_fetcher import PermissionDeniedError
from app.monitoring.logger import configure_logging
from app.orchestrator.ingestion_manager import IngestionManager
from app.processing.embedding_engine import EmbeddingEngine
from app.server import create_http_server

logger = logging.getLogger(__name__)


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


@cli.command("reindex-completed")
@click.option("--limit", type=int, default=None, help="Max completed sermons to re-embed.")
def reindex_completed(limit: Optional[int]) -> None:
    """Re-embed completed sermons without replacing their paragraph records."""
    manager, _ = _build_manager()
    try:
        metrics = asyncio.run(manager.reindex_completed(limit=limit))
    except PermissionDeniedError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(metrics.to_dict(), indent=2))


@cli.command()
@click.option("--query", "-q", required=True, help="Search query text.")
@click.option("--limit", type=int, default=5, show_default=True, help="Max results.")
@click.option("--threshold", type=float, default=0.5, show_default=True, help="Similarity threshold.")
def search(query: str, limit: int, threshold: float) -> None:
    """Semantic search across indexed sermon paragraphs using Gemini query embeddings."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)
    client = get_supabase_client(settings)
    paragraph_repo = ParagraphRepository(client)
    embedder = EmbeddingEngine(settings)
    query_vec = embedder.embed_query(query)
    matches = paragraph_repo.search_similar(
        query_vec,
        match_threshold=threshold,
        match_count=limit,
        embedding_model=settings.active_embedding_model,
    )
    click.echo(json.dumps({"query": query, "count": len(matches), "matches": matches}, indent=2))


@cli.command()
@click.option("--host", default="0.0.0.0", show_default=True, help="Bind address.")
@click.option("--port", type=int, default=None, help="Port to listen on (defaults to $PORT or 10000).")
def serve(host: str, port: Optional[int]) -> None:
    """Run an HTTP server for Render/cloud Web Service health checks and job triggers."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)
    bind_port = port if port is not None else int(os.environ.get("PORT", settings.PORT))
    server = create_http_server(
        host=host,
        port=bind_port,
        settings=settings,
        manager_factory=_build_manager,
    )
    logger.info("Starting worker HTTP server on %s:%s", host, bind_port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


@cli.command("runpod")
def runpod_cmd() -> None:
    """Start the Runpod queue-based serverless worker."""
    from app.runpod_handler import start_runpod_serverless

    start_runpod_serverless()


if __name__ == "__main__":
    cli()
