"""End-to-end ingestion orchestrator coordinating discovery, fetch, processing, and DB sync."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

import httpx

from app.config import Settings
from app.database.paragraph_repository import ParagraphRecord, ParagraphRepository
from app.database.sermon_repository import SermonRepository
from app.discovery.catalogue import CatalogueDiscoveryEngine
from app.discovery.source_validator import validate_source_for_ingestion
from app.fetcher.pdf_fetcher import CloudPdfFetcher, PermissionDeniedError
from app.fetcher.stream_manager import PdfValidationError
from app.monitoring.logger import get_logger
from app.monitoring.metrics import PipelineMetrics
from app.orchestrator.queue_manager import QueueManager
from app.orchestrator.retry_manager import RetryManager
from app.processing.embedding_engine import EmbeddingEngine
from app.processing.pdf_extractor import PdfExtractionError, extract_paragraphs_from_pdf

logger = get_logger(__name__)


class IngestionManager:
    """Coordinates the full Branham sermon ingestion pipeline."""

    def __init__(
        self,
        settings: Settings,
        sermon_repo: SermonRepository,
        paragraph_repo: ParagraphRepository,
        discovery_engine: Optional[CatalogueDiscoveryEngine] = None,
        pdf_fetcher: Optional[CloudPdfFetcher] = None,
        embedding_engine: Optional[EmbeddingEngine] = None,
    ) -> None:
        self._settings = settings
        self._sermon_repo = sermon_repo
        self._paragraph_repo = paragraph_repo
        self._discovery = discovery_engine or CatalogueDiscoveryEngine(settings)
        self._fetcher = pdf_fetcher or CloudPdfFetcher(settings)
        self._embedder = embedding_engine or EmbeddingEngine(settings)
        self._queue = QueueManager(sermon_repo)
        self._retry = RetryManager(settings.MAX_RETRIES)
        self.metrics = PipelineMetrics()

    async def discover(
        self,
        catalogue_url: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> Dict[str, int]:
        """Discover sermons from the official catalogue and enqueue them."""
        discovered = await self._discovery.discover(
            catalogue_url=catalogue_url,
            transport=transport,
        )
        counts = {"discovered": len(discovered), "pending": 0, "permission_required": 0, "failed": 0}

        for item in discovered:
            validation = validate_source_for_ingestion(
                source_pdf_url=item.source_pdf_url,
                allowed_pdf_domains=self._settings.ALLOWED_PDF_DOMAINS,
                permission_confirmed=self._settings.SOURCE_PERMISSION_CONFIRMED,
            )
            self._sermon_repo.upsert_discovered(item, initial_status=validation.status)
            if validation.status in counts:
                counts[validation.status] += 1

        self.metrics.sermons_discovered += len(discovered)
        self.metrics.sermons_pending += counts["pending"]
        self.metrics.sermons_permission_required += counts["permission_required"]
        return counts

    async def ingest_pending(
        self,
        limit: Optional[int] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> PipelineMetrics:
        """Process authorized pending/interrupted sermons with bounded concurrency."""
        if not self._settings.SOURCE_PERMISSION_CONFIRMED:
            raise PermissionDeniedError(
                "SOURCE_PERMISSION_CONFIRMED is false. Confirm source usage rights in .env before ingesting."
            )

        # Promote previously permission_required/discovered sermons that have a PDF URL
        for row in self._queue.get_discovered_or_blocked():
            validation = validate_source_for_ingestion(
                source_pdf_url=row.get("source_pdf_url"),
                allowed_pdf_domains=self._settings.ALLOWED_PDF_DOMAINS,
                permission_confirmed=True,
            )
            if validation.allowed:
                self._sermon_repo.update_status(int(row["id"]), "pending", clear_error=True)

        queue = self._queue.get_pending_batch(limit=limit)
        if not queue:
            logger.info("No pending sermons to ingest.")
            return self.metrics

        # Load embedding model once before spawning concurrent tasks
        self._embedder.load_model()
        semaphore = asyncio.Semaphore(self._settings.WORKER_CONCURRENCY)

        async def _bounded_process(row: Dict[str, Any]) -> None:
            async with semaphore:
                await self._process_sermon_row(
                    row, force_reindex=False, transport=transport
                )

        await asyncio.gather(*(_bounded_process(row) for row in queue))
        return self.metrics

    async def retry_failed(
        self,
        limit: Optional[int] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> PipelineMetrics:
        """Retry failed sermons that have not exceeded MAX_RETRIES."""
        if not self._settings.SOURCE_PERMISSION_CONFIRMED:
            raise PermissionDeniedError(
                "SOURCE_PERMISSION_CONFIRMED is false. Confirm source usage rights before retrying."
            )

        failed_rows = self._queue.get_failed(limit=limit)
        eligible = [row for row in failed_rows if self._retry.can_retry(row)]
        if not eligible:
            logger.info("No eligible failed sermons to retry.")
            return self.metrics

        self._embedder.load_model()
        semaphore = asyncio.Semaphore(self._settings.WORKER_CONCURRENCY)

        async def _bounded_retry(row: Dict[str, Any]) -> None:
            async with semaphore:
                await self._process_sermon_row(
                    row, force_reindex=False, transport=transport
                )

        await asyncio.gather(*(_bounded_retry(row) for row in eligible))
        return self.metrics

    async def reindex_sermon(
        self,
        sermon_code: str,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> PipelineMetrics:
        """Force re-ingestion of a specific sermon by sermon_code."""
        if not self._settings.SOURCE_PERMISSION_CONFIRMED:
            raise PermissionDeniedError(
                "SOURCE_PERMISSION_CONFIRMED is false. Confirm source usage rights before reindexing."
            )

        row = self._sermon_repo.get_by_code(sermon_code.upper())
        if row is None:
            raise ValueError(f"Sermon {sermon_code!r} not found in database. Run discover first.")

        self._embedder.load_model()
        await self._process_sermon_row(row, force_reindex=True, transport=transport)
        return self.metrics

    async def reindex_completed(
        self,
        limit: Optional[int] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> PipelineMetrics:
        """Re-embed completed sermons in place for a safe model migration."""
        if not self._settings.SOURCE_PERMISSION_CONFIRMED:
            raise PermissionDeniedError(
                "SOURCE_PERMISSION_CONFIRMED is false. Confirm source usage rights before reindexing."
            )
        rows = self._sermon_repo.list_by_statuses(["completed"], limit=limit)
        self._embedder.load_model()
        for row in rows:
            await self._process_sermon_row(row, force_reindex=True, transport=transport)
        return self.metrics

    async def _process_sermon_row(
        self,
        row: Dict[str, Any],
        *,
        force_reindex: bool,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        sermon_id = int(row["id"])
        sermon_code = str(row["sermon_code"])
        pdf_url = row.get("source_pdf_url")
        started = time.monotonic()

        validation = validate_source_for_ingestion(
            source_pdf_url=pdf_url,
            allowed_pdf_domains=self._settings.ALLOWED_PDF_DOMAINS,
            permission_confirmed=self._settings.SOURCE_PERMISSION_CONFIRMED,
        )
        if not validation.allowed:
            self._sermon_repo.update_status(
                sermon_id, validation.status, last_error=validation.reason
            )
            self.metrics.record_failure(validation.reason or "Unauthorized source")
            return

        assert isinstance(pdf_url, str)
        self._sermon_repo.update_status(sermon_id, "processing", clear_error=True)

        try:
            async with self._fetcher.fetch_temporary_pdf(
                pdf_url, transport=transport
            ) as streamed:
                # Skip reprocessing if already completed and content hash is unchanged
                if (
                    not force_reindex
                    and row.get("ingestion_status") == "completed"
                    and row.get("content_hash") == streamed.content_hash
                ):
                    logger.info(
                        "Skipping unchanged completed sermon",
                        extra={"sermon_code": sermon_code},
                    )
                    self._sermon_repo.update_status(sermon_id, "completed", clear_error=True)
                    return

                extraction = await asyncio.to_thread(
                    extract_paragraphs_from_pdf, streamed.temp_path
                )

                if extraction.requires_ocr:
                    self._sermon_repo.update_status(
                        sermon_id,
                        "requires_ocr",
                        total_pages=extraction.total_pages,
                        total_paragraphs=0,
                        content_hash=streamed.content_hash,
                        last_error=extraction.ocr_reason,
                    )
                    self.metrics.record_requires_ocr(
                        extraction.ocr_reason or "OCR required"
                    )
                    return

                # Upsert by sermon/page/paragraph preserves paragraph row IDs while
                # replacing vectors during a model migration.

                batch_size = max(1, self._settings.EMBEDDING_BATCH_SIZE)
                total_records = 0
                sermon_input_tokens = 0
                sermon_cost_usd = 0.0

                for start in range(0, len(extraction.paragraphs), batch_size):
                    para_batch = extraction.paragraphs[start : start + batch_size]
                    batch_texts = [p.paragraph_text for p in para_batch]
                    batch_ids = [
                        f"{sermon_code}:{p.page_number}:{p.paragraph_number}"
                        for p in para_batch
                    ]

                    if hasattr(self._embedder, "aembed_documents"):
                        batch_result = await self._embedder.aembed_documents(
                            batch_texts, ids=batch_ids
                        )
                        vectors = [item.embedding for item in batch_result.items]
                        sermon_input_tokens += batch_result.total_input_tokens
                        sermon_cost_usd += batch_result.estimated_cost_usd
                    else:
                        vectors = await asyncio.to_thread(
                            self._embedder.encode_batch, batch_texts
                        )

                    batch_records: List[ParagraphRecord] = [
                        ParagraphRecord(
                            sermon_id=sermon_id,
                            page_number=para.page_number,
                            paragraph_number=para.paragraph_number,
                            paragraph_text=para.paragraph_text,
                            embedding=vec,
                            embedding_model=self._embedder.provider.model_name,
                        )
                        for para, vec in zip(para_batch, vectors)
                    ]

                    # Checkpoint after each successful embedding batch
                    self._paragraph_repo.upsert_batch(
                        batch_records, batch_size=len(batch_records)
                    )
                    total_records += len(batch_records)

                stored_count = self._paragraph_repo.count_for_sermon(sermon_id)
                if stored_count < total_records:
                    raise RuntimeError(
                        f"Integrity check failed for {sermon_code}: expected >= {total_records} rows, found {stored_count}."
                    )

                elapsed_ms = int((time.monotonic() - started) * 1000)
                self._sermon_repo.update_status(
                    sermon_id,
                    "completed",
                    total_pages=extraction.total_pages,
                    total_paragraphs=total_records,
                    content_hash=streamed.content_hash,
                    processing_time_ms=elapsed_ms,
                    clear_error=True,
                )
                self.metrics.record_success(
                    pages=extraction.total_pages,
                    paragraphs=total_records,
                    embeddings=total_records,
                    elapsed_ms=elapsed_ms,
                    input_tokens=sermon_input_tokens,
                    estimated_cost_usd=sermon_cost_usd,
                )
                logger.info(
                    "Sermon ingested successfully",
                    extra={
                        "sermon_code": sermon_code,
                        "pages": extraction.total_pages,
                        "paragraphs": total_records,
                        "input_tokens": sermon_input_tokens,
                        "estimated_cost_usd": round(sermon_cost_usd, 6),
                        "elapsed_ms": elapsed_ms,
                    },
                )

        except (PermissionDeniedError,) as exc:
            self._sermon_repo.update_status(
                sermon_id, "permission_required", last_error=str(exc)
            )
            self.metrics.record_failure(str(exc))
        except (PdfValidationError, PdfExtractionError, Exception) as exc:
            next_retries = self._retry.next_retry_count(row)
            self._sermon_repo.update_status(
                sermon_id,
                "failed",
                retry_count=next_retries,
                last_error=str(exc),
            )
            self.metrics.record_failure(str(exc))
            logger.error(
                "Sermon ingestion failed",
                extra={"sermon_code": sermon_code, "error": str(exc)},
            )
