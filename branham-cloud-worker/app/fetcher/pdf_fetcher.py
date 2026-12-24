"""Cloud PDF fetcher with domain whitelisting, rate limiting, retries, and cleanup."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

import httpx

from app.config import Settings
from app.discovery.source_validator import validate_source_for_ingestion
from app.fetcher.stream_manager import (
    PdfValidationError,
    StreamedPdfResult,
    stream_url_to_temp_file,
)
from app.monitoring.logger import get_logger

logger = get_logger(__name__)

_NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404, 410, 451}


class PermissionDeniedError(PermissionError):
    """Raised when SOURCE_PERMISSION_CONFIRMED is false or domain is not allowed."""


class CloudPdfFetcher:
    """Streams official sermon PDFs into ephemeral temp files and cleans them up."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._rate_lock = asyncio.Lock()
        self._last_request_ts: float = 0.0

    async def _respect_rate_limit(self) -> None:
        delay = self._settings.RATE_LIMIT_DELAY_SECONDS
        if delay <= 0:
            return
        async with self._rate_lock:
            elapsed = time.monotonic() - self._last_request_ts
            if elapsed < delay:
                await asyncio.sleep(delay - elapsed)
            self._last_request_ts = time.monotonic()

    @asynccontextmanager
    async def fetch_temporary_pdf(
        self,
        pdf_url: str,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> AsyncIterator[StreamedPdfResult]:
        """Download a PDF to a temporary file and guarantee deletion on exit."""
        validation = validate_source_for_ingestion(
            source_pdf_url=pdf_url,
            allowed_pdf_domains=self._settings.ALLOWED_PDF_DOMAINS,
            permission_confirmed=self._settings.SOURCE_PERMISSION_CONFIRMED,
        )
        if not validation.allowed:
            raise PermissionDeniedError(validation.reason or "Source not authorized.")

        temp_dir = self._settings.ensure_temp_dir()
        result: Optional[StreamedPdfResult] = None
        last_exc: Optional[Exception] = None

        headers = {"User-Agent": self._settings.USER_AGENT}
        timeout = httpx.Timeout(self._settings.REQUEST_TIMEOUT)

        try:
            async with httpx.AsyncClient(
                headers=headers,
                timeout=timeout,
                follow_redirects=True,
                transport=transport,
            ) as client:
                for attempt in range(self._settings.MAX_RETRIES + 1):
                    await self._respect_rate_limit()
                    try:
                        result = await stream_url_to_temp_file(
                            client=client,
                            url=pdf_url,
                            temp_dir=temp_dir,
                            max_size_bytes=self._settings.MAX_PDF_SIZE_BYTES,
                        )
                        break
                    except PdfValidationError:
                        raise
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code in _NON_RETRYABLE_STATUS_CODES:
                            raise
                        last_exc = exc
                    except (httpx.HTTPError, httpx.TimeoutException) as exc:
                        last_exc = exc

                    if attempt >= self._settings.MAX_RETRIES:
                        assert last_exc is not None
                        raise RuntimeError(
                            f"Failed to fetch PDF {pdf_url} after {self._settings.MAX_RETRIES + 1} attempts: {last_exc}"
                        ) from last_exc

                    backoff = min(2**attempt, 30)
                    logger.warning(
                        "PDF download failed; retrying with exponential backoff",
                        extra={
                            "pdf_url": pdf_url,
                            "attempt": attempt + 1,
                            "backoff_s": backoff,
                            "error": str(last_exc),
                        },
                    )
                    await asyncio.sleep(backoff)

            assert result is not None
            yield result
        finally:
            if result is not None:
                result.temp_path.unlink(missing_ok=True)
