"""Tests for CloudPdfFetcher, streaming validation, signature checks, and cleanup."""

from __future__ import annotations

from pathlib import Path

import fitz
import httpx
import pytest

from app.config import Settings
from app.fetcher.pdf_fetcher import CloudPdfFetcher, PermissionDeniedError
from app.fetcher.stream_manager import PdfValidationError, validate_pdf_signature


def _make_valid_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Paragraph one on page one.")
    data = doc.tobytes()
    doc.close()
    return data


def test_validate_pdf_signature() -> None:
    assert validate_pdf_signature(b"%PDF-1.7\n...")
    assert validate_pdf_signature(b"\xef\xbb\xbf%PDF-1.4\n...")
    assert not validate_pdf_signature(b"<html>not a pdf</html>")
    assert not validate_pdf_signature(b"")


@pytest.mark.asyncio
async def test_fetcher_streams_valid_pdf_and_cleans_up_temp_file(tmp_path: Path) -> None:
    pdf_bytes = _make_valid_pdf_bytes()
    settings = Settings(
        TEMP_DIR=tmp_path,
        SOURCE_PERMISSION_CONFIRMED=True,
        RATE_LIMIT_DELAY_SECONDS=0.0,
    )
    fetcher = CloudPdfFetcher(settings)
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=pdf_bytes,
            headers={"Content-Length": str(len(pdf_bytes))},
        )
    )

    observed_path: Path | None = None
    async with fetcher.fetch_temporary_pdf(
        "https://d2w09gj4mqt5u.cloudfront.net/repo/test.pdf",
        transport=transport,
    ) as streamed:
        observed_path = streamed.temp_path
        assert observed_path.exists()
        assert streamed.size_bytes == len(pdf_bytes)
        assert len(streamed.content_hash) == 64

    assert observed_path is not None
    assert not observed_path.exists()


@pytest.mark.asyncio
async def test_fetcher_rejects_invalid_signature(tmp_path: Path) -> None:
    settings = Settings(
        TEMP_DIR=tmp_path,
        SOURCE_PERMISSION_CONFIRMED=True,
        RATE_LIMIT_DELAY_SECONDS=0.0,
    )
    fetcher = CloudPdfFetcher(settings)
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"<html>Blocked</html>")
    )

    with pytest.raises(PdfValidationError):
        async with fetcher.fetch_temporary_pdf(
            "https://d2w09gj4mqt5u.cloudfront.net/repo/bad.pdf",
            transport=transport,
        ):
            pass

    assert list(tmp_path.glob("*.pdf")) == []


@pytest.mark.asyncio
async def test_fetcher_blocks_when_permission_not_confirmed(tmp_path: Path) -> None:
    settings = Settings(TEMP_DIR=tmp_path, SOURCE_PERMISSION_CONFIRMED=False)
    fetcher = CloudPdfFetcher(settings)

    with pytest.raises(PermissionDeniedError):
        async with fetcher.fetch_temporary_pdf(
            "https://d2w09gj4mqt5u.cloudfront.net/repo/test.pdf"
        ):
            pass


@pytest.mark.asyncio
async def test_fetcher_retries_on_transient_503(tmp_path: Path) -> None:
    pdf_bytes = _make_valid_pdf_bytes()
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(200, content=pdf_bytes)

    settings = Settings(
        TEMP_DIR=tmp_path,
        SOURCE_PERMISSION_CONFIRMED=True,
        MAX_RETRIES=2,
        RATE_LIMIT_DELAY_SECONDS=0.0,
    )
    fetcher = CloudPdfFetcher(settings)
    transport = httpx.MockTransport(handler)

    async with fetcher.fetch_temporary_pdf(
        "https://d2w09gj4mqt5u.cloudfront.net/repo/retry.pdf",
        transport=transport,
    ) as streamed:
        assert streamed.size_bytes == len(pdf_bytes)

    assert attempts["count"] == 2
