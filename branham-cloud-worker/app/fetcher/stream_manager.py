"""HTTP streaming helper that validates PDFs and writes scoped temp files."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx


class PdfValidationError(ValueError):
    """Raised when a downloaded payload fails PDF signature or size checks."""


@dataclass(frozen=True)
class StreamedPdfResult:
    """Metadata for a streamed temporary PDF file."""

    temp_path: Path
    size_bytes: int
    content_hash: str


def validate_pdf_signature(header_bytes: bytes) -> bool:
    """Verify that the payload begins with the %PDF- magic header."""
    if not header_bytes:
        return False
    cleaned = header_bytes.lstrip(b"\xef\xbb\xbf")
    return cleaned.startswith(b"%PDF-")


async def stream_url_to_temp_file(
    client: httpx.AsyncClient,
    url: str,
    temp_dir: Path,
    max_size_bytes: int,
    chunk_size: int = 65_536,
) -> StreamedPdfResult:
    """Stream an HTTPS PDF response into a temporary file, validating header and size."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"sermon_{uuid.uuid4().hex}.pdf"
    hasher = hashlib.sha256()
    total_bytes = 0
    signature_checked = False

    try:
        async with client.stream("GET", url) as response:
            response.raise_for_status()

            content_length = response.headers.get("content-length")
            if content_length is not None:
                try:
                    declared_size = int(content_length)
                except ValueError:
                    declared_size = -1
                if declared_size > max_size_bytes:
                    raise PdfValidationError(
                        f"Declared Content-Length {declared_size} exceeds limit {max_size_bytes} bytes."
                    )

            with temp_path.open("wb") as fh:
                async for chunk in response.aiter_bytes(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    if not signature_checked:
                        if not validate_pdf_signature(chunk):
                            raise PdfValidationError(
                                f"Invalid PDF signature from {url!r}; expected %PDF- header."
                            )
                        signature_checked = True

                    total_bytes += len(chunk)
                    if total_bytes > max_size_bytes:
                        raise PdfValidationError(
                            f"Streamed PDF size exceeds limit {max_size_bytes} bytes."
                        )

                    hasher.update(chunk)
                    fh.write(chunk)

        if not signature_checked or total_bytes == 0:
            raise PdfValidationError(f"Empty response or missing PDF header from {url!r}.")

        return StreamedPdfResult(
            temp_path=temp_path,
            size_bytes=total_bytes,
            content_hash=hasher.hexdigest(),
        )
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
