"""Source domain whitelist and usage-permission validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional
from urllib.parse import urlparse


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a sermon source URL and ingestion permission."""

    allowed: bool
    status: str  # 'pending' or 'permission_required' or 'failed'
    reason: Optional[str] = None


def is_allowed_https_url(url: str, allowed_domains: Iterable[str]) -> bool:
    """Return True iff URL uses HTTPS and its hostname matches the whitelist."""
    if not url:
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    normalized = {d.strip().lower() for d in allowed_domains if d.strip()}
    return host in normalized


def validate_source_for_ingestion(
    source_pdf_url: Optional[str],
    allowed_pdf_domains: Iterable[str],
    permission_confirmed: bool,
) -> ValidationResult:
    """Verify domain whitelist and explicit usage-rights confirmation."""
    if not source_pdf_url:
        return ValidationResult(
            allowed=False,
            status="failed",
            reason="No official PDF URL exposed by catalogue page.",
        )

    if not is_allowed_https_url(source_pdf_url, allowed_pdf_domains):
        return ValidationResult(
            allowed=False,
            status="permission_required",
            reason=f"PDF URL domain is not in ALLOWED_PDF_DOMAINS: {source_pdf_url}",
        )

    if not permission_confirmed:
        return ValidationResult(
            allowed=False,
            status="permission_required",
            reason="SOURCE_PERMISSION_CONFIRMED is false; bulk ingestion is blocked.",
        )

    return ValidationResult(allowed=True, status="pending", reason=None)
