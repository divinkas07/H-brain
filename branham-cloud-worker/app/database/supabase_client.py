"""Supabase client factory using service-role credentials (backend only)."""

from __future__ import annotations

import logging
import time
from typing import Callable, TypeVar

import httpx
from postgrest.exceptions import APIError
from supabase import Client, create_client

from app.config import Settings

logger = logging.getLogger(__name__)
T = TypeVar("T")

_TRANSIENT_HTTP_CODES = {"429", "500", "502", "503", "504"}


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException, ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, APIError):
        code = str(getattr(exc, "code", "") or "")
        if code in _TRANSIENT_HTTP_CODES:
            return True
        msg = str(exc).lower()
        return any(s in msg for s in ("bad gateway", "service unavailable", "gateway timeout", "too many requests"))
    return False


def execute_with_retry(
    operation: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay: float = 0.5,
) -> T:
    """Execute a synchronous Supabase/PostgREST call with exponential backoff on transient errors."""
    attempt = 0
    while True:
        try:
            return operation()
        except Exception as exc:
            if attempt >= max_retries or not _is_transient_error(exc):
                raise
            delay = base_delay * (2**attempt)
            logger.warning(
                "Transient Supabase error (attempt %d/%d), retrying in %.1fs: %s",
                attempt + 1,
                max_retries,
                delay,
                exc,
            )
            time.sleep(delay)
            attempt += 1


def get_supabase_client(settings: Settings) -> Client:
    """Create a Supabase client authenticated with the service-role key."""
    settings.validate_supabase_configured()
    return create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_ROLE_KEY)
