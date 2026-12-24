"""Retry policy and failure state tracking."""

from __future__ import annotations

from typing import Any, Dict


class RetryManager:
    """Evaluates whether a failed sermon can be retried."""

    def __init__(self, max_retries: int) -> None:
        self._max_retries = max_retries

    def can_retry(self, sermon_row: Dict[str, Any]) -> bool:
        """Return True if retry_count is strictly below MAX_RETRIES."""
        retry_count = int(sermon_row.get("retry_count") or 0)
        return retry_count < self._max_retries

    def next_retry_count(self, sermon_row: Dict[str, Any]) -> int:
        """Compute incremented retry_count."""
        return int(sermon_row.get("retry_count") or 0) + 1
