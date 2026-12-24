"""Queue selection and resume helpers for sermon ingestion."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.database.sermon_repository import SermonRepository


class QueueManager:
    """Selects sermons eligible for ingestion or resumption."""

    def __init__(self, sermon_repo: SermonRepository) -> None:
        self._repo = sermon_repo

    def get_pending_batch(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return pending sermons plus interrupted 'processing' sermons for auto-resume."""
        return self._repo.list_by_statuses(["processing", "pending"], limit=limit)

    def get_discovered_or_blocked(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return sermons in discovered or permission_required state."""
        return self._repo.list_by_statuses(
            ["discovered", "permission_required"], limit=limit
        )

    def get_failed(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return sermons in failed state."""
        return self._repo.list_by_statuses(["failed"], limit=limit)
