"""Repository for CRUD and status operations on public.sermons."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.database.supabase_client import execute_with_retry
from app.discovery.sermon_parser import DiscoveredSermon


class SermonRepository:
    """Manages persistence of sermon metadata and ingestion state."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._table = "sermons"

    def upsert_discovered(
        self,
        sermon: DiscoveredSermon,
        initial_status: str = "discovered",
    ) -> Dict[str, Any]:
        """Insert or update a discovered sermon without overwriting completed state."""
        existing = self.get_by_code(sermon.sermon_code)
        payload: Dict[str, Any] = {
            "sermon_code": sermon.sermon_code,
            "title": sermon.title,
            "preaching_date": sermon.preaching_date,
            "preaching_location": sermon.preaching_location,
            "pdf_filename": sermon.pdf_filename,
            "source_url": sermon.source_url,
            "source_pdf_url": sermon.source_pdf_url,
            "language": sermon.language,
        }
        if existing is None:
            payload["ingestion_status"] = initial_status
        elif existing.get("ingestion_status") in ("discovered", "permission_required"):
            payload["ingestion_status"] = initial_status

        resp = execute_with_retry(
            lambda: self._client.table(self._table)
            .upsert(payload, on_conflict="sermon_code")
            .execute()
        )
        rows = resp.data or []
        return rows[0] if rows else payload

    def get_by_code(self, sermon_code: str) -> Optional[Dict[str, Any]]:
        """Fetch a single sermon row by sermon_code."""
        resp = execute_with_retry(
            lambda: self._client.table(self._table)
            .select("*")
            .eq("sermon_code", sermon_code)
            .limit(1)
            .execute()
        )
        rows = resp.data or []
        return rows[0] if rows else None

    def list_by_statuses(
        self,
        statuses: List[str],
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch sermons matching any of the given ingestion statuses."""
        query = (
            self._client.table(self._table)
            .select("*")
            .in_("ingestion_status", statuses)
            .order("sermon_code")
        )
        if limit is not None:
            query = query.limit(limit)
        resp = query.execute()
        return list(resp.data or [])

    def update_status(
        self,
        sermon_id: int,
        status: str,
        *,
        total_pages: Optional[int] = None,
        total_paragraphs: Optional[int] = None,
        content_hash: Optional[str] = None,
        retry_count: Optional[int] = None,
        last_error: Optional[str] = None,
        processing_time_ms: Optional[int] = None,
        clear_error: bool = False,
    ) -> Dict[str, Any]:
        """Update sermon ingestion status and optional telemetry fields."""
        payload: Dict[str, Any] = {"ingestion_status": status}
        if total_pages is not None:
            payload["total_pages"] = total_pages
        if total_paragraphs is not None:
            payload["total_paragraphs"] = total_paragraphs
        if content_hash is not None:
            payload["content_hash"] = content_hash
        if retry_count is not None:
            payload["retry_count"] = retry_count
        if clear_error:
            payload["last_error"] = None
        elif last_error is not None:
            payload["last_error"] = last_error[:2000]
        if processing_time_ms is not None:
            payload["processing_time_ms"] = processing_time_ms

        resp = execute_with_retry(
            lambda: self._client.table(self._table)
            .update(payload)
            .eq("id", sermon_id)
            .execute()
        )
        rows = resp.data or []
        return rows[0] if rows else payload

    def list_recent(
        self,
        status: Optional[str] = None,
        limit: int = 25,
    ) -> List[Dict[str, Any]]:
        """Fetch recent sermons ordered by updated_at desc, optionally filtered by status."""
        def _run() -> Any:
            query = (
                self._client.table(self._table)
                .select(
                    "id,sermon_code,title,ingestion_status,total_pages,total_paragraphs,retry_count,processing_time_ms,last_error,updated_at"
                )
                .order("updated_at", desc=True)
                .limit(max(1, min(limit, 100)))
            )
            if status:
                query = query.eq("ingestion_status", status)
            return query.execute()

        resp = execute_with_retry(_run)
        return list(resp.data or [])

    def get_status_summary(self) -> Dict[str, Any]:
        """Compute aggregate counts and average processing time across all sermons."""
        resp = (
            self._client.table(self._table)
            .select(
                "ingestion_status,total_pages,total_paragraphs,processing_time_ms,last_error"
            )
            .execute()
        )
        rows = list(resp.data or [])
        counts: Dict[str, int] = {
            "discovered": 0,
            "pending": 0,
            "processing": 0,
            "completed": 0,
            "failed": 0,
            "requires_ocr": 0,
            "permission_required": 0,
        }
        total_pages = 0
        total_paragraphs = 0
        durations: List[int] = []
        last_error: Optional[str] = None

        for row in rows:
            status = row.get("ingestion_status", "discovered")
            counts[status] = counts.get(status, 0) + 1
            total_pages += int(row.get("total_pages") or 0)
            total_paragraphs += int(row.get("total_paragraphs") or 0)
            if row.get("processing_time_ms") is not None:
                durations.append(int(row["processing_time_ms"]))
            if row.get("last_error"):
                last_error = str(row["last_error"])

        avg_ms = round(sum(durations) / len(durations), 2) if durations else 0.0
        return {
            "total_sermons": len(rows),
            "counts": counts,
            "total_pages": total_pages,
            "total_paragraphs": total_paragraphs,
            "avg_processing_time_ms": avg_ms,
            "last_error": last_error,
        }
