"""Repository for upserting and verifying public.sermon_paragraphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from app.database.supabase_client import execute_with_retry


@dataclass(frozen=True)
class ParagraphRecord:
    """Database payload for a single vectorized sermon paragraph."""

    sermon_id: int
    page_number: int
    paragraph_number: int
    paragraph_text: str
    embedding: List[float]
    embedding_model: str = "@cf/baai/bge-base-en-v1.5"

    def to_row(self) -> Dict[str, Any]:
        """Convert to Supabase/PostgREST insert dictionary."""
        row = {
            "sermon_id": self.sermon_id,
            "page_number": self.page_number,
            "paragraph_number": self.paragraph_number,
            "paragraph_text": self.paragraph_text,
        }
        if len(self.embedding) == 768:
            # Keep legacy vectors intact while 768D models are reindexed in parallel.
            row["embedding_768"] = self.embedding
            row["embedding_model"] = self.embedding_model
        else:
            # Preserve compatibility with pre-migration 384D deployments.
            row["embedding"] = self.embedding
        return row


class ParagraphRepository:
    """Manages idempotent upserts and integrity checks on sermon_paragraphs."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._table = "sermon_paragraphs"

    def upsert_batch(
        self,
        records: Sequence[ParagraphRecord],
        batch_size: int = 50,
    ) -> int:
        """Upsert paragraph records in batches using unique (sermon_id, page_number, paragraph_number)."""
        if not records:
            return 0

        total_upserted = 0
        rows = [r.to_row() for r in records]
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            execute_with_retry(
                lambda c=chunk: self._client.table(self._table)
                .upsert(c, on_conflict="sermon_id,page_number,paragraph_number")
                .execute()
            )
            total_upserted += len(chunk)
        return total_upserted

    def delete_for_sermon(self, sermon_id: int) -> None:
        """Delete existing paragraphs for a sermon before clean re-indexing."""
        self._client.table(self._table).delete().eq("sermon_id", sermon_id).execute()

    def count_for_sermon(self, sermon_id: int) -> int:
        """Return the number of stored paragraphs for a sermon."""
        resp = (
            self._client.table(self._table)
            .select("id", count="exact")
            .eq("sermon_id", sermon_id)
            .execute()
        )
        if getattr(resp, "count", None) is not None:
            return int(resp.count)
        return len(resp.data or [])

    def search_similar(
        self,
        query_embedding: Sequence[float],
        *,
        match_threshold: float = 0.5,
        match_count: int = 10,
        filter_language: Optional[str] = None,
        filter_sermon_code: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query similar paragraphs via the Supabase match_sermon_paragraphs RPC."""
        params: Dict[str, Any] = {
            "query_embedding": list(query_embedding),
            "match_threshold": match_threshold,
            "match_count": match_count,
            "filter_language": filter_language,
            "filter_sermon_code": filter_sermon_code,
            "filter_embedding_model": embedding_model,
        }
        resp = execute_with_retry(
            lambda: self._client.rpc("match_sermon_paragraphs_768", params).execute()
        )
        return list(resp.data or [])
