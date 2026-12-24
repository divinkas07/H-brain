"""Pipeline metrics tracking for monitoring and status reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from threading import Lock
from typing import Any, Dict, Optional


@dataclass
class PipelineMetrics:
    """Aggregated ingestion pipeline metrics."""

    sermons_discovered: int = 0
    sermons_pending: int = 0
    sermons_completed: int = 0
    sermons_failed: int = 0
    sermons_requires_ocr: int = 0
    sermons_permission_required: int = 0
    total_pages_extracted: int = 0
    total_paragraphs_extracted: int = 0
    total_embeddings_generated: int = 0
    total_input_tokens: int = 0
    estimated_cost_usd: float = 0.0
    total_processing_time_ms: int = 0
    processed_count_for_avg: int = 0
    last_error: Optional[str] = None
    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    @property
    def avg_processing_time_ms(self) -> float:
        """Return average processing time per sermon in milliseconds."""
        if self.processed_count_for_avg == 0:
            return 0.0
        return round(self.total_processing_time_ms / self.processed_count_for_avg, 2)

    def record_success(
        self,
        pages: int,
        paragraphs: int,
        embeddings: int,
        elapsed_ms: int,
        *,
        input_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        """Record a successfully processed sermon."""
        with self._lock:
            self.sermons_completed += 1
            self.total_pages_extracted += pages
            self.total_paragraphs_extracted += paragraphs
            self.total_embeddings_generated += embeddings
            self.total_input_tokens += input_tokens
            self.estimated_cost_usd = round(self.estimated_cost_usd + estimated_cost_usd, 8)
            self.total_processing_time_ms += elapsed_ms
            self.processed_count_for_avg += 1

    def record_failure(self, error: str) -> None:
        """Record a failed sermon ingestion."""
        with self._lock:
            self.sermons_failed += 1
            self.last_error = error

    def record_requires_ocr(self, reason: str) -> None:
        """Record a sermon flagged as requiring OCR."""
        with self._lock:
            self.sermons_requires_ocr += 1
            self.last_error = reason

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metrics excluding internal synchronization primitives."""
        with self._lock:
            data = asdict(self)
            data.pop("_lock", None)
            data["avg_processing_time_ms"] = self.avg_processing_time_ms
            return data
