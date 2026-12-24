"""Abstract embedding provider interface and shared result models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Sequence


class EmbeddingError(RuntimeError):
    """Raised when embedding generation or validation fails."""


@dataclass(frozen=True)
class EmbeddingResultItem:
    """Single embedding vector mapped back to its source paragraph ID."""

    id: str
    index: int
    embedding: List[float]


@dataclass(frozen=True)
class EmbeddingBatchResult:
    """Result of embedding a batch of documents, including token & cost telemetry."""

    items: List[EmbeddingResultItem]
    total_input_tokens: int = 0
    estimated_cost_usd: float = 0.0
    failed_ids: List[str] = field(default_factory=list)


class EmbeddingProvider(ABC):
    """Provider abstraction for document and query embedding generation."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the embedding model identifier."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return expected output vector dimensionality."""

    @abstractmethod
    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        """Embed document paragraphs for storage/indexing."""

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Embed a single search query using identical model/dimension settings."""

    @abstractmethod
    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        """Embed a single batch of texts with explicit task type and ID mapping."""

    def validate_dimensions(self, vectors: Sequence[Sequence[float]]) -> None:
        """Verify every vector matches the configured output dimension."""
        expected = self.dimension
        for idx, vec in enumerate(vectors):
            if len(vec) != expected:
                raise EmbeddingError(
                    f"Embedding dimension mismatch at index {idx}: expected {expected}, got {len(vec)}."
                )
