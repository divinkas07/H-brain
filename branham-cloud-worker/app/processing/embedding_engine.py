"""Embedding engine facade delegating to the configured EmbeddingProvider."""

from __future__ import annotations

from typing import List, Optional, Sequence

from app.config import Settings
from app.monitoring.logger import get_logger
from app.processing.embedding_provider import EmbeddingBatchResult, EmbeddingProvider
from app.processing.gemini_embedding_provider import GeminiEmbeddingProvider

logger = get_logger(__name__)


class EmbeddingEngine:
    """Provider-backed embedding engine (defaults to Google Gemini Embedding API)."""

    def __init__(
        self,
        settings: Settings,
        provider: Optional[EmbeddingProvider] = None,
    ) -> None:
        self._settings = settings
        self._provider = provider or self._build_provider(settings)

    @staticmethod
    def _build_provider(settings: Settings) -> EmbeddingProvider:
        provider_name = settings.EMBEDDING_PROVIDER.lower().strip()
        if provider_name == "gemini":
            return GeminiEmbeddingProvider(settings)
        raise ValueError(
            f"Unsupported EMBEDDING_PROVIDER={settings.EMBEDDING_PROVIDER!r}. Use 'gemini'."
        )

    @property
    def provider(self) -> EmbeddingProvider:
        return self._provider

    def load_model(self) -> EmbeddingProvider:
        """Validate provider configuration (no local model download required)."""
        if self._settings.EMBEDDING_PROVIDER.lower().strip() == "gemini":
            self._settings.validate_gemini_configured()
        return self._provider

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        """Embed document paragraphs with token and cost tracking."""
        return self._provider.embed_documents(texts, ids=ids)

    async def aembed_documents(
        self,
        texts: Sequence[str],
        *,
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        """Asynchronously embed document paragraphs."""
        if isinstance(self._provider, GeminiEmbeddingProvider):
            return await self._provider.aembed_documents(texts, ids=ids)
        return self._provider.embed_documents(texts, ids=ids)

    def embed_query(self, query: str) -> List[float]:
        """Embed a search query using identical model and dimension settings."""
        return self._provider.embed_query(query)

    def encode_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Backwards-compatible helper returning raw vectors for a list of texts."""
        if not texts:
            return []
        result = self._provider.embed_documents(texts)
        return [item.embedding for item in result.items]
