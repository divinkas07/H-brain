"""Embedding engine facade delegating to the configured EmbeddingProvider."""

from __future__ import annotations

from typing import List, Optional, Sequence

from app.config import Settings
from app.monitoring.logger import get_logger
from app.processing.embedding_provider import EmbeddingBatchResult, EmbeddingError, EmbeddingProvider
from app.processing.cloudflare_embedding_provider import CloudflareEmbeddingProvider
from app.processing.gemini_embedding_provider import GeminiEmbeddingProvider
from app.processing.hybrid_embedding_provider import HybridEmbeddingProvider, RunpodEmbeddingProvider
from app.processing.local_embedding_provider import LocalEmbeddingProvider

logger = get_logger(__name__)


class EmbeddingEngine:
    """Provider-backed embedding engine (Cloudflare, Gemini, Local, Runpod, or Hybrid)."""

    def __init__(
        self,
        settings: Settings,
        provider: Optional[EmbeddingProvider] = None,
        model: Optional[object] = None,
    ) -> None:
        self._settings = settings
        self._uses_settings_provider = provider is None and model is None
        if provider is not None:
            self._provider = provider
        elif model is not None:
            self._provider = LocalEmbeddingProvider(settings, model=model)
        else:
            self._provider = self._build_provider(settings)

    @staticmethod
    def _build_provider(settings: Settings) -> EmbeddingProvider:
        provider_name = settings.EMBEDDING_PROVIDER.lower().strip()
        if provider_name == "cloudflare":
            return CloudflareEmbeddingProvider(settings)
        if provider_name == "gemini":
            return GeminiEmbeddingProvider(settings)
        if provider_name == "local":
            return LocalEmbeddingProvider(settings)
        if provider_name == "runpod":
            return RunpodEmbeddingProvider(settings)
        if provider_name == "hybrid":
            return HybridEmbeddingProvider(settings=settings)
        raise ValueError(
            f"Unsupported EMBEDDING_PROVIDER={settings.EMBEDDING_PROVIDER!r}. "
            "Use 'cloudflare', 'gemini', 'local', 'runpod', or 'hybrid'."
        )

    @property
    def provider(self) -> EmbeddingProvider:
        return self._provider

    def load_model(self) -> EmbeddingProvider:
        """Validate provider configuration (no local model download required)."""
        if not self._uses_settings_provider:
            return self._provider
        if self._settings.EMBEDDING_PROVIDER.lower().strip() == "gemini":
            self._settings.validate_gemini_configured()
        elif self._settings.EMBEDDING_PROVIDER.lower().strip() == "cloudflare":
            self._settings.validate_cloudflare_gateway_configured()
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
        if isinstance(self._provider, CloudflareEmbeddingProvider):
            return await self._provider.aembed_documents(texts, ids=ids)
        if isinstance(self._provider, HybridEmbeddingProvider) and isinstance(
            self._provider._primary, GeminiEmbeddingProvider
        ):
            try:
                return await self._provider._primary.aembed_documents(texts, ids=ids)
            except (EmbeddingError, ValueError) as exc:
                logger.warning(
                    "Async Gemini embedding failed, falling back to open-source provider",
                    extra={"error": str(exc)},
                )
                return self._provider._fallback.embed_documents(texts, ids=ids)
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
