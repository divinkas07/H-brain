"""Hybrid embedding provider: Gemini primary with Runpod/local open-source fallback."""

from __future__ import annotations

from typing import List, Optional, Sequence

import httpx

from app.config import Settings
from app.monitoring.logger import get_logger
from app.processing.embedding_provider import (
    EmbeddingBatchResult,
    EmbeddingError,
    EmbeddingProvider,
    EmbeddingResultItem,
)
from app.processing.gemini_embedding_provider import GeminiEmbeddingProvider
from app.processing.local_embedding_provider import LocalEmbeddingProvider

logger = get_logger(__name__)


class RunpodEmbeddingProvider(EmbeddingProvider):
    """Calls a Runpod load-balanced worker endpoint (/embed) for open-source embeddings."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self._settings = settings
        self._transport = transport

    @property
    def model_name(self) -> str:
        return self._settings.LOCAL_EMBEDDING_MODEL

    @property
    def dimension(self) -> int:
        return self._settings.EMBEDDING_DIMENSION

    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(items=[], total_input_tokens=0, estimated_cost_usd=0.0)
        url = self._settings.RUNPOD_EMBEDDING_URL.strip()
        if not url:
            raise EmbeddingError("RUNPOD_EMBEDDING_URL is not configured.")
        batch_ids = list(ids) if ids is not None else [str(i) for i in range(len(texts))]
        headers = {"Content-Type": "application/json"}
        if self._settings.RUNPOD_API_KEY.strip():
            headers["Authorization"] = f"Bearer {self._settings.RUNPOD_API_KEY.strip()}"
        endpoint = f"{url.rstrip('/')}/embed" if not url.rstrip("/").endswith("/embed") else url

        with httpx.Client(timeout=self._settings.REQUEST_TIMEOUT, transport=self._transport) as client:
            resp = client.post(endpoint, headers=headers, json={"texts": list(texts), "task_type": task_type})
            if resp.status_code != 200:
                raise EmbeddingError(f"Runpod embed error ({resp.status_code}): {resp.text[:300]}")
            data = resp.json()

        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise EmbeddingError("Runpod /embed response count mismatch.")
        parsed = [[float(x) for x in v] for v in vectors]
        self.validate_dimensions(parsed)
        items = [
            EmbeddingResultItem(id=batch_ids[i], index=i, embedding=vec)
            for i, vec in enumerate(parsed)
        ]
        return EmbeddingBatchResult(items=items, total_input_tokens=0, estimated_cost_usd=0.0)

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        return self.embed_batch(texts, task_type="RETRIEVAL_DOCUMENT", ids=ids)

    def embed_query(self, query: str) -> List[float]:
        res = self.embed_batch([query], task_type="RETRIEVAL_QUERY", ids=["query"])
        return res.items[0].embedding


class HybridEmbeddingProvider(EmbeddingProvider):
    """Uses Gemini first and falls back to Runpod or Local open-source model on error."""

    def __init__(
        self,
        primary: Optional[EmbeddingProvider] = None,
        fallback: Optional[EmbeddingProvider] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        if primary is not None and fallback is not None:
            self._primary = primary
            self._fallback = fallback
        else:
            assert settings is not None
            self._primary = primary or GeminiEmbeddingProvider(settings)
            if fallback is not None:
                self._fallback = fallback
            elif settings.RUNPOD_EMBEDDING_URL.strip():
                self._fallback = RunpodEmbeddingProvider(settings)
            else:
                self._fallback = LocalEmbeddingProvider(settings)

    @property
    def model_name(self) -> str:
        return f"hybrid:{self._primary.model_name}->{self._fallback.model_name}"

    @property
    def dimension(self) -> int:
        return self._primary.dimension

    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        try:
            return self._primary.embed_batch(texts, task_type=task_type, ids=ids)
        except (EmbeddingError, ValueError) as exc:
            logger.warning(
                "Primary embedding provider failed, falling back to open-source provider",
                extra={"error": str(exc), "fallback": self._fallback.model_name},
            )
            return self._fallback.embed_batch(texts, task_type=task_type, ids=ids)

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        try:
            return self._primary.embed_documents(texts, ids=ids)
        except (EmbeddingError, ValueError) as exc:
            logger.warning(
                "Primary embedding provider failed, falling back to open-source provider",
                extra={"error": str(exc), "fallback": self._fallback.model_name},
            )
            return self._fallback.embed_documents(texts, ids=ids)

    def embed_query(self, query: str) -> List[float]:
        try:
            return self._primary.embed_query(query)
        except (EmbeddingError, ValueError) as exc:
            logger.warning(
                "Primary query embedding failed, falling back to open-source provider",
                extra={"error": str(exc), "fallback": self._fallback.model_name},
            )
            return self._fallback.embed_query(query)
