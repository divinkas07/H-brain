"""Google Gemini Embedding API provider (gemini-embedding-001)."""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Dict, List, Optional, Sequence

import httpx

from app.config import Settings
from app.monitoring.logger import get_logger
from app.processing.embedding_provider import (
    EmbeddingBatchResult,
    EmbeddingError,
    EmbeddingProvider,
    EmbeddingResultItem,
)

logger = get_logger(__name__)

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
_MAX_GOOGLE_BATCH_ITEMS = 100
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
# Standard Gemini embedding pricing ($0.15 per 1M input tokens)
_COST_PER_MILLION_TOKENS_USD = 0.15


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (~4 chars/token) for input budgeting & telemetry."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_cost_usd(input_tokens: int) -> float:
    """Estimate USD cost for Gemini embedding input tokens."""
    return round((input_tokens / 1_000_000) * _COST_PER_MILLION_TOKENS_USD, 8)


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Gemini Embedding API client with batching, retries, and dimension validation."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self._settings = settings
        self._transport = transport
        self._async_transport = async_transport

    @property
    def model_name(self) -> str:
        return self._settings.GEMINI_EMBEDDING_MODEL

    @property
    def dimension(self) -> int:
        return self._settings.GEMINI_EMBEDDING_DIMENSION

    def _model_resource(self) -> str:
        model = self.model_name
        return model if model.startswith("models/") else f"models/{model}"

    def _prepare_text(self, text: str) -> str:
        cleaned = text.strip()
        max_chars = self._settings.GEMINI_MAX_INPUT_CHARS
        if len(cleaned) > max_chars:
            logger.warning(
                "Truncating oversized paragraph for Gemini input limit",
                extra={"original_chars": len(cleaned), "max_chars": max_chars},
            )
            return cleaned[:max_chars]
        return cleaned

    def _build_batch_payload(
        self,
        texts: Sequence[str],
        task_type: str,
    ) -> Dict[str, Any]:
        model_res = self._model_resource()
        requests = [
            {
                "model": model_res,
                "content": {"parts": [{"text": self._prepare_text(t)}]},
                "taskType": task_type,
                "outputDimensionality": self.dimension,
            }
            for t in texts
        ]
        return {"requests": requests}

    def _parse_batch_response(
        self,
        data: Dict[str, Any],
        batch_ids: Sequence[str],
        batch_texts: Sequence[str],
    ) -> EmbeddingBatchResult:
        embeddings_raw = data.get("embeddings")
        if not isinstance(embeddings_raw, list) or len(embeddings_raw) != len(batch_texts):
            raise EmbeddingError(
                f"Gemini batch response count mismatch: expected {len(batch_texts)}, "
                f"got {len(embeddings_raw) if isinstance(embeddings_raw, list) else 'invalid'}."
            )

        vectors: List[List[float]] = []
        items: List[EmbeddingResultItem] = []
        for idx, entry in enumerate(embeddings_raw):
            values = entry.get("values") if isinstance(entry, dict) else None
            if not isinstance(values, list):
                raise EmbeddingError(f"Missing embedding values for paragraph {batch_ids[idx]}.")
            vec = [float(x) for x in values]
            vectors.append(vec)
            items.append(EmbeddingResultItem(id=batch_ids[idx], index=idx, embedding=vec))

        self.validate_dimensions(vectors)
        tokens = sum(estimate_tokens(t) for t in batch_texts)
        return EmbeddingBatchResult(
            items=items,
            total_input_tokens=tokens,
            estimated_cost_usd=estimate_cost_usd(tokens),
            failed_ids=[],
        )

    def _retry_delay(self, attempt: int, response: Optional[httpx.Response] = None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    return max(0.1, float(retry_after))
                except ValueError:
                    pass
        return float(1.0 * (2**attempt))

    def _post_with_retry_sync(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._settings.validate_gemini_configured()
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._settings.GEMINI_API_KEY,
        }
        max_retries = max(0, self._settings.MAX_RETRIES)

        with httpx.Client(
            timeout=self._settings.GEMINI_REQUEST_TIMEOUT,
            transport=self._transport,
        ) as client:
            for attempt in range(max_retries + 1):
                try:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 200:
                        return resp.json()
                    if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                        delay = self._retry_delay(attempt, resp)
                        logger.warning(
                            "Gemini API transient error, retrying",
                            extra={"status_code": resp.status_code, "delay_s": delay, "attempt": attempt + 1},
                        )
                        time.sleep(delay)
                        continue
                    raise EmbeddingError(
                        f"Gemini API error ({resp.status_code}): {resp.text[:500]}"
                    )
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    if attempt < max_retries:
                        delay = self._retry_delay(attempt)
                        logger.warning(
                            "Gemini API network error, retrying",
                            extra={"error": str(exc), "delay_s": delay, "attempt": attempt + 1},
                        )
                        time.sleep(delay)
                        continue
                    raise EmbeddingError(f"Gemini API request failed: {exc}") from exc

        raise EmbeddingError("Gemini API request exhausted retries.")

    async def _post_with_retry_async(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._settings.validate_gemini_configured()
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._settings.GEMINI_API_KEY,
        }
        max_retries = max(0, self._settings.MAX_RETRIES)

        async with httpx.AsyncClient(
            timeout=self._settings.GEMINI_REQUEST_TIMEOUT,
            transport=self._async_transport,
        ) as client:
            for attempt in range(max_retries + 1):
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code == 200:
                        return resp.json()
                    if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                        delay = self._retry_delay(attempt, resp)
                        logger.warning(
                            "Gemini API transient error, retrying",
                            extra={"status_code": resp.status_code, "delay_s": delay, "attempt": attempt + 1},
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise EmbeddingError(
                        f"Gemini API error ({resp.status_code}): {resp.text[:500]}"
                    )
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    if attempt < max_retries:
                        delay = self._retry_delay(attempt)
                        logger.warning(
                            "Gemini API network error, retrying",
                            extra={"error": str(exc), "delay_s": delay, "attempt": attempt + 1},
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise EmbeddingError(f"Gemini API request failed: {exc}") from exc

        raise EmbeddingError("Gemini API request exhausted retries.")

    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(items=[], total_input_tokens=0, estimated_cost_usd=0.0)
        batch_ids = list(ids) if ids is not None else [str(i) for i in range(len(texts))]
        if len(batch_ids) != len(texts):
            raise ValueError("ids length must match texts length.")
        if len(texts) > _MAX_GOOGLE_BATCH_ITEMS:
            raise ValueError(f"Batch size {len(texts)} exceeds Gemini limit of {_MAX_GOOGLE_BATCH_ITEMS}.")

        url = f"{_GEMINI_API_BASE}/{self._model_resource()}:batchEmbedContents"
        payload = self._build_batch_payload(texts, task_type=task_type)
        data = self._post_with_retry_sync(url, payload)
        return self._parse_batch_response(data, batch_ids, texts)

    async def aembed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(items=[], total_input_tokens=0, estimated_cost_usd=0.0)
        batch_ids = list(ids) if ids is not None else [str(i) for i in range(len(texts))]
        if len(batch_ids) != len(texts):
            raise ValueError("ids length must match texts length.")
        if len(texts) > _MAX_GOOGLE_BATCH_ITEMS:
            raise ValueError(f"Batch size {len(texts)} exceeds Gemini limit of {_MAX_GOOGLE_BATCH_ITEMS}.")

        url = f"{_GEMINI_API_BASE}/{self._model_resource()}:batchEmbedContents"
        payload = self._build_batch_payload(texts, task_type=task_type)
        data = await self._post_with_retry_async(url, payload)
        return self._parse_batch_response(data, batch_ids, texts)

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(items=[], total_input_tokens=0, estimated_cost_usd=0.0)
        all_ids = list(ids) if ids is not None else [str(i) for i in range(len(texts))]
        if len(all_ids) != len(texts):
            raise ValueError("ids length must match texts length.")

        chunk_size = min(self._settings.EMBEDDING_BATCH_SIZE, _MAX_GOOGLE_BATCH_ITEMS)
        items: List[EmbeddingResultItem] = []
        total_tokens = 0
        for start in range(0, len(texts), chunk_size):
            end = start + chunk_size
            res = self.embed_batch(
                texts[start:end],
                task_type="RETRIEVAL_DOCUMENT",
                ids=all_ids[start:end],
            )
            for item in res.items:
                items.append(
                    EmbeddingResultItem(
                        id=item.id,
                        index=start + item.index,
                        embedding=item.embedding,
                    )
                )
            total_tokens += res.total_input_tokens

        return EmbeddingBatchResult(
            items=items,
            total_input_tokens=total_tokens,
            estimated_cost_usd=estimate_cost_usd(total_tokens),
            failed_ids=[],
        )

    async def aembed_documents(
        self,
        texts: Sequence[str],
        *,
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(items=[], total_input_tokens=0, estimated_cost_usd=0.0)
        all_ids = list(ids) if ids is not None else [str(i) for i in range(len(texts))]
        if len(all_ids) != len(texts):
            raise ValueError("ids length must match texts length.")

        chunk_size = min(self._settings.EMBEDDING_BATCH_SIZE, _MAX_GOOGLE_BATCH_ITEMS)
        items: List[EmbeddingResultItem] = []
        total_tokens = 0
        for start in range(0, len(texts), chunk_size):
            end = start + chunk_size
            res = await self.aembed_batch(
                texts[start:end],
                task_type="RETRIEVAL_DOCUMENT",
                ids=all_ids[start:end],
            )
            for item in res.items:
                items.append(
                    EmbeddingResultItem(
                        id=item.id,
                        index=start + item.index,
                        embedding=item.embedding,
                    )
                )
            total_tokens += res.total_input_tokens

        return EmbeddingBatchResult(
            items=items,
            total_input_tokens=total_tokens,
            estimated_cost_usd=estimate_cost_usd(total_tokens),
            failed_ids=[],
        )

    def embed_query(self, query: str) -> List[float]:
        url = f"{_GEMINI_API_BASE}/{self._model_resource()}:embedContent"
        payload = {
            "model": self._model_resource(),
            "content": {"parts": [{"text": self._prepare_text(query)}]},
            "taskType": "RETRIEVAL_QUERY",
            "outputDimensionality": self.dimension,
        }
        data = self._post_with_retry_sync(url, payload)
        values = (data.get("embedding") or {}).get("values")
        if not isinstance(values, list):
            raise EmbeddingError("Gemini embedContent response missing embedding.values.")
        vec = [float(x) for x in values]
        self.validate_dimensions([vec])
        return vec
