"""Embedding provider that calls the private Cloudflare AI gateway."""

from __future__ import annotations

import asyncio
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


class CloudflareEmbeddingProvider(EmbeddingProvider):
    """Call the shared-secret gateway; Workers AI credentials stay in Cloudflare."""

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
        return self._settings.CLOUDFLARE_EMBEDDING_MODEL

    @property
    def dimension(self) -> int:
        return self._settings.CLOUDFLARE_EMBEDDING_DIMENSION

    def _url(self, path: str) -> str:
        return f"{self._settings.CLOUDFLARE_AI_GATEWAY_URL.rstrip('/')}/api/embeddings{path}"

    def _headers(self) -> Dict[str, str]:
        self._settings.validate_cloudflare_gateway_configured()
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._settings.CLOUDFLARE_AI_GATEWAY_SECRET.strip()}",
        }

    def _parse(self, data: Dict[str, Any], texts: Sequence[str], ids: Sequence[str]) -> EmbeddingBatchResult:
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise EmbeddingError("Cloudflare gateway embedding response count mismatch.")
        try:
            parsed = [[float(value) for value in vector] for vector in vectors]
        except (TypeError, ValueError) as exc:
            raise EmbeddingError("Cloudflare gateway returned an invalid vector.") from exc
        self.validate_dimensions(parsed)
        return EmbeddingBatchResult(
            items=[EmbeddingResultItem(id=ids[i], index=i, embedding=vec) for i, vec in enumerate(parsed)],
            total_input_tokens=int(data.get("input_tokens", 0)),
            estimated_cost_usd=float(data.get("estimated_cost_usd", 0.0)),
        )

    def _request(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        headers = self._headers()
        retries = self._settings.MAX_RETRIES
        with httpx.Client(timeout=self._settings.CLOUDFLARE_REQUEST_TIMEOUT, transport=self._transport) as client:
            for attempt in range(retries + 1):
                started = time.monotonic()
                try:
                    response = client.post(self._url(path), headers=headers, json=payload)
                    elapsed_ms = round((time.monotonic() - started) * 1000)
                    if response.status_code == 200:
                        logger.info("Cloudflare AI gateway request completed", extra={"path": path or "/", "latency_ms": elapsed_ms})
                        return response.json()
                    if response.status_code not in {429, 500, 502, 503, 504} or attempt >= retries:
                        raise EmbeddingError(f"Cloudflare AI gateway error ({response.status_code}): {response.text[:300]}")
                    retry_after = response.headers.get("Retry-After")
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    if attempt >= retries:
                        raise EmbeddingError(f"Cloudflare AI gateway request failed: {exc}") from exc
                    retry_after = None
                time.sleep(min(float(retry_after) if retry_after else 2**attempt, 30))
        raise EmbeddingError("Cloudflare AI gateway exhausted retries.")

    async def _arequest(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        headers = self._headers()
        retries = self._settings.MAX_RETRIES
        async with httpx.AsyncClient(timeout=self._settings.CLOUDFLARE_REQUEST_TIMEOUT, transport=self._async_transport) as client:
            for attempt in range(retries + 1):
                started = time.monotonic()
                try:
                    response = await client.post(self._url(path), headers=headers, json=payload)
                    elapsed_ms = round((time.monotonic() - started) * 1000)
                    if response.status_code == 200:
                        logger.info("Cloudflare AI gateway request completed", extra={"path": path or "/", "latency_ms": elapsed_ms})
                        return response.json()
                    if response.status_code not in {429, 500, 502, 503, 504} or attempt >= retries:
                        raise EmbeddingError(f"Cloudflare AI gateway error ({response.status_code}): {response.text[:300]}")
                    retry_after = response.headers.get("Retry-After")
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    if attempt >= retries:
                        raise EmbeddingError(f"Cloudflare AI gateway request failed: {exc}") from exc
                    retry_after = None
                await asyncio.sleep(min(float(retry_after) if retry_after else 2**attempt, 30))
        raise EmbeddingError("Cloudflare AI gateway exhausted retries.")

    def embed_batch(self, texts: Sequence[str], *, task_type: str = "RETRIEVAL_DOCUMENT", ids: Optional[Sequence[str]] = None) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(items=[])
        batch_ids = list(ids) if ids is not None else [str(i) for i in range(len(texts))]
        if len(batch_ids) != len(texts):
            raise ValueError("ids length must match texts length.")
        return self._parse(self._request("/batch", {"texts": list(texts), "ids": batch_ids, "task_type": task_type}), texts, batch_ids)

    async def aembed_batch(self, texts: Sequence[str], *, task_type: str = "RETRIEVAL_DOCUMENT", ids: Optional[Sequence[str]] = None) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(items=[])
        batch_ids = list(ids) if ids is not None else [str(i) for i in range(len(texts))]
        if len(batch_ids) != len(texts):
            raise ValueError("ids length must match texts length.")
        return self._parse(await self._arequest("/batch", {"texts": list(texts), "ids": batch_ids, "task_type": task_type}), texts, batch_ids)

    def embed_documents(self, texts: Sequence[str], *, ids: Optional[Sequence[str]] = None) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(items=[])
        all_ids = list(ids) if ids is not None else [str(i) for i in range(len(texts))]
        if len(all_ids) != len(texts):
            raise ValueError("ids length must match texts length.")
        size = self._settings.EMBEDDING_BATCH_SIZE
        results: List[EmbeddingResultItem] = []
        tokens = 0
        cost = 0.0
        for start in range(0, len(texts), size):
            end = start + size
            batch = self.embed_batch(texts[start:end], ids=all_ids[start:end])
            results.extend(EmbeddingResultItem(item.id, start + item.index, item.embedding) for item in batch.items)
            tokens += batch.total_input_tokens
            cost += batch.estimated_cost_usd
        return EmbeddingBatchResult(results, tokens, cost)

    async def aembed_documents(self, texts: Sequence[str], *, ids: Optional[Sequence[str]] = None) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(items=[])
        all_ids = list(ids) if ids is not None else [str(i) for i in range(len(texts))]
        if len(all_ids) != len(texts):
            raise ValueError("ids length must match texts length.")
        size = self._settings.EMBEDDING_BATCH_SIZE
        items: List[EmbeddingResultItem] = []
        tokens, cost = 0, 0.0
        for start in range(0, len(texts), size):
            end = start + size
            batch = await self.aembed_batch(texts[start:end], ids=all_ids[start:end])
            items.extend(EmbeddingResultItem(item.id, start + item.index, item.embedding) for item in batch.items)
            tokens += batch.total_input_tokens
            cost += batch.estimated_cost_usd
        return EmbeddingBatchResult(items, tokens, cost)

    def embed_query(self, query: str) -> List[float]:
        return self.embed_batch([query], task_type="RETRIEVAL_QUERY", ids=["query"]).items[0].embedding
