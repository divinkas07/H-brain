"""Generation and optional reranking through the private Cloudflare gateway."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import httpx

from app.config import Settings
from app.processing.embedding_provider import EmbeddingError


class CloudflareAIService:
    def __init__(self, settings: Settings, *, transport: httpx.BaseTransport | None = None) -> None:
        self._settings = settings
        self._transport = transport

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._settings.validate_cloudflare_gateway_configured()
        url = f"{self._settings.CLOUDFLARE_AI_GATEWAY_URL.rstrip('/')}/api/{path.lstrip('/')}"
        try:
            with httpx.Client(timeout=self._settings.CLOUDFLARE_REQUEST_TIMEOUT, transport=self._transport) as client:
                response = client.post(url, headers={"Authorization": f"Bearer {self._settings.CLOUDFLARE_AI_GATEWAY_SECRET.strip()}"}, json=payload)
            if response.status_code != 200:
                raise EmbeddingError(f"Cloudflare gateway {path} error ({response.status_code}): {response.text[:300]}")
            data = response.json()
            if not isinstance(data, dict):
                raise EmbeddingError(f"Cloudflare gateway {path} returned invalid JSON shape.")
            return data
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Cloudflare gateway {path} request failed: {exc}") from exc

    def generate(self, question: str, passages: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Return an answer and sermon citations grounded in retrieved passages."""
        return self._post("generate", {"question": question, "passages": list(passages)})

    def rerank(self, query: str, passages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rerank passages on demand; the caller chooses when evaluation justifies it."""
        result = self._post("rerank", {"query": query, "passages": list(passages)})
        ranked = result.get("results")
        if not isinstance(ranked, list):
            raise EmbeddingError("Cloudflare reranker returned invalid results.")
        return ranked
