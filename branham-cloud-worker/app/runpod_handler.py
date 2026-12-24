"""Runpod Queue-Based Serverless handler for Branham Cloud Embeddings."""

from __future__ import annotations

from typing import Any, Dict

import runpod

from app.config import get_settings
from app.monitoring.logger import configure_logging
from app.processing.embedding_engine import EmbeddingEngine

_ENGINE: EmbeddingEngine | None = None


def _get_engine() -> EmbeddingEngine:
    global _ENGINE
    if _ENGINE is None:
        settings = get_settings()
        configure_logging(settings.LOG_LEVEL)
        _ENGINE = EmbeddingEngine(settings)
        _ENGINE.load_model()
    return _ENGINE


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    """Runpod serverless handler supporting batch document texts or single query."""
    job_input = job.get("input") or {}
    engine = _get_engine()

    if "query" in job_input and isinstance(job_input["query"], str):
        vec = engine.embed_query(job_input["query"])
        return {
            "model": engine.provider.model_name,
            "dimension": engine.provider.dimension,
            "embedding": vec,
        }

    texts = job_input.get("texts")
    if isinstance(texts, list) and texts:
        task_type = str(job_input.get("task_type") or "RETRIEVAL_DOCUMENT")
        res = engine.provider.embed_batch([str(t) for t in texts], task_type=task_type)
        return {
            "model": engine.provider.model_name,
            "dimension": engine.provider.dimension,
            "embeddings": [item.embedding for item in res.items],
        }

    return {"error": "Provide either 'texts' (non-empty list) or 'query' (string) in input."}


def start_runpod_serverless() -> None:
    """Start the Runpod queue-based serverless worker."""
    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    start_runpod_serverless()
