"""Sentence-Transformers embedding engine (loaded once per worker)."""

from __future__ import annotations

from typing import List, Optional, Sequence

from app.config import Settings
from app.monitoring.logger import get_logger

logger = get_logger(__name__)


class EmbeddingEngine:
    """Lazy-loaded singleton wrapper around SentenceTransformer."""

    def __init__(self, settings: Settings, model: Optional[object] = None) -> None:
        self._settings = settings
        self._model = model

    def load_model(self) -> object:
        """Load the embedding model once and reuse it across batches."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading embedding model",
                extra={"model_name": self._settings.EMBEDDING_MODEL},
            )
            self._model = SentenceTransformer(self._settings.EMBEDDING_MODEL)
        return self._model

    def encode_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Generate normalized 384-dim embeddings for a batch of texts."""
        if not texts:
            return []

        model = self.load_model()
        vectors = model.encode(  # type: ignore[attr-defined]
            list(texts),
            batch_size=self._settings.BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        result: List[List[float]] = []
        expected_dim = self._settings.EMBEDDING_DIMENSION
        for vec in vectors:
            as_list = vec.tolist() if hasattr(vec, "tolist") else list(vec)
            if len(as_list) != expected_dim:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {expected_dim}, got {len(as_list)}."
                )
            result.append([float(x) for x in as_list])
        return result
