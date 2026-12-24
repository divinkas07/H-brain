"""Open-source SentenceTransformer embedding provider (for Runpod / local fallback)."""

from __future__ import annotations

from typing import List, Optional, Sequence

from app.config import Settings
from app.monitoring.logger import get_logger
from app.processing.embedding_provider import (
    EmbeddingBatchResult,
    EmbeddingError,
    EmbeddingProvider,
    EmbeddingResultItem,
)

logger = get_logger(__name__)


class LocalEmbeddingProvider(EmbeddingProvider):
    """Open-source SentenceTransformer provider (default 768-dim BAAI/bge-base-en-v1.5)."""

    def __init__(self, settings: Settings, model: Optional[object] = None) -> None:
        self._settings = settings
        self._model = model

    @property
    def model_name(self) -> str:
        return self._settings.LOCAL_EMBEDDING_MODEL

    @property
    def dimension(self) -> int:
        return self._settings.EMBEDDING_DIMENSION

    def load_model(self) -> object:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading open-source embedding model",
                extra={"model_name": self.model_name},
            )
            self._model = SentenceTransformer(self.model_name)
        return self._model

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

        model = self.load_model()
        vectors = model.encode(  # type: ignore[attr-defined]
            list(texts),
            batch_size=self._settings.EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        parsed_vectors: List[List[float]] = []
        items: List[EmbeddingResultItem] = []
        for idx, vec in enumerate(vectors):
            as_list = [float(x) for x in (vec.tolist() if hasattr(vec, "tolist") else list(vec))]
            parsed_vectors.append(as_list)
            items.append(EmbeddingResultItem(id=batch_ids[idx], index=idx, embedding=as_list))

        self.validate_dimensions(parsed_vectors)
        return EmbeddingBatchResult(
            items=items,
            total_input_tokens=0,
            estimated_cost_usd=0.0,
            failed_ids=[],
        )

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        ids: Optional[Sequence[str]] = None,
    ) -> EmbeddingBatchResult:
        return self.embed_batch(texts, task_type="RETRIEVAL_DOCUMENT", ids=ids)

    def embed_query(self, query: str) -> List[float]:
        res = self.embed_batch([query], task_type="RETRIEVAL_QUERY", ids=["query"])
        if not res.items:
            raise EmbeddingError("LocalEmbeddingProvider returned empty query embedding.")
        return res.items[0].embedding
