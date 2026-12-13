"""Embedding models."""

from __future__ import annotations

import logging
from typing import Protocol

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def best_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SentenceTransformerEmbedder:
    """Any sentence-transformers model. Vectors are L2-normalised, so cosine similarity is a
    plain dot product."""

    def __init__(self, model: str, device: str | None = None, query_instruction: str = ""):
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.device = device or best_device()
        self.query_instruction = query_instruction
        logger.info("Loading embedding model %s on %s", model, self.device)
        self._model = SentenceTransformer(model, device=self.device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=len(texts) > 256
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode(self.query_instruction + text, normalize_embeddings=True)
        return vec.tolist()


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0
