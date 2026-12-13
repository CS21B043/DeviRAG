"""Persistent vector store on top of ChromaDB."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .documents import Document
from .embeddings import Embedder

logger = logging.getLogger(__name__)


@dataclass
class ScoredDocument:
    doc: Document
    score: float  # cosine similarity for vector hits; fused rank score after hybrid merge
    origin: str  # "vector" or "web"


class VectorStore:
    """A Chroma collection that always uses cosine space.

    Chroma reports *distances* (lower = closer). The original notebook compared those
    distances against a similarity threshold with ``>=``, which kept the least relevant
    chunks. Here everything is converted to cosine similarity (``1 - distance``) before
    any thresholding.
    """

    def __init__(self, path: str, collection: str, embedder: Embedder):
        try:
            import chromadb
        except ImportError as e:
            raise ImportError(
                "A local corpus needs the vector store: pip install 'devirag[corpus]'"
            ) from e

        self.embedder = embedder
        self._client = chromadb.PersistentClient(path=path)
        self._col = self._client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine", "embedding_model": embedder.name},
        )
        stored_model = (self._col.metadata or {}).get("embedding_model")
        if stored_model and stored_model != embedder.name:
            raise ValueError(
                f"Collection {collection!r} was built with {stored_model!r}, not "
                f"{embedder.name!r}. Use another --collection or re-create it."
            )
        space = (self._col.metadata or {}).get("hnsw:space")
        if space and space != "cosine":
            raise ValueError(f"Collection {collection!r} uses {space!r} space, not cosine.")

    def count(self) -> int:
        return self._col.count()

    def add(self, docs: Iterable[Document], batch_size: int = 128) -> int:
        """Upsert documents; returns how many were new. Re-adding the same chunks is a no-op."""
        unique: dict[str, Document] = {}
        for d in docs:
            unique.setdefault(d.id, d)
        ids = list(unique)
        added = 0
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start : start + batch_size]
            existing = set(self._col.get(ids=batch_ids, include=[])["ids"])
            new = [unique[i] for i in batch_ids if i not in existing]
            if not new:
                continue
            self._col.add(
                ids=[d.id for d in new],
                documents=[d.text for d in new],
                metadatas=[_clean_meta(d.metadata) for d in new],
                embeddings=self.embedder.embed_documents([d.text for d in new]),
            )
            added += len(new)
        return added

    def search(
        self, query: str, k: int, min_similarity: float | None = None
    ) -> list[ScoredDocument]:
        n = self.count()
        if n == 0:
            return []
        res = self._col.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=min(k, n),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
        ):
            sim = 1.0 - float(dist)
            if min_similarity is not None and sim < min_similarity:
                continue
            hits.append(ScoredDocument(Document(text or "", dict(meta or {})), sim, "vector"))
        return hits

    def reset(self) -> None:
        name, meta = self._col.name, self._col.metadata
        self._client.delete_collection(name)
        self._col = self._client.get_or_create_collection(name=name, metadata=meta)


def _clean_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Chroma only accepts str/int/float/bool metadata values."""
    out: dict[str, Any] = {}
    for k, v in meta.items():
        if v is None:
            continue
        out[str(k)] = v if isinstance(v, (str, int, float, bool)) else str(v)
    return out
