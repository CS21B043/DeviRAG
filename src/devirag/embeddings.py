"""Embedding models: in-process sentence-transformers, or any OpenAI-compatible
``/v1/embeddings`` endpoint."""

from __future__ import annotations

import importlib.util
import logging
import math
import re
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from .config import RAGConfig

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_MODEL = "BAAI/bge-small-en-v1.5"
_BGE_QUERY = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class EmbedderUnavailable(RuntimeError):
    """No embedding model can be used with the current install/configuration."""


def default_instructions(model: str) -> tuple[str, str]:
    """(query prefix, document prefix) that a model was trained with, from its name."""
    m = model.lower()
    if "nomic-embed" in m:
        return "search_query: ", "search_document: "
    if re.search(r"(?:^|[/_-])e5(?:[-_]|$)", m):
        return "query: ", "passage: "
    if ("bge" in m and "-en" in m) or "mxbai-embed" in m:
        return _BGE_QUERY, ""
    return "", ""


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


def normalize(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec))
    return [x / n for x in vec] if n else vec


class SentenceTransformerEmbedder:
    """Any sentence-transformers model, in-process. Vectors are L2-normalised."""

    def __init__(
        self,
        model: str,
        device: str | None = None,
        query_instruction: str = "",
        document_instruction: str = "",
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise EmbedderUnavailable(
                "Local embeddings need: pip install 'devirag[local]' "
                "(or use an embedding server: --embedding-backend openai)"
            ) from e
        self.name = model
        self.device = device or best_device()
        self.query_instruction = query_instruction
        self.document_instruction = document_instruction
        logger.info("Loading embedding model %s on %s", model, self.device)
        self._model = SentenceTransformer(model, device=self.device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.encode(
            [self.document_instruction + t for t in texts],
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=len(texts) > 256,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode(self.query_instruction + text, normalize_embeddings=True)
        return vec.tolist()


class OpenAIEmbedder:
    """Embeddings from an OpenAI-compatible endpoint, e.g. Ollama
    (``http://localhost:11434/v1`` with ``nomic-embed-text``), LM Studio, vLLM, llama.cpp
    ``--embeddings``, or a hosted API. Vectors are L2-normalised client-side."""

    def __init__(
        self,
        model: str,
        base_url: str | None,
        api_key: str,
        query_instruction: str = "",
        document_instruction: str = "",
        timeout: float = 120.0,
        batch_size: int = 64,
        client: Any = None,
    ):
        from openai import OpenAI

        self.name = model
        self.query_instruction = query_instruction
        self.document_instruction = document_instruction
        self.batch_size = batch_size
        self.client = client or OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(inputs), self.batch_size):
            batch = inputs[start : start + self.batch_size]
            resp = self.client.embeddings.create(model=self.name, input=batch)
            rows = sorted(resp.data, key=lambda d: d.index)
            out.extend(normalize(list(r.embedding)) for r in rows)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed([self.document_instruction + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_instruction + text])[0]


def make_embedder(config: RAGConfig) -> Embedder:
    q_default, d_default = default_instructions(config.embedding_model)
    q = q_default if config.query_instruction is None else config.query_instruction
    d = d_default if config.document_instruction is None else config.document_instruction

    backend = config.embedding_backend
    if backend == "auto":
        has_st = importlib.util.find_spec("sentence_transformers") is not None
        backend = "sentence-transformers" if has_st else "openai"
        if backend == "openai" and config.embedding_model == DEFAULT_LOCAL_MODEL:
            raise EmbedderUnavailable(
                "No embedding model available. Either install local embeddings with "
                "pip install 'devirag[local]', or use an embedding server, e.g. Ollama: "
                "DEVIRAG_EMBEDDING_BASE_URL=http://localhost:11434/v1 "
                "DEVIRAG_EMBEDDING_MODEL=nomic-embed-text"
            )

    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(config.embedding_model, config.embedding_device, q, d)
    return OpenAIEmbedder(
        config.embedding_model,
        config.embedding_base_url or config.llm_base_url,
        config.resolved_api_key(),
        q,
        d,
        timeout=config.request_timeout,
    )


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


_STOP = frozenset(
    [
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "is",
        "are",
        "was",
        "were",
        "be",
        "by",
        "at",
        "as",
        "it",
        "this",
        "that",
        "from",
        "what",
        "which",
        "who",
        "whom",
        "when",
        "where",
        "why",
        "how",
        "did",
        "does",
        "do",
        "can",
        "could",
        "would",
        "should",
    ]
)


def lexical_scores(query: str, texts: list[str]) -> list[float]:
    """BM25-style term-overlap scores. Used to rank fetched page passages when no embedding
    model is available, so ``fetch_pages`` still works on the core install."""
    tokenize = lambda s: [w for w in re.findall(r"\w+", s.lower()) if w not in _STOP]  # noqa: E731
    q_terms = set(tokenize(query))
    docs = [tokenize(t) for t in texts]
    if not q_terms or not docs:
        return [0.0] * len(texts)
    n = len(docs)
    avg_len = sum(len(d) for d in docs) / n or 1.0
    df = {t: sum(1 for d in docs if t in d) for t in q_terms}
    k1, b = 1.5, 0.75
    scores = []
    for d in docs:
        tf: dict[str, int] = {}
        for w in d:
            if w in q_terms:
                tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for t, f in tf.items():
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avg_len))
        scores.append(s)
    return scores
