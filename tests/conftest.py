from __future__ import annotations

import hashlib
import importlib.util
import math
import re
from collections.abc import Iterator

import pytest

from devirag.config import RAGConfig
from devirag.llm import Delta, ThinkSplitter
from devirag.store import VectorStore


class HashEmbedder:
    """Deterministic bag-of-words embedder: texts sharing words get similar vectors, texts
    with no words in common are orthogonal. Enough to test retrieval logic offline."""

    name = "test/hash-embedder"
    dim = 512

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            if len(w) < 3:
                continue
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class FakeLLM:
    """Records the prompt and streams a canned reply (optionally with <think>)."""

    name = "fake-llm"

    def __init__(self, reply: str = "The answer [1].", chunk: int = 3):
        self.reply = reply
        self.chunk = chunk
        self.calls: list[list[dict]] = []

    def stream(self, messages) -> Iterator[Delta]:
        self.calls.append(messages)
        s = ThinkSplitter()
        for i in range(0, len(self.reply), self.chunk):
            yield from s.feed(self.reply[i : i + self.chunk])
        yield from s.flush()


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def config(tmp_path) -> RAGConfig:
    return RAGConfig(persist_dir=str(tmp_path / "db"), retrieval_mode="vector", min_similarity=0.2)


needs_chroma = pytest.mark.skipif(
    importlib.util.find_spec("chromadb") is None, reason="needs the `corpus` extra"
)


@pytest.fixture
def store(config, embedder) -> VectorStore:
    pytest.importorskip("chromadb", reason="needs the `corpus` extra")
    return VectorStore(config.persist_dir, config.collection, embedder)
