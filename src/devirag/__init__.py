"""DeviRAG: retrieve from your own corpus and/or the live web, answer with any LLM, cite sources.

The public API is exactly what this module exports (``__all__``); see the README's
"Stability" section. Everything else (``devirag.web``, ``devirag.retrieval``, ...) is
internal and may change in any release.
"""

from .config import RAGConfig
from .documents import Document
from .embeddings import Embedder, EmbedderUnavailable
from .llm import LLM, Delta
from .pipeline import Answer, DeviRAG, Event
from .store import ScoredDocument

__all__ = [
    "LLM",
    "Answer",
    "Delta",
    "DeviRAG",
    "Document",
    "Embedder",
    "EmbedderUnavailable",
    "Event",
    "RAGConfig",
    "ScoredDocument",
]
__version__ = "0.1.0.dev0"
