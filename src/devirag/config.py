"""Configuration for DeviRAG.

Every field can be set in code, from the CLI, or through a ``DEVIRAG_<FIELD>`` environment
variable (e.g. ``DEVIRAG_LLM_MODEL``, ``DEVIRAG_RETRIEVAL_MODE``).
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any

RETRIEVAL_MODES = ("auto", "vector", "web", "hybrid")
EMBEDDING_BACKENDS = ("auto", "sentence-transformers", "openai")
LLM_BACKENDS = ("openai", "transformers")
SEARCH_ENGINES = ("duckduckgo", "brave", "searxng", "google")
QUANTIZATIONS = ("none", "4bit", "8bit")


@dataclass
class RAGConfig:
    # --- Generation -----------------------------------------------------------------------
    # "openai": any OpenAI-compatible chat endpoint (Ollama, LM Studio, vLLM, llama.cpp
    # server, hosted APIs). "transformers": load a Hugging Face model in-process.
    llm_backend: str = "openai"
    llm_model: str = "ministral-3:8b"  # best fast local model in benchmarks/RESULTS.md
    llm_base_url: str | None = None  # e.g. http://localhost:11434/v1 for Ollama
    llm_api_key: str | None = None  # falls back to DEVIRAG_LLM_API_KEY, then OPENAI_API_KEY
    temperature: float = 0.6
    top_p: float = 0.95
    max_new_tokens: int = 1024
    request_timeout: float = 300.0
    # Thinking for models that reason before answering (Qwen3.5, Gemma 4, Inkling 2, ...):
    # "auto" sends nothing (the server/model default), "off" asks for no thinking, "on" for
    # thinking. For a RAG answer, "off" is usually as accurate and several times faster
    # (benchmarks/RESULTS.md). Not every model can turn it off.
    llm_thinking: str = "auto"
    # Extra JSON merged into the request body for the openai backend
    # (e.g. {"reasoning_effort": "low"}).
    llm_extra_body: dict[str, Any] = field(default_factory=dict)

    # transformers backend only
    quantization: str = "none"
    torch_dtype: str = "auto"
    attn_implementation: str | None = None  # "sdpa", "flash_attention_2" (Ampere+), ...
    device_map: str = "auto"

    # --- Prompt ---------------------------------------------------------------------------
    # Rough budget for retrieved text in the prompt (characters, ~4 chars per token).
    max_context_chars: int = 12_000

    # --- Embeddings -----------------------------------------------------------------------
    # "sentence-transformers": in-process (needs the `local` extra).
    # "openai": any OpenAI-compatible /v1/embeddings endpoint (Ollama, LM Studio, vLLM,
    #           llama.cpp, hosted APIs).
    # "auto": sentence-transformers when installed, otherwise the endpoint.
    embedding_backend: str = "auto"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_base_url: str | None = None  # defaults to llm_base_url
    embedding_device: str | None = None  # sentence-transformers only; None = cuda > mps > cpu
    # Prefixes some embedding models were trained with (BGE, E5, nomic, ...).
    # None = choose from the model name; "" = no prefix.
    query_instruction: str | None = None
    document_instruction: str | None = None

    # --- Corpus / vector store ------------------------------------------------------------
    persist_dir: str = ".devirag"
    collection: str = "default"
    chunk_size: int = 1000  # characters
    chunk_overlap: int = 150

    # --- Retrieval ------------------------------------------------------------------------
    # "auto": hybrid when a local corpus exists (and the `corpus` extra is installed),
    # otherwise web.
    retrieval_mode: str = "auto"
    top_k: int = 5
    # Cosine similarity in [-1, 1]; vector hits below this are dropped. Tune per embedding
    # model -- `devirag search` prints scores to help.
    min_similarity: float = 0.55
    search_engine: str = "duckduckgo"
    max_search_results: int = 5
    # Download the result pages and use their best-matching passages instead of the short
    # snippets the search engine returns. Slower, much better context.
    fetch_pages: bool = False
    fetch_timeout: float = 10.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _check("retrieval_mode", self.retrieval_mode, RETRIEVAL_MODES)
        _check("llm_backend", self.llm_backend, LLM_BACKENDS)
        _check("embedding_backend", self.embedding_backend, EMBEDDING_BACKENDS)
        _check("search_engine", self.search_engine, SEARCH_ENGINES)
        _check("quantization", self.quantization, QUANTIZATIONS)
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.top_k < 1 or self.max_search_results < 1:
            raise ValueError("top_k and max_search_results must be >= 1")

    def resolved_api_key(self) -> str:
        return (
            self.llm_api_key
            or os.environ.get("DEVIRAG_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            # Local servers ignore the key, but the client insists on one.
            or "not-needed"
        )

    @classmethod
    def from_env(cls, **overrides: Any) -> RAGConfig:
        """Build a config from ``DEVIRAG_*`` environment variables, then apply overrides
        (``None`` overrides are ignored so CLI flags that weren't given fall through)."""
        values: dict[str, Any] = {}
        for f in dataclasses.fields(cls):
            raw = os.environ.get(f"DEVIRAG_{f.name.upper()}")
            if raw is not None:
                values[f.name] = _coerce(f, raw)
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)


def _check(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


def _coerce(f: dataclasses.Field, raw: str) -> Any:
    kind = str(f.type)
    if "dict" in kind:
        import json

        return json.loads(raw)
    if "bool" in kind:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if "float" in kind:
        return float(raw)
    if "int" in kind:
        return int(raw)
    if raw == "" and "None" in kind:
        return None
    return raw
