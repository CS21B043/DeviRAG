"""Locks the public API. If one of these tests fails, you changed the public surface:
adding something is fine (update the snapshot and CHANGELOG); removing or renaming is a
breaking change and needs a CHANGELOG entry under "Breaking"."""

import dataclasses
import inspect
from pathlib import Path

import pytest

import devirag
from devirag import Answer, DeviRAG, Document, Event, RAGConfig, ScoredDocument

PUBLIC = {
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
}

CONFIG_FIELDS = {
    "llm_backend", "llm_model", "llm_base_url", "llm_api_key", "temperature", "top_p",
    "max_new_tokens", "request_timeout", "llm_thinking", "llm_extra_body", "quantization", "torch_dtype",
    "attn_implementation", "device_map", "max_context_chars", "embedding_backend",
    "embedding_model", "embedding_base_url", "embedding_device", "query_instruction",
    "document_instruction", "persist_dir", "collection", "chunk_size", "chunk_overlap",
    "retrieval_mode", "top_k", "min_similarity", "search_engine", "max_search_results",
    "fetch_pages", "fetch_timeout",
}  # fmt: skip


def test_exports():
    assert set(devirag.__all__) == PUBLIC
    for name in PUBLIC:
        assert hasattr(devirag, name)


def test_version_matches_pyproject():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    meta = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert devirag.__version__ == meta["project"]["version"]


def test_config_fields():
    assert {f.name for f in dataclasses.fields(RAGConfig)} == CONFIG_FIELDS


def params(fn) -> list[str]:
    return list(inspect.signature(fn).parameters)


def test_deviRAG_methods():
    assert params(DeviRAG.__init__) == ["self", "config", "llm", "embedder", "store", "retriever"]
    for name in ("ask", "aask", "astream", "retrieve", "aretrieve"):
        assert params(getattr(DeviRAG, name)) == ["self", "question"]
    assert params(DeviRAG.ingest) == ["self", "items"]


def test_result_types():
    assert [f.name for f in dataclasses.fields(Answer)] == [
        "question", "text", "reasoning", "sources", "timings"
    ]  # fmt: skip
    assert [f.name for f in dataclasses.fields(Event)] == ["kind", "text", "sources", "answer"]
    assert [f.name for f in dataclasses.fields(ScoredDocument)] == ["doc", "score", "origin"]
    assert [f.name for f in dataclasses.fields(Document)] == ["text", "metadata"]
