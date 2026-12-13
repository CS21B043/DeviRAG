import asyncio
import dataclasses
import importlib.util
import json

import httpx
import pytest

from devirag import DeviRAG, RAGConfig
from devirag.embeddings import (
    EmbedderUnavailable,
    OpenAIEmbedder,
    default_instructions,
    lexical_scores,
    make_embedder,
)
from devirag.retrieval import WebRetriever
from devirag.web import SearchResult

HAS_ST = importlib.util.find_spec("sentence_transformers") is not None


@pytest.mark.parametrize(
    "model,expected",
    [
        (
            "BAAI/bge-small-en-v1.5",
            ("Represent this sentence for searching relevant passages: ", ""),
        ),
        ("nomic-embed-text", ("search_query: ", "search_document: ")),
        ("intfloat/multilingual-e5-large", ("query: ", "passage: ")),
        ("intfloat/e5-base-v2", ("query: ", "passage: ")),
        ("BAAI/bge-m3", ("", "")),  # multilingual BGE needs no instruction
        ("text-embedding-3-small", ("", "")),
        ("some/se5x-model", ("", "")),  # no false positive on "e5" inside a word
    ],
)
def test_default_instructions(model, expected):
    assert default_instructions(model) == expected


def _embeddings_client(seen: list):
    from openai import OpenAI

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        # return out of order to check index sorting; unnormalised vectors
        data = [
            {"object": "embedding", "index": i, "embedding": [3.0 * (i + 1), 4.0 * (i + 1)]}
            for i in range(len(body["input"]))
        ][::-1]
        return httpx.Response(
            200, json={"object": "list", "data": data, "model": body["model"], "usage": {}}
        )

    return OpenAI(
        base_url="http://emb/v1",
        api_key="k",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_openai_embedder_batches_prefixes_and_normalises():
    seen: list = []
    emb = OpenAIEmbedder(
        "nomic-embed-text", None, "k", "search_query: ", "search_document: ",
        batch_size=2, client=_embeddings_client(seen),
    )  # fmt: skip
    vecs = emb.embed_documents(["a", "b", "c"])
    assert len(vecs) == 3 and len(seen) == 2  # batched 2 + 1
    assert seen[0]["input"] == ["search_document: a", "search_document: b"]
    assert all(abs(sum(x * x for x in v) - 1) < 1e-9 for v in vecs)
    assert vecs[0] == pytest.approx([0.6, 0.8])
    emb.embed_query("q")
    assert seen[-1]["input"] == ["search_query: q"]


@pytest.mark.skipif(HAS_ST, reason="only meaningful on an install without the `local` extra")
def test_core_install_without_embedding_server_explains_what_to_do():
    with pytest.raises(EmbedderUnavailable, match="devirag\\[local\\]"):
        make_embedder(RAGConfig())


def test_explicit_openai_backend_uses_llm_base_url_by_default():
    emb = make_embedder(
        RAGConfig(
            embedding_backend="openai",
            embedding_model="nomic-embed-text",
            llm_base_url="http://localhost:11434/v1",
        )
    )
    assert isinstance(emb, OpenAIEmbedder)
    assert str(emb.client.base_url).startswith("http://localhost:11434/v1")
    assert emb.query_instruction == "search_query: "


def test_lexical_scores_prefer_matching_passages():
    texts = [
        "The first segment opened on 29 June 2015 between Alandur and Koyambedu.",
        "Ticket prices and parking information for metro stations.",
        "",
    ]
    s = lexical_scores("When did the first segment open between Alandur and Koyambedu?", texts)
    assert s[0] > s[1] >= s[2] == 0


def test_fetch_pages_works_without_an_embedder(monkeypatch):
    """Core install: --fetch-pages ranks passages lexically instead of failing."""
    from devirag import web

    async def fake_search(engine, query, n, client, attempt=0):
        return [SearchResult("Metro", "https://m.example/a", "snippet"),
                SearchResult("Other", "https://o.example/b", "snippet")]  # fmt: skip

    async def fake_fetch(url, client):
        from devirag import Document

        body = (
            "Parking and tickets. " * 80 + "\n\nThe first line opened on 29 June 2015."
            if "m.example" in url
            else "Unrelated gardening advice. " * 80
        )
        return Document(body, {"source": url, "title": "T"})

    monkeypatch.setattr(web, "search", fake_search)
    monkeypatch.setattr(web, "fetch_page", fake_fetch)
    cfg = RAGConfig(retrieval_mode="web", fetch_pages=True, chunk_size=300, chunk_overlap=50)
    hits = asyncio.run(WebRetriever(cfg, embedder=None).retrieve("When did the first line open?"))
    assert "29 June 2015" in hits[0].doc.text


def test_auto_mode_is_web_without_a_corpus(tmp_path):
    rag = DeviRAG(RAGConfig(persist_dir=str(tmp_path / "none")))
    assert rag.mode == "web"


def test_auto_mode_is_hybrid_with_a_corpus(tmp_path):
    (tmp_path / "chroma.sqlite3").write_bytes(b"")
    rag = DeviRAG(RAGConfig(persist_dir=str(tmp_path)))
    expected = "hybrid" if importlib.util.find_spec("chromadb") else "web"
    assert rag.mode == expected


def test_explicit_mode_wins(tmp_path):
    cfg = RAGConfig(persist_dir=str(tmp_path), retrieval_mode="vector")
    assert DeviRAG(cfg).mode == "vector"
    assert DeviRAG(dataclasses.replace(cfg, retrieval_mode="web")).mode == "web"
