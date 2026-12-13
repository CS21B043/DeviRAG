"""Retrievers: your own corpus (vector), the live web, or both (hybrid)."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

from . import web
from .config import RAGConfig
from .documents import Document, split_text
from .embeddings import Embedder, cosine, lexical_scores
from .store import ScoredDocument, VectorStore

logger = logging.getLogger(__name__)


class Retriever(Protocol):
    async def retrieve(self, query: str) -> list[ScoredDocument]: ...


class VectorRetriever:
    def __init__(self, store: VectorStore, config: RAGConfig):
        self.store = store
        self.config = config

    async def retrieve(self, query: str) -> list[ScoredDocument]:
        return await asyncio.to_thread(
            self.store.search, query, self.config.top_k, self.config.min_similarity
        )


class WebRetriever:
    """Search-engine results. With ``fetch_pages`` the result pages are downloaded, split,
    and only the passages most relevant to the query are kept: ranked by embedding
    similarity when an embedder is available, otherwise by BM25-style term overlap."""

    def __init__(self, config: RAGConfig, embedder: Embedder | None = None):
        self.config = config
        self.embedder = embedder

    async def retrieve(self, query: str) -> list[ScoredDocument]:
        cfg = self.config
        async with web.make_client(cfg.fetch_timeout) as client:
            results = await self._search_with_retry(query, client)
            if not results:
                return []
            docs = [
                r.to_document(cfg.search_engine)
                for r in results
                if web.is_web_url(r.url) and (r.snippet or r.title)
            ]
            if cfg.fetch_pages and docs:
                docs = await self._expand(query, docs, client)
        # Search engines return results best-first; keep that order as the score.
        return [ScoredDocument(d, 1.0 / (rank + 1), "web") for rank, d in enumerate(docs)]

    async def _search_with_retry(self, query: str, client, attempts: int = 3) -> list:
        """DuckDuckGo in particular intermittently answers "No results found" or rate-limits;
        a short backoff usually fixes it. A configuration error (missing key) fails fast."""
        cfg = self.config
        for attempt in range(attempts):
            try:
                results = await web.search(
                    cfg.search_engine, query, cfg.max_search_results, client, attempt
                )
                if results:
                    return results
                err: Exception | None = None
            except web.SearchError as e:
                logger.warning("%s", e)
                return []
            except Exception as e:
                err = e
            if attempt < attempts - 1:
                await asyncio.sleep(1.5 * (attempt + 1))
        logger.warning(
            "web search (%s) returned nothing after %d attempts%s",
            cfg.search_engine,
            attempts,
            f": {err}" if err else "",
        )
        return []

    async def _expand(self, query: str, snippets: list[Document], client) -> list[Document]:
        pages = await asyncio.gather(*(web.fetch_page(d.source, client) for d in snippets))
        passages: list[Document] = []
        for snippet, page in zip(snippets, pages, strict=True):
            if page is None:
                passages.append(snippet)  # fall back to the snippet
                continue
            title = page.title or snippet.title
            for i, chunk in enumerate(
                split_text(page.text, self.config.chunk_size, self.config.chunk_overlap)
            ):
                passages.append(Document(chunk, {**snippet.metadata, "title": title, "chunk": i}))
        if not passages:
            return snippets
        texts = [p.text for p in passages]
        if self.embedder is not None:
            q = await asyncio.to_thread(self.embedder.embed_query, query)
            vecs = await asyncio.to_thread(self.embedder.embed_documents, texts)
            scores = [cosine(q, v) for v in vecs]
        else:
            scores = lexical_scores(query, texts)
        ranked = sorted(zip(passages, scores, strict=True), key=lambda ps: -ps[1])
        # At most two passages per page so one long page can't crowd out the rest.
        per_source: dict[str, int] = {}
        out: list[Document] = []
        for p, _ in ranked:
            if per_source.get(p.source, 0) >= 2:
                continue
            per_source[p.source] = per_source.get(p.source, 0) + 1
            out.append(p)
            if len(out) >= self.config.top_k:
                break
        return out


class HybridRetriever:
    """Runs vector and web retrieval concurrently and merges them with reciprocal-rank
    fusion. Vector hits are similarity-thresholded first, so off-topic corpus chunks never
    reach the prompt just because they were the "nearest" thing in a small corpus."""

    def __init__(self, vector: VectorRetriever, web_retriever: WebRetriever, config: RAGConfig):
        self.vector = vector
        self.web = web_retriever
        self.config = config

    async def retrieve(self, query: str) -> list[ScoredDocument]:
        vec, webs = await asyncio.gather(self.vector.retrieve(query), self.web.retrieve(query))
        return reciprocal_rank_fusion([vec, webs], self.config.top_k)


def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredDocument]], k: int, c: int = 60
) -> list[ScoredDocument]:
    scores: dict[str, float] = {}
    first: dict[str, ScoredDocument] = {}
    for results in ranked_lists:
        seen_here: set[str] = set()
        for rank, hit in enumerate(results):
            key = dedupe_key(hit.doc)
            if key in seen_here:
                continue
            seen_here.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (c + rank + 1)
            first.setdefault(key, hit)
    order = sorted(scores, key=lambda key: -scores[key])[:k]
    return [ScoredDocument(first[key].doc, scores[key], first[key].origin) for key in order]


def dedupe_key(doc: Document) -> str:
    """Same URL + chunk counts as the same hit; otherwise fall back to normalised text."""
    if doc.source.startswith(("http://", "https://")):
        parts = urlsplit(doc.source)
        url = urlunsplit(
            (parts.scheme, parts.netloc.lower(), parts.path.rstrip("/"), parts.query, "")
        )
        return f"{url}#{doc.metadata.get('chunk', '')}"
    norm = re.sub(r"\s+", " ", doc.text).strip().lower()
    return hashlib.sha1(norm.encode()).hexdigest()


def dedupe(docs: list[Document]) -> list[Document]:
    seen: set[str] = set()
    out = []
    for d in docs:
        key = dedupe_key(d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out
