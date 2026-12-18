"""The DeviRAG pipeline: retrieve -> prompt -> generate."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import threading
import time
from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .config import RAGConfig
from .documents import Document, is_url, load_path, split_documents
from .embeddings import Embedder, EmbedderUnavailable, make_embedder
from .llm import LLM, Delta, make_llm
from .prompts import build_messages
from .retrieval import HybridRetriever, Retriever, VectorRetriever, WebRetriever
from .store import ScoredDocument, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class Answer:
    question: str
    text: str
    reasoning: str
    sources: list[ScoredDocument]
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def latency(self) -> float:
        return self.timings.get("total", 0.0)


@dataclass
class Event:
    kind: Literal["sources", "reasoning", "answer", "done"]
    text: str = ""
    sources: list[ScoredDocument] | None = None
    answer: Answer | None = None


def out_of_tokens_hint(config: RAGConfig) -> str:
    return (
        f"No answer: the model spent its whole budget of {config.max_new_tokens} new tokens "
        "thinking. Turn thinking off (llm_thinking='off', CLI --thinking off), or cap thinking "
        "on the server (llama-server --reasoning-budget N) and raise --max-new-tokens."
    )


class DeviRAG:
    """Components are created lazily, so e.g. a web-only setup never loads the corpus or
    the embedding model, and retrieval-only use never loads the LLM. Pass your own
    ``llm`` / ``embedder`` / ``store`` / ``retriever`` to swap anything out."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        llm: LLM | None = None,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        retriever: Retriever | None = None,
    ):
        self.config = config or RAGConfig()
        self._llm = llm
        self._embedder = embedder
        self._store = store
        self._retriever = retriever

    # -- components --------------------------------------------------------------------------

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = make_embedder(self.config)
        return self._embedder

    @property
    def mode(self) -> str:
        """The retrieval mode in effect (``auto`` resolved)."""
        c = self.config
        if c.retrieval_mode != "auto":
            return c.retrieval_mode
        if self._store is not None:
            return "hybrid"
        if not corpus_exists(c.persist_dir):
            return "web"
        if importlib.util.find_spec("chromadb") is None:
            logger.warning(
                "found a corpus in %s but the vector store isn't installed "
                "(pip install 'devirag[corpus]'); using web search only",
                c.persist_dir,
            )
            return "web"
        return "hybrid"

    def _optional_embedder(self) -> Embedder | None:
        try:
            return self.embedder
        except EmbedderUnavailable as e:
            logger.info("no embedder (%s); ranking fetched passages lexically", e)
            return None

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            if importlib.util.find_spec("chromadb") is None:
                # Say this before the embedder complains about something else.
                raise ImportError(
                    "A local corpus needs the vector store: pip install 'devirag[corpus]'"
                )
            c = self.config
            self._store = VectorStore(c.persist_dir, c.collection, self.embedder)
        return self._store

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = make_llm(self.config)
        return self._llm

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            c = self.config
            mode = self.mode
            if mode == "vector":
                self._retriever = VectorRetriever(self.store, c)
            else:
                web_embedder = None
                if c.fetch_pages:
                    web_embedder = self.embedder if mode == "hybrid" else self._optional_embedder()
                web_r = WebRetriever(c, web_embedder)
                self._retriever = (
                    web_r
                    if mode == "web"
                    else HybridRetriever(VectorRetriever(self.store, c), web_r, c)
                )
        return self._retriever

    # -- ingestion ---------------------------------------------------------------------------

    def ingest(self, items: Iterable[str | Path | Document]) -> int:
        """Add files, directories, URLs or Documents to the corpus. Returns new chunk count."""
        docs: list[Document] = []
        for item in items:
            if isinstance(item, Document):
                docs.append(item)
            elif isinstance(item, str) and is_url(item):
                from .crawl import fetch_documents

                docs.extend(fetch_documents([item]))
            else:
                docs.extend(load_path(item))
        chunks = split_documents(docs, self.config.chunk_size, self.config.chunk_overlap)
        added = self.store.add(chunks)
        logger.info("ingested %d documents -> %d chunks (%d new)", len(docs), len(chunks), added)
        return added

    # -- querying ----------------------------------------------------------------------------

    async def aretrieve(self, question: str) -> list[ScoredDocument]:
        return await self.retriever.retrieve(question)

    async def astream(self, question: str) -> AsyncIterator[Event]:
        """Yields a ``sources`` event, then ``reasoning`` / ``answer`` text deltas, then a
        ``done`` event carrying the full :class:`Answer`."""
        t0 = time.perf_counter()
        hits = await self.aretrieve(question)
        t_retrieved = time.perf_counter()
        messages, used = build_messages(question, hits, self.config.max_context_chars)
        yield Event("sources", sources=used)

        answer_parts: list[str] = []
        reasoning_parts: list[str] = []
        first_token: float | None = None
        async for d in _iterate_in_thread(lambda: self.llm.stream(messages)):
            if first_token is None:
                first_token = time.perf_counter()
            (answer_parts if d.kind == "answer" else reasoning_parts).append(d.text)
            yield Event(d.kind, d.text)
        t_end = time.perf_counter()

        answer = Answer(
            question=question,
            text="".join(answer_parts).strip(),
            reasoning="".join(reasoning_parts).strip(),
            sources=used,
            timings={
                "retrieval": t_retrieved - t0,
                "first_token": (first_token or t_end) - t_retrieved,
                "generation": t_end - t_retrieved,
                "total": t_end - t0,
            },
        )
        if not answer.text and answer.reasoning:
            logger.warning(
                "%s",
                out_of_tokens_hint(self.config),
            )
        yield Event("done", answer=answer)

    async def aask(self, question: str) -> Answer:
        async for event in self.astream(question):
            if event.kind == "done":
                assert event.answer is not None
                return event.answer
        raise RuntimeError("stream ended without an answer")

    def ask(self, question: str) -> Answer:
        """Synchronous convenience wrapper (not for use inside a running event loop --
        use ``await rag.aask(...)`` there, e.g. in Jupyter)."""
        return asyncio.run(self.aask(question))

    def retrieve(self, question: str) -> list[ScoredDocument]:
        return asyncio.run(self.aretrieve(question))


def corpus_exists(persist_dir: str) -> bool:
    return (Path(persist_dir) / "chroma.sqlite3").exists()


async def _iterate_in_thread(make_iter) -> AsyncIterator[Delta]:
    """Consume a blocking iterator on a worker thread without blocking the event loop."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    done = object()
    stop = threading.Event()

    def worker() -> None:
        try:
            it: Iterator[Delta] = make_iter()
            for item in it:
                if stop.is_set():
                    break
                loop.call_soon_threadsafe(queue.put_nowait, item)
        except BaseException as e:
            loop.call_soon_threadsafe(queue.put_nowait, e)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, done)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        while True:
            item = await queue.get()
            if item is done:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
