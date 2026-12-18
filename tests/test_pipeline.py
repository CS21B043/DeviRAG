import asyncio
import dataclasses

from conftest import FakeLLM, needs_chroma

from devirag import DeviRAG, Document
from devirag.prompts import build_messages
from devirag.store import ScoredDocument

DOCS = [
    Document(
        "DeviRAG answers questions from a local corpus and the web.",
        {"source": "readme", "title": "About"},
    ),
    Document(
        "Mangoes are a tropical fruit grown widely in South Asia.",
        {"source": "fruit", "title": "Mango"},
    ),
]


@needs_chroma
def test_vector_mode_end_to_end(config, embedder):
    """Regression: retrieval_mode='vector' crashed in the notebook (as_retriever() has no
    .retrieve()). It must retrieve and answer."""
    llm = FakeLLM("<think>check sources</think>DeviRAG answers from a corpus [1].")
    rag = DeviRAG(config, llm=llm, embedder=embedder)
    rag.ingest(DOCS)
    ans = rag.ask("What does DeviRAG answer questions from?")
    assert ans.text == "DeviRAG answers from a corpus [1]."
    assert ans.reasoning == "check sources"
    assert ans.sources[0].doc.source == "readme"
    assert set(ans.timings) == {"retrieval", "first_token", "generation", "total"}
    prompt = llm.calls[0][0]["content"]
    assert "[1] About (readme)" in prompt
    assert prompt.rstrip().endswith("Question: What does DeviRAG answer questions from?")


def test_web_mode_does_not_touch_corpus_or_embedder(config):
    """Regression: the notebook embedded the whole CSV on GPU even in web-only mode."""

    class Web:
        async def retrieve(self, q):
            return [
                ScoredDocument(
                    Document("snippet", {"source": "https://e.x", "title": "E"}), 1.0, "web"
                )
            ]

    cfg = dataclasses.replace(config, retrieval_mode="web")
    rag = DeviRAG(cfg, llm=FakeLLM("ok"), retriever=Web())
    assert rag.ask("q").text == "ok"
    assert rag._store is None and rag._embedder is None


@needs_chroma
def test_stream_event_order(config, embedder):
    rag = DeviRAG(config, llm=FakeLLM("<think>r</think>abc"), embedder=embedder)
    rag.ingest(DOCS)

    async def collect():
        return [e.kind async for e in rag.astream("DeviRAG corpus")]

    kinds = asyncio.run(collect())
    assert kinds[0] == "sources" and kinds[-1] == "done"
    assert "reasoning" in kinds and "answer" in kinds
    assert kinds.index("reasoning") < kinds.index("answer")


@needs_chroma
async def test_aask_inside_running_loop(config, embedder):
    rag = DeviRAG(config, llm=FakeLLM("fine"), embedder=embedder)
    rag.ingest(DOCS)
    assert (await rag.aask("mangoes")).text == "fine"


@needs_chroma
def test_llm_errors_propagate(config, embedder):
    class Boom:
        name = "boom"

        def stream(self, messages):
            yield from ()
            raise RuntimeError("server down")

    rag = DeviRAG(config, llm=Boom(), embedder=embedder)
    rag.ingest(DOCS)
    try:
        rag.ask("x")
    except RuntimeError as e:
        assert "server down" in str(e)
    else:
        raise AssertionError("error was swallowed")


def test_prompt_budget_keeps_question_and_numbering():
    hits = [
        ScoredDocument(Document("word " * 2000, {"source": f"s{i}", "title": f"T{i}"}), 1.0, "web")
        for i in range(5)
    ]
    messages, used = build_messages("the question?", hits, max_chars=3000)
    content = messages[0]["content"]
    assert len(used) >= 1 and len(content) < 3000 + 1000
    assert content.endswith("Question: the question?")
    assert "\n[1] T0 (s0)" in content and f"\n[{len(used) + 1}] " not in content


def test_prompt_with_no_sources():
    messages, used = build_messages("q", [], 1000)
    assert used == [] and "(no sources found)" in messages[0]["content"]


def test_warns_when_thinking_used_every_token(config, caplog):
    class Web:
        async def retrieve(self, q):
            return [
                ScoredDocument(Document("s", {"source": "https://e.x", "title": "E"}), 1.0, "web")
            ]

    cfg = dataclasses.replace(config, retrieval_mode="web", max_new_tokens=64)
    # Reasoning that never closes: the model ran out of tokens while thinking.
    rag = DeviRAG(cfg, llm=FakeLLM("<think>still thinking about it"), retriever=Web())
    with caplog.at_level("WARNING", logger="devirag.pipeline"):
        answer = rag.ask("q")
    assert answer.text == "" and answer.reasoning
    assert "64 new tokens" in caplog.text and "--thinking off" in caplog.text
