import pytest

from devirag.documents import Document
from devirag.retrieval import HybridRetriever, VectorRetriever, dedupe_key, reciprocal_rank_fusion
from devirag.store import ScoredDocument, VectorStore

CORPUS = [
    Document(
        "Chennai is the capital of Tamil Nadu on the Coromandel coast.",
        {"source": "c1", "title": "Chennai"},
    ),
    Document(
        "Photosynthesis converts light energy into chemical energy in plants.",
        {"source": "c2", "title": "Photosynthesis"},
    ),
    Document(
        "The Kaveri river flows through Karnataka and Tamil Nadu.",
        {"source": "c3", "title": "Kaveri"},
    ),
]


def test_scores_are_similarities_not_distances(store):
    store.add(CORPUS)
    hits = store.search("What is the capital of Tamil Nadu?", k=3)
    assert hits[0].doc.source == "c1"
    # higher = more similar, sorted descending, within cosine range
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert all(-1.0 <= h.score <= 1.0 for h in hits)


def test_threshold_drops_unrelated_chunks(store):
    """Regression: the notebook kept chunks whose *distance* was >= threshold, i.e. the
    least similar ones. Unrelated chunks must be dropped, related ones kept."""
    store.add(CORPUS)
    hits = store.search("Tamil Nadu capital Chennai", k=3, min_similarity=0.3)
    sources = {h.doc.source for h in hits}
    assert "c1" in sources
    assert "c2" not in sources  # photosynthesis shares no words with the query


def test_reingest_does_not_duplicate(store):
    assert store.add(CORPUS) == 3
    assert store.add(CORPUS) == 0
    assert store.count() == 3


def test_metadata_is_sanitised(store):
    store.add([Document("x" * 10, {"source": "s", "tags": ["a", "b"], "none": None, "n": 3})])
    (hit,) = store.search("xxxxxxxxxx", k=1)
    assert hit.doc.metadata["tags"] == "['a', 'b']" and "none" not in hit.doc.metadata


def test_embedding_model_mismatch_is_rejected(config, embedder, store):
    store.add(CORPUS)

    class Other(type(embedder)):
        name = "other/model"

    with pytest.raises(ValueError, match="was built with"):
        VectorStore(config.persist_dir, config.collection, Other())


def test_empty_store_returns_nothing(store):
    assert store.search("anything", k=5) == []


def sd(source, origin="web", text=None, chunk=None):
    meta = {"source": source}
    if chunk is not None:
        meta["chunk"] = chunk
    return ScoredDocument(Document(text or source, meta), 1.0, origin)


def test_rrf_rewards_agreement_and_dedupes():
    a = [sd("https://x.org/1", "vector"), sd("https://x.org/2", "vector")]
    b = [sd("https://X.org/2/", "web"), sd("https://x.org/3", "web")]  # same page as x.org/2
    fused = reciprocal_rank_fusion([a, b], k=10)
    assert [h.doc.source for h in fused][0] == "https://x.org/2"
    assert len(fused) == 3


def test_dedupe_key_for_local_text_ignores_whitespace_and_case():
    assert dedupe_key(Document("Hello   World", {"source": "a"})) == dedupe_key(
        Document("hello world", {"source": "b"})
    )


class FakeWeb:
    def __init__(self, hits):
        self.hits = hits

    async def retrieve(self, query):
        return self.hits


async def test_hybrid_merges_vector_and_web(store, config):
    store.add(CORPUS)
    web_hits = [sd("https://news.example/kaveri"), sd("https://wiki.example/chennai")]
    hybrid = HybridRetriever(VectorRetriever(store, config), FakeWeb(web_hits), config)
    hits = await hybrid.retrieve("Chennai capital of Tamil Nadu")
    origins = {h.origin for h in hits}
    assert origins == {"vector", "web"}
    assert "c2" not in {h.doc.source for h in hits}
