import asyncio

import httpx
import pytest

from devirag.config import RAGConfig
from devirag.crawl import CrawlConfig, Crawler, extract_links
from devirag.evaluate import citation_check, parse_model_spec, score

# --- config -------------------------------------------------------------------------------


def test_config_validation():
    with pytest.raises(ValueError):
        RAGConfig(retrieval_mode="bogus")
    with pytest.raises(ValueError):
        RAGConfig(chunk_size=100, chunk_overlap=100)


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("DEVIRAG_TOP_K", "9")
    monkeypatch.setenv("DEVIRAG_FETCH_PAGES", "true")
    monkeypatch.setenv("DEVIRAG_LLM_EXTRA_BODY", '{"reasoning_effort": "high"}')
    monkeypatch.setenv("DEVIRAG_LLM_MODEL", "from-env")
    cfg = RAGConfig.from_env(llm_model="from-flag", min_similarity=None)
    assert cfg.top_k == 9 and cfg.fetch_pages is True
    assert cfg.llm_extra_body == {"reasoning_effort": "high"}
    assert cfg.llm_model == "from-flag" and cfg.min_similarity == RAGConfig().min_similarity


def test_api_key_never_required_for_local_servers(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEVIRAG_LLM_API_KEY", raising=False)
    assert RAGConfig().resolved_api_key() == "not-needed"


# --- eval ---------------------------------------------------------------------------------


def test_citation_check():
    assert citation_check("A [1] and B [2][3].", 3) == (True, True)
    assert citation_check("A [4].", 3) == (True, False)
    assert citation_check("No cites.", 3) == (False, True)


def test_score_unanswerable_and_keywords():
    r = score(
        "m",
        {"question": "q", "unanswerable": True},
        "The sources don't say; I don't know.",
        "",
        1.0,
        2,
    )
    assert r.declined and r.correct_decline
    r = score(
        "m",
        {"question": "q", "expect": ["Chennai", "1639"]},
        "Founded as Madras in 1639 [1].",
        "",
        1.0,
        2,
    )
    assert r.keyword_recall == 0.5 and r.correct_decline is None


@pytest.mark.parametrize(
    "text",
    [
        "None of the provided sources mention this specific date or visitor count.",
        "The sources do not contain that figure.",
        "This can't be answered from the sources.",
        "No sources provided.",
        "The visitor count isn't mentioned.",
    ],
)
def test_decline_detection(text):
    assert score("m", {"question": "q", "unanswerable": True}, text, "", 1.0, 2).correct_decline


def test_confident_answer_is_not_a_decline():
    r = score("m", {"question": "q"}, "It opened on 29 June 2015 [1].", "", 1.0, 2)
    assert not r.declined


def test_summary_excludes_retrieval_failures():
    from devirag.evaluate import summarize

    good = score("m", {"question": "a", "expect": ["x"]}, "x [1]", "", 1.0, 3)
    empty = score("m", {"question": "b", "expect": ["y"]}, "No sources provided.", "", 1.0, 0)
    row = summarize([good, empty]).splitlines()[-1]
    assert "| 1 |" in row and "| 100% | 100% |" in row


def test_parse_model_spec():
    base = RAGConfig(llm_base_url="http://default/v1")
    c = parse_model_spec("inkling-2-mini@http://box:8000/v1", base)
    assert (c.llm_backend, c.llm_model, c.llm_base_url) == (
        "openai",
        "inkling-2-mini",
        "http://box:8000/v1",
    )
    c = parse_model_spec("transformers:Qwen/Qwen3-0.6B", base)
    assert (c.llm_backend, c.llm_model) == ("transformers", "Qwen/Qwen3-0.6B")


# --- crawler --------------------------------------------------------------------------------


def test_extract_links():
    html = '<a href="/a#frag">a</a><a href="https://o.org/b">b</a><a href="x.png">i</a><a href="mailto:z">m</a>'
    assert extract_links(html, "https://s.org/dir/") == ["https://s.org/a", "https://o.org/b"]


PAGES = {
    "/robots.txt": ("text/plain", "User-agent: *\nDisallow: /private\n"),
    "/": (
        "text/html",
        "<title>Home</title><p>"
        + "Home page text. " * 20
        + '</p><a href="/about">x</a><a href="/private/p">p</a><a href="https://elsewhere.org/">e</a>',
    ),
    "/about": (
        "text/html",
        "<title>About</title><p>" + "About page text. " * 20 + '</p><a href="/deep">d</a>',
    ),
    "/deep": ("text/html", "<title>Deep</title><p>" + "Deep page. " * 20 + "</p>"),
    "/private/p": ("text/html", "<title>Secret</title><p>no</p>"),
}


def handler(request: httpx.Request) -> httpx.Response:
    if request.url.host != "site.test":
        return httpx.Response(
            200, text="<title>Off</title><p>offsite</p>", headers={"content-type": "text/html"}
        )
    ctype, body = PAGES.get(request.url.path, ("text/html", None))
    if body is None:
        return httpx.Response(404)
    return httpx.Response(200, text=body, headers={"content-type": ctype})


def test_crawler_respects_robots_domain_and_depth():
    cfg = CrawlConfig(max_pages=10, max_depth=1, delay=0)
    pages = asyncio.run(
        Crawler(cfg, transport=httpx.MockTransport(handler)).crawl(["https://site.test/"])
    )
    titles = {p["title"] for p in pages}
    assert titles == {"Home", "About"}  # /deep is depth 2, /private is disallowed, offsite skipped
    assert all(p["content"] for p in pages)


def test_sources_roundtrip(tmp_path):
    from devirag.documents import Document
    from devirag.evaluate import load_sources, save_sources
    from devirag.store import ScoredDocument

    cache = {"q": [ScoredDocument(Document("t", {"source": "u", "chunk": 1}), 0.5, "web")]}
    save_sources(cache, tmp_path / "s.json")
    (hit,) = load_sources(tmp_path / "s.json")["q"]
    assert (hit.doc.text, hit.doc.metadata, hit.score, hit.origin) == (
        "t",
        {"source": "u", "chunk": 1},
        0.5,
        "web",
    )
    assert load_sources(tmp_path / "missing.json") == {}


def test_relative_redirect_links_are_dropped(monkeypatch):
    import asyncio

    from devirag import web
    from devirag.retrieval import WebRetriever
    from devirag.web import SearchResult

    async def fake_search(engine, query, n, client, attempt=0):
        return [
            SearchResult("Bad", "/go/v1/AUIFFvpk6nsg", "snippet"),
            SearchResult("Good", "https://ok.example/page", "snippet"),
        ]

    monkeypatch.setattr(web, "search", fake_search)
    hits = asyncio.run(WebRetriever(RAGConfig(retrieval_mode="web")).retrieve("q"))
    assert [h.doc.source for h in hits] == ["https://ok.example/page"]


def test_cited_numbers_formats():
    from devirag.evaluate import cited_numbers

    assert cited_numbers("a [1][3] b [2, 4] c [5-7] d [8–9]") == [1, 3, 2, 4, 5, 6, 7, 8, 9]
    assert cited_numbers("no cites, [x] or [2023 data]") == []


def test_number_normalisation_in_recall():
    r = score("m", {"question": "q", "expect": ["2637"]}, "It is 2,637 m tall [1].", "", 1.0, 1)
    assert r.keyword_recall == 1.0


def test_grounded_requires_cited_sources_to_hold_the_answer():
    q = {"question": "q", "expect": ["Kalki"]}
    sources = ["Ponniyin Selvan was written by Kalki Krishnamurthy.", "Unrelated page."]
    assert score("m", q, "Kalki wrote it [1].", "", 1.0, 2, sources).grounded is True
    assert score("m", q, "Kalki wrote it [2].", "", 1.0, 2, sources).grounded is False
    assert score("m", q, "Kalki wrote it.", "", 1.0, 2, sources).grounded is False
    assert score("m", q, "Kalki wrote it [1].", "", 1.0, 2).grounded is None


def test_partial_and_false_premise_kinds():
    partial = {"question": "q", "kind": "partial", "expect": ["Thimphu"]}
    r = score(
        "m", partial, "Thimphu [1]; the 1990 population isn't given in the sources.", "", 1, 1
    )
    assert r.kind == "partial" and r.keyword_recall == 1.0 and r.correct_decline is True
    r = score("m", partial, "Thimphu [1], population 42,000.", "", 1, 1)
    assert r.correct_decline is False

    fp = {"question": "q", "kind": "false_premise", "expect": ["south"]}
    r = score("m", fp, "It actually landed near the south pole [1].", "", 1, 1)
    assert r.kind == "false_premise" and r.keyword_recall == 1.0 and r.correct_decline is None


def test_decline_detected_through_markdown_emphasis():
    from devirag.evaluate import is_decline

    assert is_decline("The provided sources do **not** contain any information about it.")
    assert is_decline("The sources provided do *not* contain specific data on that.")
    assert not is_decline("Thimphu is the capital [1].")


def test_unicode_spacing_and_lenticular_citations():
    from devirag.evaluate import cited_numbers

    q = {"question": "q", "expect": ["Tamil Nadu", "long-running"]}
    r = score("m", q, "A long‑running dispute in Tamil Nadu【1】.", "", 1.0, 1)
    assert r.keyword_recall == 1.0 and r.cited and r.citations_valid
    assert cited_numbers("【2】") == [2]


def test_decline_phrasings():
    from devirag.evaluate import is_decline

    for t in [
        "The sources don’t mention it.",
        "It isn’t given in the sources.",
        "The provided sources lack this information.",
    ]:
        assert is_decline(t), t
    assert not is_decline("The region lacks water, so farming depends on the Kaveri [1].")


def test_expect_alternatives_and_declines_are_not_grounded():
    q = {"question": "q", "expect": [["3422", "3410"]]}
    sources = ["Tungsten melts at 3410 degrees C.", "Tungsten melts at 3,422 degrees C."]
    r = score("m", q, "It melts at 3410 °C [1].", "", 1.0, 2, sources)
    assert r.keyword_recall == 1.0 and r.grounded is True
    assert score("m", q, "It melts at 3410 °C [2].", "", 1.0, 2, sources).grounded is False

    fp = {"question": "q", "kind": "false_premise", "expect": ["2015"]}
    r = score("m", fp, "The provided sources do not contain the answer. [1]", "", 1, 1, ["2015"])
    assert r.keyword_recall == 0.0 and r.grounded is False


def test_ddgs_skips_backends_with_redirect_only_or_failing_results(monkeypatch):
    import ddgs

    from devirag import web

    calls = []

    class FakeDDGS:
        def text(self, query, max_results, backend):
            calls.append(backend)
            if backend == "auto":
                return [{"title": "t", "href": "/go/v1/opaque", "body": "b"}]
            if backend == "yahoo":
                raise ddgs.exceptions.DDGSException("No results found.")
            return [{"title": "Real", "href": "https://example.org/a", "body": "b"}]

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    out = web._duckduckgo("q", 3, ("auto", "yahoo", "duckduckgo", "brave"))
    assert [r.url for r in out] == ["https://example.org/a"]
    assert calls == ["auto", "yahoo", "duckduckgo"]
