# Roadmap

DeviRAG started as a Kaggle notebook ("AI-based search engine", v1.0.0 – v1.0.5). This file
carries over its plan, with each item's current status.

## Done in the rewrite (0.1)

- **Crawler → documents → chunks → vector DB → RAG answer** (v1.0.0). `devirag crawl`,
  `devirag ingest`, `devirag ask`.
- **Cleaner page text** (v1.0.1): main-content extraction with trafilatura instead of raw HTML.
- **Metadata in the index** (v1.0.1): title/description are prepended to chunk text; source
  URL and title are kept as metadata and shown as numbered citations.
- **Search-engine retrieval** (v1.0.3): DuckDuckGo (no key), Brave, SearXNG, Google CSE.
  Bing was dropped: its Search APIs were retired in Aug 2025, and the notebook's "Bing" code
  was actually Azure AI Search (a private-index service), so it never searched the web.
- **Streaming** (v1.0.5): token streaming from every backend, with reasoning (`<think>`)
  separated from the answer.
- **Runs on CPU / Apple Silicon** (v1.0.6): the default backend talks to any
  OpenAI-compatible server (Ollama, LM Studio, llama.cpp, vLLM); embeddings auto-select
  CUDA → MPS → CPU.
- **Hybrid retrieval scoring bug** (v1.0.8): Chroma returns distances, and the notebook
  thresholded them as similarities (`distance >= 0.82` keeps the *worst* matches). Fixed:
  cosine space, similarity = 1 − distance, threshold applied to similarity, then
  reciprocal-rank fusion with web results.
- **Library + CLI** (v1.0.9).

## Next

- [ ] **Model comparison** with `devirag eval`: Inkling 2 Mini, Qwen, Gemma, and the old
      DeepSeek-R1-Distill-Qwen-1.5B / EXAONE-Deep-2.4B baselines. Needs a public question set.
- [ ] **Thinking switch**: a `--thinking on|off` CLI option / `DEVIRAG_LLM_THINKING` that sends
  the right request fields (`chat_template_kwargs.enable_thinking`, `reasoning_effort`).
  Qwen3.5 with thinking off matched its thinking-on scores at 6–8x the speed
  (benchmarks/RESULTS.md); today this needs `llm_extra_body` from Python or a server flag.
- [ ] **Normalise citations in answers**: some models cite as 【1】 or [1, 2] / [1-3]
  instead of [1][2]. The eval scorer already reads these; the answer text should be
  rewritten to [n] form so CLI/UI links work for every model.
- [ ] **Citation precision**: the benchmark's "grounded" check shows models citing the
  wrong source for a correct fact (Granite 4.1 8B: right date, source [3] instead of [5]).
  Options: re-check each cited claim against its source and re-point or drop the cite.
- [ ] **Reranker**: a cross-encoder (e.g. bge-reranker) over fused hits before prompting.
- [ ] **Diffusion LLM option** (v1.0.2, LLaDA): the notebook notes say this was tried, but
      the code isn't in the saved version. Re-add as a backend if it's still worth it.
- [ ] **JavaScript rendering** (v1.1): pages built with React/Svelte etc. come back empty.
      Add an optional Playwright-based renderer (a small "web rendering service").
- [ ] **Own search backend** (v1.3): crawl + index enough of the web to drop external
      search APIs for some domains.
- [ ] **Store summaries + URLs, refetch at answer time** (v1.5 #1): `--fetch-pages` already
      does the refetch half for web results.
- [ ] **Async ingestion pipeline on a real database** (v2.0): crawler → queue → chunk/embed
      → store.

## Notes

- v1.5 #2 (bucketed search instead of scoring every chunk) is approximate-nearest-neighbour
  search: Chroma's HNSW index already does this, so retrieval isn't O(n·m).
- EXAONE models have a non-commercial licence: fine to benchmark, don't redistribute.
