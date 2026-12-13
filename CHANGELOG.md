# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/) (see "Stability" in the README for what that
means before 1.0).

## [Unreleased]

### Added
- First packaged version, rewritten from the v1.0.5 Kaggle notebook: library, `devirag`
  CLI (`ask`, `chat`, `search`, `ingest`, `crawl`, `eval`), tests.
- Retrieval from a local corpus (ChromaDB, cosine), the web (DuckDuckGo via `ddgs`, Brave,
  SearXNG, Google CSE), or both fused with reciprocal-rank fusion; `auto` mode picks
  hybrid once a corpus exists.
- `--fetch-pages`: read result pages and keep their best passages (embedding-ranked, or
  BM25-style without an embedder).
- LLM backends: any OpenAI-compatible endpoint, or Hugging Face transformers in-process;
  reasoning (`<think>`, `reasoning_content`) separated from answers.
- Embedding backends: sentence-transformers in-process, or any OpenAI-compatible
  `/v1/embeddings` endpoint; model-specific query/document prefixes chosen automatically.
- Polite crawler (robots.txt, per-host rate limit) writing JSONL for `ingest`.
- `devirag eval`: compare models on identical retrieved sources (`--sources` cache).
- Optional extras `corpus`, `local`, `pdf`, `quant`, `all`; the default install has no
  PyTorch or ChromaDB.
- Apache-2.0 licence, CI, public-API snapshot test.
