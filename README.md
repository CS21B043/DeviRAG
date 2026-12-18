# DeviRAG

A small, hackable answer engine. Ask a question; DeviRAG retrieves from **your own corpus**,
the **live web**, or **both**, and has any LLM answer with numbered citations.

> Status: alpha (0.1). APIs may change before 1.0 (see "Stability" below).
> Tested end to end with llama.cpp (llama-server) and in-process transformers on macOS
> (Apple Silicon); unit tests run on Linux in CI. Ollama, LM Studio, vLLM and hosted APIs
> use the same OpenAI-compatible client but haven't been tested end to end yet. Windows is
> untested.

```
$ devirag ask "When did the first Chennai Metro line open, and between which stations?" \
    --fetch-pages --backend transformers --model Qwen/Qwen3-0.6B
[1] Chennai Metro - Wikipedia — https://en.wikipedia.org/wiki/Chennai_Metro  (web, 0.016)
[2] List of Chennai Metro stations - Wikipedia — https://en.wikipedia.org/wiki/List_of_Chennai_Metro_stations  (web, 0.016)
[3] Project Status | CMRL - Welcome to Chennai Metro Rail — https://chennaimetrorail.org/project-status/  (web, 0.016)
...

The first Chennai Metro line opened on 29 June 2015 between Alandur and Koyambedu stations.

retrieval 10.6s · first token 3.4s · total 20.7s · Qwen/Qwen3-0.6B
```

## How it works

```
question ─┬─► vector search (Chroma, cosine, thresholded) ─┐
          └─► web search (DuckDuckGo / Brave / SearXNG)   ─┴─► reciprocal-rank fusion
                 └─ optional: fetch pages, keep best passages     │
                                                                  ▼
                       numbered sources + question ─► LLM (chat template) ─► answer [n]
```

- **Retrieval modes**: `vector` (your corpus), `web`, `hybrid` (both, fused), `auto`
  (default: `hybrid` once you've ingested a corpus, `web` before that).
- **Any LLM**: an OpenAI-compatible endpoint (Ollama, LM Studio, llama.cpp, vLLM, hosted
  APIs), or a Hugging Face model loaded in-process (`--backend transformers`).
- **Reasoning models** work out of the box: `<think>` / `reasoning_content` is separated
  from the answer (`--show-reasoning` to see it).
- **Crawler**: polite (robots.txt, per-host rate limit), static HTML.

## Install

Not on PyPI yet; install from a clone:

| Command | What you get | Size* |
|---|---|---|
| `pip install -e .` | Web answer engine: search + any OpenAI-compatible LLM | ~80 MB |
| `pip install -e '.[corpus]'` | + your own documents (ChromaDB vector store) | +~270 MB |
| `pip install -e '.[local]'` | + models in-process with PyTorch (local embeddings, transformers backend) | +~900 MB, more with CUDA |
| `pip install -e '.[pdf]'` | + PDF ingestion | small |
| `pip install -e '.[quant]'` | + 4/8-bit bitsandbytes for the transformers backend (CUDA) | |
| `pip install -e '.[all]'` | corpus + local + pdf | |

\*measured on macOS arm64, Python 3.12.

Python ≥ 3.10. Without `[local]`, embeddings can come from a server instead: e.g. Ollama
with `ollama pull nomic-embed-text`, then `DEVIRAG_EMBEDDING_BASE_URL=http://localhost:11434/v1`
and `DEVIRAG_EMBEDDING_MODEL=nomic-embed-text`. With no embedding model at all,
`--fetch-pages` still works but ranks page passages by keyword overlap, which is
noticeably less precise than embeddings.

## Quick start

Run a model locally, e.g. with [Ollama](https://ollama.com). The default model is
Ministral 3 8B, the best fast model in the [local benchmark](https://github.com/CS21B043/DeviRAG/blob/main/benchmarks/RESULTS.md):

```bash
ollama pull ministral-3:8b
export DEVIRAG_LLM_BASE_URL=http://localhost:11434/v1

devirag ask "What is retrieval-augmented generation?" --mode web
```

Or with llama.cpp, using the exact file that was benchmarked:

```bash
llama-server -hf unsloth/Ministral-3-8B-Instruct-2512-GGUF:UD-Q4_K_XL --jinja --cache-ram 0 --port 8080
export DEVIRAG_LLM_BASE_URL=http://localhost:8080/v1
```

Smaller and faster still: Qwen3.5-4B (`qwen3.5:4b`, 2.9 GB) scored the same with thinking
turned off, at 7–10 s per answer:

```bash
devirag ask "..." --model qwen3.5:4b --thinking off      # or DEVIRAG_LLM_THINKING=off
```

With thinking on it takes about a minute, and without a thinking cap on the server it can
use up every new token before it answers.

Build a corpus and ask it (needs `[corpus]`, plus `[local]` or an embedding server):

```bash
devirag crawl https://docs.python.org/3/tutorial/ --max-pages 30 -o py.jsonl
devirag ingest py.jsonl ./my-notes/ paper.pdf
devirag search "list comprehensions"          # inspect retrieval + scores, no LLM
devirag ask "How do list comprehensions work?" --mode vector
devirag chat                                   # interactive
```

From Python:

```python
from devirag import DeviRAG, RAGConfig

rag = DeviRAG(RAGConfig(llm_base_url="http://localhost:11434/v1"))  # ministral-3:8b
rag.ingest(["./my-notes"])
answer = rag.ask("What did I decide about the API design?")
print(answer.text)
for i, s in enumerate(answer.sources, 1):
    print(i, s.doc.source)
```

In Jupyter, use `await rag.aask(...)` (and `async for ev in rag.astream(...)` to stream).

## Comparing models

`devirag eval` answers the same questions **from the same retrieved sources** with several
models, so differences come from the model:

```bash
devirag eval examples/questions.jsonl --mode web --fetch-pages \
  --sources results/sources.json \
  --models ministral-3:8b inkling-2-mini@http://gpu-box:8000/v1 transformers:Qwen/Qwen3-0.6B \
  --out results/run.jsonl
```

`--sources` saves what retrieval returned on the first run and reuses it afterwards, so
later comparisons see byte-identical sources (and free search engines aren't hit again).

It reports latency, keyword recall (`expect`), whether answers cite sources and whether the
citations point at real sources, and whether the model declines on `unanswerable` questions.
Questions whose retrieval came back empty are counted under "no sources" and left out of the
model's scores.

`examples/questions.jsonl` (six questions) is a smoke test, not a benchmark.

**Which local model?** [benchmarks/RESULTS.md](https://github.com/CS21B043/DeviRAG/blob/main/benchmarks/RESULTS.md) compares eleven GGUF
models of 8 GB or less on a 16 GB Apple M4, using 41 questions including false premises and
partly unanswerable ones. Short version: **Qwen3.5-4B with thinking off** (2.9 GB, 7–10 s per
answer) and **Ministral 3 8B** (5.3 GB, 16–22 s, no settings needed) answered, cited and
declined correctly on every question; Inkling 2 Mini also scored perfectly at 1.6-bit (7.8 GB)
but leaves a 16 GB machine almost no free memory. If you serve with llama-server on a 16 GB Mac, start it
with `--cache-ram 0`: its prompt cache can otherwise grow to 8 GB and push the machine into swap.

## Configuration

Every setting is a field on `RAGConfig` (see `src/devirag/config.py`) and can be set with a
`DEVIRAG_<FIELD>` environment variable or a CLI flag. Common ones:

| Env var | Default | |
|---|---|---|
| `DEVIRAG_LLM_BACKEND` | `openai` | `openai` (any compatible server) or `transformers` |
| `DEVIRAG_LLM_BASE_URL` | – | e.g. `http://localhost:11434/v1` |
| `DEVIRAG_LLM_MODEL` | `ministral-3:8b` | model name / HF id |
| `DEVIRAG_LLM_API_KEY` | – | only for hosted APIs (falls back to `OPENAI_API_KEY`) |
| `DEVIRAG_LLM_THINKING` | `auto` | `off` / `on`: switch thinking for reasoning models (Qwen3.5, Gemma 4, …); `auto` sends nothing |
| `DEVIRAG_LLM_EXTRA_BODY` | `{}` | JSON merged into requests, e.g. `{"reasoning_effort":"low"}` |
| `DEVIRAG_RETRIEVAL_MODE` | `auto` | `auto`, `vector`, `web`, `hybrid` |
| `DEVIRAG_SEARCH_ENGINE` | `duckduckgo` | `duckduckgo`, `brave`, `searxng`, `google` |
| `DEVIRAG_FETCH_PAGES` | `false` | read result pages, not just snippets |
| `DEVIRAG_MIN_SIMILARITY` | `0.55` | cosine cut-off for corpus hits |
| `DEVIRAG_EMBEDDING_BACKEND` | `auto` | `sentence-transformers` (in-process), `openai` (any compatible server), `auto` |
| `DEVIRAG_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | sentence-transformers id, or the server's model name |
| `DEVIRAG_EMBEDDING_BASE_URL` | – | embeddings endpoint; defaults to `DEVIRAG_LLM_BASE_URL` |

Search API keys: `BRAVE_API_KEY`, `SEARXNG_URL`, `GOOGLE_API_KEY` + `GOOGLE_CSE_ID`.

## Development

```bash
uv sync --all-extras
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

CI (`.github/workflows/ci.yml`) runs lint, tests on Python 3.10–3.13, a core-install job
that fails if PyTorch or ChromaDB sneak into the default install, and a wheel build check.
Tests use fake models and mocked HTTP, so CI downloads no model weights.

## Stability

The public API is what `devirag/__init__.py` exports: `DeviRAG`, `RAGConfig`, `Document`,
`Answer`, `Event`, `ScoredDocument`, plus the `LLM` / `Embedder` protocols and `Delta` for
plugging in your own backends; and the `devirag` CLI. Everything else is internal.

- `tests/test_public_api.py` snapshots that surface, so it can't change by accident.
- Until 1.0, a minor release (0.x → 0.y) may break the public API, always with a
  **Breaking** entry in [CHANGELOG.md](https://github.com/CS21B043/DeviRAG/blob/main/CHANGELOG.md). Patch releases never break it.
- From 1.0, breaking changes only in major releases, after a deprecation period.

See [ROADMAP.md](https://github.com/CS21B043/DeviRAG/blob/main/ROADMAP.md) for where this came from and what's next.

## Author

Built by [Dhananjayan Sudhakar](https://dhananjayan.com) ([GitHub](https://github.com/CS21B043)).
Questions and ideas: [open an issue](https://github.com/CS21B043/DeviRAG/issues) or write to
dev@dhananjayan.com.

## Licence

Apache-2.0. Copyright 2026 Dhananjayan Sudhakar. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
