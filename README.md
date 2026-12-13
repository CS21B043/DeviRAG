# DeviRAG

A small, hackable answer engine. Ask a question; DeviRAG retrieves from **your own corpus**,
the **live web**, or **both**, and has any LLM answer with numbered citations.

> Status: pre-release (0.1.0.dev0). APIs may change.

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

- **Retrieval modes**: `vector` (your corpus), `web`, `hybrid` (default; both, fused).
- **Any LLM**: an OpenAI-compatible endpoint (Ollama, LM Studio, llama.cpp, vLLM, hosted
  APIs), or a Hugging Face model loaded in-process (`--backend transformers`).
- **Reasoning models** work out of the box: `<think>` / `reasoning_content` is separated
  from the answer (`--show-reasoning` to see it).
- **Crawler**: polite (robots.txt, per-host rate limit), static HTML.

## Install

```bash
pip install -e .                 # core (OpenAI-compatible backend)
pip install -e '.[local]'        # + in-process transformers backend
pip install -e '.[local,quant]'  # + 4/8-bit bitsandbytes (CUDA)
pip install -e '.[pdf]'          # + PDF ingestion
```

Python ≥ 3.10.

## Quick start

Run a model locally, e.g. with [Ollama](https://ollama.com):

```bash
ollama pull qwen3:4b
export DEVIRAG_LLM_BASE_URL=http://localhost:11434/v1
export DEVIRAG_LLM_MODEL=qwen3:4b

devirag ask "What is retrieval-augmented generation?" --mode web
```

Build a corpus and ask it:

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

rag = DeviRAG(RAGConfig(llm_base_url="http://localhost:11434/v1", llm_model="qwen3:4b"))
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
  --models qwen3:4b inkling-2-mini@http://gpu-box:8000/v1 transformers:Qwen/Qwen3-0.6B \
  --out results/run.jsonl
```

`--sources` saves what retrieval returned on the first run and reuses it afterwards, so
later comparisons see byte-identical sources (and free search engines aren't hit again).

It reports latency, keyword recall (`expect`), whether answers cite sources and whether the
citations point at real sources, and whether the model declines on `unanswerable` questions.
Questions whose retrieval came back empty are counted under "no sources" and left out of the
model's scores.

Baseline on `examples/questions.jsonl` (web, `--fetch-pages`, Apple M4):

| model | keyword recall | cites sources | correct declines | avg latency |
|---|---|---|---|---|
| Qwen/Qwen3-0.6B (transformers, MPS) | 100% | 0% | 100% | 6.4 s |

Six questions is a smoke test, not a benchmark.

**Bigger models.** Inkling 2 Mini (26B MoE, ~3.4B active) needs roughly 18–20 GB at 4-bit,
so it won't fit a 16 GB laptop; serve it from a larger machine or a GPU notebook (vLLM /
llama.cpp / LM Studio all expose an OpenAI-compatible endpoint) and pass
`inkling-2-mini@http://HOST:PORT/v1`.

## Configuration

Every setting is a field on `RAGConfig` (see `src/devirag/config.py`) and can be set with a
`DEVIRAG_<FIELD>` environment variable or a CLI flag. Common ones:

| Env var | Default | |
|---|---|---|
| `DEVIRAG_LLM_BACKEND` | `openai` | `openai` (any compatible server) or `transformers` |
| `DEVIRAG_LLM_BASE_URL` | – | e.g. `http://localhost:11434/v1` |
| `DEVIRAG_LLM_MODEL` | `inkling-2-mini` | model name / HF id |
| `DEVIRAG_LLM_API_KEY` | – | only for hosted APIs (falls back to `OPENAI_API_KEY`) |
| `DEVIRAG_LLM_EXTRA_BODY` | `{}` | JSON merged into requests, e.g. `{"reasoning_effort":"low"}` |
| `DEVIRAG_RETRIEVAL_MODE` | `hybrid` | `vector`, `web`, `hybrid` |
| `DEVIRAG_SEARCH_ENGINE` | `duckduckgo` | `duckduckgo`, `brave`, `searxng`, `google` |
| `DEVIRAG_FETCH_PAGES` | `false` | read result pages, not just snippets |
| `DEVIRAG_MIN_SIMILARITY` | `0.55` | cosine cut-off for corpus hits |
| `DEVIRAG_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | any sentence-transformers model |

Search API keys: `BRAVE_API_KEY`, `SEARXNG_URL`, `GOOGLE_API_KEY` + `GOOGLE_CSE_ID`.

## Development

```bash
uv sync --extra local --extra pdf
uv run pytest
uv run ruff check .
```

See [ROADMAP.md](ROADMAP.md) for where this came from and what's next.

## Licence

Apache-2.0
