"""Command-line interface: ``devirag {ask,chat,search,ingest,crawl,eval}``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from .config import EMBEDDING_BACKENDS, LLM_BACKENDS, RETRIEVAL_MODES, SEARCH_ENGINES, RAGConfig
from .pipeline import DeviRAG

DIM, RESET = "\033[2m", "\033[0m"


def _config_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("configuration (defaults come from DEVIRAG_* env vars)")
    g.add_argument("--mode", dest="retrieval_mode", choices=RETRIEVAL_MODES)
    g.add_argument("--backend", dest="llm_backend", choices=LLM_BACKENDS)
    g.add_argument("--model", dest="llm_model")
    g.add_argument(
        "--base-url",
        dest="llm_base_url",
        help="OpenAI-compatible endpoint, e.g. http://localhost:11434/v1 (Ollama)",
    )
    g.add_argument("--engine", dest="search_engine", choices=SEARCH_ENGINES)
    g.add_argument(
        "--fetch-pages",
        dest="fetch_pages",
        action="store_true",
        default=None,
        help="read the result pages, not just the search snippets",
    )
    g.add_argument("-k", "--top-k", dest="top_k", type=int)
    g.add_argument("--min-similarity", dest="min_similarity", type=float)
    g.add_argument("--max-new-tokens", dest="max_new_tokens", type=int)
    g.add_argument("--temperature", type=float)
    g.add_argument(
        "--thinking",
        dest="llm_thinking",
        choices=("auto", "on", "off"),
        help="let reasoning models think before answering (default: auto = model default)",
    )
    g.add_argument("--collection")
    g.add_argument("--persist-dir", dest="persist_dir")
    g.add_argument("--embedding-model", dest="embedding_model")
    g.add_argument("--embedding-backend", dest="embedding_backend", choices=EMBEDDING_BACKENDS)
    g.add_argument(
        "--embedding-base-url",
        dest="embedding_base_url",
        help="OpenAI-compatible embeddings endpoint (defaults to --base-url)",
    )
    g.add_argument("--quantization", choices=("none", "4bit", "8bit"))


def _config(ns: argparse.Namespace) -> RAGConfig:
    keys = {
        "retrieval_mode",
        "llm_backend",
        "llm_model",
        "llm_base_url",
        "llm_thinking",
        "search_engine",
        "fetch_pages",
        "top_k",
        "min_similarity",
        "max_new_tokens",
        "temperature",
        "collection",
        "persist_dir",
        "embedding_model",
        "embedding_backend",
        "embedding_base_url",
        "quantization",
    }
    return RAGConfig.from_env(**{k: getattr(ns, k, None) for k in keys})


def _print_sources(sources) -> None:
    if not sources:
        print(f"{DIM}(no sources){RESET}")
        return
    for i, hit in enumerate(sources, 1):
        d = hit.doc
        print(
            f"{DIM}[{i}] {d.title or 'Untitled'} — {d.source}  ({hit.origin}, {hit.score:.3f}){RESET}"
        )


async def _answer(rag: DeviRAG, question: str, show_reasoning: bool, stream: bool) -> None:
    in_reasoning = False
    async for ev in rag.astream(question):
        if ev.kind == "sources":
            _print_sources(ev.sources)
            print()
        elif ev.kind == "reasoning" and show_reasoning and stream:
            if not in_reasoning:
                print(f"{DIM}thinking: ", end="")
                in_reasoning = True
            print(ev.text, end="", flush=True)
        elif ev.kind == "answer" and stream:
            if in_reasoning:
                print(f"{RESET}\n")
                in_reasoning = False
            print(ev.text, end="", flush=True)
        elif ev.kind == "done":
            a = ev.answer
            if not stream:
                if show_reasoning and a.reasoning:
                    print(f"{DIM}thinking: {a.reasoning}{RESET}\n")
                print(a.text, end="")
            if in_reasoning:
                print(RESET, end="")
            if not a.text and not a.reasoning:  # (out of tokens while thinking is logged)
                print(f"{DIM}(empty answer){RESET}", end="")
            t = a.timings
            print(
                f"\n\n{DIM}retrieval {t['retrieval']:.1f}s · first token {t['first_token']:.1f}s · "
                f"total {t['total']:.1f}s · {rag.llm.name}{RESET}"
            )


def cmd_ask(ns: argparse.Namespace) -> None:
    rag = DeviRAG(_config(ns))
    asyncio.run(_answer(rag, " ".join(ns.question), ns.show_reasoning, not ns.no_stream))


def cmd_chat(ns: argparse.Namespace) -> None:
    rag = DeviRAG(_config(ns))
    print(f"DeviRAG chat — mode={rag.mode}, model={rag.config.llm_model}. Ctrl-D to quit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if q:
            asyncio.run(_answer(rag, q, ns.show_reasoning, True))


def cmd_search(ns: argparse.Namespace) -> None:
    rag = DeviRAG(_config(ns))
    hits = rag.retrieve(" ".join(ns.query))
    if ns.json:
        print(
            json.dumps(
                [
                    {"score": h.score, "origin": h.origin, "text": h.doc.text, **h.doc.metadata}
                    for h in hits
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    for i, h in enumerate(hits, 1):
        print(f"[{i}] {h.score:.3f} {h.origin:6} {h.doc.title or 'Untitled'} — {h.doc.source}")
        print(f"    {h.doc.text[:300].replace(chr(10), ' ')}\n")


def cmd_ingest(ns: argparse.Namespace) -> None:
    rag = DeviRAG(_config(ns))
    if ns.reset:
        rag.store.reset()
    added = rag.ingest(ns.paths)
    print(
        f"added {added} new chunks; collection '{rag.config.collection}' now has {rag.store.count()}"
    )


def cmd_crawl(ns: argparse.Namespace) -> None:
    from .crawl import CrawlConfig, Crawler, write_jsonl

    cfg = CrawlConfig(
        max_pages=ns.max_pages, max_depth=ns.depth, same_domain=not ns.any_domain, delay=ns.delay
    )
    pages = asyncio.run(Crawler(cfg).crawl(ns.urls))
    write_jsonl(pages, ns.out)
    print(f"wrote {len(pages)} pages to {ns.out}")


def cmd_eval(ns: argparse.Namespace) -> None:
    from .evaluate import run_eval, summarize

    results = run_eval(ns.questions, ns.models, _config(ns), ns.out, ns.sources)
    print()
    print(summarize(results))


def _quiet_libraries() -> None:
    """Hide progress bars and advisory warnings from the ML stack (heavy libraries are
    imported lazily, so setting these here still takes effect)."""
    import os
    import warnings

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # chromadb
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", message=".*SOCKS support.*")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    for name in ("huggingface_hub", "sentence_transformers", "transformers", "chromadb", "httpx"):
        logging.getLogger(name).setLevel(logging.ERROR)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="devirag", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question", nargs="+")
    p.add_argument("--show-reasoning", action="store_true")
    p.add_argument("--no-stream", action="store_true")
    _config_args(p)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="interactive question loop")
    p.add_argument("--show-reasoning", action="store_true")
    _config_args(p)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("search", help="show what retrieval returns (with scores), no LLM")
    p.add_argument("query", nargs="+")
    p.add_argument("--json", action="store_true")
    _config_args(p)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ingest", help="add files, folders or URLs to the local corpus")
    p.add_argument("paths", nargs="+")
    p.add_argument("--reset", action="store_true", help="empty the collection first")
    _config_args(p)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("crawl", help="crawl sites into a JSONL file for `ingest`")
    p.add_argument("urls", nargs="+")
    p.add_argument("-o", "--out", default="crawl.jsonl")
    p.add_argument("--max-pages", type=int, default=50)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--delay", type=float, default=1.0, help="seconds between hits per host")
    p.add_argument("--any-domain", action="store_true", help="follow links off the seed domains")
    p.set_defaults(func=cmd_crawl)

    p = sub.add_parser("eval", help="compare models on the same questions and sources")
    p.add_argument("questions", help="JSONL file of questions")
    p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="model specs: NAME, NAME@BASE_URL, or transformers:HF_ID",
    )
    p.add_argument("--out", help="write per-question results as JSONL")
    p.add_argument(
        "--sources",
        help="JSON file of retrieved sources: reused if present, written otherwise, so "
        "every model (and every rerun) answers from identical sources",
    )
    _config_args(p)
    p.set_defaults(func=cmd_eval)

    ns = parser.parse_args(argv)
    if not ns.verbose:
        _quiet_libraries()
    logging.basicConfig(
        level=logging.INFO if ns.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        ns.func(ns)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        if ns.verbose:
            raise
        msg = f"{type(e).__name__}: {e}"
        if type(e).__name__ in {"APIConnectionError", "ConnectError"}:
            msg += "\nIs the LLM server running? Set --base-url / DEVIRAG_LLM_BASE_URL."
        print(f"\nerror: {msg}\n(run with -v for the full traceback)", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
