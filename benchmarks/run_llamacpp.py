"""Benchmark local GGUF models with llama.cpp's llama-server, one model at a time.

For each model in models.tsv that is already in the Hugging Face cache, this starts
llama-server, answers every question in questions.jsonl from the same frozen sources
(sources.json), records quality, speed and peak memory, stops the server, and finally
writes a markdown summary.

    uv run python benchmarks/run_llamacpp.py                  # all downloaded models
    uv run python benchmarks/run_llamacpp.py qwen3.5-4b phi-4-mini

Needs: `brew install llama.cpp` (or any llama-server on PATH) and `pip install -e '.[local]'`
for the BGE embedder used by --fetch-pages when the sources are first collected.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

from devirag.config import RAGConfig
from devirag.evaluate import Result, load_sources, run_eval, score
from devirag.prompts import build_messages

HERE = Path(__file__).parent
RESULTS_ROOT = HERE / "results"
RESULTS = RESULTS_ROOT  # set per question suite in main()


def load_models(path: Path) -> list[dict]:
    models = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, repo, file, *notes = line.split("\t")
        models.append(
            {"name": name, "repo": repo, "file": file, "notes": notes[0] if notes else ""}
        )
    return models


def cached_path(repo: str, file: str) -> Path | None:
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo, file, local_files_only=True))
    except Exception:
        return None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class PeakRSS(threading.Thread):
    """Samples a process's resident memory (includes the memory-mapped weights it uses)."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid, self.peak_kb, self._stop = pid, 0, threading.Event()
        self.min_free_pct: int | None = None  # system-wide, from `memory_pressure`
        self._ticks = 0

    def run(self) -> None:
        while not self._stop.is_set():
            out = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(self.pid)], capture_output=True, text=True
            )
            if out.stdout.strip():
                self.peak_kb = max(self.peak_kb, int(out.stdout.strip()))
            if self._ticks % 4 == 0:  # every ~2 s
                free = _free_memory_pct()
                if free is not None:
                    self.min_free_pct = (
                        free if self.min_free_pct is None else min(self.min_free_pct, free)
                    )
            self._ticks += 1
            self._stop.wait(0.5)

    def stop(self) -> float:
        self._stop.set()
        return self.peak_kb / 1024 / 1024  # GB


def _free_memory_pct() -> int | None:
    """macOS system-wide free memory percentage; below ~20% the OS compresses and swaps,
    and speed numbers stop meaning anything."""
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"free percentage: (\d+)%", out)
    return int(m.group(1)) if m else None


def start_server(
    gguf: Path, port: int, log: Path, ctx: int, reasoning_budget: int, reasoning: str = "auto"
) -> subprocess.Popen:
    cmd = [
        shutil.which("llama-server") or "llama-server",
        "-m", str(gguf),
        "--host", "127.0.0.1", "--port", str(port),
        "-c", str(ctx), "-np", "1", "-ngl", "999", "-fa", "auto",
        "--jinja", "--reasoning-format", "deepseek",
        "--reasoning-budget", str(reasoning_budget),
        "--reasoning", reasoning,
        "--no-webui",
        # Keep the weights resident: on a busy 16 GB Mac, macOS otherwise compresses the
        # model's memory and generation crawls (seen: 60 s per answer for a 4B model).
        "--load-mode", "mmap+mlock",
        # No prompt cache: it keeps ~1 GB of state per past prompt in RAM (default cap
        # 8 GB). Every benchmark prompt is different, so it only causes memory pressure.
        "--cache-ram", "0",
    ]  # fmt: skip
    if reasoning == "off":
        # Some templates (Inkling 2) ignore the on/off switch and read reasoning_effort
        # instead (none/minimal/low/medium/high, default high). Others ignore this.
        cmd += ["--reasoning-effort", "none"]
    fh = log.open("w")
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)


def wait_healthy(port: int, proc: subprocess.Popen, timeout: float = 600) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError("llama-server did not become healthy")


def summarize(rows: list[dict]) -> str:
    head = (
        "| model | size | load s | peak RSS GB | min free mem | gen tok/s | prompt tok/s | median latency s "
        "| keyword recall | cites | valid cites | grounded | correct declines | errors |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [head]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['size_gb']:.2f} GB | {r.get('load_s', 0):.0f} | "
            f"{r.get('peak_rss_gb', 0):.1f} | {_mem(r.get('min_free_pct'))} | {_f(r.get('gen_tps'))} | {_f(r.get('prompt_tps'))} | "
            f"{_f(r.get('latency'))} | {_p(r.get('recall'))} | {_p(r.get('cites'))} | "
            f"{_p(r.get('valid'))} | {_p(r.get('grounded'))} | {_p(r.get('declines'))} | {r.get('errors', '-')} |"
        )
    return "\n".join(lines)


def _f(v):
    return "-" if v is None else f"{v:.1f}"


def ordered_rows(summary: dict, models_path: Path) -> list[dict]:
    """Summary rows in models.tsv order, each model followed by its -nothink run."""
    names = [m["name"] for m in load_models(models_path)]
    order = [n for base in names for n in (base, f"{base}-nothink")]
    return [summary[n] for n in order if n in summary]


def _mem(pct):
    if pct is None:
        return "-"
    return f"{pct}%" + (" ⚠️ swapping" if pct < 20 else "")


def _p(v):
    return "-" if v is None else f"{100 * v:.0f}%"


def aggregate(results: list[Result]) -> dict:
    ok = [r for r in results if not r.error]
    with_sources = [r for r in ok if r.n_sources > 0]

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    # Timings use the median: one answer stalled by system sleep or memory pressure
    # (seen: 570 s instead of 40 s) would otherwise dominate the average.
    def median(xs):
        xs = sorted(x for x in xs if x is not None)
        if not xs:
            return None
        mid = len(xs) // 2
        return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2

    return {
        "n": len(results),
        "errors": len(results) - len(ok),
        "latency": median([r.latency for r in ok]),
        "gen_tps": median([r.gen_tokens_per_s for r in ok]),
        "prompt_tps": median([r.prompt_tokens_per_s for r in ok]),
        "completion_tokens": mean([r.completion_tokens for r in ok]),
        # answer quality on everything with expected keywords (answerable, partial, false premise)
        "recall": mean([r.keyword_recall for r in with_sources]),
        "cites": mean([float(r.cited) for r in with_sources if r.kind != "unanswerable"]),
        "valid": mean([float(r.citations_valid) for r in ok]),
        "grounded": mean([None if r.grounded is None else float(r.grounded) for r in with_sources]),
        "declines": mean(
            [None if r.correct_decline is None else float(r.correct_decline) for r in ok]
        ),
        "reasoning_chars": mean([r.reasoning_chars for r in ok]),
    }


def rescore(questions: Path, sources: Path, config: RAGConfig, models_path: Path) -> None:
    """Re-score every saved answer in this suite with the current scorer. The sources each
    answer saw are rebuilt exactly as run_eval built them; timings and memory are kept."""
    qs = {q["question"]: q for q in map(json.loads, questions.read_text().splitlines()) if q}
    cache = load_sources(sources)
    summary_path = RESULTS / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for out in sorted(RESULTS.glob("*.jsonl")):
        old = [Result(**json.loads(line)) for line in out.read_text().splitlines() if line]
        new = []
        for r in old:
            q = qs.get(r.question)
            if q is None or r.error:
                new.append(r)
                continue
            _, used = build_messages(
                r.question, cache.get(r.question, []), config.max_context_chars
            )
            texts = [f"{h.doc.title}\n{h.doc.text}" for h in used]
            s = score(r.model, q, r.answer, "", r.latency, r.n_sources, texts)
            s.reasoning_chars = r.reasoning_chars
            s.completion_tokens = r.completion_tokens
            s.gen_tokens_per_s = r.gen_tokens_per_s
            s.prompt_tokens_per_s = r.prompt_tokens_per_s
            new.append(s)
        out.write_text("".join(json.dumps(asdict(r)) + "\n" for r in new))
        name = out.stem
        if name in summary and not isinstance(summary[name].get("errors"), str):
            summary[name].update(aggregate(new))
        print(f"rescored {name}: {len(new)} answers")
    summary_path.write_text(json.dumps(summary, indent=1))
    rows = ordered_rows(summary, models_path)
    (RESULTS / "summary.md").write_text(summarize(rows) + "\n")
    print(summarize(rows))


def prepare_sources(questions: Path, sources: Path, config: RAGConfig, passes: int = 3) -> None:
    """Retrieve sources for every question (retrying empty ones on later passes, since free
    web search rate-limits) and freeze them in ``sources``."""
    from devirag.evaluate import load_sources, save_sources
    from devirag.pipeline import DeviRAG

    qs = [
        json.loads(line)["question"] for line in questions.read_text().splitlines() if line.strip()
    ]
    cache = load_sources(sources)
    rag = DeviRAG(config)
    for n in range(passes):
        missing = [q for q in qs if not cache.get(q)]
        if not missing:
            break
        print(f"pass {n + 1}: retrieving {len(missing)} question(s)", flush=True)
        for q in missing:
            cache[q] = rag.retrieve(q)
            pages = len({h.doc.source for h in cache[q]})
            print(f"  {len(cache[q])} passages from {pages} pages | {q[:60]}", flush=True)
            save_sources(cache, sources)
            time.sleep(2)  # be gentle with the free search engines
    missing = [q for q in qs if not cache.get(q)]
    print(f"done: {len(qs) - len(missing)}/{len(qs)} questions have sources -> {sources}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("only", nargs="*", help="model names from models.tsv (default: all downloaded)")
    ap.add_argument("--models", default=str(HERE / "models.tsv"))
    ap.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    ap.add_argument(
        "--sources", default=None, help="default: benchmarks/results/<suite>/sources.json"
    )
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument(
        "--reasoning-budget",
        type=int,
        default=1024,
        help="max thinking tokens for reasoning models (-1 unlimited, 0 off)",
    )
    ap.add_argument(
        "--prepare-only", action="store_true", help="only collect and freeze the sources, then exit"
    )
    ap.add_argument(
        "--reasoning",
        choices=["auto", "on", "off"],
        default="auto",
        help="thinking mode for models that support it; 'off' saves results as <model>-nothink",
    )
    ap.add_argument(
        "--rescore",
        action="store_true",
        help="re-score saved answers with the current scorer (no models are run)",
    )
    args = ap.parse_args()

    global RESULTS
    RESULTS = RESULTS_ROOT / Path(args.questions).stem
    args.sources = args.sources or str(RESULTS / "sources.json")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "logs").mkdir(exist_ok=True)
    models = [m for m in load_models(Path(args.models)) if not args.only or m["name"] in args.only]
    if args.reasoning == "off":
        for m in models:
            m["name"] += "-nothink"
    base = RAGConfig(
        retrieval_mode="web", fetch_pages=True, llm_backend="openai",
        max_new_tokens=args.max_new_tokens, temperature=0.6, top_p=0.95, request_timeout=600,
    )  # fmt: skip

    if args.prepare_only:
        prepare_sources(Path(args.questions), Path(args.sources), base)
        return
    if args.rescore:
        rescore(Path(args.questions), Path(args.sources), base, Path(args.models))
        return

    summary_path = RESULTS / "summary.json"
    summary: dict[str, dict] = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    for m in models:
        gguf = cached_path(m["repo"], m["file"])
        if gguf is None:
            print(f"skip {m['name']}: not downloaded yet ({m['repo']}/{m['file']})")
            continue
        size_gb = gguf.stat().st_size / 1e9
        port = free_port()
        print(f"\n=== {m['name']} ({size_gb:.2f} GB) on :{port}", flush=True)
        proc = start_server(
            gguf,
            port,
            RESULTS / "logs" / f"{m['name']}.log",
            args.ctx,
            args.reasoning_budget,
            args.reasoning,
        )
        rss = PeakRSS(proc.pid)
        rss.start()
        row = {"name": m["name"], "file": m["file"], "size_gb": size_gb, "notes": m["notes"]}
        try:
            row["load_s"] = wait_healthy(port, proc)
            results = run_eval(
                args.questions, [f"{m['name']}@http://127.0.0.1:{port}/v1"], base,
                out_path=RESULTS / f"{m['name']}.jsonl", sources_path=args.sources,
            )  # fmt: skip
            row.update(aggregate(results))
        except Exception as e:
            row["errors"] = f"{type(e).__name__}: {e}"
            print(f"  FAILED: {row['errors']}", file=sys.stderr)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            row["peak_rss_gb"] = rss.stop()
            row["min_free_pct"] = rss.min_free_pct
        summary[m["name"]] = row
        summary_path.write_text(json.dumps(summary, indent=1))

    rows = ordered_rows(summary, Path(args.models))
    (RESULTS / "summary.md").write_text(summarize(rows) + "\n")
    print("\n" + summarize(rows))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
