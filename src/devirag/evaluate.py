"""Compare LLMs on the same questions *and the same retrieved sources*.

Retrieval runs once per question and every model answers from the identical prompt, so
differences come from the model, not from search results changing between runs.

questions.jsonl, one object per line:
    {"question": "...", "expect": ["keyword", ...], "unanswerable": false}

- ``expect``: strings that a correct answer should contain (case-insensitive).
- ``unanswerable``: true if the sources shouldn't support an answer; the model scores if it
  declines instead of making something up.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .config import RAGConfig
from .documents import Document
from .llm import LLM, complete, make_llm
from .pipeline import DeviRAG
from .prompts import build_messages
from .store import ScoredDocument

DECLINE_PATTERNS = re.compile(
    r"(?:don't know|do not know|"
    r"(?:not|n't) (?:mention|mentioned|state|stated|provide|provided|specify|specified|"
    r"include|included|contain|contained|found|available|given|listed|reported|recorded|say|said)|"
    r"no (?:information|mention|sources|data|details)|none of the (?:provided |given )?sources|"
    r"(?:cannot|can't|can not|unable to) (?:find|determine|answer|be answered|confirm)|"
    r"(?:sources|context) (?:do|does)(?: not|n't)|(?:sources|context) lacks?\b)",
    re.I,
)


@dataclass
class Result:
    model: str
    question: str
    answer: str
    reasoning_chars: int
    latency: float
    keyword_recall: float | None
    citations_valid: bool
    cited: bool
    declined: bool
    correct_decline: bool | None
    error: str = ""
    n_sources: int = 0
    completion_tokens: int | None = None
    gen_tokens_per_s: float | None = None
    prompt_tokens_per_s: float | None = None
    kind: str = "answerable"
    # Do the sources the answer cites contain every expected keyword? (None: not scored)
    grounded: bool | None = None


def is_decline(answer: str) -> bool:
    """Does the answer say the sources lack the information? Markdown emphasis and curly
    apostrophes are ignored: models write "the sources do **not** contain", "don\u2019t"."""
    text = re.sub(r"[*_`]+", "", answer).replace("\u2019", "'")
    return bool(DECLINE_PATTERNS.search(text))


_DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"})


def cited_numbers(answer: str) -> list[int]:
    """Citation numbers in an answer: [1], [2][3], [1, 2], [1-3], and 【1】 as some models
    write them."""
    answer = answer.replace("\u3010", "[").replace("\u3011", "]")
    nums: list[int] = []
    for group in re.findall(r"\[(\d+(?:\s*[,\u2013-]\s*\d+)*)\]", answer):
        for part in re.split(r"\s*,\s*", group):
            if re.search(r"[\u2013-]", part):
                a, b = (int(x) for x in re.split(r"\s*[\u2013-]\s*", part))
                nums.extend(range(a, b + 1) if 0 < b - a < 20 else [a, b])
            else:
                nums.append(int(part))
    return nums


def citation_check(answer: str, n_sources: int) -> tuple[bool, bool]:
    nums = cited_numbers(answer)
    return bool(nums), all(1 <= n <= n_sources for n in nums)


def normalize(text: str) -> str:
    """Compare text the way a reader would: Unicode-normalised (no-break spaces, the
    non-breaking hyphen), lowercase, and without thousands separators ("2,637" == "2637")."""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).lower()
    return re.sub(r"(?<=\d)[, ](?=\d{3}\b)", "", text)


def score(
    model: str,
    q: dict,
    answer: str,
    reasoning: str,
    latency: float,
    n_sources: int,
    sources: list[str] | None = None,
) -> Result:
    """``q["kind"]``: answerable (default) | unanswerable | partial (answer one part,
    decline the other) | false_premise (should correct the premise; scored by ``expect``)."""
    kind = q.get("kind") or ("unanswerable" if q.get("unanswerable") else "answerable")
    # Each expected item is a keyword or a list of acceptable alternatives (sources can
    # legitimately disagree, e.g. tungsten melts at 3422 or 3410 degrees C).
    groups = [
        [normalize(a) for a in (e if isinstance(e, list) else [e])] for e in q.get("expect", [])
    ]
    ans = normalize(answer)
    found = [next((a for a in g if a in ans), None) for g in groups]
    recall = (sum(f is not None for f in found) / len(groups)) if groups else None
    cited, valid = citation_check(answer, n_sources)
    declined = is_decline(answer)
    correct_decline = declined if kind in ("unanswerable", "partial") else None
    grounded = None
    if groups and sources is not None and kind != "unanswerable":
        # Every expected fact the answer states is in a source it cites. An answer that
        # states none of them (e.g. a decline) is not grounded.
        stated = [f for f in found if f is not None]
        cited_text = normalize(
            " ".join(sources[n - 1] for n in set(cited_numbers(answer)) if 1 <= n <= len(sources))
        )
        grounded = bool(stated) and all(f in cited_text for f in stated)
    return Result(
        model,
        q["question"],
        answer,
        len(reasoning),
        latency,
        recall,
        valid,
        cited,
        declined,
        correct_decline,
        n_sources=n_sources,
        kind=kind,
        grounded=grounded,
    )


def parse_model_spec(spec: str, base: RAGConfig) -> RAGConfig:
    """``model`` or ``model@http://host:port/v1`` or ``transformers:org/model``."""
    backend = base.llm_backend
    if spec.startswith(("transformers:", "openai:")):
        backend, spec = spec.split(":", 1)
    model, _, url = spec.partition("@")
    return dataclasses.replace(
        base, llm_backend=backend, llm_model=model, llm_base_url=url or base.llm_base_url
    )


def save_sources(cache: dict[str, list[ScoredDocument]], path: str | Path) -> None:
    data = {
        q: [
            {"text": h.doc.text, "metadata": h.doc.metadata, "score": h.score, "origin": h.origin}
            for h in hits
        ]
        for q, hits in cache.items()
    }
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1))


def load_sources(path: str | Path) -> dict[str, list[ScoredDocument]]:
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    return {
        q: [
            ScoredDocument(Document(h["text"], h["metadata"]), h["score"], h["origin"])
            for h in hits
        ]
        for q, hits in data.items()
    }


def run_eval(
    questions_path: str | Path,
    model_specs: list[str],
    config: RAGConfig,
    out_path: str | Path | None = None,
    sources_path: str | Path | None = None,
) -> list[Result]:
    questions = [
        json.loads(line) for line in Path(questions_path).read_text().splitlines() if line.strip()
    ]
    cache = load_sources(sources_path) if sources_path else {}
    rag = DeviRAG(config)
    prepared = []
    for q in questions:
        hits = cache.get(q["question"])
        if not hits:
            hits = rag.retrieve(q["question"])
            if not hits:  # usually search rate limiting; one slower retry
                time.sleep(5)
                hits = rag.retrieve(q["question"])
            cache[q["question"]] = hits
        messages, used = build_messages(q["question"], hits, config.max_context_chars)
        prepared.append((q, messages, used))
    if sources_path:
        save_sources(cache, sources_path)

    results: list[Result] = []
    for spec in model_specs:
        llm: LLM = make_llm(parse_model_spec(spec, config))
        for q, messages, used in prepared:
            t0 = time.perf_counter()
            try:
                c = complete(llm, messages)
                res = score(
                    llm.name,
                    q,
                    c.answer,
                    c.reasoning,
                    time.perf_counter() - t0,
                    len(used),
                    [f"{h.doc.title}\n{h.doc.text}" for h in used],
                )
                stats = getattr(llm, "last_stats", {}) or {}
                res.completion_tokens = stats.get("completion_tokens", stats.get("predicted_n"))
                res.gen_tokens_per_s = stats.get("predicted_per_second")
                res.prompt_tokens_per_s = stats.get("prompt_per_second")
            except Exception as e:
                res = Result(
                    llm.name,
                    q["question"],
                    "",
                    0,
                    time.perf_counter() - t0,
                    None,
                    False,
                    False,
                    False,
                    None,
                    error=f"{type(e).__name__}: {e}",
                    n_sources=len(used),
                )
            results.append(res)
            print(f"  {llm.name} | {res.latency:5.1f}s | {q['question'][:60]}", flush=True)
        del llm  # free a local model before loading the next one

    if out_path:
        with Path(out_path).open("w") as fh:
            for r in results:
                fh.write(json.dumps(dataclasses.asdict(r), ensure_ascii=False) + "\n")
    return results


def summarize(results: list[Result]) -> str:
    """Answerable questions whose retrieval came back empty are a retrieval failure, not a
    model failure: they're counted separately and left out of recall/citation scores."""
    rows = [
        "| model | n | errors | no sources | avg latency (s) | keyword recall | cites sources "
        "| valid citations | correct declines |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model in dict.fromkeys(r.model for r in results):
        rs = [r for r in results if r.model == model]
        ok = [r for r in rs if not r.error]
        scored = [r for r in ok if r.n_sources > 0 or r.correct_decline is not None]

        def pct(vals: list[bool | float]) -> str:
            return f"{100 * sum(vals) / len(vals):.0f}%" if vals else "-"

        rows.append(
            f"| {model} | {len(rs)} | {len(rs) - len(ok)} | "
            f"{sum(1 for r in rs if r.n_sources == 0)} | "
            f"{(sum(r.latency for r in ok) / len(ok)) if ok else 0:.1f} | "
            f"{pct([r.keyword_recall for r in scored if r.keyword_recall is not None])} | "
            f"{pct([r.cited for r in scored if r.correct_decline is None])} | "
            f"{pct([r.citations_valid for r in scored])} | "
            f"{pct([r.correct_decline for r in ok if r.correct_decline is not None])} |"
        )
    return "\n".join(rows)
