# Local model benchmark

Which small model should answer DeviRAG questions on a laptop? Eleven models, all GGUF files
of 8 GB or less, were run through the same retrieval-augmented questions on one machine.

**Recommendation for a 16 GB Mac:**

- **Qwen3.5-4B with thinking turned off** (Unsloth `UD-Q4_K_XL`, 2.9 GB): perfect on both
  question sets (right answers, cited, citations that hold the answer, correct declines) at a
  median of 7–10 s per answer. Smallest and fastest of the perfect scorers, but you have to
  turn thinking off (`devirag --thinking off`, see [Thinking off](#thinking-off)); with
  thinking on it takes about a minute per answer.
- **Ministral 3 8B** (Unsloth `UD-Q4_K_XL`, 5.3 GB): also perfect on both sets, 16–22 s per
  answer, and it never thinks, so it needs no server settings. DeviRAG's default model.

Also worth knowing:

- **Qwen3.5-9B** with thinking off matched the 4B model's perfect scores at 16 s; with
  thinking on it took 110 s for the same result.
- **Fastest:** LFM2.5-8B-A1B (12 s; 47 tokens/s, only ~1B of its 8B parameters are active per
  token). It turns down false-premise questions ("the sources do not contain the answer")
  instead of correcting the premise, and its thinking can't be turned off.
- **Inkling 2 Mini** fits only as Unsloth's 1.6-bit `UD-IQ1_S` (7.8 GB). Even at that size it
  scored perfectly on both sets, but it leaves a 16 GB Mac about 11% free memory, runs at
  ~9 tokens/s, and its thinking can only be reduced (40–48 s per answer), not turned off.
  Worth it on a machine with more memory, not on this one.
- **Avoid for DeviRAG:** Phi-4-mini and DeepSeek-R1-Distill-Qwen-1.5B (the model the original
  notebook used). Both answer correctly but cite sources in only 11–21% of answers, and on the
  hard set they rarely decline what the sources can't answer.

## Hard set (18 questions)

[`questions_hard.jsonl`](questions_hard.jsonl): false premises ("Why did Chandrayaan-3 land
near the Moon's north pole?"), questions with one answerable and one unanswerable part,
comparisons, exact numbers, and questions the sources cannot answer. Speeds here are the
cleanest in this benchmark (prompt cache off, models locked in memory).

| model | GGUF | size | median latency | gen tok/s | recall | cites | grounded | correct declines |
|---|---|---|---|---|---|---|---|---|
| **Ministral 3 8B** | UD-Q4_K_XL | 5.3 GB | 22 s | 11.0 | 100% | 100% | 100% | 100% |
| Qwen3.5-4B | UD-Q4_K_XL | 2.9 GB | 59 s | 20.2 | 100% | 100% | 100% | 100% |
| Qwen3.5-9B | UD-IQ2_M | 3.7 GB | 94 s | 12.5 | 100% | 100% | 100% | 100% |
| Qwen3.5-9B | UD-Q4_K_XL | 6.0 GB | 110 s | 11.1 | 100% | 100% | 100% | 100% |
| Inkling 2 Mini ¹ | UD-IQ1_S | 7.8 GB | 53 s | 9.1 | 100% | 100% | 100% | 100% |
| Granite 4.1 8B | UD-Q4_K_XL | 5.5 GB | 19 s | 12.2 | 100% | 100% | 88% | 100% |
| Gemma 4 12B | UD-Q4_K_XL | 7.4 GB | 116 s | 6.2 | 94% | 100% | 94% | 100% |
| Gemma 4 E4B | UD-Q4_K_XL | 5.1 GB | 37 s | 16.1 | 88% | 88% | 88% | 100% |
| LFM2.5-8B-A1B | UD-Q4_K_XL | 5.4 GB | 12 s | 47.0 | 75% | 88% | 75% | 100% |
| Phi-4-mini | Q4_K_M | 2.5 GB | 7 s | 30.3 | 75% | 19% | 19% | 75% |
| DeepSeek-R1-Distill-Qwen-1.5B | Q4_K_M | 1.1 GB | 11 s | 54.6 | 75% | 12% | 6% | 25% |

¹ Ran with ~11% system memory free, so its speed is a lower bound.

## Thinking off

Six of the models think before answering (DeepSeek-R1-Distill always does). Each was run
again with thinking turned off (`llama-server --reasoning off`), on the same questions and
sources. Median seconds per answer and scores, thinking on → off:

| model | hard set latency | hard set recall / grounded | basic set latency | basic set recall / grounded |
|---|---|---|---|---|
| Qwen3.5-4B | 59 → **7 s** | 100 / 100% → 100 / 100% | 63 → **10 s** | 100 / 100% → 100 / 100% |
| Qwen3.5-9B (UD-Q4_K_XL) | 110 → **16 s** | 100 / 100% → 100 / 100% | 113 → **16 s** | 100 / 100% → 100 / 100% |
| Qwen3.5-9B (UD-IQ2_M) | 94 → **14 s** | 100 / 100% → 94 / 94% | 97 → **13 s** | 100 / 100% → 95 / 89% |
| Gemma 4 12B | 116 → **26 s** | 94 / 94% → 94 / 94% | 76 → **21 s** | 100 / 100% → 100 / 100% |
| Gemma 4 E4B | 37 → **7 s** | 88 / 88% → 75 / 75% | 29 → **6 s** | 100 / 100% → 100 / 100% |
| Inkling 2 Mini ¹ | 53 → 48 s | 100 / 100% → 100 / 100% | 45 → 40 s | 100 / 100% → 100 / 100% |

Correct declines stayed at 100% for every model in both modes.

- For the Qwen models thinking bought nothing on these questions: the same scores, 6–8 times
  slower. The 2-bit Qwen3.5-9B lost one answer without it (it named Noam Shazeer as first
  author of "Attention Is All You Need"; a source mentions him only as first in an early draft).
- Gemma 4 E4B without thinking answers false premises with "the sources do not state why…"
  instead of correcting them.
- ¹ Inkling's template ignores the on/off switch and reads `reasoning_effort` instead. Even at
  `none` it still thinks, about 25% less. LFM2.5-8B-A1B's template has no way to turn thinking
  off, so it was not re-run.

How to turn thinking off: in DeviRAG, `--thinking off` (CLI), `DEVIRAG_LLM_THINKING=off`, or
`RAGConfig(llm_thinking="off")`. It sends the fields llama.cpp, vLLM and SGLang read
(`chat_template_kwargs`) and the one Ollama reads (`reasoning_effort: "none"`); tested here
with llama-server. On the server side, llama-server `--reasoning off` does the same for every
request.

## Basic set (23 questions)

[`questions.jsonl`](questions.jsonl): 19 factual questions and 4 the sources can't answer.
Seven models score perfectly here, so it mainly screens out models that don't cite.

| model | median latency | recall | cites | grounded | correct declines |
|---|---|---|---|---|---|
| Ministral 3 8B | 16 s | 100% | 100% | 100% | 100% |
| Granite 4.1 8B | 15 s | 100% | 100% | 95% | 100% |
| LFM2.5-8B-A1B | 11 s | 95% | 100% | 95% | 100% |
| Gemma 4 E4B | 29 s | 100% | 100% | 100% | 100% |
| Qwen3.5-4B ² | 63 s | 100% | 100% | 100% | 100% |
| Qwen3.5-9B UD-IQ2_M ² | 97 s | 100% | 100% | 100% | 100% |
| Qwen3.5-9B UD-Q4_K_XL ² | 113 s | 100% | 100% | 100% | 100% |
| Gemma 4 12B ² | 76 s | 100% | 100% | 100% | 100% |
| Inkling 2 Mini UD-IQ1_S ² | 45 s | 100% | 100% | 100% | 100% |
| Phi-4-mini | 6 s | 100% | 21% | 21% | 100% |
| DeepSeek-R1-Distill-Qwen-1.5B | 8 s | 95% | 11% | 11% | 100% |

² Ran with under 20% system memory free (several before the prompt-cache fix below); use the
hard-set timings for these models.

## What the columns mean

- **recall**: share of expected keywords found in the answer. Numbers are compared without
  thousands separators, text after Unicode normalisation; an expected answer may list
  alternatives when the sources disagree (tungsten melts at 3422 °C, older sources say 3410).
- **cites**: the answer cites at least one source (`[1]`, `[1, 2]`, `[1-3]`, `【1】`).
- **grounded**: every expected fact the answer states appears in a source it cites. This
  catches right answers with wrong citations (Granite: "classes began on 5 August 2015 [3]",
  when the date is only in source [5]). Answers that state none of the facts are not grounded.
- **correct declines**: on questions the sources can't answer (fully or in part), the answer
  says so instead of inventing something.
- **latency**: median seconds per answer, including thinking. **gen tok/s**: median generation
  speed reported by llama-server.

## Setup

- MacBook with Apple M4 and 16 GB unified memory, macOS 15.5, on power.
- llama.cpp `llama-server` 1.1.1 (Homebrew, Metal), all layers on the GPU, 8K context, one
  slot, `--jinja`, `--reasoning-format deepseek`, `--reasoning-budget 1024`.
- GGUF files from Unsloth on Hugging Face ([`models.tsv`](models.tsv) has the exact files).
- DeviRAG web retrieval with `--fetch-pages`. Sources were collected once per question set and
  frozen, so every model saw byte-identical sources. Every expected answer was checked to be
  present in its sources.
- Generation: temperature 0.6, top-p 0.95, up to 2,048 new tokens.

Per-answer results (every answer, its scores and timings) are in
[`results/`](results/), one JSONL file per model and question set, with `summary.md` per set.
The frozen sources are not committed: they are text copied from other people's web pages.
`--prepare-only` collects new ones, but the web changes, so they won't be byte-identical.

Reproduce:

```bash
uv run python benchmarks/run_llamacpp.py --questions benchmarks/questions_hard.jsonl --prepare-only
uv run python benchmarks/run_llamacpp.py --questions benchmarks/questions_hard.jsonl
```

## Running local models on a 16 GB Mac

What this benchmark ran into, and what to do about it:

- **Turn off or cap llama-server's prompt cache** (`--cache-ram 0`). By default it keeps up to
  8 GB of past prompt state in memory, about 1 GB per prompt here. A 7 GB model plus that cache
  drove the machine into swap: Gemma 4 12B fell from 6.5 to 0.2 tokens/s.
- **Lock the model in memory** (`--load-mode mmap+mlock`; older builds: `--mlock`). Otherwise
  macOS compresses the weights under memory pressure, and a 4B model took a minute per answer
  with long stalls.
- **Keep about 4 GB free beyond the model file** for the 8K context and the OS. Models of
  7–8 GB fit, but only with other apps closed.
- **Long runs need the Mac awake.** Closing the lid sleeps the machine even with `caffeinate`.

## Limits

- 41 questions in total, written by the author, one run per model at temperature 0.6: treat
  differences of one or two answers as noise.
- Keyword scoring checks that the answer contains the expected fact, not that everything else
  in it is right. Misses were spot-checked by hand; the ones that turned out to be scorer or
  question errors led to fixes, which were then applied to every model's saved answers.
- One machine and one inference engine. MLX or a different quantisation may change the speed
  ranking; quality differences between quantisations of the same model were small here
  (Qwen3.5-9B at 2-bit matched 4-bit).
