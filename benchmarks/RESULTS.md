# Local model benchmark

Which small model should answer DeviRAG questions on a laptop? Eleven models, all GGUF files
of 8 GB or less, were run through the same retrieval-augmented questions on one machine.

**Recommendation for a 16 GB Mac: Ministral 3 8B** (Unsloth `UD-Q4_K_XL`, 5.3 GB). It was the
only fast model with a perfect score on both question sets: right answers, cited, citations
that hold the answer, and correct declines, at a median of 16–22 s per answer.

- **Smaller or more careful:** Qwen3.5-4B (2.9 GB) also scored perfectly, but takes about a
  minute per answer because it thinks for ~1,000 tokens first.
- **Fastest:** LFM2.5-8B-A1B (12 s; 47 tokens/s, only ~1B of its 8B parameters are active per
  token). It turns down false-premise questions ("the sources do not contain the answer")
  instead of correcting the premise.
- **Inkling 2 Mini** fits only as Unsloth's 1.6-bit `UD-IQ1_S` (7.8 GB). Even at that size it
  scored perfectly on both sets, but it leaves a 16 GB Mac about 11% free memory and runs at
  ~9 tokens/s. Worth it on a machine with more memory, not on this one.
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
