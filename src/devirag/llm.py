"""LLM backends.

Every backend turns chat messages into a stream of ``Delta`` events, each tagged as either
``reasoning`` (a thinking model's scratchpad) or ``answer``. Reasoning can arrive in a
separate API field (vLLM / DeepSeek ``reasoning_content``, Ollama / OpenRouter
``reasoning``) or inline as ``<think>...</think>``; both end up as ``reasoning`` deltas.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from .config import RAGConfig

logger = logging.getLogger(__name__)

Message = dict[str, str]
Kind = Literal["reasoning", "answer"]


@dataclass
class Delta:
    kind: Kind
    text: str


@dataclass
class Completion:
    answer: str
    reasoning: str = ""


class LLM(Protocol):
    name: str

    def stream(self, messages: list[Message]) -> Iterator[Delta]: ...


def complete(llm: LLM, messages: list[Message]) -> Completion:
    answer, reasoning = [], []
    for d in llm.stream(messages):
        (reasoning if d.kind == "reasoning" else answer).append(d.text)
    return Completion("".join(answer).strip(), "".join(reasoning).strip())


# --------------------------------------------------------------------------------------------
# <think> handling
# --------------------------------------------------------------------------------------------

OPEN, CLOSE = "<think>", "</think>"


class ThinkSplitter:
    """Incrementally splits ``<think>...</think>`` out of streamed text, even when a tag is
    cut across chunk boundaries. ``starts_in_reasoning`` covers chat templates (e.g.
    DeepSeek-R1 distills) that put the opening ``<think>`` in the prompt, so the model only
    ever emits the closing tag."""

    def __init__(self, starts_in_reasoning: bool = False):
        self.in_think = starts_in_reasoning
        self.buf = ""
        self.seen_any = False

    def feed(self, text: str) -> list[Delta]:
        self.buf += text
        out: list[Delta] = []
        while self.buf:
            tag = CLOSE if self.in_think else OPEN
            idx = self.buf.find(tag)
            if idx >= 0:
                self._emit(out, self.buf[:idx])
                self.buf = self.buf[idx + len(tag) :]
                self.in_think = not self.in_think
                continue
            # Hold back a possible partial tag at the end of the buffer.
            keep = _partial_suffix(self.buf, tag)
            self._emit(out, self.buf[: len(self.buf) - keep])
            self.buf = self.buf[len(self.buf) - keep :]
            break
        return out

    def flush(self) -> list[Delta]:
        out: list[Delta] = []
        self._emit(out, self.buf)
        self.buf = ""
        return out

    def _emit(self, out: list[Delta], text: str) -> None:
        if not text:
            return
        kind: Kind = "reasoning" if self.in_think else "answer"
        if kind == "answer" and not self.seen_any:
            text = text.lstrip()
            if not text:
                return
        self.seen_any = self.seen_any or kind == "answer"
        if out and out[-1].kind == kind:
            out[-1].text += text
        else:
            out.append(Delta(kind, text))


def _partial_suffix(text: str, tag: str) -> int:
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


def split_think(text: str) -> Completion:
    """Non-streaming helper. Handles a missing opening tag (``reasoning</think>answer``)."""
    starts_open = CLOSE in text and (OPEN not in text or text.index(CLOSE) < text.index(OPEN))
    s = ThinkSplitter(starts_in_reasoning=starts_open)
    deltas = s.feed(text) + s.flush()
    answer = "".join(d.text for d in deltas if d.kind == "answer").strip()
    reasoning = "".join(d.text for d in deltas if d.kind == "reasoning").strip()
    return Completion(answer, reasoning)


# --------------------------------------------------------------------------------------------
# OpenAI-compatible servers (Ollama, LM Studio, vLLM, llama.cpp, SGLang, hosted APIs)
# --------------------------------------------------------------------------------------------


THINKING_MODES = ("auto", "on", "off")


def thinking_fields(mode: str) -> dict[str, Any]:
    """Request fields that switch thinking on or off across OpenAI-compatible servers.
    llama.cpp, vLLM and SGLang pass ``chat_template_kwargs`` to the model's chat template
    (Qwen3.5 and Gemma 4 read ``enable_thinking``, Inkling 2 reads ``reasoning_effort``);
    Ollama reads the top-level ``reasoning_effort``. Servers ignore fields they don't know,
    but strict hosted APIs may reject them, which is why "auto" sends nothing."""
    if mode not in THINKING_MODES:
        raise ValueError(f"llm_thinking must be one of {THINKING_MODES}, not {mode!r}")
    if mode == "off":
        return {
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"},
        }
    if mode == "on":
        return {"chat_template_kwargs": {"enable_thinking": True}}
    return {}


def template_kwargs(mode: str) -> dict[str, Any]:
    """Chat-template variables for in-process (transformers) generation."""
    return thinking_fields(mode).get("chat_template_kwargs", {})


def request_extras(cfg: RAGConfig) -> dict[str, Any]:
    """Thinking fields merged with ``llm_extra_body``; the user's own fields win."""
    extras = thinking_fields(cfg.llm_thinking)
    for key, value in (cfg.llm_extra_body or {}).items():
        if isinstance(value, dict) and isinstance(extras.get(key), dict):
            extras[key] = {**extras[key], **value}
        else:
            extras[key] = value
    return extras


class OpenAICompatibleLLM:
    def __init__(self, config: RAGConfig, client: Any = None):
        from openai import OpenAI

        self.config = config
        self.name = config.llm_model
        self.client = client or OpenAI(
            base_url=config.llm_base_url,
            api_key=config.resolved_api_key(),
            timeout=config.request_timeout,
        )
        # Token counts and server timings of the most recent call, when the server reports
        # them (usage: OpenAI-style; timings: llama.cpp's llama-server).
        self.last_stats: dict[str, Any] = {}

    def stream(self, messages: list[Message]) -> Iterator[Delta]:
        cfg = self.config
        self.last_stats = {}
        stream = self.client.chat.completions.create(
            model=cfg.llm_model,
            messages=messages,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_new_tokens,
            stream=True,
            stream_options={"include_usage": True},
            extra_body=request_extras(cfg) or None,
        )
        splitter = ThinkSplitter()
        for chunk in stream:
            self._record_stats(chunk)
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            extra = getattr(delta, "model_extra", None) or {}
            reasoning = (
                getattr(delta, "reasoning_content", None)
                or extra.get("reasoning_content")
                or extra.get("reasoning")
            )
            if reasoning:
                yield Delta("reasoning", reasoning)
            if delta.content:
                yield from splitter.feed(delta.content)
        yield from splitter.flush()

    def _record_stats(self, chunk: Any) -> None:
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            self.last_stats["prompt_tokens"] = usage.prompt_tokens
            self.last_stats["completion_tokens"] = usage.completion_tokens
        timings = (getattr(chunk, "model_extra", None) or {}).get("timings")
        if isinstance(timings, dict):
            for key in ("prompt_per_second", "predicted_per_second", "prompt_n", "predicted_n"):
                if key in timings:
                    self.last_stats[key] = timings[key]


# --------------------------------------------------------------------------------------------
# In-process Hugging Face transformers
# --------------------------------------------------------------------------------------------


class TransformersLLM:
    def __init__(self, config: RAGConfig):
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ImportError("The transformers backend needs: pip install 'devirag[local]'") from e

        self.config = config
        self.name = config.llm_model
        kwargs: dict[str, Any] = {"device_map": config.device_map, "dtype": config.torch_dtype}
        if config.attn_implementation:
            kwargs["attn_implementation"] = config.attn_implementation
        if config.quantization != "none":
            kwargs["quantization_config"] = _bnb_config(config.quantization)
        logger.info("Loading %s (%s)", config.llm_model, kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(config.llm_model)
        self.model = AutoModelForCausalLM.from_pretrained(config.llm_model, **kwargs)
        self.model.eval()
        self._lock = threading.Lock()  # one generate() at a time per loaded model

    def _encode(self, messages: list[Message]) -> tuple[dict[str, Any], bool]:
        tok = self.tokenizer
        if tok.chat_template:
            prompt = tok.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                **template_kwargs(self.config.llm_thinking),
            )
        else:  # base model without a chat template
            prompt = "\n\n".join(m["content"] for m in messages) + "\n\nAnswer:"
        # Some reasoning templates pre-open the think block in the prompt.
        starts_in_reasoning = prompt.rstrip().endswith(OPEN)
        # The template already contains BOS etc., so don't add special tokens twice.
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
        return {k: v.to(self.model.device) for k, v in enc.items()}, starts_in_reasoning

    def _gen_kwargs(self) -> dict[str, Any]:
        cfg = self.config
        kw: dict[str, Any] = {
            "max_new_tokens": cfg.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if cfg.temperature > 0:
            kw.update(do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p)
        else:
            kw.update(do_sample=False)
        return kw

    def stream(self, messages: list[Message]) -> Iterator[Delta]:
        from transformers import TextIteratorStreamer

        inputs, starts_in_reasoning = self._encode(messages)
        # A fresh streamer per call: sharing one across requests interleaves their tokens.
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=self.config.request_timeout,
        )
        errors: list[BaseException] = []

        def run() -> None:
            try:
                with self._lock:
                    self.model.generate(**inputs, **self._gen_kwargs(), streamer=streamer)
            except BaseException as e:  # surface errors from the worker thread
                errors.append(e)
                streamer.on_finalized_text("", stream_end=True)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        splitter = ThinkSplitter(starts_in_reasoning)
        try:
            for text in streamer:
                yield from splitter.feed(text)
            yield from splitter.flush()
        finally:
            thread.join()
        if errors:
            raise errors[0]


def _bnb_config(mode: str):
    import torch
    from transformers import BitsAndBytesConfig

    if mode == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    compute = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute,
        bnb_4bit_use_double_quant=True,
    )


def make_llm(config: RAGConfig) -> LLM:
    if config.llm_backend == "transformers":
        return TransformersLLM(config)
    return OpenAICompatibleLLM(config)
