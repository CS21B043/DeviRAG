import json

import httpx
import pytest

from devirag.config import RAGConfig
from devirag.llm import Delta, OpenAICompatibleLLM, ThinkSplitter, complete, split_think


def run(splitter: ThinkSplitter, pieces: list[str]) -> list[Delta]:
    out: list[Delta] = []
    for p in pieces:
        out += splitter.feed(p)
    out += splitter.flush()
    merged: list[Delta] = []
    for d in out:
        if merged and merged[-1].kind == d.kind:
            merged[-1] = Delta(d.kind, merged[-1].text + d.text)
        else:
            merged.append(d)
    return merged


TEXT = "<think>plan it</think>\n\nFinal answer [1]."


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 100])
def test_think_split_across_any_boundary(size):
    pieces = [TEXT[i : i + size] for i in range(0, len(TEXT), size)]
    assert run(ThinkSplitter(), pieces) == [
        Delta("reasoning", "plan it"),
        Delta("answer", "Final answer [1]."),
    ]


def test_think_starts_open_when_template_preopens():
    out = run(ThinkSplitter(starts_in_reasoning=True), ["reason", "ing</th", "ink>ans", "wer"])
    assert out == [Delta("reasoning", "reasoning"), Delta("answer", "answer")]


def test_no_think_tags_and_lookalike_text():
    assert run(ThinkSplitter(), ["a < b and <thin", " ice"]) == [
        Delta("answer", "a < b and <thin ice")
    ]


def test_split_think_non_streaming():
    assert split_think("r1</think> ans").answer == "ans"
    assert split_think("r1</think> ans").reasoning == "r1"
    assert split_think("plain").answer == "plain"
    assert split_think("<think>x</think>y").reasoning == "x"


def _sse(chunks: list[dict]) -> bytes:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return body.encode()


def _chunk(delta: dict) -> dict:
    return {
        "id": "x",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }


def make_llm(chunks: list[dict], seen: list) -> OpenAICompatibleLLM:
    from openai import OpenAI

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, content=_sse(chunks), headers={"content-type": "text/event-stream"}
        )

    client = OpenAI(
        base_url="http://test/v1",
        api_key="k",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cfg = RAGConfig(llm_model="m", max_new_tokens=77, llm_extra_body={"reasoning_effort": "low"})
    return OpenAICompatibleLLM(cfg, client=client)


def test_openai_backend_reasoning_field_and_inline_think():
    seen: list = []
    llm = make_llm(
        [
            _chunk({"role": "assistant", "reasoning_content": "field-reasoning "}),
            _chunk({"reasoning": "more"}),
            _chunk({"content": "<think>inline</th"}),
            _chunk({"content": "ink>Hello"}),
            _chunk({"content": " world [1]"}),
        ],
        seen,
    )
    c = complete(llm, [{"role": "user", "content": "hi"}])
    assert c.answer == "Hello world [1]"
    assert c.reasoning == "field-reasoning moreinline"
    body = seen[0]
    assert body["model"] == "m" and body["max_tokens"] == 77 and body["stream"] is True
    assert body["reasoning_effort"] == "low"  # extra_body passthrough


def test_openai_backend_records_usage_and_llamacpp_timings():
    seen: list = []
    final = {
        "id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
        "timings": {"prompt_n": 120, "prompt_per_second": 410.5, "predicted_n": 30,
                    "predicted_per_second": 42.25},
    }  # fmt: skip
    llm = make_llm([_chunk({"content": "Hi [1]"}), final], seen)
    assert complete(llm, [{"role": "user", "content": "q"}]).answer == "Hi [1]"
    assert llm.last_stats == {
        "prompt_tokens": 120, "completion_tokens": 30, "prompt_per_second": 410.5,
        "predicted_per_second": 42.25, "prompt_n": 120, "predicted_n": 30,
    }  # fmt: skip
    assert seen[0]["stream_options"] == {"include_usage": True}


def test_thinking_switch_request_fields():
    from devirag.llm import request_extras

    assert request_extras(RAGConfig()) == {}  # auto: nothing a strict API could reject
    off = request_extras(RAGConfig(llm_thinking="off"))
    assert off["reasoning_effort"] == "none"  # Ollama
    assert off["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "none"}
    on = request_extras(RAGConfig(llm_thinking="on"))
    assert on == {"chat_template_kwargs": {"enable_thinking": True}}
    # The user's own extra_body wins, and chat_template_kwargs are merged key by key.
    mixed = request_extras(
        RAGConfig(
            llm_thinking="off",
            llm_extra_body={"reasoning_effort": "low", "chat_template_kwargs": {"x": 1}},
        )
    )
    assert mixed["reasoning_effort"] == "low"
    assert mixed["chat_template_kwargs"] == {
        "enable_thinking": False,
        "reasoning_effort": "none",
        "x": 1,
    }
    with pytest.raises(ValueError, match="llm_thinking"):
        request_extras(RAGConfig(llm_thinking="maybe"))


def test_thinking_off_reaches_the_request_body():
    seen: list = []
    llm = make_llm([_chunk({"content": "ok"})], seen)
    llm.config = RAGConfig(llm_model="m", llm_thinking="off")
    complete(llm, [{"role": "user", "content": "hi"}])
    assert seen[0]["chat_template_kwargs"]["enable_thinking"] is False
